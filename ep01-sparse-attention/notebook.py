# %% [markdown]
# # 第 1 集 · 稀疏注意力：只看值得看的
#
# 配套《前沿模型拆解》第 1 集。你会亲手做三件事：
#
# 1. **算账**：用 MiniMax 论文的公式，复现“1M 上下文下注意力计算量降到 1/28.4”；
# 2. **造轮子**：从零写一个 DeepSeek Sparse Attention（DSA）的索引器，走完“预热 → 稀疏训练”两个阶段；
# 3. **做对照**：和滑动窗口、随机选择、理想选择（oracle）、按块选择比一比，看清它的优点和代价。
#
# 笔记本电脑 CPU 上约 1 分钟跑完；有 GPU 或 Apple 芯片会自动使用。
#
# > 这是**教学用的小实验**：1 层注意力、合成数据。它能说明机制，不能替代论文里的大模型结论。

# %%
import copy, json, math, time
import matplotlib.pyplot as plt
import torch, torch.nn as nn, torch.nn.functional as F

T_START = time.time()
dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
torch.manual_seed(0)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25})
RESULTS = {}          # 视频里引用的实验数字都来自这里
print("device:", dev, "| torch", torch.__version__)

# %% [markdown]
# ## 1 · 先算账：长上下文到底贵在哪
#
# 设查询头数 $H_q$、KV 头数 $H_{kv}$、头维度 $d_h$、序列长度 $N$。[MiniMax Sparse Attention](https://arxiv.org/abs/2606.13392) 式 (12) 给出整段序列的因果注意力 FLOPs（$kB_k$ 是选中的 token 总数）：
#
# $$F_{\text{dense}} = 2 H_q d_h N^2 \qquad F_{\text{sparse}} = \underbrace{H_{kv}\, d_{idx} N^2}_{\text{索引器}} + \underbrace{4 H_q d_h N \cdot kB_k}_{\text{只对选中的 token 做注意力}}$$
#
# 注意：索引器仍然是 $O(N^2)$，只是**常数小得多**（头少、维度低、精度低）。稀疏注意力没有消灭平方项，它把平方项变便宜了。

# %%
Hq, Hkv, d, d_idx, budget = 64, 4, 128, 128, 16 * 128     # 论文 109B 实验模型：选 16 个块，每块 128 个 token
dense_flops  = lambda N: 2 * Hq * d * N                    # 平均到每个 token（整段除以 N）
index_flops  = lambda N: Hkv * d_idx * N
select_flops = lambda N: 4 * Hq * d * min(budget, N / 2)
sparse_flops = lambda N: index_flops(N) + select_flops(N)

for N in (8_192, 131_072, 1_048_576):
    print(f"N={N:>9,}  dense {dense_flops(N)/1e9:6.2f} G   sparse {sparse_flops(N)/1e9:5.3f} G   -> {dense_flops(N)/sparse_flops(N):4.1f}x")
N1M = 2**20
ratio = dense_flops(N1M) / sparse_flops(N1M)
assert abs(ratio - 28.4) < 0.05, ratio                     # 与论文公布的 28.4x 一致
RESULTS["flops_ratio_1m"], RESULTS["index_share_1m"] = ratio, index_flops(N1M) / sparse_flops(N1M)
print(f"\n1M 时，稀疏方案里索引器自己占了 {RESULTS['index_share_1m']:.0%} 的计算量：这正是 IndexShare、QSA 的池化索引要解决的问题")

# %%
Ns = [2**i for i in range(12, 21)]
fig, ax = plt.subplots(figsize=(6.4, 3.6))
ax.loglog(Ns, [dense_flops(n) for n in Ns], "o-", label="dense")
ax.loglog(Ns, [sparse_flops(n) for n in Ns], "o-", label="sparse (total)")
ax.loglog(Ns, [index_flops(n) for n in Ns], "--", label="  indexer part")
ax.set(xlabel="context length N", ylabel="attention FLOPs per token", title="Attention cost per token (MSA eq. 12)")
ax.legend(); plt.show()

# %% [markdown]
# ## 2 · 一个最小的长上下文任务：翻笔记
#
# 上下文是 $L$ 条“笔记”，每条 = 一个随机编码（键）+ 一个值。查询给出**带噪声的键**，要求答出对应的值。
# 答案可能在上下文的任何位置，所以“只看最近”一定会失败，这正是长上下文检索的本质困难。

# %%
C, NV = 32, 32                       # 键的维度；值的种类（瞎猜正确率 1/32 ≈ 3%）

def make_batch(B, L, Q=32, noise=0.35):
    code = torch.randn(B, L, C, device=dev)
    val  = torch.randint(NV, (B, L), device=dev)
    pick = torch.randint(L, (B, Q), device=dev)                       # 每个查询问哪条笔记
    q    = code.gather(1, pick[..., None].expand(-1, -1, C))
    return code, val, q + noise * torch.randn_like(q), val.gather(1, pick)

# %% [markdown]
# ## 3 · 模型：普通注意力 + 一个闪电索引器
#
# [DSA](https://arxiv.org/abs/2512.02556) 的索引分数（论文式 1）：
#
# $$I_{t,s}=\sum_{j=1}^{H^I} w^I_{t,j}\cdot \mathrm{ReLU}\!\left(q^I_{t,j}\cdot k^I_s\right)$$
#
# 三个关键设计，代码里都标了号：
#
# - **①** 索引器很小：2 个头、每头 8 维；主注意力是 4 个头、每头 16 维；
# - **②** 索引器的输入 `detach`：它只从 KL 损失学习，不干扰主干；
# - **③** KL 的老师是主注意力自己的分布（对头取平均），同样 `detach`。

# %%
D, H, HI, DI = 64, 4, 2, 8

class SparseRetriever(nn.Module):
    def __init__(s):
        super().__init__()
        s.key_in, s.val_in, s.norm = nn.Linear(C, D), nn.Embedding(NV, D), nn.RMSNorm(D)
        s.q, s.k, s.v, s.o = (nn.Linear(D, D, bias=False) for _ in range(4))
        s.idx_q, s.idx_k = nn.Linear(D, HI * DI, bias=False), nn.Linear(D, DI, bias=False)          # ①
        s.idx_w = nn.Linear(D, HI)
        s.head = nn.Sequential(nn.RMSNorm(D), nn.Linear(D, 2 * D), nn.GELU(), nn.Linear(2 * D, NV))

    def index_scores(s, hq, hk):
        hq, hk = hq.detach(), hk.detach()                                                           # ②
        z = F.relu(torch.einsum("bqhd,bld->bqhl", s.idx_q(hq).unflatten(-1, (HI, DI)), s.idx_k(hk)))
        return (s.idx_w(hq)[..., None] * z).sum(2)

    def forward(s, code, val, q, mode="dense", k=32, block=1):
        hk, hq = s.norm(s.key_in(code) + s.val_in(val)), s.norm(s.key_in(q))
        B, L, Q = hk.shape[0], hk.shape[1], hq.shape[1]
        split = lambda t: t.unflatten(-1, (H, D // H)).transpose(1, 2)
        a = split(s.q(hq)) @ split(s.k(hk)).transpose(-1, -2) / math.sqrt(D // H)
        full = a.softmax(-1).mean(1).detach()                         # 密集注意力的分布：用作 oracle 和评估
        kl = a.new_zeros(())

        # 选谁？每种 mode 只是换一个打分方式
        score = None
        if mode == "window": score = torch.arange(L, device=dev).float().expand(B, Q, L)
        if mode == "random": score = torch.rand(B, Q, L, device=dev)
        if mode == "oracle": score = full
        if mode == "dsa":    score = s.index_scores(hq, hk)
        if score is None:                                             # dense / warmup：全部保留
            keep = torch.ones(B, Q, L, dtype=torch.bool, device=dev)
        else:                                                         # block>1 时按块选（MSA：块分 = 块内最大值）
            by_block = score.unflatten(-1, (L // block, block)).amax(-1)
            top = by_block.topk(k // block, -1).indices
            keep = torch.zeros_like(by_block, dtype=torch.bool).scatter(-1, top, True).repeat_interleave(block, -1)

        p = a.masked_fill(~keep[:, None], -1e9).softmax(-1)
        if mode in ("warmup", "dsa"):
            teacher = p.mean(1).detach()                                                            # ③
            student = s.index_scores(hq, hk).masked_fill(~keep, -1e9).log_softmax(-1)
            kl = (teacher * ((teacher + 1e-9).log() - student)).masked_fill(~keep, 0).sum(-1).mean()
        s.mass = (full * keep).sum(-1).mean().item()                  # 选中的 token 覆盖了多少注意力质量
        return s.head(hq + s.o((p @ split(s.v(hk))).transpose(1, 2).flatten(2))), kl

# %%
def train(model, mode, steps, k=32, lr=3e-3, L=512):
    params = [p for n, p in model.named_parameters() if mode != "warmup" or n.startswith("idx_")]   # 预热：只训练索引器
    opt, log = torch.optim.AdamW(params, lr=lr), []
    for i in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr * min(1, (i + 1) / 30) * (0.5 * (1 + math.cos(math.pi * i / steps)) + 0.02)
        l = L
        if mode == "dense" and i < 0.7 * steps:                       # 长度课程：先短后长，否则检索能力很难从零出现
            l = int(8 * 2 ** (6 * min(1, 1.6 * i / steps) * torch.rand(1).item() ** 0.5))
        code, val, q, y = make_batch(32, l)
        logits, kl = model(code, val, q, mode, k)
        ce = F.cross_entropy(logits.flatten(0, 1), y.flatten())
        (kl if mode == "warmup" else ce + kl).backward()
        opt.step(); opt.zero_grad()
        log.append((ce.item(), kl.item(), (logits.argmax(-1) == y).float().mean().item()))
    return log

@torch.no_grad()
def evaluate(model, mode, k=32, L=512, block=1, n=12):
    acc = 0.0
    for _ in range(n):
        code, val, q, y = make_batch(8, L)
        acc += (model(code, val, q, mode, k, block)[0].argmax(-1) == y).float().mean().item() / n
    return acc

t0 = time.time()
base = SparseRetriever().to(dev)
train(base, "dense", 800)
RESULTS["dense"] = acc_dense = evaluate(base, "dense")
print(f"密集注意力：准确率 {acc_dense:.1%}（训练 {time.time()-t0:.0f}s）")

# %% [markdown]
# ## 4 · 注意力本来就是集中的
#
# 训练好之后，看看每个查询的注意力集中在多少个 token 上。

# %%
code, val, q, y = make_batch(8, 512)
with torch.no_grad():
    hk, hq = base.norm(base.key_in(code) + base.val_in(val)), base.norm(base.key_in(q))
    split = lambda t: t.unflatten(-1, (H, D // H)).transpose(1, 2)
    p = (split(base.q(hq)) @ split(base.k(hk)).transpose(-1, -2) / math.sqrt(D // H)).softmax(-1).mean(1)
cum = p.sort(-1, descending=True).values.cumsum(-1).mean((0, 1)).cpu()
RESULTS["top32_mass"] = cum[31].item()
RESULTS["example_attention"] = p[0, 0].cpu().tolist()                 # 视频里画的那一条真实注意力
fig, ax = plt.subplots(figsize=(6.4, 3.2))
ax.plot(range(1, 513), cum); ax.axvline(32, ls="--", c="gray")
ax.set(xscale="log", xlabel="top-k tokens (of 512)", ylabel="attention mass covered", title="Attention is already concentrated"); plt.show()
print(f"前 32 个 token（6%）覆盖了 {cum[31]:.0%} 的注意力")

# %% [markdown]
# 所以真正的问题不是“能不能只看一小部分”，而是：**怎么在不算完整注意力的前提下，知道该看哪一小部分？**
#
# ## 5 · 阶段一：索引器预热
#
# 主干完全冻结、注意力保持密集，只训练索引器去模仿主注意力。DeepSeek-V3.2 用了 1,000 步；这里 300 步就够。

# %%
warm = copy.deepcopy(base)
log_w = train(warm, "warmup", 300, lr=1e-2)
RESULTS["warmup_kl"] = [log_w[0][1], log_w[-1][1]]
print(f"KL：{log_w[0][1]:.2f} -> {log_w[-1][1]:.2f}")

ks = [1, 2, 4, 8, 16, 32, 64, 128]
selectors = {"oracle": "oracle", "DSA indexer": "dsa", "random": "random", "sliding window": "window"}
curves = {name: [evaluate(warm, mode, k) for k in ks] for name, mode in selectors.items()}
RESULTS["ks"], RESULTS["curves"] = ks, curves
fig, ax = plt.subplots(figsize=(6.4, 3.8))
for name, c in curves.items():
    ax.plot(ks, c, "o-", label=name)
ax.axhline(acc_dense, ls="--", c="gray", label="dense")
ax.set(xscale="log", xlabel="k: tokens selected (of 512)", ylabel="accuracy", ylim=(0, 1.03), title="Same budget, different selectors")
ax.legend(fontsize=8); plt.show()
print("k=32 时：", {n: f"{c[ks.index(32)]:.1%}" for n, c in curves.items()})

# %% [markdown]
# 同样只看 32 个 token：滑动窗口和随机选择离瞎猜不远，索引器则接近密集注意力。
#
# 再和 oracle（直接用真实注意力来挑）比：k 很小时索引器明显落后。它只有 8 维，排序有误差，**k 就是给误差留的余量**。DeepSeek-V3.2 在 128K 的训练序列上取 k = 2048。
#
# ## 6 · 阶段二：稀疏训练，以及“不预热会怎样”

# %%
sparse, cold, window = copy.deepcopy(warm), copy.deepcopy(base), copy.deepcopy(base)
logs = {"with warm-up": train(sparse, "dsa", 300, lr=1e-3),
        "cold start": train(cold, "dsa", 300, lr=1e-3),
        "sliding window": train(window, "window", 300, lr=1e-3)}
smooth = lambda log, step: torch.tensor([x[2] for x in log]).unfold(0, 10, step).mean(-1)
fig, ax = plt.subplots(figsize=(6.4, 3.4))
for name, l in logs.items():
    ax.plot(smooth(l, 1), label=name)
ax.axhline(acc_dense, ls="--", c="gray")
ax.set(xlabel="sparse training step", ylabel="train accuracy (k=32)", ylim=(0, 1.03)); ax.legend(); plt.show()
RESULTS["sparse_logs"] = {n: smooth(l, 10).tolist() for n, l in logs.items()}
RESULTS["final"] = {"dsa": evaluate(sparse, "dsa"), "cold": evaluate(cold, "dsa"), "window": evaluate(window, "window")}
print({n: f"{v:.1%}" for n, v in RESULTS["final"].items()})

# %% [markdown]
# **诚实的观察**：在这个小任务上，冷启动最后也能追上来大半。预热的价值在于**切换那一刻基本不掉点**；对一个已经训练好的大模型，这一点非常重要。
# Qwen 的报告（[2608.30320](https://arxiv.org/abs/2608.30320)）也观察到：索引器完成密集蒸馏后直接启用，性能会明显下降，需要继续联合训练才能恢复。
#
# ## 7 · 按 token 选，还是按块选？
#
# GPU 喜欢连续内存。MiniMax 的 MSA 仍然逐个 token 打分，再取块内最大值，按 128 个 token 的块来选；Qwen 的 QSA 先把 4 个 token 的键池化成一个微块再打分，所以打分量也降到 1/4。固定预算 64 个 token，改变块大小：

# %%
blocks = [1, 2, 4, 8, 16, 32]
RESULTS["blocks"] = {"size": blocks, "acc": [evaluate(sparse, "dsa", 64, block=b) for b in blocks]}
for b, a in zip(blocks, RESULTS["blocks"]["acc"]):
    print(f"块大小 {b:>2} × {64//b:>2} 块 = 64 token   准确率 {a:.1%}")

# %% [markdown]
# 我们的笔记互不相关，答案散落在各处，所以这是**按块选的最坏情况**：块越大，预算里陪跑的 token 越多。
# 真实文本有局部性（相关的句子往往挨在一起），损失会小得多；换来的是更规整的内存访问。这是一笔“精度换硬件效率”的交易。
#
# ## 8 · 上下文变长，固定的 k 还够吗？

# %%
Ls = [512, 1024, 2048, 4096, 8192]
RESULTS["length"] = {"L": Ls, "dense": [evaluate(sparse, "dense", L=L, n=4) for L in Ls],
                     "k128": [evaluate(sparse, "dsa", 128, L, n=4) for L in Ls],
                     "k32": [evaluate(sparse, "dsa", 32, L, n=4) for L in Ls]}
fig, ax = plt.subplots(figsize=(6.4, 3.4))
for n in ("dense", "k128", "k32"):
    ax.plot(Ls, RESULTS["length"][n], "o-", label=n)
ax.set(xscale="log", xlabel="context length (trained at 512)", ylabel="accuracy", ylim=(0, 1.03)); ax.legend(); plt.show()
print({n: [f"{v:.0%}" for v in RESULTS["length"][n]] for n in ("dense", "k128", "k32")})

# %% [markdown]
# 上下文越长，混淆项越多，一个只有 8 维的索引器越容易排错。读到“稀疏注意力无损”时，记得问一句：在多长的上下文、什么任务上测的？
#
# ## 9 · 真的更快吗？测一次解码
#
# 前面都是用掩码“模拟”稀疏。这里真正只取出 k 个 KV 来算，在 CPU 上测单个 token 的注意力耗时。

# %%
@torch.no_grad()
def decode_ms(L, Hq=32, Hkv=4, d=64, k=2048, d_idx=32, reps=15):
    K, V, Ki = torch.randn(Hkv, L, d), torch.randn(Hkv, L, d), torch.randn(L, d_idx)
    q, qi = torch.randn(Hkv, Hq // Hkv, d), torch.randn(d_idx)
    def dense_step():
        return (q @ K.transpose(1, 2)).softmax(-1) @ V
    def sparse_step():
        top = (Ki @ qi).topk(min(k, L)).indices                       # 索引器：一次小的矩阵乘 + top-k
        return (q @ K[:, top].transpose(1, 2)).softmax(-1) @ V[:, top]
    out = []
    for step in (dense_step, sparse_step):
        times = []
        for _ in range(reps):
            t = time.perf_counter(); step(); times.append(time.perf_counter() - t)
        out.append(sorted(times)[reps // 2] * 1e3)                    # 取中位数
    return out

lat = {L: decode_ms(L) for L in (4096, 16384, 65536, 262144)}
for L, (a, b) in lat.items():
    print(f"L={L:>7,}  dense {a:6.2f} ms   sparse {b:5.2f} ms   {a/b:4.1f}x")
RESULTS["decode_ms"] = {str(L): v for L, v in lat.items()}

# %% [markdown]
# 耗时因机器而异，请看趋势：上下文越长，差距越大；上下文短时，索引和 top-k 的固定开销会吃掉大部分收益。
#
# ## 10 · 动手练习
#
# 1. **IndexShare**：把模型改成两层，让第 2 层直接复用第 1 层的 top-k，看准确率掉多少。GLM-5.2 每 4 层共用一个索引器；Qwen 的报告则测到共享索引会低于全注意力基线。你的结果支持谁？
# 2. 把索引器维度 `DI` 从 8 改到 16、32，画出“达到 95% 准确率所需的 k”。
# 3. 去掉 ② 处的 `detach`，观察主任务的损失会怎样变化。
# 4. 让笔记有局部性（例如每条事实占连续 4 个 token），重做第 7 节，按块选的劣势还在吗？
#
# ## 参考资料
#
# - DeepSeek-V3.2（DSA）：[arXiv 2512.02556](https://arxiv.org/abs/2512.02556)　·　DeepSeek-V4（CSA/HCA）：[2606.19348](https://arxiv.org/abs/2606.19348)
# - MiniMax Sparse Attention：[2606.13392](https://arxiv.org/abs/2606.13392)　·　MSA2：[2612.07395](https://arxiv.org/abs/2612.07395)
# - Qwen3.8-Next（QSA）：[2608.30320](https://arxiv.org/abs/2608.30320)　·　IndexCache / IndexShare：[2603.12201](https://arxiv.org/abs/2603.12201)

# %%
json.dump(RESULTS, open("results.json", "w"), indent=1)
print(f"全部完成，用时 {time.time()-T_START:.0f}s；结果已写入 results.json")
