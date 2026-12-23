# %% [markdown]
# # 第 2 集 · 线性注意力的回归：一块会擦写的白板
#
# 配套《前沿模型拆解》第 2 集。你会亲手做四件事：
#
# 1. **算账**：KV Cache 随长度增长，线性注意力的状态不增长，差多少？
# 2. **造轮子**：从零写“只累加”和“先擦再写”（门控 Delta）两种线性注意力，并验证逐步计算与并行计算完全等价；
# 3. **压测**：白板的容量是有限的，写多少条会糊？
# 4. **混合**：Kimi K3 和 Qwen3.8 都用 3 层线性 + 1 层全局注意力。为什么非要留那一层？
#
# 笔记本电脑 CPU 上约 2 分钟跑完。
#
# > 这是**教学用的小实验**：4 层小模型、合成数据、单个随机种子。它说明机制，不能替代论文里的大模型结论。

# %%
import json, math, time
import matplotlib.pyplot as plt
import torch, torch.nn as nn, torch.nn.functional as F

T_START = time.time()
torch.manual_seed(0)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25})
RESULTS = {}          # 视频里引用的实验数字都来自这里
print("torch", torch.__version__)

# %% [markdown]
# ## 1 · 先算账：会长大的缓存，和不会长大的状态
#
# 全注意力要保存每个 token 的键和值，缓存是 $O(N)$。线性注意力只保存一个固定大小的矩阵 $S \in \mathbb{R}^{d_k \times d_v}$（每个头一个）。
#
# [Kimi K3 技术报告](https://arxiv.org/abs/2607.24653)：93 层注意力里，69 层是 KDA（线性），24 层是 Gated MLA（全局），也就是每 3 层线性配 1 层全局，末尾再加一层全局。只有全局层的缓存会随长度增长：

# %%
kda, mla = 69, 24
assert kda == 3 * (mla - 1)                                   # 23 个 (3 KDA + 1 MLA) 块，外加末尾 1 层 MLA
RESULTS["k3_layers"] = [kda, mla]
RESULTS["k3_growing_share"] = mla / (kda + mla)
print(f"缓存会增长的层只占 {mla/(kda+mla):.0%}；同样的单层缓存大小下，长上下文的 KV Cache 省掉约 {kda/(kda+mla):.0%}")

# 举例（假设的单层配置，两种层取相同的头数和维度）：96 个头、每头 dk = dv = 64、FP16
H, dk, dv, B_ = 96, 64, 64, 2
kv_bytes = lambda N: H * (dk + dv) * B_ * N
state_bytes = H * dk * dv * B_
print(f"一层的状态：{state_bytes/1e6:.2f} MB，固定不变")
for N in (1_000, 100_000, 1_000_000):
    print(f"N={N:>9,}   一层的 KV：{kv_bytes(N)/1e6:>9,.1f} MB   = 状态的 {kv_bytes(N)/state_bytes:,.0f} 倍")
RESULTS["break_even_tokens"] = state_bytes / kv_bytes(1)
print(f"超过 {state_bytes/kv_bytes(1):.0f} 个 token，状态就比 KV 小")

# %% [markdown]
# 省下来的是**存储**。代价是什么？100 万个 token 的信息，要挤进同一个固定大小的矩阵。下面就来看它怎么写、怎么忘、什么时候糊。
#
# ## 2 · 三种写法
#
# 把状态 $S$ 想成白板。每来一个 token，就把“键 → 值”写上去；提问时用 $S^\top q$ 读出来。
#
# | 写法 | 更新 | 直觉 |
# |---|---|---|
# | 只累加 | $S \leftarrow S + k v^\top$ | 只写不擦 |
# | Delta | $S \leftarrow S + \beta\, k\,(v - S^\top k)^\top$ | 先看这个键上原来写了什么，只补差值 |
# | 门控 Delta | 先 $S \leftarrow \alpha S$，再做 Delta | 再加一个“整体淡忘”的旋钮 |
#
# 第三种就是 Gated DeltaNet（[Qwen3.8-Flash-Next](https://arxiv.org/abs/2608.30320) 式 1–4）。[Kimi Delta Attention](https://arxiv.org/abs/2510.26692) 把 $\alpha$ 从每个头一个数，细化成每个通道一个数。

# %%
def write_all(keys, vals, mode, alpha=1.0, beta=1.0):
    S = torch.zeros(keys.shape[-1], vals.shape[-1])
    for k, v in zip(keys, vals):
        S = alpha * S
        S = S + beta * torch.outer(k, v if mode == "add" else v - S.T @ k)
    return S


# 同一个键连续写 5 次不同的值，再读出来：应该得到最后一次的值
unit = lambda x: F.normalize(x, dim=-1)
k = unit(torch.randn(64)); vs = torch.randn(5, 64)
for mode in ("add", "delta"):
    out = write_all(k.expand(5, -1), vs, mode).T @ k
    err = ((out - vs[-1]).norm() / vs[-1].norm()).item()
    RESULTS[f"overwrite_err_{mode}"] = err
    print(f"{mode:>5}: 与最新值的相对误差 {err:.1%}")
assert RESULTS["overwrite_err_delta"] < 1e-4

# %% [markdown]
# 只累加的写法把 5 个值糊在了一起；Delta 会先擦掉旧值，读出的正好是最新值。
#
# ## 3 · 白板有多大？
#
# 一块 $d_k = 64$ 的白板只有 64 个互相垂直的方向。写入 $n$ 个随机键，再逐个读回来，看能不能在 $n$ 个候选值里认出正确的那个：

# %%
def recall(n, mode, dk=64, trials=5):
    hit = 0
    for _ in range(trials):
        K, V = unit(torch.randn(n, dk)), unit(torch.randn(n, dk))
        hit += ((K @ write_all(K, V, mode)) @ V.T).argmax(-1).eq(torch.arange(n)).float().mean().item()
    return hit / trials


ns = [8, 16, 32, 64, 128, 256, 512]
RESULTS["capacity"] = {"n": ns, **{m: [recall(n, m) for n in ns] for m in ("add", "delta")}}
print("写入条数", ns)
for m in ("add", "delta"):
    print(f"{m:>6}  ", "  ".join(f"{a:.0%}" for a in RESULTS["capacity"][m]))
plt.figure(figsize=(6, 3.2))
for m in ("add", "delta"):
    plt.semilogx(ns, RESULTS["capacity"][m], "o-", base=2, label=m)
plt.axvline(64, ls="--", c="gray"); plt.text(66, 0.05, "dk = 64"); plt.xlabel("pairs written"); plt.ylabel("recall"); plt.legend(); plt.show()

# %% [markdown]
# 固定大小的状态装不下无限多条**精确**记忆，两种写法最后都会糊。
#
# 注意一个容易被忽略的代价：超过容量后，Delta 反而比只累加**忘得更快**。每写一个新键，它都会擦到方向相近的旧键，所以留下的主要是最近写入的内容。“能更新”和“记得多”是一对取舍，这也是为什么 β 要由模型自己学。
#
# ## 4 · 逐步算 = 并行算
#
# 递推要一步一步算，GPU 不喜欢。展开递推可以得到一个下三角方程组。记写入误差 $e_t = v_t - \tilde S_{t-1}^\top k_t$，从第 $i$ 步到第 $t$ 步的留存率 $\rho_{ti} = \prod_{j=i+1}^{t} \alpha_j$：
#
# $$e_t + \sum_{i<t} \rho_{ti}\,\beta_i\,(k_t^\top k_i)\, e_i = v_t$$
#
# 解一次三角方程，就得到整段的结果。Kimi 和 Qwen 的训练代码把序列切成小块，块内用这个思路并行，块之间传递状态。

# %%
def mix_parallel(q, k, v, log_a, beta, erase=True):
    """q,k,v: [..., L, d]；log_a, beta: [..., L]"""
    g = log_a.cumsum(-1)
    rho = (g[..., :, None] - g[..., None, :]).tril().exp().tril()
    e = v
    if erase:
        A = ((k @ k.mT) * rho * beta[..., None, :]).tril(-1) + torch.eye(k.shape[-2], dtype=k.dtype)
        e = torch.linalg.solve_triangular(A, v, upper=False, unitriangular=True)
    return ((q @ k.mT) * rho) @ (beta[..., None] * e)


def mix_serial(q, k, v, log_a, beta):
    S, out = torch.zeros(k.shape[-1], v.shape[-1], dtype=k.dtype), []
    for t in range(len(k)):
        S = log_a[t].exp() * S
        S = S + beta[t] * torch.outer(k[t], v[t] - S.T @ k[t])
        out.append(S.T @ q[t])
    return torch.stack(out)


L, d = 200, 32
q, k, v = unit(torch.randn(L, d).double()), unit(torch.randn(L, d).double()), torch.randn(L, d).double()
log_a, beta = -torch.rand(L).double() * 0.1, torch.rand(L).double()
gap = (mix_parallel(q, k, v, log_a, beta) - mix_serial(q, k, v, log_a, beta)).abs().max().item()
print(f"逐步 vs 并行，最大差异 {gap:.1e}"); assert gap < 1e-9
RESULTS["parallel_gap"] = gap

# %% [markdown]
# ### 顺带一提：Kimi K3 为什么给遗忘设下限
#
# 并行形式里要除以累计留存率。留存率连乘会越来越小，倒数可能溢出。K3 规定每步的 $\log\alpha > -5$（式 5），于是 16 个 token 的小块里，倒数不超过 $e^{80}$，正好落在 BF16 的表示范围内，整块都能用张量核心计算：

# %%
bf16_max = torch.finfo(torch.bfloat16).max
print(f"e^80 = {math.exp(80):.1e}  <  BF16 最大值 {bf16_max:.1e}  ≈ e^{math.log(bf16_max):.1f}")
assert math.exp(5 * 16) < bf16_max < math.exp(5 * 18)

# %% [markdown]
# ## 5 · 训练四个小模型
#
# 任务“查最新值”：一串“键 = 值”的赋值，每个键平均被写两次；最后问某个键的**最新**值，就像追踪代码里的变量。键越多，越考验容量。
#
# 四个模型都是 4 层、宽度 64、4 个头（每头 $d_k = 16$），只有混合方式不同，都不加位置编码（K3 也是 NoPE）：

# %%
NV, KEYS = 16, 512


def batch(B, W, K, Q=16):
    pool = torch.stack([torch.randperm(KEYS)[:K] for _ in range(B)])
    idx = torch.stack([torch.randperm(K) for _ in range(B)])                         # 每个键至少写一次
    if W > K:
        idx = torch.cat([idx, torch.randint(0, K, (B, W - K))], 1)
    idx = idx.gather(1, torch.rand(B, W).argsort(1))
    val, q = torch.randint(0, NV, (B, W)), torch.randint(0, K, (B, Q))
    last = ((idx[:, None] == q[:, :, None]).float() * torch.arange(1, W + 1)).argmax(-1)
    return pool.gather(1, idx), val, pool.gather(1, q), val.gather(1, last)


class Mixer(nn.Module):
    def __init__(s, kind, d=64, h=4):
        super().__init__()
        s.kind, s.h, s.dk = kind, h, d // h
        s.qkv, s.o = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
        if kind != "full":
            s.gate = nn.Linear(d, 2 * h)                                              # 写入门 β 与遗忘门 α
            nn.init.zeros_(s.gate.weight); s.gate.bias.data = torch.tensor([2.0] * h + [-5.0] * h)

    def forward(s, x):
        B, L, D = x.shape
        q, k, v = s.qkv(x).view(B, L, 3, s.h, s.dk).permute(2, 0, 3, 1, 4)
        if s.kind == "full":
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            b, a = s.gate(x).transpose(1, 2).chunk(2, 1)
            y = mix_parallel(unit(q), unit(k), v, -F.softplus(a), b.sigmoid(), erase=s.kind == "delta")
        return s.o(F.rms_norm(y, (s.dk,)).transpose(1, 2).reshape(B, L, D))


class Net(nn.Module):
    def __init__(s, kinds, d=64):
        super().__init__()
        s.k, s.v, s.out = nn.Embedding(KEYS, d), nn.Embedding(NV + 1, d), nn.Linear(d, NV)
        s.mix = nn.ModuleList(Mixer(k, d) for k in kinds)
        s.ff = nn.ModuleList(nn.Sequential(nn.RMSNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d)) for _ in kinds)
        s.norm = nn.ModuleList(nn.RMSNorm(d) for _ in kinds)

    def forward(s, key, val, qk):
        x = torch.cat([s.k(key) + s.v(val), s.k(qk) + s.v.weight[NV]], 1)
        for mix, ff, norm in zip(s.mix, s.ff, s.norm):
            x = x + mix(norm(x)); x = x + ff(x)
        return s.out(x[:, -qk.shape[1]:])


@torch.no_grad()
def accuracy(net, K, n=8):
    hit = 0
    for _ in range(n):
        key, val, q, y = batch(32, 2 * K, K)
        hit += (net(key, val, q).argmax(-1) == y).float().mean().item() / n
    return hit


def train(kinds, steps=600):
    torch.manual_seed(1)
    net = Net(kinds); opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=0.01)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps, pct_start=0.1)
    for _ in range(steps):
        K = int(2 ** (torch.rand(1).item() * 5 + 2))                                  # 4–128 个键，混着练
        key, val, q, y = batch(32, min(2 * K, 192), K)
        loss = F.cross_entropy(net(key, val, q).flatten(0, 1), y.flatten())
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step()
    return net


KS = [4, 8, 16, 32, 64, 128]
models = {"add": ["add"] * 4, "delta": ["delta"] * 4, "hybrid": ["delta"] * 3 + ["full"], "full": ["full"] * 4}
RESULTS["ks"], RESULTS["latest"], nets = KS, {}, {}
print(f"{'键的数量':>10}", *[f"{k:>6}" for k in KS])
for name, kinds in models.items():
    t = time.time(); nets[name] = train(kinds)
    RESULTS["latest"][name] = [accuracy(nets[name], K) for K in KS]
    print(f"{name:>10}", *[f"{a:>6.1%}" for a in RESULTS["latest"][name]], f"  ({time.time()-t:.0f}s)")

# %%
plt.figure(figsize=(6.4, 3.6))
for name, ys in RESULTS["latest"].items():
    plt.semilogx(KS, ys, "o-", base=2, label=name)
plt.xlabel("number of keys (each written ~2x)"); plt.ylabel("latest value correct"); plt.ylim(0, 1.03); plt.legend(); plt.show()
r = RESULTS["latest"]
assert r["delta"][1] > r["add"][1] and r["hybrid"][-1] > r["delta"][-1] + 0.3 and r["full"][-1] >= r["hybrid"][-1] - 0.02

# %% [markdown]
# 读图：
#
# - 键少的时候，**先擦再写**明显好过只累加；
# - 键一多，纯线性的模型都会垮掉，因为状态装不下；
# - 只要把**最后一层**换成全局注意力，就能找回大部分准确率，而会增长的缓存只有 1/4；
# - 混合模型和全注意力之间仍有差距。省下的不是免费的。
#
# ## 6 · 每生成一个 token 有多快？
#
# 状态更新的耗时与历史长度无关；全注意力要读完整个缓存。下面只计时单层的核心运算（CPU，数字因机器而异）：

# %%
def clock(f, n=30):
    for _ in range(5): f()
    ts = []
    for _ in range(n):
        t = time.perf_counter(); f(); ts.append(time.perf_counter() - t)
    return sorted(ts)[n // 2] * 1e3


H, dk = 16, 64
S, q1, k1, v1 = torch.randn(H, dk, dk), torch.randn(H, 1, dk), unit(torch.randn(H, 1, dk)), torch.randn(H, 1, dk)
def step_state():
    s = 0.99 * S; s = s + 0.9 * k1.mT @ (v1 - k1 @ s); return q1 @ s
linear_ms = clock(step_state, 200)
RESULTS["decode_ms"] = {}
for N in (1024, 8192, 65536, 262144):
    K_, V_ = torch.randn(H, N, dk), torch.randn(H, N, dk)
    full_ms = clock(lambda: F.scaled_dot_product_attention(q1, K_, V_))
    RESULTS["decode_ms"][N] = [full_ms, linear_ms]
    print(f"历史 {N:>7,} token   全注意力 {full_ms:7.3f} ms   状态更新 {linear_ms:.3f} ms   {full_ms/linear_ms:6.1f}x")

# %% [markdown]
# 长上下文下单层核心运算能差几十到上百倍（短上下文时状态更新反而更慢），整机却没有这么多：混合模型里还有 1/4 的全局层，还有 MLP 和其他开销。Kimi Linear 论文报告的解码加速是**最多约 6 倍**（1M 上下文）。
#
# ## 7 · 别只看一家的结论
#
# | 来源 | 结论 | 条件 |
# |---|---|---|
# | [Kimi Linear](https://arxiv.org/abs/2510.26692) | 混合模型在公平对比下优于全注意力 | 48B-A3B，从头训练，3:1 |
# | [Qwen3.8-Flash-Next](https://arxiv.org/abs/2608.30320) 表 1 | GDN 混合在 9 项中赢 8 项 | 25B-A3B，32K 上下文，从头训练 |
# | [GLM-5](https://arxiv.org/abs/2602.15763) 表 5 | GDN 在 RULER@128K 低 11.3 分 | 9B，**由全注意力模型改造**，1:1 |
#
# 前两家从头训练，GLM 是在现成模型上改造，考的又正好是长距离精确检索，也就是第 3 节里白板最弱的地方。这些数字都由各家自己测量。
#
# ## 练习
#
# 1. 把混合模型里的全局层从最后一层挪到第一层，准确率怎么变？为什么？
# 2. 把每头维度从 16 提到 32（状态变成 2 倍），`delta` 的曲线往右移了多少？
# 3. 把遗忘门 $\alpha$ 改成每个通道一个（这就是 KDA），并行公式要改哪里？
# 4. 每个键只写一次时（`W = K`），`add` 和 `delta` 的差距还在吗？

# %%
json.dump(RESULTS, open("results.json", "w"), ensure_ascii=False, indent=1)
print(f"全部完成，用时 {time.time()-T_START:.0f}s；结果已写入 results.json")
