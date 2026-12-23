# %% [markdown]
# # 第 5 集 · 残差连接革命：十年没动过的那根线
#
# 配套《前沿模型拆解》第 5 集。2026 年有三家几乎同时改了同一个地方——那条从 2015 年用到现在的残差连接。你会亲手做六件事：
#
# 1. **看见稀释**：PreNorm 堆到 60 层，第 1 层写进去的东西还剩多少？
# 2. **加宽**：把一条残差流变成四条，最省事的写法（AltUp）就能让每层有地方放东西；
# 3. **连乘爆炸**：Hyper-Connections 为什么训练会崩？60 层连乘一遍就看到了；
# 4. **Sinkhorn-Knopp**：20 次迭代把矩阵拧成双随机，增益从上千回到 1 附近——这就是 mHC；
# 5. **把深度当序列**：AttnRes 用一个伪查询对之前所有层做 softmax，看它学出来的权重图；
# 6. **算访存账**：标准残差 3d、mHC 34d、Block AttnRes 5.5d——这些数字是怎么来的。
#
# 笔记本电脑 CPU 上约 2 分钟跑完。
#
# > 这些小实验用来**看清论文描述的机制**，不是在比较谁更强。各家的效果数字都直接引自原文，并标注出处。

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
# ## 1 · PreNorm 的稀释
#
# 现在的 Transformer 每一层都是这么写的：
#
# $$h_{l+1} = h_l + f_l(\mathrm{Norm}(h_l))$$
#
# 展开来看，$h_L$ 就是所有层输出的**等权求和**，每一项的系数都是 1。问题在于 $f_l$ 读到的是**归一化之后**的输入：它看到的只是方向，看不到长度。随着深度增加，$\|h_l\|$ 一直在涨，于是早写进去的东西，在后面层眼里占的比例越来越小。
#
# [Attention Residuals](https://arxiv.org/abs/2603.15031) §1 把这件事称作 **PreNorm dilution**（稀释）。下面直接量一量：每层写入一个单位长度、方向随机的向量，看第 1 层的那一份还剩多少比例。

# %%
L, D, TRIAL = 60, 512, 64
g = torch.Generator().manual_seed(1)
h = torch.randn(TRIAL, D, generator=g) / math.sqrt(D)           # 词嵌入
first, norms, share = h.clone(), [], []
for l in range(L):
    y = torch.randn(TRIAL, D, generator=g) / math.sqrt(D)       # 这一层写进残差流的东西
    h = h + y
    norms.append(h.norm(dim=-1).mean().item())
    share.append(((first * h).sum(-1) / h.norm(dim=-1) / first.norm(dim=-1)).mean().item())

RESULTS["dilute"] = dict(norms=norms, share=share, grow=norms[-1] / norms[0], share_end=share[-1])
print(f"第 1 层写入后 ‖h‖ = {norms[0]:.2f}，第 {L} 层之后 ‖h‖ = {norms[-1]:.2f}：涨了 {RESULTS['dilute']['grow']:.1f} 倍（≈ √L = {math.sqrt(L):.1f}）")
print(f"第 1 层那一份占的比例：开始 100%，到第 {L} 层只剩 {share[-1]:.1%}")

fig, ax = plt.subplots(1, 2, figsize=(9, 3))
ax[0].plot(range(1, L + 1), norms); ax[0].set_xlabel("layer"); ax[0].set_ylabel("‖h‖"); ax[0].set_title("the residual stream keeps growing")
ax[1].plot(range(1, L + 1), share); ax[1].set_xlabel("layer"); ax[1].set_ylabel("share of layer 1"); ax[1].set_title("what layer 1 wrote, diluted")
plt.tight_layout(); plt.show()
assert norms[-1] > 5 * norms[0] and share[-1] < 0.2

# %% [markdown]
# 随机方向下 $\|h\|$ 按 $\sqrt{L}$ 涨；真实模型里各层输出并不独立，论文测到的是**接近线性**的增长（AttnRes 图 5b）。两种情况下结论一样：**深层必须写得越来越大声，才能被听见**。
#
# 这就带来 AttnRes 论文记录的另一个现象：baseline 的梯度集中在最前面几层，深度方向分布很不均匀。
#
# ## 2 · 加宽：一条变四条
#
# 第一类改法是**加宽残差流**。原来每个 token 在层与层之间只传一个 $d$ 维向量，现在传 $n_r$ 个：
#
# $$R^{(l)} \in \mathbb{R}^{n_r \times d}$$
#
# 最省事的版本（[Qwen3.8-Next](https://github.com/QwenLM/Qwen3.8-Next) §2.2 里叫简化版 AltUp）：每层读的时候按固定权重把几条分支加起来，写的时候**只写进一条**，按深度轮流：
#
# $$x^{(l)} = \sum_i h_i R^{(l)}_i, \qquad R^{(l+1)}_i = R^{(l)}_i + \mathbb{1}[i = l \bmod n_r]\, y^{(l)}$$
#
# 这样每条分支只攒了 $L/n_r$ 层的东西，稀释就慢了 $n_r$ 倍。代价只是多搬 $n_r$ 倍的残差数据——没有任何矩阵乘法。

# %%
def dilution(nr, L=60, D=512, TRIAL=64, seed=1):
    """返回每一层读到的输入里，第 1 层那一份占的比例"""
    g = torch.Generator().manual_seed(seed)
    R = (torch.randn(TRIAL, D, generator=g) / math.sqrt(D))[:, None].repeat(1, nr, 1)
    first, out = R[:, 0].clone(), []
    for l in range(L):
        x = R.mean(1)                                            # 读：等权读所有分支
        out.append(((first * x).sum(-1) / x.norm(dim=-1) / first.norm(dim=-1)).mean().item())
        y = torch.randn(TRIAL, D, generator=g) / math.sqrt(D)
        R[:, l % nr] = R[:, l % nr] + y                          # 写：轮流写一条
    return out

RESULTS["width"] = {str(nr): dilution(nr) for nr in (1, 2, 4, 8)}
print("分支数   第 10 层   第 30 层   第 60 层")
for nr, v in RESULTS["width"].items():
    print(f"{nr:>4}    {v[9]:>7.1%}   {v[29]:>7.1%}   {v[59]:>7.1%}")

plt.figure(figsize=(5.4, 3.2))
for nr, v in RESULTS["width"].items():
    plt.plot(range(1, L + 1), v, label=f"$n_r$ = {nr}")
plt.xlabel("layer"); plt.ylabel("share of layer 1 in what this layer reads"); plt.legend(); plt.title("widening slows the dilution"); plt.show()
assert RESULTS["width"]["4"][-1] > 1.5 * RESULTS["width"]["1"][-1]

# %% [markdown]
# 分支越多，早期信息保留得越久。Qwen 报告说，光是这一步（不加任何新的矩阵乘法），25B-A3B 的 MoE 模型在 400B token 上训练损失就降了约 0.01（§2.2）。
#
# 接下来的问题是：读和写要不要也学出来？三家给出了三种答案。
#
# ## 3 · Hyper-Connections：加了读写矩阵，训练就崩了
#
# [Hyper-Connections](https://arxiv.org/abs/2409.19606) 把上面那个固定的读/写换成三个可学习映射：输入映射 $A_l \in \mathbb{R}^{1 \times n}$、残差映射 $B_l \in \mathbb{R}^{n \times n}$、输出映射 $C_l \in \mathbb{R}^{n \times 1}$：
#
# $$X_{l+1} = B_l X_l + C_l\, \mathcal{F}_l(A_l X_l)$$
#
# 关键在 $B_l$：它在**每一层**都把几条分支重新搅拌一次。那么 60 层之后，一个信号被放大了多少倍？把这些矩阵连乘起来就知道了。
#
# [mHC 论文](https://arxiv.org/abs/2512.24880) §3 用的指标叫 **Amax Gain Magnitude**：复合映射 $\prod_l B_l$ 的行和绝对值最大者（前向放大），和列和绝对值最大者（反向放大）。

# %%
def gain(mats):
    """复合映射的前向/反向最大增益"""
    P = torch.eye(mats.shape[-1]).expand(mats.shape[0], -1, -1).clone()
    for l in range(mats.shape[1]):
        P = mats[:, l] @ P
    return P.sum(-1).abs().amax(-1), P.sum(-2).abs().amax(-1)

def sinkhorn(M, it=20):
    """Sinkhorn-Knopp：交替归一化行与列，把非负矩阵推向双随机"""
    M = M.exp()
    for _ in range(it):
        M = M / M.sum(-1, keepdim=True)
        M = M / M.sum(-2, keepdim=True)
    return M

N, NL, TRY = 4, 60, 300

def walk(M):
    """边连乘边记录：返回每个深度上的前向增益中位数，以及最终的前向/反向最大增益"""
    P, med = torch.eye(M.shape[-1]).expand(M.shape[0], -1, -1).clone(), []
    for l in range(M.shape[1]):
        P = M[:, l] @ P
        med.append(P.sum(-1).abs().amax(-1).median().item())
    return med, P.sum(-1).abs().amax(-1).max().item(), P.sum(-2).abs().amax(-1).max().item()

STDS = (0.05, 0.1, 0.15, 0.2, 0.3)
gen = torch.Generator().manual_seed(3)
RESULTS["gain"] = {}
print("每层偏离单位阵   单层最大行和          HC 连乘 60 层                mHC 连乘 60 层")
for std in STDS:
    raw = std * torch.randn(TRY, NL, N, N, generator=gen)
    hc = torch.eye(N) + raw                                      # HC：单位阵附近的自由矩阵
    mhc = sinkhorn(6 * torch.eye(N) + 6 * raw)                   # mHC：同样的随机参数，投影到双随机矩阵上
    row = {}
    for name, M in (("HC", hc), ("mHC", mhc)):
        med, fmax, bmax = walk(M)
        row[name] = dict(curve=med, single=M.sum(-1).abs().amax(-1).amax(-1).median().item(), fwd_med=med[-1], fwd_max=fmax, bwd_max=bmax)
    RESULTS["gain"][str(std)] = row
    print(f"{std:>10}   {row['HC']['single']:>12.2f}   中位 {row['HC']['fwd_med']:>9.2f} 最大 {row['HC']['fwd_max']:>11.1f}   中位 {row['mHC']['fwd_med']:>5.2f} 最大 {row['mHC']['fwd_max']:>5.2f}")

plt.figure(figsize=(5.8, 3.2))
for std in STDS:
    plt.semilogy(range(1, NL + 1), RESULTS["gain"][str(std)]["HC"]["curve"], label=f"HC, std={std}")
plt.semilogy(range(1, NL + 1), RESULTS["gain"][str(STDS[-1])]["mHC"]["curve"], "k--", lw=2, label="mHC (any std)")
plt.axhline(1, color="0.6", lw=0.8); plt.xlabel("layers multiplied"); plt.ylabel("forward gain (median)"); plt.legend(fontsize=8); plt.title("compound gain over depth"); plt.show()
BIG = RESULTS["gain"][str(STDS[-1])]
assert BIG["HC"]["fwd_max"] > 100 * BIG["mHC"]["fwd_max"] and BIG["mHC"]["fwd_max"] < 1.3

# %% [markdown]
# 每一层单独看都很温和：行和最多 1.2 到 2 之间。但指数是会累积的——每层多偏一点点，60 层连乘之后就相差几个数量级。而 mHC 那条虚线不管扰动多大，始终贴着 1。
#
# （这里每层的偏离幅度是**假设**的随机扰动，用来看清连乘的放大效应；真实模型里的 $B_l$ 是训练出来的。）
#
# 论文测到的是同一回事：27B 模型上，HC 的 Amax Gain Magnitude **峰值达到 3000**，训练在约 12k 步出现 loss 飙升；mHC 的复合增益最大约 **1.6**，小了三个数量级（[mHC](https://arxiv.org/abs/2512.24880) §3、§5.4）。
#
# ## 4 · 为什么双随机矩阵能稳住
#
# mHC 把 $B_l$ 约束到**双随机矩阵**（行和、列和都是 1，元素非负）构成的集合——Birkhoff 多面体 $\mathcal{M}$。三条性质刚好对上三个需求：
#
# | 性质 | 意义 |
# |---|---|
# | 谱范数 $\|B\|_2 \le 1$ | 这一步不会放大信号（非扩张） |
# | $\mathcal{M}$ 对乘法封闭 | 叠多少层，复合映射仍在 $\mathcal{M}$ 里 |
# | 行和 = 列和 = 1 | 前向信号增益和反向梯度增益都是 1 |
#
# 怎么把一个任意矩阵变成双随机？**Sinkhorn-Knopp**：取指数保证非负，然后轮流按行、按列归一化。实际实现必须截断迭代次数，V4 用 20 次。

# %%
M0 = (6 * torch.eye(N) + 6 * raw[:1, 0]).exp()
its, errs = [0, 1, 2, 5, 10, 20, 50], []
for it in its:
    M = M0.clone()
    for _ in range(it):
        M = M / M.sum(-1, keepdim=True); M = M / M.sum(-2, keepdim=True)
    M = M / M.sum(-1, keepdim=True) if it == 0 else M
    errs.append(max((M.sum(-1) - 1).abs().max().item(), (M.sum(-2) - 1).abs().max().item()))
RESULTS["sinkhorn"] = dict(iters=its, err=errs)
print("迭代次数 ", *[f"{i:>8}" for i in its])
print("行列和误差", *[f"{e:>8.1e}" for e in errs])
print(f"\nV4 用 {20} 次迭代，残留误差 {errs[its.index(20)]:.1e}：这点偏差就是论文里反向增益略微偏离 1 的原因")
assert errs[-1] < errs[0] / 1e3

# %% [markdown]
# 偏差随迭代数指数下降。20 次之后行列和已经准到小数点后好几位——所以论文里复合增益最大也只偏到 1.6，而不是回到精确的 1。
#
# 还有两个细节一起保证了稳定：输入映射 $A_l$ 和输出映射 $C_l$ 用 Sigmoid 压到非负且有界，避免信号互相抵消；三个映射都拆成**静态 + 动态**两部分，动态部分由当前输入预测（[mHC](https://arxiv.org/abs/2512.24880) §4.1）。
#
# **效果**（27B，zero-shot 平均，mHC 论文表 4）：baseline 54.3 → HC 56.3 → mHC 57.6。工程开销：加了融合算子、选择性重算、调整 DualPipe 之后，整体只占 1F1B 流水线段的 **6.7%**（§3.4.2 / V4 §3.4.2）。
#
# ## 5 · 另一条路：把深度当成序列
#
# Kimi 的想法完全不同。他们注意到一个对偶：
#
# - **时间方向**上，Transformer 早就不用 RNN 的"把过去压成一个状态"了，而是用注意力，让每个位置自己挑要看哪些历史；
# - **深度方向**上，我们却还在用残差连接——把所有前面层的输出等权累加成一个状态。这不就是 RNN 吗？
#
# 于是 [Attention Residuals](https://arxiv.org/abs/2603.15031)：每层配一个可学习的**伪查询** $q_l = w_l$，对前面所有层的输出做 softmax 注意力，自己决定读谁：
#
# $$\alpha_{i \to l} = \frac{\phi(q_l, k_i)}{\sum_j \phi(q_l, k_j)}, \qquad h_l = \sum_{i<l} \alpha_{i \to l} \cdot v_i, \qquad \phi(q,k) = \exp\big(q^\top \mathrm{RMSNorm}(k)\big)$$
#
# 其中 $k_i = v_i = f_i(h_i)$，$i = 0$ 那一项是词嵌入。注意 RMSNorm：没有它，输出幅度大的层会单凭"嗓门大"抢走权重。
#
# 下面用一个 16 层的小模型跑一遍，看它学出来什么。任务要**有深度方向的依赖**才有意义：给一个起点和 4 个动作，每个动作是一张置换表，必须一步接一步地走，才知道终点落在哪。

# %%
STATES, ACTS, STEPS, D2, LAYERS = 8, 5, 4, 64, 16
TABLE = torch.stack([torch.arange(STATES)] + [torch.randperm(STATES, generator=torch.Generator().manual_seed(7 + i)) for i in range(ACTS - 1)])

class AttnRes(nn.Module):
    """每层用一个伪查询，对之前所有层的输出做 softmax 注意力"""
    def __init__(s, mode="attnres", block=4):
        super().__init__()
        s.mode, s.block = mode, block
        s.st = nn.Embedding(STATES, D2)
        s.ac = nn.Embedding(ACTS * STEPS, D2)                    # 第 k 步的动作 a：一个独立的嵌入
        s.n = nn.ModuleList(nn.RMSNorm(D2) for _ in range(LAYERS))
        s.f = nn.ModuleList(nn.Sequential(nn.Linear(D2, 3 * D2), nn.GELU(), nn.Linear(3 * D2, D2)) for _ in range(LAYERS))
        s.q = nn.Parameter(torch.zeros(LAYERS + 1, D2))          # 初始化为 0：一开始权重均匀，等价于平均所有层
        s.out = nn.Linear(D2, STATES)

    def read(s, srcs, l):
        V = torch.stack(srcs, 1)
        if s.mode == "pre":
            return V.sum(1)                                      # 标准残差：等权累加
        a = (F.rms_norm(V, (D2,)) @ s.q[l]).softmax(1)
        s.alpha.append(a.mean(0).detach())
        return (a[..., None] * V).sum(1)

    def forward(s, start, act):
        h = s.st(start) + s.ac(act + torch.arange(STEPS) * ACTS).sum(1)
        s.alpha, srcs, cur = [], [h], None
        for l in range(LAYERS):
            if s.mode == "block" and l % s.block == 0 and cur is not None:
                srcs, cur = srcs + [cur], None                   # Block AttnRes：整块求和后才对外可见
            y = s.f[l](s.n[l](s.read(srcs + ([cur] if cur is not None else []), l)))
            if s.mode == "block":
                cur = y if cur is None else cur + y
            else:
                srcs = srcs + [y]
        return s.out(s.read(srcs + ([cur] if cur is not None else []), LAYERS))

def batch(B, gen):
    """起点 + STEPS 个动作，每个动作是一张置换表；要一步步走才知道终点"""
    start = torch.randint(STATES, (B,), generator=gen)
    act = torch.randint(ACTS, (B, STEPS), generator=gen)
    y = start
    for k in range(STEPS):
        y = TABLE[act[:, k], y]
    return start, act, y

def train(mode, steps=600, lr=3e-3, seed=0):
    torch.manual_seed(seed)
    m, gen = AttnRes(mode), torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(m.parameters(), lr=lr)
    for i in range(steps):
        for p in opt.param_groups: p["lr"] = lr * min(1, (i + 1) / 50) * (0.5 + 0.5 * math.cos(math.pi * i / steps))
        a, b, y = batch(256, gen)
        loss = F.cross_entropy(m(a, b), y)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    with torch.no_grad():
        a, b, y = batch(4096, torch.Generator().manual_seed(99))
        o = m(a, b)
        return m, (o.argmax(1) == y).float().mean().item(), F.cross_entropy(o, y).item()

m, acc, loss = train("attnres")
RESULTS["toy"] = dict(attnres=dict(acc=acc, loss=loss))
print(f"Full AttnRes：答对 {acc:.1%}，loss {loss:.3f}")

# %%
A = torch.zeros(LAYERS + 1, LAYERS + 1)                          # 学出来的 α：行 = 读的层，列 = 被读的来源
for l, a in enumerate(m.alpha):
    A[l, :len(a)] = a
RESULTS["alpha"] = A.tolist()
diag = [A[l, l].item() for l in range(1, LAYERS + 1)]            # 紧挨着的前一层
emb = [A[l, 0].item() for l in range(1, LAYERS + 1)]             # 输入那一项
even = [1 / (l + 1) for l in range(1, LAYERS + 1)]               # 等权累加时每个来源该有的权重
peak = [A[l, :l + 1].max().item() / even[l - 1] for l in range(1, LAYERS + 1)]
RESULTS["toy"].update(diag=sum(diag) / len(diag), emb=sum(emb) / len(emb), even=sum(even) / len(even), peak=sum(peak) / len(peak))
print(f"读紧邻前一层  ：平均 {sum(diag)/len(diag):.1%}（等权累加时平均只有 {sum(even)/len(even):.1%}）")
print(f"读最初的输入  ：平均 {sum(emb)/len(emb):.1%}")
print(f"每层最重的那一项，是等权基准的 {sum(peak)/len(peak):.1f} 倍——它确实在挑，而不是平均")

plt.figure(figsize=(4.6, 4))
plt.imshow(A, cmap="magma", vmin=0); plt.colorbar(label=r"$\alpha_{i \to l}$")
plt.xlabel("source (0 = embedding)"); plt.ylabel("layer doing the reading"); plt.title("what each layer chose to read"); plt.show()
assert 1.3 < sum(peak) / len(peak)

# %% [markdown]
# 权重偏离了均匀，但偏得不多——这个 16 层小模型上，每层最重的那一项大约是等权基准的 1.8 倍。它确实在挑，只是任务太浅，选择的余地有限。
#
# 论文在真实语言模型上看到的结构更丰富（[AttnRes](https://arxiv.org/abs/2603.15031) 图 8）：**对角占优**（最常读紧挨着的前一层）、**词嵌入的权重始终不为零**（尤其在注意力层之前）、以及一些**偏离对角线的亮点**——学出来的跳连。还有分工：注意力层之前读得更宽，MLP 层之前更依赖近处。
#
# ## 6 · Full 还是 Block：访存账
#
# Full AttnRes 要把**所有**层的输出留着，内存和流水线通信都是 $O(Ld)$。Block AttnRes 把 $L$ 层分成 $N$ 块，块内求和成一个代表，块间才做注意力，于是降到 $O(Nd)$。

# %%
m_b, acc_b, loss_b = train("block")
m_p, acc_p, loss_p = train("pre")
RESULTS["toy"]["block"] = dict(acc=acc_b, loss=loss_b)
RESULTS["toy"]["pre"] = dict(acc=acc_p, loss=loss_p)
print(f"{'等权累加（标准残差）':<22} 答对 {acc_p:.1%}  loss {loss_p:.3f}")
print(f"{'Block AttnRes（S = 4）':<22} 答对 {acc_b:.1%}  loss {loss_b:.3f}")
print(f"{'Full AttnRes':<22} 答对 {acc:.1%}  loss {loss:.3f}")
print("\n（小模型只为看机制；真实规模的对比见下面引用的论文数字）")

# %%
# 每个 token 每层因为残差机制产生的访存（不含层本身的 I/O）。来源：AttnRes 表 1、mHC 表 2
Ld, Nb, m_hc = 128, 8, 4
S = Ld // Nb
cost = {
    "标准残差": 3,
    f"mHC (n={m_hc})": 8 * m_hc + 2,
    f"Full AttnRes (L={Ld})": S + Nb,
    f"Block AttnRes (S={S})": Nb / S + 3 + 2,
}
RESULTS["io"] = cost
for k, v in cost.items():
    print(f"{k:<24} {v:>5.1f} d")
assert cost["标准残差"] < cost[f"Block AttnRes (S={S})"] < cost[f"mHC (n={m_hc})"]

# %% [markdown]
# mHC 的 $34d$ 里，大头是 $B_l$ 那个 $n \times n$ 混合：它每层都要把整个加宽后的残差流读一遍、写一遍。Block AttnRes 只要 $5.5d$，因为块间那一次注意力的开销被块内 16 层**摊薄**了。
#
# 这也解释了 V4.1 的 **Single-Pass mHC**（[V4.1-Flash](https://arxiv.org/abs/2609.19969) §2.4.1）：原来的三个算子有数据依赖，必须顺序执行，残差流要读两遍。把输入混合系数**往后挪一个 block**（这一块用上一块算出来的 $A_{l-1}$），依赖就断了，于是能融成一个 Mega-mHC 算子，访存从 $(3n+2)d$ 降到 $(2n+2)d$——正好是理想下界。论文说这个位移"几乎不影响效果"。
#
# ## 7 · 三家，三种花法
#
# 三种设计都是"加宽 + 读写"，区别只在于把表达能力花在哪里：
#
# | | 加宽 | 读（$H_\text{mix}$） | 写（$H_\text{combine}$） | 分支混合（$H_\text{res}$） |
# |---|---|---|---|---|
# | [mHC](https://arxiv.org/abs/2512.24880)（DeepSeek-V4 / V4.1） | $n = 4$ | 每分支一个标量 | 每分支一个标量 | $n\times n$，约束成双随机 |
# | [Gated Residual](https://github.com/QwenLM/Qwen3.8-Next)（Qwen3.8-Next） | $n_r = 4$ | **逐通道**门控（GatedNorm） | 每分支一个标量 | **去掉** |
# | [AttnRes](https://arxiv.org/abs/2603.15031)（Kimi K3） | 不加宽 | 对所有前层做 softmax | 直接写 | — |
#
# Qwen 的消融给出了几条很具体的经验（§2.2）：
#
# - **读比写重要**：把读细化到逐通道有用，把写细化到逐通道几乎没用；
# - **$H_\text{res}$ 可以去掉**：读写够强之后它不再带来提升，去掉还省一次整条残差流的读；
# - **门要用 Sigmoid**：比 tanh 更稳，这一点和 mHC 一致；
# - **loss 和下游分数会脱节**：静态 → 动态只降了 0.002 的 loss，benchmark 却涨了 1.98 分。
#
# 最后一条值得单独记住：Qwen 还试过把读稀疏化（只读门值最高的两条分支），**预训练指标几乎没变，后训练之后质量明显掉**——只看预训练指标会做出错误的决定。
#
# ## 8 · 加宽的那几条分支，到底在干什么
#
# 加宽到底改变了什么？先看最基本的一件事：第 0 层写进去的东西，在后面各层读到的内容里还占多少。

# %%
def decay(nr, L=20, D=256, seed=5):
    """第 0 层写进去的东西，占第 v 层读到内容的份额，随 v 怎么衰减"""
    g = torch.Generator().manual_seed(seed)
    R = torch.zeros(nr, L + 1, D)                                # 分支 × 写入者 × 通道：分开记账，便于分解
    R[:, 0] = torch.randn(D, generator=g) / math.sqrt(D)         # 第 0 层写进每一条分支
    out = []
    for v in range(1, L + 1):
        x = R.mean(0)                                            # 读：等权读所有分支
        out.append((x[0].norm() / x.norm(dim=-1).sum()).item())
        R[(v - 1) % nr, v] = torch.randn(D, generator=g) / math.sqrt(D)   # 写：轮流写一条
    return out

RESULTS["decay"] = {str(nr): decay(nr) for nr in (1, 4)}
print("读的层      一条流     四条流")
for v in (1, 5, 10, 20):
    one, four = RESULTS["decay"]["1"][v - 1], RESULTS["decay"]["4"][v - 1]
    print(f"第 {v:>2} 层   {one:>8.1%}   {four:>8.1%}")

plt.figure(figsize=(5.4, 3.2))
for nr, v in RESULTS["decay"].items():
    plt.plot(range(1, 21), v, label=f"$n_r$ = {nr}")
plt.xlabel("layer doing the reading"); plt.ylabel("share contributed by layer 0"); plt.legend(); plt.title("how fast layer 0 fades out"); plt.show()
assert RESULTS["decay"]["4"][-1] > RESULTS["decay"]["1"][-1]

# %% [markdown]
# 这里两条曲线的差别还只是"衰减慢一点"。真正的变化来自**可学习的写入门控** $s^{(u)}_c$：它让同一个输出在不同分支上留下不同的量，于是同一份信息可以**以不同强度同时到达近处和远处**。单条残差流做不到这件事——它对每个写入者只有一个衰减率。
#
# Qwen 在训练好的模型上做了这个分解（$\Delta_{uv}$，对照组是同样配方但没有 GR 的模型），结果是：
#
# - **一条分支专门走长程**，其余三条都是本地的（典型跨度 10.9 层 vs 3.4–3.9 层）；五个检查点都是这样，而且每次只有一条；
# - 第 0 层 GDN → 第 15 层注意力这条路径，占比从对照的 0.020 升到 **0.138**（第 15 层有 30 个写入者，等分只有 0.03）；
# - 按跨度汇总：相邻层多拿 0.96，长程（跨 > 12 层）多拿 0.91，而**中程（跨 2–12 层）少了 3.21**；加权平均跨度几乎没变（3.97 vs 3.91）。
#
# 也就是说，加宽并没有让信息整体"传得更远"，而是**把中程的份额挪给了近程和长程**——少数几条路径被挑出来加强了。读得最多的是**softmax 注意力层**：Qwen 认为全局注意力在这个混合架构里充当了整合长程信息的枢纽，而线性层（GDN）会把这些信息压掉。
#
# 还有一个工程细节：GR 的残差流可以存成 **FP8**。读写都有门控把幅度压在一个窄区间里，正好适合低精度格式，搬运的字节数比 BF16 少一半，质量几乎无损。

# %%
json.dump(RESULTS, open("results.json", "w"), ensure_ascii=False, indent=1)
print(f"全部完成，用时 {time.time()-T_START:.0f}s；结果已写入 results.json")

# %% [markdown]
# ## 练习
#
# 1. 第 3 节里把 `raw` 的幅度从 0.15 调到 0.3，HC 的增益会变成多少？mHC 呢？
# 2. 第 4 节把 Sinkhorn 迭代次数降到 5 次，第 3 节的连乘增益会漂多少？（这就是 V4 为什么要用 20 次）
# 3. 第 5 节把 `q` 的初始化从 0 改成随机，看第一层的 α 还均不均匀——论文特地把它初始化为 0，就是为了让训练从"等权累加"出发。
