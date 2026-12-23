# %% [markdown]
# # 第 10 集 · 投机解码：先猜一段，再一次验完
#
# 配套《前沿模型拆解》第 10 集。大模型一个字一个字地吐，每个字都要把整个模型过一遍。**投机解码**让一个小的草稿器先猜一段，大模型一次前向把这一段全验了——而且输出分布一点不变。
#
# 这一集顺着开源技术的发展走一遍：模型自带的 MTP 头、[EAGLE-3](https://arxiv.org/abs/2503.01840)、并行成块的 [DFlash](https://arxiv.org/abs/2602.06036)，以及 DeepSeek V4 系列在用的 [DSpark](https://arxiv.org/abs/2607.05147)。你会亲手做五件事：
#
# 1. **验证无损**：草稿器再差，采样出来的分布也和大模型一样；
# 2. **时间账**：$L=(T_{draft}+T_{verify})/\tau$，以及单个位置的接受率等于 $1-\mathrm{TV}$；
# 3. **撞车**：一次并行猜一整块，为什么会猜出 "of problem"；
# 4. **Markov 头**：补上"看前一个字"这一步，接受率衰减就缓下来；
# 5. **按负载决定验几个**：置信度头加调度器。
#
# 全部在小词表上做，笔记本电脑 CPU 上一分钟内跑完。
#
# > 这些小实验用来**看清论文描述的机制**。速度数字都引自原文并标注出处。

# %%
import json, math, time
import matplotlib.pyplot as plt
import numpy as np
import torch, torch.nn.functional as F

T_START = time.time()
rng = np.random.default_rng(0)
torch.manual_seed(0)
torch.set_num_threads(4)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25})
RESULTS = {}          # 视频里引用的实验数字都来自这里

# %% [markdown]
# ## 1 · 猜了再验，为什么是无损的
#
# 草稿器按自己的分布 $q$ 抽一个字 $x$，大模型的分布是 $p$。规则是（[Leviathan 2023](https://arxiv.org/abs/2211.17192)）：
#
# - 以概率 $\min(1,\ p(x)/q(x))$ **接受** $x$；
# - 否则**拒绝**，改从 $\max(0,\ p-q)$（归一化后）里重抽一个。
#
# 两条路加起来，最后抽到每个字的概率正好是 $p$。下面故意给一个很差的草稿器，抽一百万次看分布。

# %%
def speculate_one(p, q, n):
    """对同一个位置重复做 n 次“猜—验”，返回最终的字和被接受的比例。"""
    V = len(p)
    x = rng.choice(V, size=n, p=q)
    ok = rng.random(n) < np.minimum(1.0, p[x] / q[x])
    rest = np.maximum(0.0, p - q)
    out = x.copy()
    out[~ok] = rng.choice(V, size=int((~ok).sum()), p=rest / rest.sum())
    return out, ok.mean()

V = 8
p = rng.dirichlet(np.ones(V) * 0.8)            # 大模型
q = rng.dirichlet(np.ones(V) * 0.8)            # 一个很差的草稿器
out, acc = speculate_one(p, q, 1_000_000)
freq = np.bincount(out, minlength=V) / len(out)
tv = 0.5 * np.abs(p - q).sum()
print(f"草稿器和大模型的总变差距离 TV = {tv:.3f}")
print(f"实测接受率 {acc:.3f}      理论值 1 − TV = {1 - tv:.3f}")
print(f"最终采样分布与 p 的最大偏差 {np.abs(freq - p).max():.4f}   （纯抽样噪声）")
RESULTS["lossless"] = {"tv": float(tv), "accept": float(acc), "max_dev": float(np.abs(freq - p).max())}

fig, ax = plt.subplots(figsize=(7, 3.2))
w, i = 0.27, np.arange(V)
ax.bar(i - w, p, w, label="target p"); ax.bar(i, q, w, label="draft q (poor)"); ax.bar(i + w, freq, w, label="sampled after verify")
ax.set_xlabel("token"); ax.set_ylabel("probability"); ax.set_title("a poor drafter costs speed, not correctness"); ax.legend(fontsize=8)
plt.tight_layout(); plt.show()

# %% [markdown]
# 草稿器差，只会让接受率变低、速度变慢，**不会改变输出**。顺带得到一个后面要用的结论：单个位置的接受概率正好是 $c^* = 1-\tfrac12\|p-q\|_1$（DSpark 论文式 8 用它来训练置信度头）。
#
# ## 2 · 时间账
#
# 每一轮：草稿器出一段（$T_{draft}$），大模型一次前向验完（$T_{verify}$），拿到 $\tau$ 个字。平均每个字的耗时
#
# $$L=\frac{T_{draft}+T_{verify}}{\tau}$$
#
# 要快，就三个办法：**猜得快**、**猜得准**、**验得巧**。
#
# 自回归草稿器（DeepSeek-V3 的 MTP、EAGLE-3）一次出一个字，$T_{draft}$ 跟着块长线性涨；并行草稿器（DFlash）一次前向出整块。下面用一组**示意性的**时间单位（不是实测）看这个形状。

# %%
T_V, T_AR, T_PAR = 1.0, 0.12, 0.18           # 示意单位：一次验证、自回归草稿一个字、并行草稿一整块
gammas = np.arange(1, 17)
t_ar, t_par = T_AR * gammas, np.full_like(gammas, T_PAR, dtype=float)
plt.figure(figsize=(6.2, 3.2))
plt.plot(gammas, t_ar, "o-", ms=4, label="autoregressive drafter (MTP, EAGLE-3)")
plt.plot(gammas, t_par, "o-", ms=4, label="parallel drafter (DFlash)")
plt.xlabel("block length"); plt.ylabel("drafting time (illustrative)"); plt.title("why parallel drafters can afford long blocks"); plt.legend(fontsize=8)
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 3 · 并行草稿的"撞车"
#
# 并行草稿器一次算出所有位置的分布，所以第 2 个位置**不知道第 1 个位置抽到了什么**。DSpark 论文用的例子：后面接 "of course" 和 "no problem" 都说得通。

# %%
words1, words2 = ["of", "no"], ["course", "problem"]
joint = np.array([[0.5, 0.0], [0.0, 0.5]])        # 大模型：只有 of course / no problem
m1, m2 = joint.sum(1), joint.sum(0)               # 并行草稿器只能给出每个位置各自的边缘分布
drafted = np.outer(m1, m2)
for a in range(2):
    for b in range(2):
        print(f"{words1[a]:>3} {words2[b]:<8} 大模型 {joint[a, b]:.2f}   并行草稿 {drafted[a, b]:.2f}")
print(f"\n草稿里有 {drafted[0, 1] + drafted[1, 0]:.0%} 是大模型绝不会说的组合。")
RESULTS["collision"] = {"bad_share": float(drafted[0, 1] + drafted[1, 0])}

# %% [markdown]
# 每个位置单看都没错，拼起来就错了。块越长，这种错误越多，后面位置的接受率掉得越快。
#
# ## 4 · 半自回归：并行主干 + 一个很轻的 Markov 头
#
# [DSpark](https://arxiv.org/abs/2607.05147) 保留并行主干给出的基础 logits $U_k$，再加一个只看**前一个字**的偏置：
#
# $$p_k(v)\propto \exp\big(U_k(v) + B(x_{k-1}, v)\big),\qquad B = W_1 W_2,\ \ W_1\in\mathbb R^{V\times r},\ W_2\in\mathbb R^{r\times V}$$
#
# 这一步必须按顺序采样，所以要非常轻：低秩分解（论文默认 $r=256$）。
#
# 下面造一个可以精确计算的"大模型"：下一个字主要由前一个字决定，再掺一点更早的字。并行草稿器直接用**理论上最好的边缘分布**，这样看到的衰减完全来自"位置之间互不知情"。

# %%
V, G = 24, 8                                                       # 词表、草稿块长
def rand_dist(shape, sharp):
    z = torch.randn(*shape) * sharp
    return z.softmax(-1)

A1 = rand_dist((V, V), 2.6)                                        # 只看前一个字
A2 = rand_dist((V, V, V), 2.6)                                     # 看前两个字
MIX = 0.25
P = (1 - MIX) * A1[None, :, :] + MIX * A2                          # P[更早, 前一个, 下一个]

def sample_blocks(n):
    """返回 anchor 前一个字、anchor、以及之后真实的 G 个字。"""
    seq = [torch.randint(0, V, (n,)), torch.randint(0, V, (n,))]
    for _ in range(G + 6):
        seq.append(torch.multinomial(P[seq[-2], seq[-1]], 1)[:, 0])
    s = torch.stack(seq, 1)[:, 5:]
    return s[:, 0], s[:, 1], s[:, 2:2 + G]

def marginals(before, anchor):
    """给定上下文，每个位置 k 的边缘分布（精确递推，不做抽样）。"""
    state = F.one_hot(before, V).float()[:, :, None] * F.one_hot(anchor, V).float()[:, None, :]
    out = []
    for _ in range(G):
        state = torch.einsum("nij,ijk->njk", state, P)
        out.append(state.sum(1))
    return torch.stack(out, 1)                                     # [n, G, V]

before, anchor, truth = sample_blocks(6000)
base = marginals(before, anchor).clamp_min(1e-9).log()             # U_k

def fit_markov(rank, steps=250):
    torch.manual_seed(1)
    w1 = (torch.randn(V, rank) * 0.05).requires_grad_()
    w2 = (torch.randn(rank, V) * 0.05).requires_grad_()
    opt = torch.optim.Adam([w1, w2], lr=0.05)
    prev = torch.cat([anchor[:, None], truth[:, :-1]], 1)
    for _ in range(steps):
        logits = base + torch.cat([torch.zeros(len(prev), 1, V), (w1[prev] @ w2)[:, 1:]], 1)   # 第 1 位不加偏置
        loss = F.cross_entropy(logits.reshape(-1, V), truth.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
    return w1.detach(), w2.detach()

# %% [markdown]
# 现在让两种草稿器各自**抽样出草稿**，再按第 1 节的规则逐位验证，量每个位置的条件接受率（前面都过了，这一位过不过）。

# %%
@torch.no_grad()
def acceptance(head=None, n=20000):
    before, anchor, _ = sample_blocks(n)
    base = marginals(before, anchor).clamp_min(1e-9).log()
    a, b = before.clone(), anchor.clone()
    alive = torch.ones(n, dtype=torch.bool)
    rates, total = [], torch.zeros(n)
    for k in range(G):
        logits = base[:, k]
        if head is not None and k > 0:
            logits = logits + head[0][b] @ head[1]                  # b 是草稿里的前一个字
        q = logits.softmax(-1)
        x = torch.multinomial(q, 1)[:, 0]
        target = P[a, b]
        ratio = target.gather(1, x[:, None])[:, 0] / q.gather(1, x[:, None])[:, 0]
        ok = torch.rand(n) < ratio
        rates.append(float(ok[alive].float().mean()))
        alive &= ok
        total += alive
        a, b = b, x
    return rates, float(total.mean()) + 1                           # +1：被拒处重抽的那个字

head = fit_markov(rank=16)                                        # 第 1 位的基础分布本来就是精确的，头从第 2 位起作用（DSpark 是主干和头联合训练）
r_par, tau_par = acceptance(None)
r_mk, tau_mk = acceptance(head)
print("位置          " + "".join(f"{k:>6}" for k in range(1, G + 1)))
print("并行边缘分布  " + "".join(f"{v:6.2f}" for v in r_par) + f"    每轮拿到 {tau_par:.2f} 个字")
print("加 Markov 头  " + "".join(f"{v:6.2f}" for v in r_mk) + f"    每轮拿到 {tau_mk:.2f} 个字")
RESULTS["accept"] = {"parallel": r_par, "markov": r_mk, "tau_parallel": tau_par, "tau_markov": tau_mk}

plt.figure(figsize=(6.4, 3.4))
plt.plot(range(1, G + 1), r_par, "o-", label="parallel draft (marginals)")
plt.plot(range(1, G + 1), r_mk, "o-", label="+ Markov head")
plt.ylim(0, 1); plt.xlabel("position in the block"); plt.ylabel("conditional acceptance"); plt.title("acceptance decay inside a block"); plt.legend()
plt.tight_layout(); plt.show()

# %% [markdown]
# 第 1 个位置两者几乎一样——那里本来就知道前一个字（anchor）。从第 2 个位置开始，并行草稿器不知道自己刚抽了什么，接受率掉下去；Markov 头把这条信息补回来。
#
# 低秩要多低？

# %%
rows = []
for r in (1, 2, 4, 8, 16):
    _, tau = acceptance(fit_markov(rank=r))
    rows.append((r, tau))
    print(f"r = {r:>2}   每轮拿到 {tau:.2f} 个字   头的参数量 {2 * V * r}")
RESULTS["rank"] = [{"r": r, "tau": t} for r, t in rows]

# %% [markdown]
# ## 5 · 验几个，看负载
#
# 猜出 8 个字，不一定要全验。验得越多，这一批的前向越大；排在后面、很可能被拒的字，占了算力却换不来东西。DSpark 给每个位置配一个**置信度头**，估"前面都过了、这一位也过"的概率 $c_k$，连乘得到存活概率 $a_k=\prod_{j\le k}c_j$。
#
# 调度器按 $a_k$ 从高到低一个个往批里加，算系统总吞吐
#
# $$\Theta = \tau \cdot \mathrm{SPS}(B)$$
#
# $\tau$ 是这一批期望拿到的字数，$\mathrm{SPS}(B)$ 是批大小为 $B$ 时引擎每秒能跑几步。$\Theta$ 一往下掉就停（论文算法 1 的早停）。下面的 SPS 曲线是**示意的**。

# %%
def schedule(conf, capacity):
    """conf: [请求数, G] 每个位置的置信度。返回每个请求验几个字，以及吞吐轨迹。"""
    R = len(conf)
    sps = lambda B: 1.0 / (1.0 + B / capacity)                     # 批越大，每秒能跑的步数越少（示意）
    length = np.zeros(R, dtype=int)
    surv = np.ones(R)
    tau, B = float(R), R                                           # 每个请求至少拿到 1 个字
    best, path = tau * sps(B), []
    while (length < conf.shape[1]).any():
        cand = np.where(length < conf.shape[1], surv * conf[np.arange(R), np.minimum(length, conf.shape[1] - 1)], -1)
        r = int(cand.argmax())                                     # 下一个最值得验的字
        theta = (tau + cand[r]) * sps(B + 1)
        if theta <= best:
            break
        tau, B, best = tau + cand[r], B + 1, theta
        surv[r] = cand[r]; length[r] += 1
        path.append(theta)
    return length, path

n_req = 64
easy = rng.uniform(0.3, 0.97, size=(n_req, 1))                     # 有的请求好猜（代码），有的难猜（闲聊）
conf = np.clip(easy + rng.normal(0, 0.04, size=(n_req, G)), 0.02, 0.99)
load = {}
for name, cap in [("空闲", 2000), ("中等", 200), ("繁忙", 40)]:
    L, path = schedule(conf, cap)
    hard, soft = L[easy[:, 0] < 0.55], L[easy[:, 0] > 0.8]
    load[name] = {"mean": float(L.mean()), "easy": float(soft.mean()), "hard": float(hard.mean())}
    print(f"{name}：平均每个请求验 {L.mean():.2f} 个字   好猜的请求 {soft.mean():.2f}，难猜的 {hard.mean():.2f}")
RESULTS["schedule"] = load

plt.figure(figsize=(6.4, 3.4))
for name, lb, cap in [("空闲", "light load", 2000), ("中等", "medium load", 200), ("繁忙", "heavy load", 40)]:
    L, _ = schedule(conf, cap)
    order = np.argsort(easy[:, 0])
    plt.plot(easy[order, 0], L[order], ".", label=lb)
plt.xlabel("how predictable the request is"); plt.ylabel("tokens verified"); plt.title("verify longer when idle, shorter when busy"); plt.legend()
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 6 · 论文里报的数字
#
# | 方法 | 做法 | 原文报告 |
# |---|---|---|
# | [EAGLE-3](https://arxiv.org/abs/2503.01840) | 自回归草稿头，融合大模型多层特征 | 最高 6.5× 提速 |
# | [DFlash](https://arxiv.org/abs/2602.06036) | 块扩散草稿器，一次前向出整块 | 超过 6×，相对 EAGLE-3 最高 2.5× |
# | [DSpark](https://arxiv.org/abs/2607.05147) | DFlash 主干 + Markov 头 + 置信度调度 | 线上相对 MTP-1，同等吞吐下单用户速度：V4-Flash 快 60%–85%，V4-Pro 快 57%–78% |
# | [DeepSeek-V4.1-Flash](https://arxiv.org/abs/2609.19969) | DSpark：3 层，128 token 滑动窗口，一次 5 个位置 | 预训练之后单独训练草稿器，主干冻结 |
#
# 不同论文的模型、硬件和基线都不一样，这几行**不能横向比**。

# %%
json.dump(RESULTS, open("results.json", "w"), ensure_ascii=False, indent=1)
print(f"总计 {time.time() - T_START:.0f} s")
print("已写入 results.json：" + "、".join(RESULTS))

# %% [markdown]
# ## 练习
#
# 1. **块长**：把 `G` 从 8 改成 4 和 16。并行草稿器和加 Markov 头的 $\tau$ 各自怎么变？
# 2. **更长的记忆**：把 `MIX` 从 0.25 调到 0.8（下一个字更依赖更早的字）。只看前一个字的 Markov 头还够用吗？DSpark 为此还给了一个 RNN 头，试着写一个。
# 3. **置信度不准**：把调度器用的 `conf` 整体调高 0.1（过度自信），吞吐会掉多少？论文为什么要做事后校准？
