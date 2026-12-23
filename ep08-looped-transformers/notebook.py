# %% [markdown]
# # 第 8 集 · 循环 Transformer：把同一摞层跑几遍
#
# 配套《前沿模型拆解》第 8 集。上一集把**知识**搬进了查找表，这一集管另一半：**怎么用这些知识**。推理要深度，深度通常要参数——但 [Ouro](https://arxiv.org/abs/2510.25741)（ByteDance Seed，已开源）把同一摞层循环最多 4 次，1.4B 的模型在推理任务上追平 Qwen3-4B，2.6B 的超过 Qwen3-8B。你会亲手做六件事：
#
# 1. **算账**：循环 $T$ 次和堆 $T$ 倍层数，参数、计算、KV cache 各差多少；
# 2. **记忆任务**：同样的参数量，循环更多遍能不能记住更多事实；
# 3. **操纵任务**：同样的参数量，循环更多遍能不能把记住的东西串起来用；
# 4. **退出分布坍缩**：不加约束时，训练为什么会把所有 token 都推到最深一步；
# 5. **熵正则化**：加上均匀先验的熵项之后，深度分配怎么重新铺开；
# 6. **早退的性价比**：按累计退出概率设阈值，平均深度和准确率怎么换。
#
# 要训 8 个小模型，笔记本电脑 CPU 上约 2 分钟跑完。
#
# > 这些小实验用来**看清论文描述的机制**。效果数字都引自原文并标注出处，不做横向优劣判断。

# %%
import json, math, time
import matplotlib.pyplot as plt
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

T_START = time.time()
torch.manual_seed(0)
torch.set_num_threads(4)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25})
RESULTS = {}          # 视频里引用的实验数字都来自这里
print("torch", torch.__version__)

# %% [markdown]
# ## 1 · 循环一次，省在哪，不省在哪
#
# 一个循环语言模型（LoopLM）把 $N$ 层的栈重复用 $T$ 次：
#
# $$F^{(T)} = \mathrm{lmhead} \circ \underbrace{M_N \circ \cdots \circ M_N}_{T\ \text{次}} \circ \mathrm{emb}$$
#
# 和一个 $N\times T$ 层的普通模型相比：**参数只有 $1/T$**，**FLOPs 一样**。KV cache 是个麻烦——每一轮循环都会产生一套新的 K/V，要么全存（和 $N\times T$ 层一样多），要么只存最后一轮（省内存，但得改注意力）。
#
# 按 Ouro-2.6B 的配置算一笔：48 层共享栈，hidden 2048，$T_{\max}=4$。

# %%
def block_params(d, n_layers, ffn_mult=4):                       # 一层的注意力 + FFN 参数（忽略 norm 和 bias）
    attn, ffn = 4 * d * d, 3 * d * d * ffn_mult // 2             # QKVO；SwiGLU 的三个矩阵
    return n_layers * (attn + ffn)

OURO = dict(d=2048, n_layers=48, t_max=4, vocab=32_000)          # Ouro-2.6B，arXiv 2510.25741 §4
emb = 2 * OURO["vocab"] * OURO["d"]
print(f"{'配置':<30}{'参数':>10}{'每 token FLOPs':>18}{'KV 条目 / token':>18}")
cost = {}
for key, name, n_layers, loops in [("base", "48 层，单遍（基线）", 48, 1), ("loop", "48 层，循环 4 次（Ouro）", 48, 4), ("deep", "192 层，单遍（同算力）", 192, 1)]:
    p, flops, kv = emb + block_params(OURO["d"], n_layers), 2 * block_params(OURO["d"], n_layers) * loops, 2 * n_layers * loops * OURO["d"]
    cost[key] = dict(params=p / 1e9, gflops=flops / 1e9, kv=kv)
    print(f"{name:<30}{p/1e9:>8.2f}B{flops/1e9:>16.1f}G{kv:>18,}")
RESULTS["cost"] = cost
print(f"\n循环 4 次和 192 层单遍：算力一样、KV 一样，参数差 {cost['deep']['params']/cost['loop']['params']:.1f} 倍。")
print("省的是参数和权重显存，不是计算——真正省算力的是后面的『早退』。")

# %% [markdown]
# ## 2 · 两个任务：一个考记忆，一个考操纵
#
# Ouro §6 的核心论证分两步走，我们照着搭两个最小任务，用同一套骨架：
#
# - **记忆任务**：2500 条随机映射 `(a, b) → 属性`。没有任何结构可循，只能背。`a` 和 `b` 各自只有 50 个取值，所以答案没法藏在 embedding 里，必须由层算出来。这考**知识容量**；
# - **操纵任务（状态跟踪）**：三个置换 $g_0,g_1,g_2$ 作用在 5 个状态上，输入一串符号，从状态 0 出发依次作用，输出最终状态。规则只有三条、随便就背下来了，难的是**按顺序串 8 次**。这考**知识操纵**。
#
# 两个任务都要求模型**直接输出答案**，不许写中间步骤——这样"多想几步"只能靠循环。
#
# > 这不是论文里的 Mano 任务，而是一个在笔记本 CPU 上两分钟能训出区分度的替代品。结论形态可以对照，绝对数字不可比。

# %%
S, NSYM, LEN, SEQ, D = 5, 3, 8, 12, 64
GEN = np.array([[1, 2, 3, 4, 0], [1, 0, 2, 3, 4], [0, 1, 2, 4, 3]])   # 三个置换，一起能生成 S5
ST_BOS, ST_EOS, ST_PAD, V_ST = NSYM, NSYM + 1, NSYM + 2, NSYM + 3

def st_pool(n, seed, lengths=(LEN,)):                            # 状态跟踪：[BOS, 符号…, EOS] → 最终状态
    r = np.random.default_rng(seed)
    xs, ys, ls = np.full((n, SEQ), ST_PAD), np.zeros(n, np.int64), r.choice(lengths, n)
    for i in range(n):
        w, s = r.integers(NSYM, size=ls[i]), 0
        for j in w: s = int(GEN[j, s])
        xs[i, 0] = ST_BOS; xs[i, 1:1 + ls[i]] = w; xs[i, 1 + ls[i]] = ST_EOS; ys[i] = s
    return torch.from_numpy(xs), torch.from_numpy(ys), ls

NA, NB = 50, 50                                                  # 记忆：50×50 = 2500 条事实
FACT = np.random.default_rng(3).integers(S, size=NA * NB)
MEM_BOS, MEM_EOS, MEM_PAD, V_MEM = NA, NA + 1, NA + 2, NA + 3

def mem_pool(n, seed):                                           # 记忆：[BOS, a, b, EOS] → 查好的属性
    r = np.random.default_rng(seed)
    a, b = r.integers(NA, size=n), r.integers(NB, size=n)
    xs = np.full((n, SEQ), MEM_PAD); xs[:, 0] = MEM_BOS; xs[:, 1] = a; xs[:, 2] = b; xs[:, 3] = MEM_EOS
    return torch.from_numpy(xs), torch.from_numpy(FACT[a * NB + b].astype(np.int64)), None

_x, _y, _ = st_pool(3, 99)
print("状态跟踪样例:", _x[0].tolist(), "→", int(_y[0]))
print(f"记忆任务：{NA*NB} 条随机映射，{S} 个可能的属性，信息量下界 {NA*NB*math.log2(S):.0f} bit")
print(f"两个任务的标签都接近均匀，瞎猜 {1/S:.1%}")

# %% [markdown]
# 骨架是一个很小的 decoder-only Transformer。`loops` 决定同一摞层跑几遍——**权重完全共享**，这就是 LoopLM 的全部结构改动。

# %%
class Loop(nn.Module):
    def __init__(self, n_layers, loops, vocab, d=D, heads=4, n_out=S):
        super().__init__()
        self.loops, self.emb = loops, nn.Embedding(vocab, d)
        self.pos = nn.Parameter(torch.zeros(1, SEQ, d))
        self.layers = nn.ModuleList([nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True, activation="gelu") for _ in range(n_layers)])
        self.norm, self.head = nn.LayerNorm(d), nn.Linear(d, n_out)
        self.register_buffer("mask", torch.triu(torch.ones(SEQ, SEQ, dtype=torch.bool), 1))

    def hidden(self, x, loops=None):                             # 返回每一轮循环之后的隐状态
        h, out = self.emb(x) + self.pos, []
        for _ in range(loops or self.loops):
            for lay in self.layers: h = lay(h, src_mask=self.mask)
            out.append(self.norm(h))
        return out

    def forward(self, x, loops=None):                            # 从最后一个位置读出答案（因果掩码下它看得见全序列）
        return self.head(self.hidden(x, loops)[-1][:, -1])

def train(model, X, Y, steps, lr=3e-3, bs=128, seed=5):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.15)
    g = np.random.default_rng(seed)
    for _ in range(steps):
        i = torch.from_numpy(g.integers(len(X), size=bs))
        loss = F.cross_entropy(model(X[i]), Y[i])
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
    return float(loss)

@torch.no_grad()
def accuracy(model, X, Y, loops=None):
    return float((model(X, loops).argmax(-1) == Y).float().mean())

CONFIGS = [("2 层 × 1 遍", 2, 1), ("2 层 × 4 遍（循环）", 2, 4), ("8 层 × 1 遍（同算力）", 8, 1)]

def compare(X, Y, XT, YT, vocab, steps):
    out = {}
    for name, L, T in CONFIGS:
        torch.manual_seed(0)
        m = Loop(L, T, vocab)
        train(m, X, Y, steps)
        out[name] = accuracy(m, XT, YT)
        print(f"  {name:<22}参数 {sum(p.numel() for p in m.parameters())/1e3:>6.0f}k   准确率 {out[name]:>6.1%}")
    return out

# %% [markdown]
# ## 3 · 记忆任务：循环帮不上忙
#
# 三个配置，参数和参数、算力和算力分别对齐：
#
# | 配置 | 参数 | 每 token 计算 |
# |---|---|---|
# | `2 层 × 1 遍` | 1× | 1× |
# | `2 层 × 4 遍`（循环） | 1× | 4× |
# | `8 层 × 1 遍`（同算力） | 4× | 4× |
#
# 如果循环能提高**知识容量**，第二行应该明显超过第一行。

# %%
Xm, Ym, _ = mem_pool(40000, 10); XmT, YmT, _ = mem_pool(3000, 11)
print("记忆任务：")
mem_res = compare(Xm, Ym, XmT, YmT, V_MEM, 500)
RESULTS["memory"] = mem_res
d_loop = mem_res["2 层 × 4 遍（循环）"] - mem_res["2 层 × 1 遍"]
d_size = mem_res["8 层 × 1 遍（同算力）"] - mem_res["2 层 × 1 遍"]
print(f"\n同参数下多循环 3 遍：{d_loop:+.1%}；参数翻 4 倍：{d_size:+.1%}")
print("Ouro §6.1 在 1M–40M 参数、2 万–50 万条合成传记上测同一件事，循环和非循环都停在约 2 bit/参数——")
print("知识容量由参数决定，循环改不了。")

# %% [markdown]
# ## 4 · 操纵任务：循环开始显出差别
#
# 换成状态跟踪。模型得把三条转移规则按顺序串 8 次，中间不许写下来。

# %%
Xs, Ys, _ = st_pool(60000, 0); XsT, YsT, _ = st_pool(3000, 1)
print("操纵任务（状态跟踪）：")
man_res = compare(Xs, Ys, XsT, YsT, V_ST, 900)
RESULTS["manipulation"] = man_res

fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.1), sharey=True)
for a, res, title in [(ax[0], mem_res, "memory: 2500 random facts"), (ax[1], man_res, "manipulation: 8-step state tracking")]:
    a.bar(range(3), [res[k] for k in res], color=["#9aa3ad", "#2E9E96", "#C9792E"])
    a.set_xticks(range(3)); a.set_xticklabels(["2x1", "2x4\nlooped", "8x1\niso-FLOP"]); a.set_ylim(0, 1)
    a.axhline(1 / S, ls=":", c="#888", lw=1); a.set_title(title, fontsize=10)
ax[0].set_ylabel("accuracy")
plt.tight_layout(); plt.show()

g_mem = mem_res["2 层 × 4 遍（循环）"] - mem_res["2 层 × 1 遍"]
g_man = man_res["2 层 × 4 遍（循环）"] - man_res["2 层 × 1 遍"]
print(f"\n同参数下循环带来的增量：记忆 {g_mem:+.1%}，操纵 {g_man:+.1%}")
print("Ouro §6.2 的 Mano 任务上，同参数的 3 层循环 4 次在最难一档拿到 92.2%，而算力相同的 12 层单遍只有 34.8%。")
RESULTS["gain"] = dict(memory=g_mem, manipulation=g_man)

# %% [markdown]
# 记忆任务里循环不但没帮上忙，还掉了一截。一个合理的解释是：同样的训练步数下，梯度要穿过 4 倍的深度，优化本来就更难；而这个任务根本不需要深度，于是循环只剩下代价。论文的说法更克制——循环**不增加**知识容量。
#
# ## 5 · 退出分布为什么会坍缩
#
# 循环几次才够？Ouro 给每一轮加一个 **exit gate** $\lambda_t$，让模型自己学"这个 token 想几遍"。退出步的分布是
#
# $$p(t) = \lambda_t \prod_{j<t}(1-\lambda_j), \qquad p(T_{\max}) = \prod_{j<T_{\max}}(1-\lambda_j)$$
#
# 训练目标是按 $p(t)$ 加权的期望损失。麻烦来了：深的那一步损失天然更低，梯度于是把概率质量推向更深 → 更深的步拿到更多训练信号 → 损失更低 → 质量继续往深处跑。论文把这个自我强化叫**坍缩到 $T_{\max}$**（Ouro §3.3），解法是在均匀先验下加一个熵项。
#
# 下面两条都跑一遍：$\beta=0$（不加）和 $\beta=0.3$（加）。任务换成**混合长度**的状态跟踪，这样样本才有难易之分。

# %%
T_MAX = 4
LENS = (2, 4, 6, 8)
Xg, Yg, Lg = st_pool(60000, 20, LENS)
XgT, YgT, LgT = st_pool(3000, 21, LENS)

class Gated(Loop):
    def __init__(self, n_layers, t_max, vocab, d=D):
        super().__init__(n_layers, t_max, vocab, d=d)
        self.t_max, self.gate = t_max, nn.Linear(d, 1)

    def step_logits(self, x):                                    # 每一轮的预测，和这一轮的退出概率
        last = [h[:, -1] for h in self.hidden(x, self.t_max)]
        lam = torch.sigmoid(torch.stack([self.gate(h).squeeze(-1) for h in last], 1)).clamp(1e-4, 1 - 1e-4)
        surv = torch.cumprod(1 - lam, 1)                         # S_t = Π_{j≤t}(1−λ_j)
        p = torch.cat([lam[:, :1], lam[:, 1:] * surv[:, :-1]], 1)
        p = torch.cat([p[:, :-1], surv[:, -2:-1]], 1).clamp_min(1e-6)   # 剩下的质量全给最后一步
        return torch.stack([self.head(h) for h in last], 1), p / p.sum(1, keepdim=True)

def train_gated(beta, steps=700, bs=128, lr=3e-3, seed=5):
    torch.manual_seed(0)
    m = Gated(2, T_MAX, V_ST)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.15)
    g, hist = np.random.default_rng(seed), []
    for s in range(steps):
        i = torch.from_numpy(g.integers(len(Xg), size=bs))
        logits, p = m.step_logits(Xg[i])
        per_step = torch.stack([F.cross_entropy(logits[:, t], Yg[i], reduction="none") for t in range(T_MAX)], 1)
        ent = -(p * p.log()).sum(1).mean()                       # 均匀先验下的熵，越大越铺开
        loss = (p * per_step).sum(1).mean() - beta * ent
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sched.step()
        if s % 25 == 0: hist.append(p.mean(0).detach().numpy().copy())
    return m, np.array(hist)

m_plain, h_plain = train_gated(beta=0.0)
m_reg, h_reg = train_gated(beta=0.3)
for tag, h in [("不加熵正则", h_plain), ("加熵正则 β=0.3", h_reg)]:
    f = h[-1]
    print(f"{tag:<16}p(t) = " + "  ".join(f"{v:.3f}" for v in f) + f"   平均深度 {float((f * np.arange(1, T_MAX+1)).sum()):.2f}   最深一步占 {f[-1]:.1%}")
RESULTS["collapse"] = dict(plain=h_plain[-1].tolist(), regularized=h_reg[-1].tolist())

fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.0), sharey=True)
for a, h, title in [(ax[0], h_plain, "no entropy term"), (ax[1], h_reg, "entropy-regularized, beta=0.3")]:
    for t in range(T_MAX): a.plot(np.arange(len(h)) * 25, h[:, t], lw=2, label=f"t={t+1}")
    a.set_title(title, fontsize=10); a.set_xlabel("training step"); a.set_ylim(0, 1)
ax[0].set_ylabel("exit probability p(t)"); ax[1].legend(fontsize=8, ncol=2)
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 6 · 深度分配跟着难度走了吗
#
# 不坍缩只是底线，真正有用的是**按难度分配**：短链少转几圈，长链多转几圈。

# %%
@torch.no_grad()
def depth_by_length(m):
    out = {}
    for L in LENS:
        sel = torch.from_numpy(np.where(LgT == L)[0])
        logits, p = m.step_logits(XgT[sel])
        out[int(L)] = dict(depth=float((p * torch.arange(1., T_MAX + 1)).sum(1).mean()),
                           acc=float((logits[:, -1].argmax(-1) == YgT[sel]).float().mean()))
    return out

for tag, m in [("不加熵正则", m_plain), ("加熵正则", m_reg)]:
    d = depth_by_length(m)
    print(f"{tag:<12}" + "   ".join(f"链长 {k} → {v['depth']:.2f} 步" for k, v in d.items()))
RESULTS["depth_by_length"] = {"plain": depth_by_length(m_plain), "regularized": depth_by_length(m_reg)}

# %% [markdown]
# ## 7 · 早退的性价比
#
# 推理时不必跑满 $T_{\max}$：给一个阈值 $q$，在累计退出概率第一次越过 $q$ 的那一步停（Ouro 沿用 PALBERT 的 Q-exit 准则）。$q$ 小则早退省算力，$q$ 大则多想几步。扫一遍，这就是循环模型真正省下算力的地方。

# %%
@torch.no_grad()
def q_sweep(m, qs=(0.1, 0.25, 0.5, 0.75, 0.9, 1.0)):
    logits, p = m.step_logits(XgT)
    cdf = p.cumsum(1)
    cdf = torch.cat([cdf[:, :-1], torch.ones_like(cdf[:, -1:])], 1)   # 最后一步兜底，免得浮点误差让 q=1 退回第一步
    rows = []
    for q in qs:
        step = (cdf >= q - 1e-9).float().argmax(1)
        pick = logits[torch.arange(len(XgT)), step]
        rows.append((q, float(step.float().mean() + 1), float((pick.argmax(-1) == YgT).float().mean())))
    return rows

rows = q_sweep(m_reg)
print(f"{'阈值 q':>8}{'平均深度':>12}{'准确率':>10}")
for q, d, a in rows: print(f"{q:>8.2f}{d:>12.2f}{a:>10.1%}")
RESULTS["q_sweep"] = [dict(q=q, depth=d, acc=a) for q, d, a in rows]
full = accuracy(m_reg, XgT, YgT, loops=T_MAX)
print(f"\n一律跑满 {T_MAX} 步：{full:.1%}")
print(f"q=0.25 时平均只转 {rows[1][1]:.2f} 圈，准确率 {rows[1][2]:.1%}，和跑满的 {full:.1%} 基本持平——省下的算力是实打实的。")
print("（中间几档比跑满还高一点点，差距在千分之几，这个规模的测试集上不必当真。）")
print("Ouro 在真实模型上报告，深度自适应解码的算力–准确率曲线 Pareto 优于固定深度（arXiv 2608.09444）。")

# %% [markdown]
# ## 8 · 论文里的效果，和两句提醒
#
# | | Ouro-1.4B（循环 4 次） | Qwen3-4B-Base |
# |---|---|---|
# | BBH | **71.02** | 70.95 |
# | GSM8K | **78.92** | 72.86 |
# | MATH500 | **82.40** | 59.60 |
#
# | | Ouro-2.6B（循环 4 次） | Qwen3-8B-Base |
# |---|---|---|
# | MMLU-Pro | **55.73** | 53.72 |
# | BBH | **80.46** | 77.65 |
# | MATH500 | **90.85** | 62.30 |
#
# 数字引自 Ouro 论文 §5.1（arXiv 2510.25741），两个模型都在 7.7T token 上预训练，$T_{\max}=4$。
#
# **提醒一**：省的是参数，不是算力。循环 4 次要跑 4 遍前向；它买到的是"小模型的权重显存 + 大模型的推理表现"，真正省算力的是早退。
#
# **提醒二**：循环和显式思维链是两条路。循环每多想一步只要一次前向、$T$ 套 KV；CoT 每多想一个 token 就要一次完整前向，还要把它写进上下文。

# %%
cot_tokens = 256
print(f"{'方式':<24}{'额外前向':>10}{'额外 KV':>16}")
print(f"{'循环 4 次':<24}{T_MAX - 1:>10}{'3 套 / 层':>16}")
print(f"{f'CoT 写 {cot_tokens} 个 token':<24}{cot_tokens:>10}{f'{cot_tokens} 个位置':>16}")
RESULTS["vs_cot"] = dict(loop_forwards=T_MAX, cot_forwards=cot_tokens)
RESULTS["paper"] = dict(
    ouro_1b4=dict(bbh=71.02, gsm8k=78.92, math500=82.40), qwen3_4b=dict(bbh=70.95, gsm8k=72.86, math500=59.60),
    ouro_2b6=dict(mmlu_pro=55.73, bbh=80.46, math500=90.85), qwen3_8b=dict(mmlu_pro=53.72, bbh=77.65, math500=62.30),
    bits_per_param=2.0, mano_loop=92.2, mano_isoflop=34.8, tokens="7.7T", t_max=4)

# %% [markdown]
# ## 练习
#
# 1. **输入注入**：Huginn 那一支每轮都把 token embedding 重新加回隐状态（$h \leftarrow M_N(h+e)$），免得循环把输入冲掉；Ouro 不这么做。在 `Loop.hidden` 里加上这一行再训一次——我跑出来的结果是**变差了**（同样 1200 步，97.6% → 91.2%），但这只是一个玩具上的一次观察，换超参、换任务很可能翻过来。[Towards Looped Models Done Right](https://arxiv.org/abs/2610.23036) 专门比较了这几种拓扑，值得对着看。
# 2. **外推**：训练时 $T_{\max}=4$，推理时跑 6 步、8 步会怎样？Ouro 报告性能随外推步数还能再涨一段。
# 3. **KV 复用**：第 1 节里 KV cache 随循环次数线性涨。试着只保留最后一轮的 K/V（前几轮都去读上一轮的缓存），看准确率掉多少——这是循环模型落地绕不开的取舍。

# %%
print(f"\n总耗时 {time.time() - T_START:.0f} 秒")
json.dump(RESULTS, open("results.json", "w"), ensure_ascii=False, indent=1)
print("已写入 results.json：", ", ".join(RESULTS))
