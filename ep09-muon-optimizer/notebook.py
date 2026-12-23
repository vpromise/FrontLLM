# %% [markdown]
# # 第 9 集 · Muon：把更新矩阵正交化
#
# 配套《前沿模型拆解》第 9 集。前八集都在改模型，这一集改的是**优化器**——训练时每一步往哪儿走、走多远。
#
# AdamW 把一个权重矩阵看成一袋互不相干的数，逐个元素缩放。但权重是**矩阵**，是作用在隐空间上的算子。[Muon](https://arxiv.org/abs/2502.16982)（Momentum Orthogonalized by Newton-Schulz）先把动量矩阵正交化，再拿去更新权重。2026 年它已经在 [Kimi K2](https://arxiv.org/abs/2507.20534)（1T）、GLM-4.5 / GLM-5（744B）、DeepSeek-V4（1.6T）的预训练里跑过。
#
# 你会亲手做六件事：
#
# 1. **看谱**：动量矩阵的奇异值有多不均匀，正交化到底做了什么；
# 2. **Newton-Schulz**：不做 SVD，用一个五次多项式迭代五步把奇异值推到 1；
# 3. **系数**：为什么是 $a=3.4445,\ b=-4.7750,\ c=2.0315$；
# 4. **训一个小模型**：把 Muon 接进训练循环，看它实际送给权重的更新长什么样；
# 5. **放大要补的两件事**：权重衰减，以及把更新 RMS 对齐 AdamW（Lemma 1）；
# 6. **QK-Clip**：注意力 logit 爆炸，以及它为什么会自己失活。
#
# 要训四个小模型，笔记本电脑 CPU 上约 2 分钟跑完。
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
# ## 1 · 一个矩阵的更新，方向是不均匀的
#
# 取一个真实训练里的动量矩阵来看它的奇异值。做个最小的复现：随机初始化一层线性层，在一个低秩的回归任务上跑几十步，把动量 $M$ 存下来。
#
# 奇异值 $\sigma_1 \ge \sigma_2 \ge \cdots$ 告诉我们这次更新在各个方向上分别推了多远。如果 $\sigma_1$ 比 $\sigma_{100}$ 大两个数量级，那这一步基本只在一个方向上动。

# %%
D_IN, D_OUT, RANK = 256, 256, 8
W_true = torch.randn(D_OUT, RANK) @ torch.randn(RANK, D_IN) / math.sqrt(D_IN)    # 低秩的目标

layer = nn.Linear(D_IN, D_OUT, bias=False)
mom = torch.zeros_like(layer.weight)
for step in range(60):
    x = torch.randn(256, D_IN)
    loss = F.mse_loss(layer(x), x @ W_true.T)
    layer.zero_grad(); loss.backward()
    mom.mul_(0.95).add_(layer.weight.grad)                       # 普通动量
    layer.weight.data.add_(mom, alpha=-0.02)

sv = torch.linalg.svdvals(mom)
print(f"动量矩阵 {tuple(mom.shape)}  奇异值：最大 {sv[0]:.4f}  中位 {sv.median():.4f}  最小 {sv[-1]:.2e}")
print(f"条件数 σ₁/σ_min = {sv[0] / sv[-1]:.1f}        前 8 个奇异值占总能量的 {sv[:8].sum() / sv.sum():.1%}")
RESULTS["momentum_spectrum"] = {"cond": float(sv[0] / sv[-1]), "top8_share": float(sv[:8].sum() / sv.sum())}

# %% [markdown]
# 任务的秩是 8，动量矩阵的能量也就压在最前面几个方向上。按这个矩阵原样更新，这一步几乎只在那几个方向上走；其余几百个方向上的信息被它们盖过去了。
#
# **正交化**就是把所有奇异值都设成 1：$M = U\Sigma V^\top \Rightarrow O = UV^\top$。方向全部保留，步长全部拉平。

# %%
U, S, Vh = torch.linalg.svd(mom, full_matrices=False)
O_exact = U @ Vh                                                 # 精确正交化（SVD 版，太贵，不能在训练里用）
print(f"正交化后的奇异值：最大 {torch.linalg.svdvals(O_exact)[0]:.6f}  最小 {torch.linalg.svdvals(O_exact)[-1]:.6f}")

fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
ax[0].semilogy(sv.numpy(), lw=2); ax[0].set_title("momentum matrix"); ax[0].set_xlabel("index"); ax[0].set_ylabel("singular value")
ax[1].plot(torch.linalg.svdvals(O_exact).numpy(), lw=2, color="C1"); ax[1].set_ylim(0, 1.4)
ax[1].set_title("after orthogonalization  $UV^\\top$"); ax[1].set_xlabel("index")
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 2 · Newton-Schulz：五步把奇异值推到 1
#
# SVD 在训练循环里太贵（$O(n^3)$，而且 GPU 上不好并行）。Muon 用一个**奇次多项式迭代**近似同一件事：
#
# $$X_0 = \frac{M}{\|M\|_F},\qquad X_k = a X_{k-1} + b\,(X_{k-1}X_{k-1}^\top)X_{k-1} + c\,(X_{k-1}X_{k-1}^\top)^2 X_{k-1}$$
#
# 关键在于：这个迭代**只用矩阵乘法**，而且对 $X$ 做的事等价于对它每个奇异值 $\sigma$ 作用同一个标量多项式 $f(\sigma)=a\sigma+b\sigma^3+c\sigma^5$。只要 $f$ 把 $(0,1]$ 里的数都推向 1，迭代几次所有奇异值就都靠近 1 了。
#
# Muon 用的系数是 $a=3.4445,\ b=-4.7750,\ c=2.0315$（[Jordan 2024](https://kellerjordan.github.io/posts/muon/)，Moonshot 沿用），步数 $N=5$。

# %%
A_NS, B_NS, C_NS = 3.4445, -4.7750, 2.0315

def newton_schulz(G, steps=5, eps=1e-7):
    """Muon 的正交化：只用矩阵乘法，五步。短边放前面，乘法量小一些。"""
    X = G.float()
    tall = X.shape[0] > X.shape[1]
    if tall:
        X = X.T
    X = X / (X.norm() + eps)                                     # 奇异值全部落进 (0, 1]
    for _ in range(steps):
        A = X @ X.T
        B = B_NS * A + C_NS * (A @ A)
        X = A_NS * X + B @ X
    return X.T if tall else X

O_ns = newton_schulz(mom, steps=5)
sv_ns = torch.linalg.svdvals(O_ns)
print(f"五步之后的奇异值：最大 {sv_ns[0]:.4f}  最小 {sv_ns[-1]:.4f}  中位 {sv_ns.median():.4f}")
print(f"和精确的 UVᵀ 相比，逐元素相对误差 {((O_ns - O_exact).norm() / O_exact.norm()):.2%}")
print(f"耗时对比（{D_OUT}×{D_IN}）：")
for name, fn in [("torch.linalg.svd", lambda: torch.linalg.svd(mom, full_matrices=False)), ("Newton-Schulz ×5", lambda: newton_schulz(mom, 5))]:
    t0 = time.time(); [fn() for _ in range(20)]; print(f"  {name:<20}{(time.time() - t0) / 20 * 1000:7.2f} ms")

# %% [markdown]
# 五步之后奇异值并不是精确的 1，而是落在 1 附近的一段区间里——这正是设计意图。论文试过 $N=10$：正交化更准，但**训练效果没有更好**，所以取 $N=5$（arXiv 2502.16982 §2.2）。
#
# 看一下迭代每一步把谱推成什么样。

# %%
X = mom / mom.norm()
specs = [torch.linalg.svdvals(X).numpy()]
for _ in range(5):
    A = X @ X.T
    X = A_NS * X + (B_NS * A + C_NS * (A @ A)) @ X
    specs.append(torch.linalg.svdvals(X).numpy())

plt.figure(figsize=(6.4, 3.6))
for k, s in enumerate(specs):
    plt.semilogy(s, lw=1.8, label=f"step {k}", alpha=0.45 + 0.11 * k)
plt.axhline(1.0, color="k", ls="--", lw=1, alpha=0.5)
plt.xlabel("index"); plt.ylabel("singular value"); plt.title("Newton-Schulz pushes every singular value to 1")
plt.legend(fontsize=8, ncol=2); plt.tight_layout(); plt.show()

# %% [markdown]
# ## 3 · 系数是怎么选出来的
#
# 迭代的全部行为都装在标量多项式 $f(\sigma)=a\sigma+b\sigma^3+c\sigma^5$ 里。要求有两条：
#
# 1. $f$ 在 1 附近有不动点（$f(1)\approx 1$），这样大的奇异值不会跑飞；
# 2. 对**很小**的 $\sigma$，$f(\sigma)\approx a\sigma$ 要快速放大——因为 $X_0=M/\|M\|_F$ 之后，小奇异值可能只有 $10^{-3}$ 量级。
#
# $a=3.4445$ 就是那个放大倍数。把它和一个"老实"的选择（$a=1.5,b=-0.5,c=0$，经典 Newton-Schulz）画在一起比。

# %%
x = np.linspace(0, 1.3, 400)
f_muon = A_NS * x + B_NS * x**3 + C_NS * x**5
f_classic = 1.5 * x - 0.5 * x**3
print(f"f(1) = {A_NS + B_NS + C_NS:.4f}        f(0.01) / 0.01 = {(A_NS * 0.01 + B_NS * 0.01**3 + C_NS * 0.01**5) / 0.01:.3f}（一步放大 {A_NS:.2f} 倍）")

plt.figure(figsize=(6.0, 3.6))
plt.plot(x, f_muon, lw=2, label="Muon:  3.4445x − 4.7750x³ + 2.0315x⁵")
plt.plot(x, f_classic, lw=2, label="classic:  1.5x − 0.5x³")
plt.plot(x, x, "k--", lw=1, alpha=0.6, label="y = x")
plt.ylim(0, 1.8); plt.xlabel("σ"); plt.ylabel("f(σ)"); plt.title("one Newton-Schulz step, seen on a single singular value")
plt.legend(fontsize=8); plt.tight_layout(); plt.show()

# %% [markdown]
# Muon 的曲线在 $\sigma$ 很小时陡得多（斜率 3.44 对 1.5），代价是它在 1 附近**不收敛到精确的 1**，而是在一段区间里摆动。前面说过，这个不精确是可以接受的。
#
# ## 4 · 放到训练里：一个检索任务
#
# 任务：序列里散布着若干 `(键, 值)` 对，最后给一个查询键，要求输出对应的值。这是注意力最典型的活，也会逼模型学出很尖锐的注意力——第 6 节要用到这一点。

# %%
NSYM, NPAIR, D_MODEL, NHEAD, NLAYER = 16, 4, 128, 4, 2
SEQ = 2 * NPAIR + 1

def make_batch(n):
    keys = torch.stack([torch.randperm(NSYM)[:NPAIR] for _ in range(n)])             # 每条序列里键不重复
    vals = torch.randint(0, NSYM, (n, NPAIR))
    pick = torch.randint(0, NPAIR, (n,))
    x = torch.zeros(n, SEQ, dtype=torch.long)
    x[:, 0:2 * NPAIR:2], x[:, 1:2 * NPAIR:2] = keys, vals
    x[:, -1] = keys[torch.arange(n), pick]                                           # 末位是查询键
    return x, vals[torch.arange(n), pick]

class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h, self.dh = h, d // h
        self.wq, self.wk, self.wv, self.wo = (nn.Linear(d, d, bias=False) for _ in range(4))
        self.ff = nn.Sequential(nn.Linear(d, 4 * d, bias=False), nn.GELU(), nn.Linear(4 * d, d, bias=False))
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.max_logit = torch.zeros(h)                                              # 每头的最大 logit，QK-Clip 要用

    def forward(self, x):
        B, S, D = x.shape
        z = self.n1(x)
        q, k, v = (m(z).view(B, S, self.h, self.dh).transpose(1, 2) for m in (self.wq, self.wk, self.wv))
        att = (q @ k.transpose(-1, -2)) / math.sqrt(self.dh)
        self.max_logit = att.detach().abs().amax(dim=(0, 2, 3))                      # [h]
        x = x + self.wo((att.softmax(-1) @ v).transpose(1, 2).reshape(B, S, D))
        return x + self.ff(self.n2(x))

class Retriever(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb, self.pos = nn.Embedding(NSYM, D_MODEL), nn.Embedding(SEQ, D_MODEL)
        self.layers = nn.ModuleList(Block(D_MODEL, NHEAD) for _ in range(NLAYER))
        self.norm, self.head = nn.LayerNorm(D_MODEL), nn.Linear(D_MODEL, NSYM, bias=False)

    def forward(self, x):
        z = self.emb(x) + self.pos(torch.arange(x.shape[1]))
        for l in self.layers:
            z = l(z)
        return self.head(self.norm(z))[:, -1]

# %% [markdown]
# Muon 只管**二维的权重矩阵**；embedding、LayerNorm、lm_head 这些照旧交给 AdamW（arXiv 2502.16982 §2.3）。下面是完整的 Muon，连同论文的两个放大改动——先把它们关掉，第 5 节再逐个打开。

# %%
class Muon:
    """Momentum Orthogonalized by Newton-Schulz。rms_match 和 wd 是 Moonshot 加的两个改动。"""
    def __init__(self, params, lr=0.02, momentum=0.95, wd=0.0, ns_steps=5, rms_match=False):
        self.p = [p for p in params if p.ndim == 2]
        self.lr, self.mu, self.wd, self.ns, self.rms_match = lr, momentum, wd, ns_steps, rms_match
        self.buf = [torch.zeros_like(p) for p in self.p]
        self.last_rms = []

    @torch.no_grad()
    def step(self):
        self.last_rms = []
        for p, b in zip(self.p, self.buf):
            if p.grad is None:
                continue
            b.mul_(self.mu).add_(p.grad)
            g = p.grad.add(b, alpha=self.mu)                                         # Nesterov 动量
            o = newton_schulz(g, self.ns)
            scale = 0.2 * math.sqrt(max(p.shape)) if self.rms_match else 1.0         # 式 (4)
            self.last_rms.append(float((o * scale).square().mean().sqrt()))
            p.add_(o * scale + self.wd * p, alpha=-self.lr)

    def zero_grad(self):
        for p in self.p:
            p.grad = None

def train(opt_name, steps=700, lr=None, tau=None, seed=0, track_logit=False, **muon_kw):
    torch.manual_seed(seed)
    model = Retriever()
    mats = [p for n, p in model.named_parameters() if p.ndim == 2 and not any(k in n for k in ("emb", "pos", "head"))]
    rest = [p for p in model.parameters() if not any(p is m for m in mats)]
    if opt_name == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=lr or 3e-3, weight_decay=0.01)
        muon = None
    else:
        muon = Muon(mats, lr=lr or 2e-2, **muon_kw)
        opt = torch.optim.AdamW(rest, lr=3e-3, weight_decay=0.01)
    hist, logits, clipped = [], [], []
    for s in range(steps):
        x, y = make_batch(128)
        loss = F.cross_entropy(model(x), y)
        opt.zero_grad(); muon and muon.zero_grad(); loss.backward()
        opt.step(); muon and muon.step()
        if tau is not None:                                                          # QK-Clip，更新之后做
            n = 0
            for l in model.layers:
                for h in range(NHEAD):
                    if l.max_logit[h] > tau:
                        g = math.sqrt(float(tau / l.max_logit[h]))
                        sl = slice(h * l.dh, (h + 1) * l.dh)
                        l.wq.weight.data[sl] *= g
                        l.wk.weight.data[sl] *= g
                        n += 1
            clipped.append(n)
        if track_logit:
            logits.append(float(max(l.max_logit.max() for l in model.layers)))
        hist.append(float(loss))
    with torch.no_grad():
        x, y = make_batch(2000)
        acc = float((model(x).argmax(-1) == y).float().mean())
    return dict(model=model, loss=hist, acc=acc, logits=logits, clipped=clipped, muon=muon, opt=opt)

# %%
t0 = time.time()
first = train(opt_name="muon")
print(f"Muon（先不带两项改动）  loss {first['loss'][0]:.3f} → {np.mean(first['loss'][-20:]):.3f}   {time.time() - t0:.0f}s")

plt.figure(figsize=(6.2, 3.4))
plt.plot(np.convolve(first["loss"], np.ones(20) / 20, "valid"), lw=2)
plt.xlabel("step"); plt.ylabel("training loss (smoothed)"); plt.title("Muon in the training loop: key-value retrieval")
plt.tight_layout(); plt.show()

# %% [markdown]
# > 这是一个玩具模型，只用来确认优化器接对了、模型在学。效果数字看论文：Moonlight-16B（3B 激活）用 Muon 训练，**只用约 52% 的训练 FLOPs** 就达到了 AdamW 版本的同等性能（arXiv 2502.16982，图 1 与 §3）。
#
# 现在看机制本身：**实际送给权重的更新**长什么样。取第一层的 $W_q$，把 Muon 这一步更新矩阵的奇异值谱画出来，旁边放一条 AdamW 式的逐元素更新作参照。

# %%
def update_spectrum():
    """取两个优化器在同一个位置（第 1 层 W_q）真正送出去的更新矩阵。"""
    ra = train(opt_name="adamw", steps=120)
    wq = ra["model"].layers[0].wq.weight
    st = ra["opt"].state[wq]
    upd_a = st["exp_avg"] / (st["exp_avg_sq"].sqrt() + 1e-8)                     # AdamW 的 m̂/√v̂
    rm = train(opt_name="muon", steps=120, lr=3e-3, wd=0.1, rms_match=True)
    upd_m = newton_schulz(rm["muon"].buf[0], 5)                                  # muon.p[0] 就是第 1 层的 W_q
    out = []
    for u in (upd_a, upd_m):
        sv = torch.linalg.svdvals(u.detach())
        out.append((sv / sv[0]).numpy())
    return out

spec_a, spec_m = update_spectrum()
print(f"更新矩阵的谱（归一化到 σ₁=1）：AdamW 的 σ_min/σ₁ = {spec_a[-1]:.4f}，Muon 的 σ_min/σ₁ = {spec_m[-1]:.4f}")
print(f"有效秩（谱占总和一半所需的方向数）：AdamW {int(np.searchsorted(np.cumsum(spec_a) / spec_a.sum(), 0.5)) + 1}，Muon {int(np.searchsorted(np.cumsum(spec_m) / spec_m.sum(), 0.5)) + 1}（共 {len(spec_a)} 个方向）")
RESULTS["update_spectrum"] = {"adamw_min": float(spec_a[-1]), "muon_min": float(spec_m[-1])}

fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
ax[0].semilogy(np.maximum(spec_a, 1e-7), lw=2, label="AdamW update  $\\hat{m}/\\sqrt{\\hat{v}}$")
ax[0].semilogy(np.maximum(spec_m, 1e-7), lw=2, label="Muon update  NS(momentum)")
ax[0].set_xlabel("index"); ax[0].set_ylabel("singular value  (σ / σ₁)"); ax[0].set_title("update spectrum"); ax[0].legend(fontsize=8)
for sp, lb in ((spec_a, "AdamW"), (spec_m, "Muon")):
    ax[1].plot(np.cumsum(sp) / sp.sum(), lw=2, label=lb)
ax[1].axhline(0.5, color="k", ls="--", lw=1, alpha=0.5)
ax[1].set_xlabel("number of directions"); ax[1].set_ylabel("share of total spectrum"); ax[1].set_title("how spread out the step is"); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 5 · 放大到真实训练，要补两件事
#
# 小规模上这样就能跑，但 Moonshot 把 Muon 推到十亿参数、万亿 token 时发现两个问题（arXiv 2502.16982 §2.3）。
#
# **其一：权重衰减。** 原版 Muon 没有权重衰减。没有它，权重和层输出的 RMS 会一直涨，涨到超出 bf16 能精确表示的范围。下面跑 300 步看权重范数。

# %%
norms = {}
for tag, wd in [("wd = 0", 0.0), ("wd = 0.1", 0.1)]:
    torch.manual_seed(0)
    model = Retriever()
    mats = [p for n, p in model.named_parameters() if p.ndim == 2 and not any(k in n for k in ("emb", "pos", "head"))]
    muon = Muon(mats, lr=0.02, wd=wd)
    opt = torch.optim.AdamW([p for p in model.parameters() if not any(p is m for m in mats)], lr=3e-3)
    seq = []
    for s in range(600):
        x, y = make_batch(128)
        loss = F.cross_entropy(model(x), y)
        opt.zero_grad(); muon.zero_grad(); loss.backward(); opt.step(); muon.step()
        seq.append(float(torch.stack([p.square().mean().sqrt() for p in mats]).mean()))
    norms[tag] = seq
    print(f"{tag:<10}权重 RMS：起点 {seq[0]:.4f} → 600 步后 {seq[-1]:.4f}（涨了 {seq[-1] / seq[0]:.1f} 倍）")
RESULTS["weight_decay"] = {k: {"start": v[0], "end": v[-1], "ratio": v[-1] / v[0]} for k, v in norms.items()}

plt.figure(figsize=(6.0, 3.4))
for tag, seq in norms.items():
    plt.plot(seq, lw=2, label=tag.replace("wd", "weight decay"))
plt.xlabel("step"); plt.ylabel("mean weight RMS"); plt.title("without weight decay the weights keep growing")
plt.legend(); plt.tight_layout(); plt.show()

# %% [markdown]
# **其二：更新的 RMS 跟着矩阵形状走。** 正交化之后的 $O$ 满足 $O^\top O \approx I$，于是它的逐元素 RMS 只取决于形状：
#
# > **Lemma 1**（arXiv 2502.16982）：形状 $[A,B]$ 的满秩矩阵，Muon 更新的理论 RMS 是 $1/\sqrt{\max(A,B)}$。
#
# 这很麻烦：同一个学习率，作用在 $[128,128]$ 和 $[128,512]$ 两个矩阵上，实际步长差一倍。AdamW 没有这个问题——它的更新 RMS 大致恒定在 0.2–0.4。
#
# 先把 Lemma 1 验一遍。

# %%
print(f"{'形状':<16}{'实测 RMS':>12}{'1/√max(A,B)':>16}{'×0.2√max(A,B) 之后':>22}")
rms_rows = []
for shape in [(128, 128), (128, 512), (512, 128), (256, 1024), (1024, 4096)]:
    g = torch.randn(*shape)
    o = newton_schulz(g, 5)
    r = float(o.square().mean().sqrt())
    matched = float((o * 0.2 * math.sqrt(max(shape))).square().mean().sqrt())
    print(f"{str(shape):<16}{r:>12.4f}{1 / math.sqrt(max(shape)):>16.4f}{matched:>22.4f}")
    rms_rows.append({"shape": list(shape), "rms": r, "theory": 1 / math.sqrt(max(shape)), "matched": matched})
RESULTS["lemma1"] = rms_rows

# %% [markdown]
# 实测和 $1/\sqrt{\max(A,B)}$ 对得上。所以 Moonshot 把更新乘上 $0.2\sqrt{\max(A,B)}$：
#
# $$W_t = W_{t-1} - \eta_t\left(0.2\cdot O_t\cdot\sqrt{\max(A,B)} + \lambda W_{t-1}\right)$$
#
# 右边一列显示，不管什么形状，更新 RMS 都落到 0.2 —— 正好落进 AdamW 的 0.2–0.4 区间。**这一步的实际好处是：为 AdamW 调好的学习率和权重衰减可以直接拿来用**，不用重调。

# %%
torch.manual_seed(0)
full = train(opt_name="muon", lr=3e-3, wd=0.1, rms_match=True)          # 注意：学习率直接用 AdamW 那一个
print(f"Muon（带权重衰减 + RMS 对齐）  最终 loss {np.mean(full['loss'][-20:]):.4f}   准确率 {full['acc']:.1%}")
print(f"该步各矩阵的更新 RMS：{', '.join(f'{v:.3f}' for v in full['muon'].last_rms)}")
print("（比表格里的 0.2 小：表格用的是随机满秩矩阵，而训练中的动量矩阵接近低秩，5 步 NS 不会把极小的奇异值推到 1）")
RESULTS["train"] = {"loss": float(np.mean(full["loss"][-20:])), "acc": full["acc"]}

# %% [markdown]
# ## 6 · QK-Clip：注意力 logit 爆炸，以及它为什么会自己停
#
# Kimi K2 报告里讲了一个 Muon 更容易碰上的毛病：**注意力 logit 爆炸**（arXiv 2507.20534 §2.1）。一个 9B 激活 / 53B 总参数的 MoE 模型用裸 Muon 训练，max logit 很快冲过 **1000**，接着就是 loss spike 甚至发散。
#
# 先在我们的检索任务上把它复现出来——这个任务要求注意力非常尖锐，正好是 logit 会涨的场景。

# %%
TAU = 15.0
t0 = time.time()
plain = train(opt_name="muon", steps=1800, lr=1.2e-2, wd=0.1, rms_match=True, track_logit=True, seed=1)
clip = train(opt_name="muon", steps=1800, lr=1.2e-2, wd=0.1, rms_match=True, track_logit=True, tau=TAU, seed=1)
print(f"裸 Muon：   max logit 峰值 {max(plain['logits']):.1f}   准确率 {plain['acc']:.1%}")
print(f"MuonClip： max logit 峰值 {max(clip['logits']):.1f}   准确率 {clip['acc']:.1%}   （τ = {TAU:g}，{time.time() - t0:.0f}s）")
RESULTS["qk_clip"] = {"tau": TAU, "plain_peak": max(plain["logits"]), "clip_peak": max(clip["logits"]),
                      "plain_acc": plain["acc"], "clip_acc": clip["acc"]}

# %% [markdown]
# QK-Clip 的做法是：**每一步更新完之后**，看每个头这一批里的最大 logit $S^h_{\max}$，超过阈值 $\tau$ 就把这个头的 $W_q$、$W_k$ 各乘上 $\sqrt{\gamma_h}$：
#
# $$\gamma_h = \min\left(1,\ \frac{\tau}{S^h_{\max}}\right),\qquad W_q^h \leftarrow \sqrt{\gamma_h}\,W_q^h,\qquad W_k^h \leftarrow \sqrt{\gamma_h}\,W_k^h$$
#
# 它不改这一步的前向和反向，只是把权重按比例缩回去；而且**按头做**，只动真正超标的那几个头。（K2 用的是 MLA，缩放只作用在非共享的 $q_C$、$k_C$、$q_R$ 上，共享的 $k_R$ 不动，免得一个头影响其他头。）
#
# 最有意思的是最后一张图：**触发 clip 的头数先升后降**。缩小 $W_q$、$W_k$ 之后，模型会用别的方式把这条注意力表达出来，于是 logit 自己落回阈值附近，clip 就越来越少被叫到。

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
ax[0].plot(plain["logits"], lw=1.6, label="plain Muon")
ax[0].plot(clip["logits"], lw=1.6, label=f"MuonClip (tau={TAU:g})")
ax[0].axhline(TAU, color="k", ls="--", lw=1, alpha=0.6)
ax[0].set_xlabel("step"); ax[0].set_ylabel("max attention logit"); ax[0].set_title("attention logits"); ax[0].legend(fontsize=8)
w = 20
ax[1].plot(np.convolve(clip["clipped"], np.ones(w) / w, "valid"), lw=2, color="C1")
ax[1].set_xlabel("step"); ax[1].set_ylabel(f"heads clipped per step (of {NHEAD * NLAYER})")
ax[1].set_title("how often QK-Clip has to fire")
plt.tight_layout(); plt.show()

seg = [float(np.mean(clip["clipped"][i:i + 200])) for i in range(0, len(clip["clipped"]), 200)]
print("每 200 步里，平均每步被 clip 的头数（共 8 个头）：")
print("   " + "  ".join(f"{v:5.2f}" for v in seg))
print(f"高峰在第 {200 * int(np.argmax(seg))}–{200 * int(np.argmax(seg)) + 200} 步（{max(seg):.2f}），最后 200 步是 {seg[-1]:.2f}")
RESULTS["qk_clip"]["clipped_by_200"], RESULTS["qk_clip"]["clipped_peak"], RESULTS["qk_clip"]["clipped_last"] = seg, max(seg), seg[-1]

# %% [markdown]
# 这和 K2 在真实训练里报告的是同一个方向，只是程度不同。K2 用 $\tau=100$：max logit 迅速顶到 100 这条线，走完约 **30%** 的训练步之后自己掉下来、**不再触发**——QK-Clip 变成了一个纯粹**临时**的约束。我们这个 1.6M 的玩具模型只跑 1800 步，触发次数从高峰回落到一半，没有归零；要看到完整的失活，得有论文那个量级的训练。K2 用 MuonClip 在 **15.5 万亿 token** 上预训练，**一次 loss spike 都没有**（arXiv 2507.20534 §2.1，图 2）。
#
# ## 7 · 2026 年它跑在哪些模型上
#
# | 模型 | 规模 | 用法 |
# |---|---|---|
# | Moonlight-16B | 3B 激活 / 16B | Muon + 权重衰减 + RMS 对齐；约 52% FLOPs 达到 AdamW 同等水平 |
# | Kimi K2 | 32B 激活 / 1T | MuonClip（Muon + QK-Clip，τ=100），15.5T token 零 spike |
# | GLM-4.5 / GLM-5 | 最大 744B | Muon，外加 **Muon Split**：按头拆开 MLA 的上投影矩阵，各自正交化 |
# | DeepSeek-V4 | 1.6T | Muon，配 hybrid ZeRO 的分布式实现 |
#
# 分布式这一侧也补齐了：Newton-Schulz 只要 5 步，优化器本身的耗时相对前反向可以忽略；要紧的是正交化需要**完整的矩阵**，而参数是切片存的，所以得多一轮通信。各家的实现（Moonshot 的 Distributed Muon、DeepSeek 的 hybrid ZeRO、DeepSpeed 的 Muon、DMuon）都是在解这一个问题。

# %%
print(json.dumps({k: v for k, v in RESULTS.items() if k != "lemma1"}, ensure_ascii=False, indent=1)[:900])
json.dump(RESULTS, open("results.json", "w"), ensure_ascii=False, indent=1)
print(f"\n总计 {time.time() - T_START:.0f} s")
print("已写入 results.json：" + "、".join(RESULTS))

# %% [markdown]
# ## 练习
#
# 1. **步数**：把 `newton_schulz` 的 `steps` 从 5 改到 1、2、3、10，看谱和最终准确率怎么变。论文说 10 步正交化更准但训练效果没更好——在这个玩具任务上也成立吗？
# 2. **系数**：换成经典系数 $(1.5,-0.5,0)$ 跑完整训练。小奇异值放大得慢，会不会拖慢收敛？
# 3. **τ 的取舍**：把 QK-Clip 的 $\tau$ 从 15 调到 5 和 40。太紧会压住模型该有的尖锐注意力，太松就起不到作用——在这个任务上哪个区间是安全的？
# 4. **关掉 RMS 对齐**：令 `rms_match=False`，然后把学习率手动乘上 $0.2\sqrt{\max(A,B)}$ 里的典型值，看看能不能手调回同样的曲线。这正是这项改动想替你省掉的事。
