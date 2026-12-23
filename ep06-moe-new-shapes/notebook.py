# %% [markdown]
# # 第 6 集 · MoE 新形态：专家更多、更小、更难管
#
# 配套《前沿模型拆解》第 6 集。专家数从几十涨到近千，每个 token 激活的也从 2 个涨到 16 个——但激活参数量几乎没变。这是怎么做到的，又带来了什么新麻烦？你会亲手做六件事：
#
# 1. **算账**：专家变多变小，哪一项成本在涨？为什么"激活 16 个"没有把通信量翻 8 倍；
# 2. **潜空间专家**：把路由专家搬进低维空间，同样的通信预算能激活几个？
# 3. **激活会炸**：SwiGLU 两个因子都无界，换成有界的 SiTU-GLU 之后差多少；
# 4. **负载均衡**：固定步长的偏置更新，和按分位数一步到位，差在收敛速度和振荡；
# 5. **直方图估分位数**：几百个桶够不够？误差有多大；
# 6. **视觉 token 扎堆**：图像块彼此太像的时候热点有多严重，反过来让专家挑 token 又要付什么代价。
#
# 笔记本电脑 CPU 上几秒钟跑完。
#
# > 这些小实验用来**看清论文描述的机制**。各家的效果数字都引自原文并标注出处，不做横向优劣判断。

# %%
import json, math, time
import matplotlib.pyplot as plt
import numpy as np
import torch, torch.nn.functional as F

T_START = time.time()
torch.manual_seed(0)
rng = np.random.default_rng(0)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25})
RESULTS = {}          # 视频里引用的实验数字都来自这里
print("torch", torch.__version__)

# %% [markdown]
# ## 1 · 专家越来越多，越来越小
#
# 先把各家公开的配置摆在一起。稀疏度 = 路由专家总数 ÷ 每个 token 激活的个数。
#
# 来源：[DeepSeek-V4](https://arxiv.org/abs/2606.19348) §4.2.1、[Kimi K3](https://arxiv.org/abs/2607.24653) §2.3、[Qwen3.8-Next](https://github.com/QwenLM/Qwen3.8-Next) §1、[GLM-5](https://arxiv.org/abs/2611.xxxxx) §2.1、[MiniMax-M4](https://github.com/MiniMax-AI/MiniMax-M4) §2.4。

# %%
CONF = [                                                        # (名字, 路由专家数, 每 token 激活数, 总参数 T, 激活参数 B)
    ("DeepSeek-V3", 256, 8, 0.671, 37),
    ("DeepSeek-V4-Pro", 384, 6, 1.6, 49),
    ("GLM-5", 256, 8, None, None),
    ("Qwen3.8-Flash-Next", 512, 10, 0.125, 6),
    ("Kimi K3", 896, 16, 2.8, 104),
]
print(f"{'模型':<22}{'路由专家':>8}{'激活':>6}{'稀疏度':>8}{'激活占比':>10}")
for name, n, k, tot, act in CONF:
    frac = f"{act / (tot * 1000):.1%}" if tot else "—"
    print(f"{name:<22}{n:>8}{k:>6}{n / k:>8.0f}{frac:>10}")
RESULTS["conf"] = [dict(name=n, experts=e, active=a, sparsity=e / a) for n, e, a, _, _ in CONF]

# %% [markdown]
# 注意两件事同时在变：**专家数在涨**（256 → 896），**每个 token 激活的个数也在涨**（6 → 16）。
#
# 第二件事是有代价的。传统 MoE 里，每个被选中的专家都收到完整的 $d$ 维向量，所以**通信量和专家权重的搬运量都随激活数线性增长**。激活 16 个就是激活 2 个的 8 倍。
#
# ## 2 · 潜空间专家：让"激活更多"变便宜
#
# [LatentMoE](https://arxiv.org/abs/2607.24653)（Kimi K3 §2.3 采用）把**模型宽度**和**路由专家的宽度**拆开：
#
# - **共享专家**保持全宽 $d$，处理所有 token 都需要的通用变换；
# - **路由专家**在一个压缩的潜空间里工作，宽度 $\ell \ll d$。
#
# $$u = \sum_{i \in T_k(x)} p_i\, E_i^{\text{routed}}(W_\downarrow x), \qquad y = \sum_j E_j^{\text{shared}}(x) + W_\uparrow\, \mathrm{RMSNorm}(u)$$
#
# 每个 token 只做一次 $W_\downarrow$ 降维，然后把**低维**的 $z$ 发给选中的专家。于是分发的字节数降到 $\ell/d$。

# %%
d, ell, k_old, BYTES = 7168, 2048, 2, 2                         # d 和 ℓ 的量级参考 K3；BF16
def dispatch(k, width):                                         # 一个 token 发出去 + 收回来的字节数
    return 2 * k * width * BYTES

budget = dispatch(k_old, d)                                     # 老办法激活 2 个全宽专家的预算
k_new = budget / dispatch(1, ell)
RESULTS["latent"] = dict(d=d, ell=ell, ratio=d / ell, k_old=k_old, k_new=k_new, budget_kb=budget / 1024)
print(f"全宽专家：一个 token 发给 1 个专家要搬 {dispatch(1, d)/1024:.0f} KB；潜空间专家只要 {dispatch(1, ell)/1024:.0f} KB（{d/ell:.1f} 倍）")
print(f"同样的通信预算（{budget/1024:.0f} KB，老办法激活 {k_old} 个全宽专家），潜空间里可以激活 {k_new:.0f} 个")
print(f"\nK3 实际用了 896 个专家激活 16 个，稀疏度 {896/16:.0f}；共享专家固定 2 个，保持全宽")
assert abs(k_new / k_old - d / ell) < 1e-9        # 能多激活几倍，正好等于压缩了几倍

# %% [markdown]
# 这就是"专家更多、更小"的由来：把路由专家挪进低维空间之后，**激活个数**这个旋钮才变得便宜，专家的**专业化空间**也随之变大。
#
# 代价在下一节：路由分支变成了 $W_\downarrow \to$ 门控多分支专家 $\to W_\uparrow$，接近**四个连续的矩阵乘法**串起来。在 2.8T 的规模上，这个病态结构会让路由分支的内部激活爆炸（K3 §2.3）。
#
# ## 3 · 让激活不炸：从 SwiGLU 到 SiTU-GLU
#
# SwiGLU 是现在的标配：$\mathrm{Swish}(W_g x) \odot W_u x$。问题是**两个因子都无界**——两边同时出现大值时，乘积会放大成离群点，在低精度算术里还会溢出。
#
# K3 的 **SiTU-GLU** 给两边都加一个光滑的软上限 $\mathrm{softcap}(x, \beta) = \beta \tanh(x/\beta)$：
#
# $$\mathrm{SiTU\text{-}GLU}(x) = \beta_1 \tanh\!\Big(\frac{W_g x}{\beta_1}\Big) \odot \sigma(W_g x) \odot \beta_2 \tanh\!\Big(\frac{W_u x}{\beta_2}\Big)$$
#
# K3 取 $\beta_1 = 4$（门分支）、$\beta_2 = 25$（上分支），所以输出被钉死在 $|f| \le \beta_1\beta_2 = 100$。DeepSeek 走的是另一条路：**硬裁剪**，V4 把 SwiGLU 的线性分量夹到 $[-10, 10]$，门分量上限也是 10（[V4](https://arxiv.org/abs/2606.19348) §3.5）。

# %%
B1, B2 = 4.0, 25.0
swish = lambda x: x * torch.sigmoid(x)
swiglu = lambda g, u: swish(g) * u
situ = lambda g, u: B1 * torch.tanh(g / B1) * torch.sigmoid(g) * (B2 * torch.tanh(u / B2))
clamp = lambda g, u: torch.clamp(swish(g.clamp(max=10.0)), max=10.0) * u.clamp(-10, 10)   # V4 的做法

x = torch.linspace(-10, 100, 400)
plt.figure(figsize=(6, 3.2))
for f, n in ((swiglu, "SwiGLU"), (situ, "SiTU-GLU ($\\beta_1$=4, $\\beta_2$=25)"), (clamp, "SwiGLU clamped to ±10")):
    plt.plot(x, f(x, x), label=n)
plt.axhline(B1 * B2, color="0.6", lw=0.8, ls="--"); plt.annotate(f"$\\beta_1\\beta_2$ = {B1*B2:.0f}", (60, B1 * B2 + 60))
plt.yscale("symlog"); plt.xlabel("x (both branches)"); plt.ylabel("f(x)"); plt.legend(fontsize=8); plt.title("the same input, three gates"); plt.show()

# 一批带离群通道的真实些的输入
g = torch.randn(4096, 2048) * 1.4
u = torch.randn(4096, 2048) * 1.4
hot = torch.randperm(2048)[:12]
g[:, hot] *= 7; u[:, hot] *= 7                                   # 少数通道特别大，真实模型里常见
RESULTS["glu"] = {}
FP8_MAX = 448.0                                                  # FP8-E4M3 能表示的最大值；V4 和 M4 的训练都用 FP8
print(f"{'':<14}{'最大绝对值':>12}{'超出 FP8 范围':>15}{'与 SwiGLU 的相关性':>20}")
base = swiglu(g, u)
for f, n in ((swiglu, "SwiGLU"), (situ, "SiTU-GLU"), (clamp, "clamp ±10")):
    y = f(g, u)
    corr = torch.corrcoef(torch.stack([y.flatten(), base.flatten()]))[0, 1].item()
    over = (y.abs() > FP8_MAX).float().mean().item()
    RESULTS["glu"][n] = dict(amax=y.abs().max().item(), over=over, corr=corr)
    print(f"{n:<14}{y.abs().max().item():>12,.0f}{over:>14.3%}{corr:>19.3f}")
assert RESULTS["glu"]["SiTU-GLU"]["amax"] <= B1 * B2 + 1e-3 and RESULTS["glu"]["SwiGLU"]["over"] > 0

# %% [markdown]
# SwiGLU 的最大值被那几个离群通道推到很高；SiTU-GLU 硬性封顶在 100，而且和 SwiGLU 的输出仍然高度相关——因为两条曲线在原点附近几乎重合，只在大值区才分开。
#
# 这正是设计目标：**保住常用区间的响应，只掐掉尾巴**。
#
# ## 4 · 近千个专家，怎么让它们不偏食
#
# 现在的主流做法是 **auxiliary-loss-free**：给每个专家一个偏置 $b_j$，只用来影响"选谁"，不参与权重计算，也不参与梯度：
#
# $$T_i = \mathrm{argtopk}(s_i + b), \qquad p_{i,j} = \frac{s_{i,j}}{\sum_{r \in T_i} s_{i,r}}$$
#
# 原来的更新规则是**固定步长**：$b_j \leftarrow b_j + \gamma \cdot \mathrm{sign}(\bar\ell - \ell_j)$。$\gamma$ 太小收敛慢，太大会振荡。专家从 256 涨到 896 之后，这个矛盾变得更尖锐。
#
# K3 的 **Quantile Balancing** 换了个思路：直接把每个专家的偏置设到**让它拿到目标负载**的那个分位数上。做法是把 Top-$k$ 换成 Top-$(k+1)$——第 $k{+}1$ 名的分数就是这个 token 的**门槛** $\alpha_i$，于是"专家 $j$ 能拿到多少 token"等价于"有多少个 $s_{i,j} - \alpha_i$ 超过 $-b_j$"。把它设成边际的 $(1-k/n)$ 分位数，一步到位。

# %%
N_EXP, K_ACT, M_TOK, STEPS = 128, 4, 4096, 60
TARGET = M_TOK * K_ACT / N_EXP
pref = torch.from_numpy(rng.normal(0, 1, N_EXP).astype("float32"))       # 专家天生有冷热：路由分数的系统性偏好
pref = pref - pref.mean()

def one_step(b, gen):
    s = torch.sigmoid(torch.randn(M_TOK, N_EXP, generator=gen) * 0.8 + pref)
    top = (s + b).topk(K_ACT + 1, dim=1)                        # Top-(k+1)：前 k 个是真正的路由，第 k+1 个是门槛
    load = torch.zeros(N_EXP).index_add_(0, top.indices[:, :K_ACT].flatten(), torch.ones(M_TOK * K_ACT))
    return s, top.values[:, K_ACT], load

def run(rule, gamma=0.001, steps=STEPS, seed=1):
    gen, b, hist = torch.Generator().manual_seed(seed), torch.zeros(N_EXP), []
    for _ in range(steps):
        s, cut, load = one_step(b, gen)
        hist.append((load.max() / TARGET).item())                # 最热专家的负载倍数
        if rule == "fixed":
            b = b + gamma * torch.sign(load.mean() - load)
        else:                                                    # Quantile Balancing
            b = -torch.quantile(s - cut[:, None], 1 - K_ACT / N_EXP, dim=0)
            b = b - b.mean()
    return hist

RESULTS["balance"] = {n: run(*a) for n, a in (("fixed γ=0.001", ("fixed", 0.001)), ("fixed γ=0.01", ("fixed", 0.01)), ("quantile", ("quantile",)))}
print(f"目标：每个专家 {TARGET:.0f} 个 token。下面是最热专家拿到的倍数")
print(f"{'':<16}{'第 1 步':>9}{'第 5 步':>9}{'第 20 步':>9}{'第 60 步':>9}")
for n, h in RESULTS["balance"].items():
    print(f"{n:<16}{h[0]:>9.2f}{h[4]:>9.2f}{h[19]:>9.2f}{h[-1]:>9.2f}")

plt.figure(figsize=(6, 3.2))
for n, h in RESULTS["balance"].items():
    plt.plot(h, label=n)
plt.axhline(1, color="0.6", lw=0.8); plt.xlabel("step"); plt.ylabel("hottest expert / target"); plt.legend(); plt.title("how fast the load evens out"); plt.show()
assert RESULTS["balance"]["quantile"][-1] < RESULTS["balance"]["fixed γ=0.001"][-1]

# %% [markdown]
# 固定步长里，$\gamma$ 小了几十步都追不上，$\gamma$ 大了就在目标附近来回晃。分位数规则一步就落到目标负载附近，之后只跟着数据分布微调。
#
# MiniMax 的做法介于两者之间（[M4](https://github.com/MiniMax-AI/MiniMax-M4) §2.4.1）：仍然是固定步长，但给 $b_e$ 配一个**有界的带符号失衡计数器**——同一个方向连续失衡就把步长逐渐放大（有上限），方向一反转就纠正并清零。这是在用"连续同向"的证据自动调 $\gamma$。
#
# 注意一个共同的细节：偏置**只影响选谁，不影响权重**，而且本批次算出来的偏置**下一步才生效**——否则一批数据就会用自己算出来的偏置来路由自己。
#
# ## 5 · 分位数怎么在几千张卡上算
#
# 上面那行 `torch.quantile` 在单机上没问题。真实训练里，一个全局批次的"边际"有几百万个，还分散在所有卡和梯度累积步上，**精确分位数没法算**。
#
# K3 的办法是**直方图**：每张卡把自己那份边际统计成固定的几百个桶，一次 all-reduce 把计数加起来，再从合并后的计数里读出分位数。计数是可加的，所以无论数据怎么分片，直方图都代表完整的全局批次——误差只来自**桶宽**。

# %%
vals = torch.from_numpy(np.concatenate([rng.normal(0, 1, 400_000), rng.normal(2.5, 0.6, 100_000)]).astype("float32"))
exact = torch.quantile(vals, 1 - K_ACT / N_EXP).item()
lo, hi = vals.min().item(), vals.max().item()
RESULTS["hist"] = dict(exact=exact, bins={})
print(f"精确分位数：{exact:.5f}（{500_000:,} 个样本）")
for nb in (64, 128, 256, 512, 2048):
    counts = torch.histc(vals, nb, lo, hi)                       # 每张卡算这个，再 all-reduce 求和
    edges = torch.linspace(lo, hi, nb + 1)
    idx = int((counts.cumsum(0) >= (1 - K_ACT / N_EXP) * len(vals)).nonzero()[0])
    est = edges[idx].item()
    RESULTS["hist"]["bins"][nb] = dict(est=est, err=abs(est - exact), width=(hi - lo) / nb)
    print(f"{nb:>5} 个桶：估计 {est:>8.5f}  误差 {abs(est - exact):.5f}  桶宽 {(hi - lo) / nb:.5f}")
assert RESULTS["hist"]["bins"][512]["err"] < RESULTS["hist"]["bins"][64]["err"]

# %% [markdown]
# 误差始终小于一个桶宽——这正是论文给出的界。几百个桶就够了，每个专家只要传几百个整数，通信代价可以忽略。
#
# ## 6 · 路由还会把训练带崩
#
# 专家多了之后还有一类问题：**loss 尖峰**。DeepSeek 在 V4 的训练里发现，尖峰总是和 MoE 层的离群值绑在一起，而路由机制本身会放大这种离群（[V4](https://arxiv.org/abs/2606.19348) §3.5）。
#
# 他们的解法是 **Anticipatory Routing**（预判路由）：第 $t$ 步仍然用当前参数 $\theta_t$ 算特征，但**路由索引**用历史参数 $\theta_{t-\Delta t}$ 算。实现上在第 $t-\Delta t$ 步就把第 $t$ 步的数据提前取来，算好路由索引缓存起来——这就是"预判"的由来。
#
# 两个工程细节值得注意：
#
# - 预计算路由索引只需要一次前向，把它和专家并行的通信重叠起来，额外墙钟开销约 **20%**；
# - 他们还加了自动检测：**只在出现 loss 尖峰时**才切换到这个模式，跑一段再切回常规训练。于是整体开销可以忽略。
#
# Qwen 记录了另一个和路由有关的坑（[Qwen3.8-Next](https://github.com/QwenLM/Qwen3.8-Next) §3）：**router 不要用 Muon**。Muon 会放大训练早期的波动并让 router 不稳；在中后期用虽然不出事，但也没有收益。所以他们的 router 单独留给 AdamW。可能的解释是：router 的每个输出维度对应一个专家的分数，这些维度之间并不像普通权重矩阵那样可以同等看待。
#
# ## 7 · 视觉 token 会扎堆
#
# MiniMax 在多模态训练里碰到一个特有的问题：**视觉 token 彼此太像**，于是倾向于选同一批专家，形成热点，长上下文训练时尤其明显。
#
# 他们的做法是对视觉 token 改用 **block-wise expert choice**：在一个视觉块内，反过来让**每个专家挑 token**——每个专家选亲和度最高的 $c_B$ 个，于是每个专家的视觉负载有了硬上限。还有一个关键隔离：**只有文本 token 参与负载统计**，免得视觉的分布扰动文本的路由状态。

# %%
def hotspots(sim, n_exp=64, k=4, m=1024, seed=2):
    """sim = token 之间的相似程度（0 = 互相独立，1 = 完全一样）"""
    g = torch.Generator().manual_seed(seed)
    shared = torch.randn(1, n_exp, generator=g)
    s = math.sqrt(1 - sim) * torch.randn(m, n_exp, generator=g) + math.sqrt(sim) * shared
    target = m * k / n_exp
    load = torch.zeros(n_exp).index_add_(0, s.topk(k, 1).indices.flatten(), torch.ones(m * k))
    c = min(int(k * m / n_exp), m)                               # 每个专家挑固定个数，负载上限由定义保证
    picked = torch.zeros(m, dtype=torch.bool)
    picked[s.topk(c, dim=0).indices.flatten()] = True            # 专家选 token：每个专家挑亲和度最高的 c 个
    return (load.max() / target).item(), (~picked).float().mean().item()

RESULTS["hot"] = {}
print(f"{'token 相似度':<14}{'最热专家负载':>16}{'没人选的 token':>18}")
for sim in (0.0, 0.3, 0.6, 0.9):
    a, b = hotspots(sim)
    RESULTS["hot"][str(sim)] = dict(token_choice=a, dropped=b)
    print(f"{sim:<14}{a:>15.2f}x{b:>17.1%}")
assert RESULTS["hot"]["0.9"]["token_choice"] > 2 * RESULTS["hot"]["0.0"]["token_choice"]

# %%
json.dump(RESULTS, open("results.json", "w"), ensure_ascii=False, indent=1)
print(f"全部完成，用时 {time.time()-T_START:.0f}s；结果已写入 results.json")

# %% [markdown]
# token 越像，热点越严重——相似度 0.9 时最热的专家拿到了平均值的十几倍。
#
# 让专家来挑，负载上限由定义保证——而且最后一列显示，它对"token 都很像"这件事天然免疫：落空率在四档相似度下完全不动。原因是专家是在 token **之间**排名，所有 token 共有的那部分亲和度在列内比较时被消掉了，而 token 选专家是在专家之间排名，共有的那部分恰好决定了谁是热点。
#
# 代价出现在另一头：**总有约 1.5% 的 token 一个专家都没选中**，只能靠残差直接跳过这一层。图像和视频的 token 冗余大，漏掉百分之一点几无所谓；文本漏一个词就可能换一个意思，所以 M4 只在视觉块上用 expert-choice，文本块仍然是 token 选专家。
#
# ## 小结
#
# | 问题 | 做法 | 出处 |
# |---|---|---|
# | 激活更多专家太贵 | 路由专家搬进潜空间，共享专家保持全宽 | LatentMoE / Kimi K3 §2.3 |
# | 路由分支激活爆炸 | 聚合后加 RMSNorm；SiTU-GLU 软封顶 | Kimi K3 §2.3.1–2.3.2 |
# | 同上 | SwiGLU 硬裁剪到 ±10 | DeepSeek-V4 §3.5 |
# | 近千专家的负载均衡 | 分位数一步到位 + 直方图估计 | Quantile Balancing / K3 §2.3.3 |
# | 同上 | 有界的带符号失衡计数器自动调步长 | MiniMax-M4 §2.4.1 |
# | 路由引发 loss 尖峰 | 用历史参数算路由索引，仅在尖峰时启用 | DeepSeek-V4 §3.5 |
# | router 训练不稳 | router 留给 AdamW，不用 Muon | Qwen3.8-Next §3 |
# | 视觉 token 扎堆 | 块内改为专家选 token；只有文本参与负载统计 | MiniMax-M4 §2.4.1 |
#
# ## 练习
#
# 1. 第 2 节把 $\ell$ 从 2048 调到 1024，同样的通信预算能激活几个专家？专家的容量够吗？
# 2. 第 4 节把专家数从 128 调到 896（K3 的规模），固定步长还要多少步才能收敛？
# 3. 第 4 节给 `quantile` 规则加上"本批次立刻生效"（去掉延迟一步），看负载会不会反而变差。
