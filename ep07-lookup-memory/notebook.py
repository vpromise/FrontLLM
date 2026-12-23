# %% [markdown]
# # 第 7 集 · 查表式记忆：给 Transformer 装一个真正的查找表
#
# 配套《前沿模型拆解》第 7 集。MoE 让**计算**变稀疏，但模型要记住"黛安娜王妃"这种固定搭配，仍然得靠前几层的注意力和 FFN 一点点拼出来——用计算去模拟查表。[Engram](https://arxiv.org/abs/2601.07372) 补上了缺失的那个原语：**条件记忆**，一次哈希查表，O(1)，不花一点 FLOPs。你会亲手做六件事：
#
# 1. **算账**：记住一万条固定映射，用 MLP 要多少参数，用查找表要多少；
# 2. **tokenizer 压缩**：为什么 `Apple` 和 ` apple` 必须先合并成同一个 ID；
# 3. **多头哈希**：表开多大、几个头、为什么长度取素数——碰撞率差多少；
# 4. **上下文门控**：查出来的记忆和上下文矛盾时，那个标量门会不会自己关掉；
# 5. **U 形分配律**：固定稀疏参数预算，在"算"和"记"之间怎么分，验证损失最低；
# 6. **关掉记忆**：事实知识塌掉，阅读理解几乎不动——论文里那条功能分界线。
#
# 笔记本电脑 CPU 上约 1 分钟跑完。
#
# > 这些小实验用来**看清论文描述的机制**。效果数字都引自原文并标注出处，不做横向优劣判断。

# %%
import json, math, time
import matplotlib.pyplot as plt
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

T_START = time.time()
torch.manual_seed(0)
rng = np.random.default_rng(0)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25})
RESULTS = {}          # 视频里引用的实验数字都来自这里
print("torch", torch.__version__)

# %% [markdown]
# ## 1 · 用计算记东西，有多贵
#
# 先把问题摆清楚。假设要记住 $R$ 条固定映射（"这个 3-gram → 这个向量"），两种存法：
#
# - **用计算**：一个 MLP，把 N-gram 的 one-hot 压进隐层再读出来。它必须把所有映射挤进同一组权重，容量上限由隐层宽度决定，而且每个 token 都要把整个矩阵乘一遍；
# - **用查表**：一张 $M \times d$ 的表，哈希出行号直接取。参数随 $M$ 线性涨，但**每个 token 只碰一行**，FLOPs 不变。
#
# 下面按 Engram 在 DeepSeek-V4.1-Flash 里的实际配置（阶 2/3/4，各 8 个哈希头，每头约 1600 万条目）算一笔账。

# %%
D_MEM, R = 256, 10_000                                           # 记忆向量维度；要记住的映射条数
def mlp_params(hidden, d_in=D_MEM, d_out=D_MEM):                 # 一个两层 MLP 的参数量
    return d_in * hidden + hidden * d_out

def mlp_flops(hidden, d_in=D_MEM, d_out=D_MEM):                  # 每个 token 的乘加数
    return 2 * (d_in * hidden + hidden * d_out)

ENGRAM = dict(orders=(2, 3, 4), heads=8, entries=16_000_000, dim_per_order=2048)   # V4.1-Flash §2.4.2
tbl = len(ENGRAM["orders"]) * ENGRAM["heads"] * ENGRAM["entries"] * (ENGRAM["dim_per_order"] // ENGRAM["heads"])
look = len(ENGRAM["orders"]) * ENGRAM["heads"]                   # 每个 token 取回的行数
print(f"Engram 一个模块：{tbl/1e9:.0f}B 参数，每个 token 只取 {look} 行，共 {look * ENGRAM['dim_per_order'] // ENGRAM['heads']:,} 个数")
print(f"V4.1-Flash 两个模块合计 196B 记忆参数，骨干 552B，每 token 激活 8B\n")

print(f"{'MLP 隐层':<12}{'参数':>12}{'每 token 乘加':>16}")
for h in (1024, 4096, 16384, 65536):
    print(f"{h:<12}{mlp_params(h)/1e6:>10.1f}M{mlp_flops(h)/1e6:>14.1f}M")
RESULTS["cost"] = dict(table_params_b=tbl / 1e9, rows_per_token=look,
                       mlp_64k_params_m=mlp_params(65536) / 1e6, mlp_64k_flops_m=mlp_flops(65536) / 1e6)
print("\n查表：参数想加多少加多少，每 token 的乘加数恒为 0——这就是“记忆与计算解耦”")
assert mlp_flops(65536) > 1e6 and look == 24

# %% [markdown]
# ## 2 · tokenizer 压缩：先让同义的 token 合并
#
# N-gram 要当查找表的**键**，键就必须稳定。可子词 tokenizer 为了无损还原，会把 `Apple`、` apple`、`APPLE` 分到不同 ID——同一个词被拆成好几把钥匙，每把都只分到一部分训练信号。
#
# Engram 先过一层**词表投影** $P: V \to V'$：按 NFKC 规范化、转小写等规则把 token ID 折叠成规范 ID。论文报告在 128k 词表上有效规模缩掉 **23%**（§2.2）。下面在一份小词表上重现这个折叠。

# %%
import unicodedata
BASE = ["apple", "Banana", "ORANGE", "grape", "Lemon", "peach", "Melon", "cherry"]
VOCAB = []                                                       # 子词 tokenizer 的典型产物：同一个词的多种写法各占一个 ID
for w in BASE:
    VOCAB += [w, " " + w, w.upper(), w.lower(), " " + w.lower(), w.capitalize()]
VOCAB += [f"tok{i}" for i in range(40)]                          # 一批无需合并的普通 token
canon = lambda s: unicodedata.normalize("NFKC", s).strip().lower()
proj = {i: canon(t) for i, t in enumerate(VOCAB)}                # P: V → V'
uniq = sorted(set(proj.values()))
print(f"原始词表 {len(VOCAB)} 个 ID → 规范 ID {len(uniq)} 个，缩减 {1 - len(uniq)/len(VOCAB):.1%}")
print("例：", {t: canon(t) for t in VOCAB[:6]})
RESULTS["compress"] = dict(raw=len(VOCAB), canonical=len(uniq), shrink=1 - len(uniq) / len(VOCAB))

ids = np.array([uniq.index(proj[i]) for i in range(len(VOCAB))])
hits_raw = np.bincount(np.arange(len(VOCAB)), minlength=len(VOCAB))
hits_can = np.bincount(ids, minlength=len(uniq))
print(f"\n同一个词的训练信号：压缩前最多分散在 {hits_raw.max() * 6} 个键上，压缩后集中到 {hits_can.max()} 次命中同一个键")
assert len(uniq) < len(VOCAB)

# %% [markdown]
# ## 3 · 多头哈希：表开多大，碰撞才够少
#
# N-gram 的组合空间是天文数字（128k 词表的 3-gram 就有 $2 \times 10^{15}$ 种），不可能逐个开参数。Engram 用哈希：一个轻量的**乘法-异或**哈希 $\varphi_{n,k}$ 把 N-gram 砸进一张 $M_{n,k}$ 行的表，**表长取素数**。
#
# 单头必然撞车，所以每个阶 $n$ 开 $K$ 个头，各自用不同的哈希和不同的素数表长。两个 N-gram 要在**所有 $K$ 个头上同时相撞**，才会被模型彻底混为一谈——概率是单头的 $K$ 次方。
#
# 下面真造一个乘法-异或哈希，数一数。

# %%
MASK = (1 << 64) - 1
def mxhash(gram, seed):                                          # 轻量乘法-异或哈希
    h = (seed * 0x9E3779B97F4A7C15) & MASK
    for x in gram:
        h ^= (int(x) + 0x9E3779B9 + ((h << 6) & MASK) + (h >> 2)) & MASK
        h = (h * 0xFF51AFD7ED558CCD) & MASK
        h ^= h >> 33
    return h

from collections import Counter
def collide(n_gram, M, heads, seeds=(1, 2, 3, 4, 5, 6, 7, 8)):
    """所有头上同时相撞的 N-gram 对，占全部对数的比例"""
    idx = [[mxhash(g, s) % M for g in n_gram] for s in seeds[:heads]]             # (heads, G)
    cnt = np.array(list(Counter(zip(*idx)).values()))                             # 每个“全头组合”被几个 N-gram 占用
    return (cnt * (cnt - 1) // 2).sum() / (len(n_gram) * (len(n_gram) - 1) / 2)

G = rng.integers(0, 50_000, size=(12_000, 3))                    # 一万两千个 3-gram
RESULTS["hash"] = {}
print(f"{'表长':<14}{'头数':>6}{'全撞比例':>14}{'≈ 1/M^K':>12}")
for M, heads in ((4099, 1), (4099, 2), (4099, 3), (65_537, 1), (65_537, 2)):
    r = collide(G, M, heads)
    RESULTS["hash"][f"{M}x{heads}"] = r
    print(f"{M:<14}{heads:>6}{r:>14.2e}{M ** -heads:>12.1e}")
print("\n每加一个头，全撞概率就再乘一次表长的倒数——撞一次没关系，要所有头一起撞才会被混为一谈")
assert RESULTS["hash"]["4099x3"] < RESULTS["hash"]["4099x2"] < RESULTS["hash"]["4099x1"]

# 表长取素数：拿一批“对齐到 16 的倍数”的 token ID 来试，这是实际词表里常见的结构
G_ALIGNED = rng.integers(0, 3_000, size=(12_000, 3)) * 16
print(f"\n{'输入':<20}{'4096 = 2^12':>14}{'4099 素数':>12}")
for name, g in (("随机 token", G), ("对齐到 16 的倍数", G_ALIGNED)):
    a, b = collide(g, 4096, 1), collide(g, 4099, 1)
    RESULTS["hash"][f"pow2/{name}"], RESULTS["hash"][f"prime/{name}"] = a, b
    print(f"{name:<20}{a:>14.2e}{b:>12.2e}")

# %% [markdown]
# ## 4 · 上下文门控：查错了就把门关上
#
# 查出来的记忆是**与上下文无关的先验**：哈希会撞车，词也会有歧义（"苹果"是水果还是公司）。所以 Engram 不直接把它加进残差流，而是让当前隐状态 $h_t$ 当 Query、记忆 $e_t$ 当 Key/Value，算一个标量门：
#
# $$\alpha_t = \sigma\!\left(\frac{\mathrm{RMSNorm}(h_t)^\top \mathrm{RMSNorm}(k_t)}{\sqrt{d}}\right), \qquad \tilde v_t = \alpha_t \cdot v_t$$
#
# 记忆和上下文对得上，门开；对不上，门趋近 0，噪声就被摁住了。下面造三种情形看门的分布。

# %%
D = 256
rms = lambda x: x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6) * math.sqrt(x.shape[-1])
W_K = torch.randn(D, D) / math.sqrt(D)
gate = lambda h, e: torch.sigmoid((rms(h) * rms(e @ W_K.T)).sum(-1) / math.sqrt(D))

n = 4096
h = torch.randn(n, D)
pinv = torch.linalg.pinv(W_K).T
e_match = h @ pinv + 1.6 * torch.randn(n, D)                            # 记忆大体上是上下文要的，但带噪声
e_noise = torch.randn(n, D)                                            # 哈希撞出来的无关记忆
e_anti = -(h @ pinv) + 1.6 * torch.randn(n, D)                         # 与上下文相反
RESULTS["gate"] = {}
print(f"{'情形':<12}{'门的均值':>12}{'中位数':>10}{'>0.5 的比例':>14}")
for name, e in (("一致", e_match), ("无关", e_noise), ("矛盾", e_anti)):
    a = gate(h, e)
    RESULTS["gate"][name] = dict(mean=a.mean().item(), median=a.median().item(), open=(a > 0.5).float().mean().item())
    print(f"{name:<12}{a.mean().item():>12.3f}{a.median().item():>10.3f}{(a > 0.5).float().mean().item():>14.1%}")

plt.figure(figsize=(6, 3.0))
for name, e in (("match", e_match), ("unrelated", e_noise), ("contradicting", e_anti)):
    plt.hist(gate(h, e).numpy(), bins=np.linspace(0, 1, 61), alpha=0.6, label=name)
plt.xlabel("gate α"); plt.ylabel("count"); plt.legend(); plt.title("the gate closes on memory that does not fit"); plt.show()
assert RESULTS["gate"]["矛盾"]["mean"] < RESULTS["gate"]["一致"]["mean"]

# %% [markdown]
# ## 5 · U 形分配律：一半靠算，一半靠记
#
# 论文最核心的结论来自 **Sparsity Allocation**：在固定的稀疏参数预算里，分配比例 $\rho$（给 MoE 的那份）从 0 扫到 100%，验证损失呈 **U 形**。两头都不好——纯 MoE 得用深度去重建静态模式，纯记忆则没了动态计算能力。论文在 10B 规模上的最优点在 $\rho \approx 75\%\text{–}80\%$，损失从 1.7248 降到 1.7109（§3.1）。
#
# 下面用一个玩具复现这个形状：任务一半是**查表型**（固定 3-gram → 固定答案，只能记），一半是**计算型**（两个 token 的模加，只能算）。模型 = 一个 MLP（算）+ 一张哈希表（记），**总参数固定**，只改分配比例。
#
# > 这里只说明"为什么会是 U 形"，绝对位置和真实规模无关——论文的 $\rho^\star$ 是在 5.7B / 9.9B 上测的。

# %%
V, C, N_RULE, NTR = 64, 16, 6000, 90_000
rule_key = rng.integers(0, V, size=(N_RULE, 3))                  # 查表型：这些 3-gram 的答案是死记的，没有任何规律
rule_val = rng.integers(0, C, size=N_RULE)

def make(n, seed):
    g = np.random.default_rng(seed)
    x = g.integers(0, V, size=(n, 3))
    memo = g.random(n) < 0.5                                     # 一半查表型，一半计算型
    pick = g.integers(0, N_RULE, size=n)
    x[memo] = rule_key[pick[memo]]
    y = np.where(memo, rule_val[pick], (x[:, 1] + x[:, 2]) % C)  # 计算型：后两个 token 的模加
    return torch.from_numpy(x), torch.from_numpy(y).long(), torch.from_numpy(memo)

Xtr, Ytr, Mtr = make(NTR, 1)
Xte, Yte, Mte = make(6000, 2)

class Model(nn.Module):
    """rho = 给 MLP（算）的参数份额，剩下的给哈希记忆表（记）。两者总参数固定"""
    BUDGET, D_EMB = 200_000, 32

    def __init__(s, rho):
        super().__init__()
        s.rho = rho
        s.emb = nn.Embedding(V, s.D_EMB)
        s.hid = max(int(rho * s.BUDGET) // (3 * s.D_EMB + C), 1)  # MLP 隐层宽度随 ρ 伸缩
        s.mlp = nn.Sequential(nn.Linear(3 * s.D_EMB, s.hid), nn.GELU(), nn.Linear(s.hid, C))
        s.M = max(int((1 - rho) * s.BUDGET) // C, 1)              # 记忆槽数随 1−ρ 伸缩；一个槽直接存一份 logits
        s.mem = nn.Embedding(s.M, C)
        nn.init.zeros_(s.mem.weight)
        s.params = s.hid * (3 * s.D_EMB + C) + s.M * C

    def idx(s, x):                                                # 确定性寻址：行号只看输入 token
        h = torch.zeros(len(x), dtype=torch.long)
        for j in range(3):
            h = (h * 1_000_003 + x[:, j] + 7) % s.M
        return h

    def forward(s, x, use_mem=True):
        y = s.mlp(s.emb(x).flatten(1))
        if use_mem and s.M > 1:
            y = y + s.mem(s.idx(x))
        return y

def train(rho, steps=500, bs=512, seed=0):
    torch.manual_seed(seed)
    m = Model(rho)
    opt = torch.optim.Adam(m.parameters(), lr=5e-3)
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        i = torch.randint(0, NTR, (bs,), generator=g)
        loss = F.cross_entropy(m(Xtr[i]), Ytr[i])
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return m, F.cross_entropy(m(Xte), Yte).item()

RHOS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
curve, models = [], {}
for r in RHOS:
    m, l = train(r)
    curve.append(l); models[r] = m
    print(f"ρ={r:.1f}  MLP 隐层 {m.hid:<5} 记忆槽 {m.M:<6} 参数 {m.params/1000:.0f}k   验证损失 {l:.4f}")
best = RHOS[int(np.argmin(curve))]
RESULTS["alloc"] = dict(rho=list(RHOS), loss=curve, best=best, n_rule=N_RULE, paper_best="75%–80%", paper_loss=[1.7248, 1.7109])
print(f"\n最低点在 ρ={best:.0%}；两端都更差——这就是论文那条 U 形曲线的形状")

plt.figure(figsize=(6, 3.2))
plt.plot([r * 100 for r in RHOS], curve, "o-")
plt.xlabel("ρ = share of the budget given to compute (%)"); plt.ylabel("validation loss"); plt.title("all compute, or all memory — both are worse"); plt.show()
assert curve[0] > min(curve) and curve[-1] > min(curve)

# %% [markdown]
# ## 6 · 确定性寻址：索引能提前算出来
#
# 这是 Engram 相对 MoE 路由的一个硬优势：MoE 选哪个专家要等隐状态算出来，而 Engram 的行号**只取决于输入 token**。整条序列一进来，所有层、所有位置的索引就全定了，可以在前面几层还在算的时候，用后台 RDMA 把那几行从主机内存搬过来。
#
# 论文把一张 **100B 参数的表完全放在主机内存**，4B / 8B 稠密骨干上端到端吞吐只掉 **1.9% / 2.8%**（§6.4 表 4）。
#
# 还有一个帮忙的性质：自然语言的 N-gram 服从 Zipf 分布，少数热门 N-gram 占掉绝大部分访问。下面按 Zipf 分布抽访问序列，看看一个只装得下 1% 表项的缓存能挡掉多少次慢速读取。

# %%
THROUGHPUT = {"4B-Dense": (9031.62, 8858.28), "8B-Dense": (6315.52, 6140.02)}      # 论文表 4
for k, (base, off) in THROUGHPUT.items():
    print(f"{k:<10} 基线 {base:>9,.0f} tok/s → 挂 100B Engram（放主机内存）{off:>9,.0f} tok/s   掉 {1 - off/base:.1%}")
RESULTS["throughput"] = {k: dict(base=b, engram=o, drop=1 - o / b) for k, (b, o) in THROUGHPUT.items()}

M_TABLE, N_ACCESS = 2_000_000, 400_000
zipf = rng.zipf(1.2, N_ACCESS) % M_TABLE                         # Zipf：少数 N-gram 占掉大部分访问
RESULTS["cache"] = {}
print(f"\n{'缓存容量':<16}{'命中率':>10}")
for frac in (0.001, 0.005, 0.01, 0.05):
    top = np.argsort(np.bincount(zipf, minlength=M_TABLE))[-int(M_TABLE * frac):]
    hit = np.isin(zipf, top).mean()
    RESULTS["cache"][f"{frac:.1%}"] = hit
    print(f"{frac:>8.1%} 的表项{hit:>14.1%}")
print("\n热的那一小撮留在显存，长尾留在主机内存甚至 SSD——论文说的多级缓存")
assert RESULTS["cache"]["1.0%"] > 0.5

# %% [markdown]
# ## 7 · 把记忆关掉：知识塌了，理解还在
#
# 论文做过一个很干脆的压力测试：训练好之后，推理时**直接把稀疏记忆的输出清零**，骨干一个字不改。结果是一条清晰的功能分界线（§6.3 图 6）：
#
# - **事实知识**只剩原来的 **29%–44%**（TriviaQA 只剩 29%）；
# - **阅读理解**保住 **81%–93%**（C3 保住 93%）。
#
# 也就是说，记忆确实被搬进了那张表，而依赖上下文的能力还留在骨干里。下面在第 5 节训好的模型上做同一件事：把哈希表清零，分别看查表型样本和计算型样本掉多少。

# %%
m = models[0.2]                                     # 取记忆占大头的那个配置：规则多到 MLP 记不下，只能靠表
with torch.no_grad():
    base = m(Xte); off = m(Xte, use_mem=False)
acc = lambda logit, mask: (logit[mask].argmax(1) == Yte[mask]).float().mean().item()
RESULTS["ablate"] = {}
print(f"{'样本类型':<12}{'原始准确率':>12}{'关掉记忆':>12}{'保留比例':>12}")
for name, mask in (("查表型", Mte), ("计算型", ~Mte)):
    a, b = acc(base, mask), acc(off, mask)
    RESULTS["ablate"][name] = dict(full=a, ablated=b, retained=b / max(a, 1e-9))
    print(f"{name:<12}{a:>12.1%}{b:>12.1%}{b / max(a, 1e-9):>12.1%}")
RESULTS["ablate"]["paper"] = dict(factual="29%–44%", reading="81%–93%")
assert RESULTS["ablate"]["查表型"]["retained"] < RESULTS["ablate"]["计算型"]["retained"]

# %%
json.dump(RESULTS, open("results.json", "w"), ensure_ascii=False, indent=1)
print(f"全部完成，用时 {time.time()-T_START:.0f}s；结果已写入 results.json")

# %% [markdown]
# 方向和论文一致：切掉记忆之后，**只有查表型样本掉**，计算型样本一点不受影响（甚至略升，因为少了一路噪声）。
#
# 但幅度比论文小得多——论文是掉到 29%，这里只掉一成。原因值得说清楚：玩具里的 MLP **没有别的活要干**，训练时它会顺手把那几千条规则也背进权重里，于是记忆表被切掉时还有个替补。真实模型的骨干要同时应付推理、上下文、生成，死记硬背对它是纯粹的负担——论文的机制分析正好显示，有了 Engram 之后骨干的前几层不再做"静态重建"，等于把网络**变深**了（§6.1）。所以那里的功能分界线才会那么陡。
#
# 这也是读论文时值得留心的地方：一个机制在玩具规模上"方向对、幅度小"，往往说明它真正的价值要到资源紧张时才显现。
#
# ## 小结
#
# | 问题 | 做法 | 出处 |
# |---|---|---|
# | Transformer 没有查表原语 | 条件记忆：哈希 N-gram → 查一行，O(1) | Engram §2.1 |
# | N-gram 组合空间爆炸 | 多头哈希 + 素数表长，撞车要所有头同时撞 | Engram §2.2 |
# | 同一个词被拆成多把钥匙 | 词表投影，NFKC + 小写折叠，128k 词表有效规模 −23% | Engram §2.2 |
# | 查出来的记忆可能是噪声 | 上下文感知门控，$h$ 作 Query，对不上就关门 | Engram §2.3 |
# | 稀疏预算怎么分 | U 形分配律，20%–25% 给记忆最优 | Engram §3.1 |
# | 表太大放不进显存 | 索引只依赖输入 token，提前预取；Zipf 多级缓存 | Engram §2.5、§6.4 |
# | 训练时优化器状态太大 | 动量 + Sinkhorn 平衡代替 Adam，学习率 ×5 | V4.1-Flash §2.5 |
# | 落地规模 | 196B 记忆参数，阶 {2,3,4}、8 头、每头 16M 条目、FP8 | V4.1-Flash §2.4.2 |
#
# ## 练习
#
# 1. 第 3 节把表长从素数 4099 换成 4096，再把输入 3-gram 改成全是偶数，看碰撞率怎么变。
# 2. 第 5 节把查表型样本的比例从 50% 调到 20%，U 形的最低点往哪边移？
# 3. 第 5 节把记忆表的寻址从 `idx` 改成"用隐状态算 top-1 槽位"（即 MoE 式路由），还能不能提前预取？
