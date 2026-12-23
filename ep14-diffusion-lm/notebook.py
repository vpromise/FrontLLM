# %% [markdown]
# # 番外 · 扩散语言模型：不从左往右写
#
# 配套《前沿模型拆解》番外篇。前面十三集讲的模型都是**自回归**的：一个字一个字，从左往右。**扩散语言模型**换了一种写法：先给出一整段全是 `[MASK]` 的空白，每一步同时猜很多个位置，逐步把空白填满。
#
# 这一集顺着几篇公开论文走一遍：从头训练的 [LLaDA](https://arxiv.org/abs/2502.09992)、并行解码的置信度阈值 [Fast-dLLM](https://arxiv.org/abs/2505.22618)、分块的 [Block Diffusion](https://arxiv.org/abs/2503.09573)，以及已经上线的代码模型 [Mercury](https://arxiv.org/abs/2506.17298) 和 [Seed Diffusion](https://arxiv.org/abs/2508.02193)。你会亲手做五件事：
#
# 1. **看一次去噪**：一段全是 `[MASK]` 的序列，怎么一步步变成句子；
# 2. **训练目标**：为什么损失要乘 $1/t$；
# 3. **并行解码会撞车**：一步填太多，会写出 "New Diego"；
# 4. **置信度阈值**：只填有把握的位置；
# 5. **分块扩散**：块和块之间从左往右，块内并行，KV cache 又能用了。
#
# 全部在一个能精确算出概率的小玩具上做，不训练任何模型，笔记本电脑 CPU 上几秒跑完。
#
# > 这些小实验用来**看清论文描述的机制**。模型效果和速度数字都引自原文并标注出处，不比较哪家更强。

# %%
import json, math, time
import matplotlib.pyplot as plt
import numpy as np

T_START = time.time()
rng = np.random.default_rng(0)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25})
RESULTS = {}          # 视频里引用的实验数字都来自这里

# %% [markdown]
# ## 0 · 一个能精确算概率的小语言
#
# 一句话由 6 个"地名"组成，每个地名是两个词，从六个里等概率挑：San Diego、San Jose、San Francisco、New York、New Delhi、Los Angeles。所以一句话有 12 个词、$6^6=46656$ 种可能。
#
# 因为可能的句子能全部列出来，"看到一部分词之后，某个空位是什么词的概率"可以**精确**算出来——这就相当于一个训练到完美的掩码预测器。后面所有实验都用它，不用训练。

# %%
PHRASES = [("San", "Diego"), ("San", "Jose"), ("San", "Francisco"), ("New", "York"), ("New", "Delhi"), ("Los", "Angeles")]
WORDS = ["San", "New", "Los", "Diego", "Jose", "Francisco", "York", "Delhi", "Angeles"]
ID = {w: i for i, w in enumerate(WORDS)}
SLOTS, L, V, MASK = 6, 12, len(WORDS), -1
NP = len(PHRASES)
VALID = {(ID[a], ID[b]) for a, b in PHRASES}
print(f"可能的句子 {NP ** SLOTS} 种，每句 {L} 个词；真实的熵 = 6 × ln 6 = {SLOTS * math.log(NP):.3f} nats")

PH = np.array([[ID[a], ID[b]] for a, b in PHRASES])

def predict(x):
    """完美的掩码预测器：给定部分可见的序列 x（MASK 表示空位），返回每个位置上各个词的概率。
    6 个地名彼此独立，所以逐个地名算：和已经看到的词相容的那几个地名，等概率。"""
    p = np.zeros((L, V))
    for k in range(SLOTS):
        a, b = x[2 * k], x[2 * k + 1]
        ok = PH[((PH[:, 0] == a) | (a == MASK)) & ((PH[:, 1] == b) | (b == MASK))]
        if len(ok) == 0:                       # 这个地名已经撞车（两个词都填了），没有空位要预测
            continue
        for j in (0, 1):
            p[2 * k + j] = np.bincount(ok[:, j], minlength=V) / len(ok)
    return p

def text(x):
    return " ".join("____" if t == MASK else WORDS[t] for t in x)

def is_valid(x):
    return all((x[2 * k], x[2 * k + 1]) in VALID for k in range(SLOTS))

# %% [markdown]
# ## 1 · 看一次去噪
#
# LLaDA 的生成过程（原文 §2.4）：从全是 `[MASK]` 开始，每一步让模型**同时**预测所有空位，然后只保留其中一部分，其余重新盖回去。保留哪些？LLaDA 用的是**低置信度重新掩码**：把模型最没把握的那些重新盖上，留下最有把握的。
#
# 下面一共 6 步，每步填 2 个词。

# %%
def denoise(steps, choose="confidence", show=False):
    x = np.full(L, MASK)
    per = [L // steps + (1 if k < L % steps else 0) for k in range(steps)]
    for k in range(steps):
        p = predict(x)
        masked = np.where(x == MASK)[0]
        conf = p[masked].max(1)
        if choose == "confidence":
            order = masked[np.argsort(-conf + 1e-9 * rng.random(len(masked)))]   # 最有把握的先填（同分时随机）
        else:
            order = rng.permutation(masked)                                    # 随机挑位置
        pick = order[:per[k]]
        for i in pick:                                                         # 被选中的位置各自独立地从预测分布里抽一个词
            x[i] = rng.choice(V, p=p[i])
        if show:
            print(f"第 {k + 1} 步：{text(x)}")
    return x

_ = denoise(6, show=True)

# %% [markdown]
# ## 2 · 训练目标：为什么要乘 1/t
#
# 训练时（LLaDA 公式 3）：随机取一个掩码比例 $t\sim U(0,1)$，每个词以概率 $t$ 被盖住，模型去猜被盖住的那些词：
#
# $$\mathcal{L}=-\mathbb{E}_{t,\,x_0,\,x_t}\Big[\frac{1}{t}\sum_{i}\mathbf{1}[x_t^i=\text{M}]\log p_\theta(x_0^i\mid x_t)\Big]$$
#
# 原文说这个损失是负对数似然的**上界**，所以它是一个正经的生成模型；而 MaskGIT 式的目标少了 $1/t$ 这一项，就和最大似然失去了联系。
#
# 用完美预测器验证一下：带 $1/t$ 的损失应该正好等于这门小语言真实的熵；去掉 $1/t$，数字就对不上了。

# %%
def mdm_loss(n=20000, weight=True):
    total = 0.0
    for _ in range(n):
        x0 = np.array([ID[w] for k in rng.integers(NP, size=SLOTS) for w in PHRASES[k]])
        t = rng.random()
        m = rng.random(L) < t
        if not m.any():
            continue
        xt = np.where(m, MASK, x0)
        p = predict(xt)
        nll = -np.log(p[np.where(m)[0], x0[m]]).sum()
        total += nll / t if weight else nll
    return total / n

true_h = SLOTS * math.log(NP)
with_w, without_w = mdm_loss(weight=True), mdm_loss(weight=False)
print(f"真实的熵                {true_h:.3f} nats")
print(f"带 1/t 的损失           {with_w:.3f} nats")
print(f"去掉 1/t 的损失         {without_w:.3f} nats")
RESULTS["loss"] = {"entropy": true_h, "with_weight": with_w, "without_weight": without_w}

# %% [markdown]
# 带 $1/t$ 时，损失落在真实熵上（这里预测器是完美的，上界正好取等，剩下的一点差别是抽样误差）；去掉之后只剩六成左右，不再是似然的界——模型学得再好，这个数也不告诉你它离真实分布有多远。
#
# ## 3 · 并行解码会撞车
#
# 扩散模型快，是因为一步能填好几个词。但被选中的位置是**各自独立地**从自己的预测分布里抽词的（Fast-dLLM 称之为条件独立假设，原文 §3.2）。两个强相关的位置如果在同一步被填，就可能拼出 "New Diego" 这种不存在的地名。
#
# 一共 12 个词，分别用 12、6、4、3、2、1 步填完，看生成的句子有多少是合法的。位置的挑法用两种：随机挑，和 LLaDA 的"最有把握的先填"。

# %%
STEPS = (12, 6, 4, 3, 2, 1)
TRIALS = 400
coll = {"confidence": [], "random": []}
for choose in coll:
    for s in STEPS:
        coll[choose].append(float(np.mean([is_valid(denoise(s, choose)) for _ in range(TRIALS)])))
for i, s in enumerate(STEPS):
    print(f"{s:2d} 步（每步 {L // s:2d} 个词）：合法比例  最有把握先填 {coll['confidence'][i]:6.1%}   随机挑 {coll['random'][i]:6.1%}")
RESULTS["collision"] = {"steps": list(STEPS), "confidence": coll["confidence"], "random": coll["random"]}

fig, ax = plt.subplots(figsize=(6.5, 2.6))
ax.plot([L // s for s in STEPS], coll["confidence"], "o-", label="most confident first (LLaDA)")
ax.plot([L // s for s in STEPS], coll["random"], "s--", label="random positions")
ax.set_xlabel("tokens filled per step"); ax.set_ylabel("valid sentences"); ax.set_xscale("log", base=2); ax.legend(fontsize=8)
ax.set_title("Fill too many at once and the tokens collide")
plt.tight_layout(); plt.show()

# %% [markdown]
# 随机挑位置时，每步填得越多，合法的越少：一步一个词永远合法，一步填完 12 个词几乎全错。
#
# "最有把握的先填"好得多，曲线还不是单调的：首词（San、New、Los）比尾词有把握，所以它总是先填首词。两步填完时恰好是第一步填六个首词、第二步填六个尾词——不同地名之间互不影响，所以全对。可一步把 12 个词全填，同一个地名的两个词必然一起抽，还是会撞车。
#
# ## 4 · 置信度阈值：只填有把握的
#
# 固定每步填几个词，太死板。Fast-dLLM 的做法（原文 §3.3）：每一步把**置信度超过阈值 $\tau$ 的位置全部填上**；如果一个都没有，就只填最有把握的那一个。有把握的地方一步多填，没把握的地方慢慢来。原文默认 $\tau=0.9$。

# %%
def threshold_decode(tau):
    x, steps = np.full(L, MASK), 0
    while (x == MASK).any():
        p = predict(x)
        masked = np.where(x == MASK)[0]
        conf = p[masked].max(1)
        pick = masked[conf > tau]
        if len(pick) == 0:
            pick = masked[[np.argmax(conf + 1e-9 * rng.random(len(conf)))]]
        for i in pick:
            x[i] = rng.choice(V, p=p[i])
        steps += 1
    return x, steps

thr = []
for tau in (0.1, 0.2, 0.4, 0.5, 0.9):
    runs = [threshold_decode(tau) for _ in range(TRIALS)]
    valid = float(np.mean([is_valid(x) for x, _ in runs]))
    steps = float(np.mean([s for _, s in runs]))
    thr.append({"tau": tau, "valid": valid, "steps": steps})
    print(f"τ = {tau}：合法比例 {valid:6.1%}，平均 {steps:4.1f} 步（每步 {L / steps:.1f} 个词）")
RESULTS["threshold"] = thr

# %% [markdown]
# 阈值是一个旋钮：
#
# - $\tau=0.1$：尾词（置信度 1/6）也过了线，第一步就把 12 个词全填了，全错；
# - $\tau=0.2$：只有首词过线，第一步并行填六个首词，第二步填六个尾词，**两步全对**——阈值自动找出了"可以一起填"的位置；
# - $\tau\ge0.5$：几乎没有位置过线，退化成一步一个词。
#
# 原文给了理论依据：被选中位置的置信度都足够高时，并行解码和逐个解码的结果一致（§3.3 定理 1）。
#
# > 这个玩具里每个词都是真正的选择，开始时没有一个位置有九成把握，所以 $\tau=0.9$ 在这里没有加速。真实文本里有大量几乎确定的词——标点、一个词的后半截、New 后面的 York——原文正是靠这些位置拿到加速的。
#
# ## 5 · 分块扩散：块之间从左往右
#
# 纯扩散有两个工程上的麻烦：注意力是双向的，每一步整段都要重算，**KV cache 用不上**；生成长度也得事先定好。[Block Diffusion](https://arxiv.org/abs/2503.09573) 的折中是：把输出切成块，**块和块之间自回归**，块内做扩散。已经写完的块不会再变，它们的 KV 就能缓存下来。Seed Diffusion 的推理也采用块级并行（原文 §3）。
#
# 下面用一个粗略的计数模型，比较三种写法在"顺序步数"（决定延迟）和"网络要处理的 token 数"（决定计算量）上的差别：提示 512 个词，输出 256 个词，块大小 32。

# %%
def cost(P=512, Lout=256, B=32, per_step=1):
    ar = {"steps": Lout, "tokens": P + Lout}
    s_full = Lout // per_step
    full = {"steps": s_full, "tokens": s_full * (P + Lout)}                    # 双向注意力：每一步整段重算
    s_blk = B // per_step
    block = {"steps": (Lout // B) * s_blk, "tokens": P + (Lout // B) * (s_blk * B + B)}   # 前缀已缓存：每步只算本块，块写完再存一次 KV
    return ar, full, block

table = {}
for per in (1, 2, 4):
    ar, full, block = cost(per_step=per)
    table[per] = {"ar": ar, "full": full, "block": block}
    print(f"每步 {per} 个词：  自回归 {ar['steps']:4d} 步 / {ar['tokens']:7,d} token   "
          f"纯扩散 {full['steps']:4d} 步 / {full['tokens']:7,d} token   分块扩散 {block['steps']:4d} 步 / {block['tokens']:7,d} token")
RESULTS["cost"] = table

# %% [markdown]
# 纯扩散每一步都把 768 个词重算一遍，计算量是自回归的几百倍；分块之后，前缀可以缓存，计算量降了一个数量级以上，而每步多填几个词时，顺序步数又比自回归少。Fast-dLLM 对双向模型做了**近似**的块级 KV cache，再配上置信度阈值，在 LLaDA 和 Dream 上报告了最高 27.6 倍的吞吐提升。
#
# > 这只是计数，不是实测：真实速度还取决于 batch、硬件和实现。
#
# ## 6 · 已经上线的扩散语言模型
#
# | 模型 | 规模 / 用途 | 原文报告 |
# |---|---|---|
# | LLaDA 8B | 从头训练，2.3T token | 上下文学习能力和自建的自回归基线相当；正向/反向诗句补全 51.8 / 45.6，两者接近 |
# | Mercury Coder Mini / Small | 代码 | H100 上 1109 / 737 token/s |
# | Seed Diffusion Preview | 代码 | H20 上 2146 token/s |
# | Fast-dLLM | 免训练的推理加速 | LLaDA、Dream 上最高 27.6 倍吞吐 |
#
# 三个速度数字用的硬件和测试集都不一样，**不能互相比**。
#
# ## 7 · 几篇论文说法不一样的地方
#
# 这个方向还新，论文之间有明显不同的判断。这里只把原文的说法摆出来：
#
# - **采样方式**：LLaDA 发现纯扩散采样整体最好（附录 B.4）；Block Diffusion、Fast-dLLM、Seed Diffusion 则都在块之间保持从左往右，为了能用缓存、控制延迟。
# - **质量差距**：LLaDA 报告和同规模自回归基线相当，Seed Diffusion 和 Mercury 报告代码任务上有竞争力；[DFlash](https://arxiv.org/abs/2602.06036) 则认为目前开源的扩散模型生成质量普遍还不如自回归模型，而且要很多步去噪才能保住质量。各篇的模型规模、任务和评测都不同。
# - **折中**：DFlash 把扩散模型当作投机解码的**草稿器**，再由自回归大模型一次验证，输出分布不变（第 10 集讲过）。

# %%
print(f"总计 {time.time() - T_START:.0f} s")
json.dump(RESULTS, open("results.json", "w"), ensure_ascii=False, indent=1)
print("已写入 results.json：" + "、".join(RESULTS))

# %% [markdown]
# ## 练习
#
# 1. **加一点跨地名的依赖**：比如规定相邻两个地名不能相同。第 3 节"最有把握先填"的优势还在吗？
# 2. **阈值换成比例**：Fast-dLLM 还提出了按因子控制并行度的策略（原文算法 1 的 factor 选项），试着实现它，和阈值比一比步数。
# 3. **块大小**：把第 5 节的块大小从 32 改成 8 和 128，顺序步数和计算量怎么变？
