# %% [markdown]
# # 第 4 集 · 缓存住进硬盘：历史该放哪里，怎么及时拿回来
#
# 配套《前沿模型拆解》第 4 集。上一集把每个 token 的缓存压到几百字节，这一集看它换来了什么：**整段历史都可以搬出显存**。你会亲手做六件事：
#
# 1. **算账**：Agent 的一次请求，命中缓存和没命中差多少？
# 2. **模拟命中率**：同一块存储，每个 token 占得越小，命中率越高，但有一个拐点；
# 3. **按寿命分层**：为什么 DeepSeek 不再把滑动窗口的缓存写进 SSD？
# 4. **实测你的 SSD**：为什么 MiniMax 让 16 个 token 正好占 4 KB？
# 5. **排时间表**：提前两层选好要读什么，读盘的时间就能藏起来；
# 6. **选得准吗**：直接抄前面层的答案，和用自己的索引器提前算，差在哪？
#
# 笔记本电脑 CPU 上十几秒就能跑完；第 4 节会在临时目录写一个 512 MB 的文件，测完就删。
#
# > 第 2、3、5、6 节是**模拟**，参数是写明的假设，用来看清规律；论文里的线上数据会单独标出。

# %%
import json, os, tempfile, time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import numpy as np, matplotlib.pyplot as plt

T_START = time.time()
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25})
RESULTS = {}          # 视频里引用的实验数字都来自这里
rng = np.random.default_rng(0)

# %% [markdown]
# ## 1 · 命中一次，省下多少
#
# [Kimi K3 技术报告](https://arxiv.org/abs/2607.24653) §5.4.3：100 万上下文的部署里，典型的编程请求带着 40 万 token 的前缀，真正新增的只有 4 千。

# %%
prefix, fresh, BYTES = 400_000, 4_000, 890                      # 890 字节/token：V4.1-Flash 的全局 KV（第 3 集）
RESULTS["request"] = dict(prefix=prefix, fresh=fresh, ratio=(prefix + fresh) / fresh, mb=prefix * BYTES / 1e6)
print(f"没命中要算 {prefix + fresh:,} 个 token，命中只算 {fresh:,} 个：差 {RESULTS['request']['ratio']:.0f} 倍")
print(f"代价是把这段历史存下来：{RESULTS['request']['mb']:.0f} MB。若用 V3.2 的格式（约 46,800 字节/token）要 {prefix * 46_800 / 1e9:.0f} GB")

# %% [markdown]
# ## 2 · 命中率是一条 S 形曲线
#
# 同一块存储，每个 token 占的字节减半，能记住的 token 就翻倍。那命中率会怎么变？模拟一批 Agent 会话：每一步都重发全部历史；大多数间隔是几十秒的工具调用，少数是用户离开几小时再回来。缓存满了就淘汰最久没用的会话（LRU）。

# %%
def make_trace(sessions=1500, hours=24):
    """返回按时间排序的 [(时刻, 会话, 这一步之前的历史长度, 这一步新增)]"""
    out = []
    for s in range(sessions):
        t, ctx = rng.uniform(0, hours * 3600), 0
        for step in range(1 + rng.geometric(1 / 30)):
            new = int(rng.lognormal(np.log(6000), 0.6)) if step == 0 else int(rng.lognormal(np.log(1500), 0.8))
            out.append((t, s, ctx, new)); ctx += new
            t += rng.exponential(30) if rng.random() < 0.88 else rng.lognormal(np.log(3600), 1.2)
    return sorted(out)

def hit_rate(trace, capacity):
    """按 token 加权的前缀命中率。capacity：总共能记住多少 token"""
    cache, used, hit, total = OrderedDict(), 0, 0, 0
    for _, s, ctx, new in trace:
        total += ctx + new
        if s in cache: hit += ctx; used -= cache.pop(s)
        if ctx + new <= capacity: cache[s] = ctx + new; used += ctx + new
        while used > capacity: used -= cache.popitem(last=False)[1]
    return hit / total

trace = make_trace()
peak = sum(ctx + new for _, s, ctx, new in {e[1]: e for e in trace}.values())
caps = np.geomspace(5e4, peak * 3, 28); hits = [hit_rate(trace, c) for c in caps]
storage = 20e9                                                  # 假设：给这批会话 20 GB
SIZES = {"V3.2": 46_800, "V4-Flash": 3_471, "V4.1-Flash": 890}  # 每个 token 的全局 KV 字节数（第 0、3 集）
marks = {n: [storage / b, hit_rate(trace, storage / b)] for n, b in SIZES.items()}
RESULTS["hit"] = dict(tokens=caps.tolist(), rate=hits, marks=marks, ceiling=hit_rate(trace, 1e15))
for n, (k, h) in marks.items(): print(f"{n:>11}：同样 {storage/1e9:.0f} GB 能记住 {k/1e6:7.1f} M token，命中率 {h:.0%}，要重算 {1 - h:.0%}")
print(f"存储无限大时：{RESULTS['hit']['ceiling']:.0%}（第一次出现的内容永远命不中）")

plt.figure(figsize=(6.4, 3.4)); plt.semilogx(caps, hits, lw=2)
for n, (k, h) in marks.items(): plt.scatter(k, h, s=50, zorder=3); plt.annotate(n, (k, h), (6, -14), textcoords="offset points")
plt.xlabel("tokens the cache can hold"); plt.ylabel("prefix-cache hit rate"); plt.show()
assert marks["V3.2"][1] < 0.7 < 0.85 < marks["V4-Flash"][1] < marks["V4.1-Flash"][1]

# %% [markdown]
# 曲线中间最陡：在这一段，把缓存压小，命中率立刻上升。右边是平台：再压也没有几次命中可赚，却可能伤到模型质量。不过平台上也别只看命中率：从 90% 到 95% 看着不多，要重算的部分却少了一半。
#
# [MiniMax Sparse Attention 2](https://arxiv.org/abs/2612.07395) 附录 A 就是这样定预算的：先从线上流量找到拐点，再倒推每个 token、每层能花多少字节。**压缩的目标是够用，而不是越小越好。**
#
# ## 3 · 按寿命分层
#
# V4 的持久缓存里有两种东西：
#
# - **全局 KV**：每个 token 一份，任何时候回来都有用；
# - **滑动窗口 KV**：每层只要最后 128 个 token，但**没有压缩**，而且每轮对话要在两个位置各存一份（提示结束处、输出结束处）。
#
# 每一轮新增的内容越短，后者占的比例就越高：

# %%
v4_global, swa_point = 3_471, 43 * 128 * (448 + 64 * 2)         # 43 层 × 窗口 128 × 每条 576 字节（V4 的主 KV 格式）
for new in (500, 1_000, 2_000, 4_000, 16_000):
    print(f"每轮新增 {new:>6,} token：全局 {new * v4_global/1e6:5.1f} MB，滑窗 {2 * swa_point/1e6:.1f} MB，滑窗占 {2 * swa_point / (2 * swa_point + new * v4_global):.0%}")
RESULTS["swa_share_2k"] = 2 * swa_point / (2 * swa_point + 2000 * v4_global)

gaps, last = [], {}
for t, s, _, _ in trace:
    if s in last: gaps.append(t - last[s])
    last[s] = t
gaps = np.array(gaps)
RESULTS["reuse"] = {m: float((gaps < m * 60).mean()) for m in (1, 5, 60, 1440)}
print("两次请求的间隔（模拟）：", "，".join(f"{m} 分钟内 {v:.0%}" for m, v in RESULTS["reuse"].items()))

L, W = 40, 128
print(f"滑窗缓存丢了怎么办：精确恢复重算 {L * W:,} 个 token；有界重放只算 {W} 个（第 3 集）")

# %% [markdown]
# 每轮新增 2 千 token 时，滑窗 KV 就占了将近一半。这和 [V4.1 论文](https://arxiv.org/abs/2609.19969) §3.2.1 的线上观察一致。
#
# 而它的寿命很短：对话往前走一步，旧位置的窗口就没用了。于是 V4.1 把两者分开：
#
# | | 放哪里 | 留多久 | 丢了怎么办 |
# |---|---|---|---|
# | 全局 KV | SSD | 至少 72 小时 | 从头重算 |
# | 滑窗 KV | 每台机器 10% 的内存 | 几分钟 | 重放最后 128 个 token |
#
# 不存滑窗省下将近一半，全局 KV 自己又缩到 1/4，合起来约 1/8。
#
# ## 4 · 为什么是 16 个 token、4 KB
#
# 上面的缓存只在**开始处理请求时**读一次。MiniMax 走得更远：**生成每个 token 时**，历史也留在 SSD 上，每层只读被选中的块。
#
# SSD 一次至少读一页，通常 4 KB。MSA2 每个 token、每层的 KV 是 256 字节，于是 16 个 token 正好一页。如果改成逐个 token 挑选，读 256 字节也要搬一整页。在你的机器上量一量（每次读 2,048 个 token 的缓存，正好是 MSA2 每层的预算）：

# %%
PAGE, TOKENS, KV = 4096, 2048, 256                              # MSA2：每层选 128 块 × 16 token = 2,048 token
path = os.path.join(tempfile.mkdtemp(), "kv.bin"); SIZE = 512 << 20
with open(path, "wb") as f:
    for _ in range(SIZE >> 24): f.write(rng.bytes(1 << 24))
    f.flush(); os.fsync(f.fileno())
fd = os.open(path, os.O_RDONLY)
try:
    import fcntl; fcntl.fcntl(fd, 48, 1); cold = True            # macOS 的 F_NOCACHE：绕过系统缓存，量到的才是硬盘
except (ImportError, OSError): cold = False
pool = ThreadPoolExecutor(32)

def read_ms(offsets, size, repeat=9):
    ts = []
    for _ in range(repeat):
        o = offsets(); t = time.perf_counter(); list(pool.map(lambda x: os.pread(fd, size, int(x)), o, chunksize=8)); ts.append(time.perf_counter() - t)
    return float(np.median(ts) * 1e3)

pages = SIZE // PAGE
blocks = read_ms(lambda: rng.integers(0, pages, TOKENS // 16) * PAGE, PAGE)                                # 128 个对齐的整页
single = read_ms(lambda: rng.integers(0, pages, TOKENS) * PAGE + rng.integers(0, 16, TOKENS) * KV, KV, 5)  # 2,048 个零散的 token
os.close(fd); os.remove(path); os.rmdir(os.path.dirname(path))
RESULTS["ssd"] = dict(blocks_ms=blocks, single_ms=single, cold=cold, amplification=PAGE / KV)
print(f"拿到同样的 {TOKENS:,} 个 token{'' if cold else '（系统缓存没能关掉，数字偏乐观）'}：")
print(f"  16 个一块，每块正好一页：{blocks:6.2f} ms\n  逐个 token 零散读：{single:6.2f} ms（{single / blocks:.0f} 倍；每次搬的数据是需要的 {PAGE // KV} 倍）")
assert single > 3 * blocks

# %% [markdown]
# 数字因机器而异，但零散读总是慢得多。选块的粒度，是由硬盘的一页反推出来的。
#
# 这里是 Python 加线程，每次读都要经过 CPU。MiniMax-M4 用 GPU 直接发起读取，不需要 CPU 逐个处理。
#
# ## 5 · 把读盘的时间藏起来
#
# 就算每层只读 0.5 MB，也要等。按最直接的写法，每一层都是：先选块，再读盘，然后才能算注意力。MSA2 的做法是**提前两层选好**，读盘和前面层的计算同时进行。用一个小的排程模拟（各步耗时是假设值，单位毫秒）：

# %%
ATTN, MOE, IDX = 0.15, 0.35, 0.05

def schedule(m, io, layers=60):
    """m：提前几层选块。返回 (总耗时, 时间条)。计算、选块、读盘各占一条通道，通道内排队"""
    now, disk, aux, bars, after_attn = 0.0, 0.0, 0.0, [], {}
    for n in range(layers):
        if n < m or m == 0:                                     # 前 m 层没有更早的状态可用：选块挡在主路上
            s = now; e = s + IDX; bars.append(("idx", n, s, e)); now = e
        else:                                                   # 用第 n-m 层注意力之后、MoE 之前的状态选块
            s = max(after_attn[n - m], aux); e = aux = s + IDX; bars.append(("idx", n, s, e))
        s = max(e, disk); ready = disk = s + io; bars.append(("io", n, s, ready))
        s = max(now, ready); bars.append(("attn", n, s, s + ATTN)); after_attn[n] = s + ATTN
        bars.append(("moe", n, s + ATTN, s + ATTN + MOE)); now = s + ATTN + MOE
    return now, bars

ideal = 60 * (ATTN + MOE)
RESULTS["lookahead"] = {}
print("读一层要多久   ", *[f"提前 {m} 层" for m in range(4)], "   （每层平均耗时，毫秒；不读盘是 0.50）")
for io in (0.2, 0.4, 0.6):
    row = [schedule(m, io)[0] / 60 for m in range(4)]; RESULTS["lookahead"][str(io)] = row
    print(f"{io:>8.1f} ms     ", *[f"{v:>8.2f}" for v in row])

fig, axes = plt.subplots(2, 1, figsize=(7.4, 3.8), sharex=True)
for ax, m in zip(axes, (0, 2)):
    for kind, n, s, e in schedule(m, 0.4, 7)[1]:
        ax.broken_barh([(s, e - s)], ({"attn": 2, "moe": 2, "idx": 1, "io": 0}[kind] + 0.1, 0.8), color={"attn": "#F59E0B", "moe": "#FCD9A0", "idx": "#A78BFA", "io": "#2DD4BF"}[kind], ec="white")
    ax.set_yticks([0.5, 1.5, 2.5], ["SSD read", "indexer", "compute"]); ax.set_title(f"lookahead = {m} layers", fontsize=9, loc="left")
axes[1].set_xlabel("ms"); plt.tight_layout(); plt.show()
assert RESULTS["lookahead"]["0.4"][2] < 0.56 < RESULTS["lookahead"]["0.4"][0]

# %% [markdown]
# 提前一层，只多出一个 MoE 的时间可以用来读盘；提前两层，又多出完整的一层。所以 0.4 ms 这一行，提前一层还会露出一截，提前两层就几乎完全藏住了。
#
# 如果读一层比算一层还慢（最后一行），提前再多层也没用：硬盘本身成了瓶颈。
#
# ## 6 · 提前选，选得准吗？
#
# 两种偷懒的办法：
#
# - **抄答案**：直接用第 $n-2$ 层选中的块；
# - **提前问**：用第 $n-2$ 层的状态，但问题由第 $n$ 层**自己的索引器**来提。
#
# 用一个随机的小模型看区别：相邻层的隐藏状态很像（残差连接），但每层的索引器各有偏好。

# %%
def overlap(d=256, blocks=4096, k=128, layers=12, drift=0.35, own=0.8, trials=6):
    copy, ask = [], []
    for _ in range(trials):
        keys = rng.normal(size=(blocks, d)); base = rng.normal(size=(d, d)); x = [rng.normal(size=d)]
        for _ in range(layers - 1): x.append(x[-1] + drift * rng.normal(size=d))                       # 每层只改动一点
        idx = [base + own * rng.normal(size=(d, d)) for _ in range(layers)]                            # 每层自己的索引器：有共性，也有偏好
        top = lambda n, state: set(np.argpartition(-(keys @ (idx[n] @ state)), k)[:k])
        for n in range(2, layers):
            truth = top(n, x[n]); copy.append(len(truth & top(n - 2, x[n - 2])) / k); ask.append(len(truth & top(n, x[n - 2])) / k)
    return float(np.mean(copy)), float(np.mean(ask))

copy, ask = overlap(); RESULTS["overlap"] = dict(copy=copy, ask=ask)
print(f"抄第 n-2 层的答案：和正确选择重合 {copy:.0%}\n用自己的索引器提前问：重合 {ask:.0%}")
assert ask > copy + 0.1

# %% [markdown]
# 随机模型只说明机制。论文在真实模型上量到的（§3.3.2）：
#
# | | 与本层选择的重合 | 效果 |
# |---|---|---|
# | 抄前面层的选择 | 超过 60%（3.2 万历史） | 多键检索**几乎归零** |
# | 用本层索引器提前选 | 多数层超过 80% | 不重新训练：多键检索 81.8% → 70.2% |
# | 同上，再继续训练 | | 检索追平；12.8 万长度上达到 99.8% |
#
# 注意第一行：重合六成听起来不错，但漏掉的恰好是这一层独有的目标。平均值会骗人。
#
# ## 7 · 三家的取舍
#
# | | 历史放哪里 | 怎么拿回来 | 代价 |
# |---|---|---|---|
# | [DeepSeek-V4.1](https://arxiv.org/abs/2609.19969) | 全局 KV 在 SSD，滑窗在内存 | 请求开始时整段读回 | 滑窗丢失时是近似恢复 |
# | [MiniMax-M4](https://github.com/MiniMax-AI/MiniMax-M4) | 完整历史在本地或远端 SSD，索引留在显存 | 生成时按块取，提前两层 | 索引器要重新训练；取慢了就得等 |
# | [Kimi K3](https://arxiv.org/abs/2607.24653) | 显存放不下时写到内存；请求送回缓存所在的集群 | 下次使用前预取 | 会话绑定集群，故障时要重算 |
#
# 这些都是各家自述的设计，没有放在同一套负载上比较过。
#
# ## 练习
#
# 1. 把第 2 节的淘汰策略从 LRU 换成“先淘汰最长的会话”，曲线怎么变？谁受益，谁吃亏？
# 2. 第 2 节里把用户离开的时间拉长一倍，拐点往哪边移？
# 3. 第 5 节加上抖动：让读盘时间有 5% 的概率变成 5 倍，提前 1 层和 2 层的差别还小吗？

# %%
json.dump(RESULTS, open("results.json", "w"), ensure_ascii=False, indent=1)
print(f"全部完成，用时 {time.time()-T_START:.0f}s；结果已写入 results.json")
