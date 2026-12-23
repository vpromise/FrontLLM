"""English version of the episode 4 notebook: one MARKDOWN entry per text cell, CODE maps Chinese inside code cells."""

MARKDOWN = [
r"""
# Episode 4 · The Cache Moves to Disk: where history lives, and how it gets back in time

Companion to episode 4 of *Frontier LLMs, Dissected*. The previous episode squeezed the cache to a few hundred bytes per token. This one shows what that buys: **the entire history can leave GPU memory**. You will do six things yourself:

1. **Do the math**: for one agent request, how far apart are a cache hit and a miss?
2. **Simulate the hit rate**: with the same storage, fewer bytes per token means more hits, up to a knee;
3. **Tier by lifetime**: why did DeepSeek stop writing the sliding-window cache to SSD?
4. **Measure your own SSD**: why does MiniMax make 16 tokens fill exactly 4 KB?
5. **Schedule it**: choose what to read two layers early and the read time disappears;
6. **Is the early choice accurate?** Copying an earlier layer's answer versus asking early with your own indexer.

Runs in well under a minute on a laptop CPU; section 4 writes a 512 MB file to a temporary folder and deletes it afterwards.

> Sections 2, 3, 5 and 6 are **simulations** with stated assumptions, meant to show the pattern. Production numbers from the papers are marked separately.
""",
r"""
## 1 · What one hit saves

[Kimi K3 technical report](https://arxiv.org/abs/2607.24653), §5.4.3: in a deployment with 1M context, a typical coding request carries a 400K-token prefix and only 4K new tokens.
""",
r"""
## 2 · The hit rate is an S-curve

With the same storage, halving the bytes per token doubles how many tokens you can remember. What does that do to the hit rate? Simulate a batch of agent sessions: every step resends the full history; most gaps are tool calls of a few tens of seconds, a few are users leaving for hours. When the cache is full, evict the least recently used session (LRU).
""",
r"""
The curve is steepest in the middle, where a smaller cache immediately raises the hit rate. On the right it is flat: more compression wins almost no extra hits and may hurt model quality. Still, don't judge the plateau by the hit rate alone: going from 90% to 95% looks small, yet it halves the tokens that must be recomputed.

This is how [MiniMax Sparse Attention 2](https://arxiv.org/abs/2612.07395), Appendix A, sets its budget: find the knee from production traffic, then work backwards to the bytes per token and per layer. **The goal of compression is "enough", not "as small as possible".**

## 3 · Tier by lifetime

V4's persistent cache holds two kinds of things:

- **global KV**: one entry per token, useful whenever the user comes back;
- **sliding-window KV**: each layer needs only the last 128 tokens, but they are **uncompressed**, and every turn saves them at two positions (end of the prompt, end of the output).

The shorter each turn, the larger the share of the second kind:
""",
r"""
With 2K new tokens per turn, sliding-window KV already takes nearly half. That matches the production observation in the [V4.1 paper](https://arxiv.org/abs/2609.19969), §3.2.1.

And it is short-lived: once the conversation moves on, the window at the old position is useless. So V4.1 separates the two:

| | Where | How long | If it is lost |
|---|---|---|---|
| Global KV | SSD | at least 72 hours | recompute from scratch |
| Sliding-window KV | 10% of each machine's main memory | a few minutes | replay the last 128 tokens |

Dropping the sliding window saves nearly half, the global KV itself shrinks to 1/4, and together that is about 1/8.

## 4 · Why 16 tokens and 4 KB

So far the cache is read once, **when a request begins**. MiniMax goes further: history stays on the SSD **while generating every token**, and each layer reads only the selected blocks.

An SSD reads at least one page at a time, typically 4 KB. MSA2 stores 256 bytes of KV per token per layer, so 16 tokens fill exactly one page. Selecting single tokens instead would move a whole page to get 256 bytes. Measure it on your machine (each read fetches the cache of 2,048 tokens, exactly MSA2's per-layer budget):
""",
r"""
Numbers vary by machine, but scattered reads are always far slower. The selection granularity is derived from the disk's page.

This is Python with threads, so every read goes through the CPU. MiniMax-M4 issues reads directly from the GPU, with no per-read CPU work.

## 5 · Hiding the read time

Even at 0.5 MB per layer, reading means waiting. Done naively, every layer selects blocks, reads the disk, and only then computes attention. MSA2 **selects two layers early**, so reads overlap with the earlier layers' computation. A small scheduling simulation (step times are assumptions, in milliseconds):
""",
r"""
Looking one layer ahead leaves only one MoE block of time for reading; looking two layers ahead adds a full layer. So in the 0.4 ms row, one layer still leaves a stub exposed, while two layers hide it almost completely.

If reading a layer is slower than computing one (last row), looking further ahead does not help: the disk itself is the bottleneck.

## 6 · Is an early selection accurate?

Two shortcuts:

- **Copy the answer**: reuse the blocks selected by layer $n-2$;
- **Ask early**: take the state of layer $n-2$, but let layer $n$'s **own indexer** ask the question.

A small random model shows the difference: neighboring layers have similar hidden states (residual connections), but each layer's indexer has its own preferences.
""",
r"""
The random model only illustrates the mechanism. What the paper measured on real models (§3.3.2):

| | Overlap with this layer's own selection | Effect |
|---|---|---|
| Copy the earlier layer's selection | above 60% (32K history) | multi-key retrieval **collapses to nearly zero** |
| Select early with this layer's indexer | above 80% for most layers | without retraining: multi-key retrieval 81.8% → 70.2% |
| Same, with continued training | | retrieval catches up; 99.8% at 128K |

Look at the first row: 60% overlap sounds fine, but what is missed is exactly what only this layer needs. Averages can mislead.

## 7 · Three labs, three trade-offs

| | Where history lives | How it comes back | The cost |
|---|---|---|---|
| [DeepSeek-V4.1](https://arxiv.org/abs/2609.19969) | global KV on SSD, sliding window in main memory | read back in one piece when a request begins | approximate recovery when the window is lost |
| [MiniMax-M4](https://github.com/MiniMax-AI/MiniMax-M4) | full history on local or remote SSD, index in GPU memory | fetched block by block while generating, two layers early | the indexer needs further training; late reads mean waiting |
| [Kimi K3](https://arxiv.org/abs/2607.24653) | main memory once GPU memory is full; requests go back to the cluster holding their cache | prefetched before the next use | sessions are tied to a cluster; a failure means recomputing |

These are each lab's own descriptions; they have not been compared on the same workload.

## Exercises

1. In section 2, replace LRU with "evict the longest session first". How does the curve change? Who wins and who loses?
2. In section 2, double the time users stay away. Which way does the knee move?
3. In section 5, add jitter: give each read a 5% chance of taking 5 times as long. Is the difference between one and two layers ahead still small?
""",
]

CODE = {
 "# 视频里引用的实验数字都来自这里": "# every experimental number quoted in the video comes from here",
 "# 890 字节/token：V4.1-Flash 的全局 KV（第 3 集）": "# 890 bytes/token: V4.1-Flash's global KV (episode 3)",
 "没命中要算 {prefix + fresh:,} 个 token，命中只算 {fresh:,} 个：差 {RESULTS['request']['ratio']:.0f} 倍": "a miss computes {prefix + fresh:,} tokens, a hit only {fresh:,}: {RESULTS['request']['ratio']:.0f}x apart",
 "代价是把这段历史存下来：{RESULTS['request']['mb']:.0f} MB。若用 V3.2 的格式（约 46,800 字节/token）要 ": "the price is storing that history: {RESULTS['request']['mb']:.0f} MB. In V3.2's format (about 46,800 bytes/token) it would take ",
 "返回按时间排序的 [(时刻, 会话, 这一步之前的历史长度, 这一步新增)]": "events sorted by time: [(time, session, history length before this step, new tokens)]",
 "按 token 加权的前缀命中率。capacity：总共能记住多少 token": "token-weighted prefix hit rate; capacity: how many tokens fit in total",
 "# 假设：给这批会话 20 GB": "# assumption: 20 GB for these sessions",
 "# 每个 token 的全局 KV 字节数（第 0、3 集）": "# global KV bytes per token (episodes 0 and 3)",
 "：同样 {storage/1e9:.0f} GB 能记住 {k/1e6:7.1f} M token，命中率 {h:.0%}，要重算 {1 - h:.0%}": ": the same {storage/1e9:.0f} GB remembers {k/1e6:7.1f} M tokens, hit rate {h:.0%}, recompute {1 - h:.0%}",
 "存储无限大时：{RESULTS['hit']['ceiling']:.0%}（第一次出现的内容永远命不中）": "with unlimited storage: {RESULTS['hit']['ceiling']:.0%} (content seen for the first time can never hit)",
 "# 43 层 × 窗口 128 × 每条 576 字节（V4 的主 KV 格式）": "# 43 layers × window 128 × 576 bytes per entry (V4's main KV format)",
 "每轮新增 {new:>6,} token：全局 {new * v4_global/1e6:5.1f} MB，滑窗 {2 * swa_point/1e6:.1f} MB，滑窗占 ": "new per turn {new:>6,} tokens: global {new * v4_global/1e6:5.1f} MB, sliding window {2 * swa_point/1e6:.1f} MB, window share ",
 '"两次请求的间隔（模拟）：", "，".join(f"{m} 分钟内 {v:.0%}"': '"gap between requests (simulated):", ", ".join(f"within {m} min {v:.0%}"',
 "滑窗缓存丢了怎么办：精确恢复重算 {L * W:,} 个 token；有界重放只算 {W} 个（第 3 集）": "if the window cache is lost: exact recovery recomputes {L * W:,} tokens, bounded replay only {W} (episode 3)",
 "# MSA2：每层选 128 块 × 16 token = 2,048 token": "# MSA2: 128 blocks × 16 tokens = 2,048 tokens per layer",
 "# macOS 的 F_NOCACHE：绕过系统缓存，量到的才是硬盘": "# F_NOCACHE on macOS: bypass the system cache so we measure the disk",
 "# 128 个对齐的整页": "# 128 aligned full pages",
 "# 2,048 个零散的 token": "# 2,048 scattered tokens",
 "拿到同样的 {TOKENS:,} 个 token{'' if cold else '（系统缓存没能关掉，数字偏乐观）'}：": "fetching the same {TOKENS:,} tokens{'' if cold else ' (system cache still on, numbers are optimistic)'}:",
 "16 个一块，每块正好一页：": "blocks of 16, one page each: ",
 "逐个 token 零散读：": "scattered single tokens:     ",
 "（{single / blocks:.0f} 倍；每次搬的数据是需要的 {PAGE // KV} 倍）": " ({single / blocks:.0f}x slower; each read moves {PAGE // KV}x the data needed)",
 "m：提前几层选块。返回 (总耗时, 时间条)。计算、选块、读盘各占一条通道，通道内排队": "m: how many layers early we select. Returns (total time, bars). Compute, indexer and disk each have a lane and queue within it",
 "# 前 m 层没有更早的状态可用：选块挡在主路上": "# the first m layers have no earlier state: selection blocks the main lane",
 "# 用第 n-m 层注意力之后、MoE 之前的状态选块": "# select with the state after layer n-m's attention, before its MoE",
 '"读一层要多久   ", *[f"提前 {m} 层" for m in range(4)], "   （每层平均耗时，毫秒；不读盘是 0.50）"': '"read per layer ", *[f"{m} ahead " for m in range(4)], "   (average ms per layer; 0.50 without the disk)"',
 "# 每层只改动一点": "# each layer changes only a little",
 "# 每层自己的索引器：有共性，也有偏好": "# each layer's own indexer: shared part plus preferences",
 "抄第 n-2 层的答案：和正确选择重合 {copy:.0%}": "copy layer n-2's answer: overlap with the right selection {copy:.0%}",
 "用自己的索引器提前问：重合 {ask:.0%}": "ask early with its own indexer: overlap {ask:.0%}",
 "全部完成，用时 {time.time()-T_START:.0f}s；结果已写入 results.json": "Done in {time.time()-T_START:.0f}s; results written to results.json",
}
