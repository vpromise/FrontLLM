"""English text of ../notebook.py: one MARKDOWN entry per markdown cell, CODE maps the Chinese in code cells."""

MARKDOWN = [r"""
# Episode 2 · The Return of Linear Attention: a whiteboard that erases

Companion to episode 2 of *Frontier LLMs, Dissected*. You will do four things yourself:

1. **Do the math**: a KV cache grows with length, a linear attention state does not. How big is the difference?
2. **Build it**: write two kinds of linear attention from scratch, "add only" and "erase, then write" (gated Delta), and verify that step-by-step and parallel computation agree;
3. **Stress it**: a whiteboard has finite capacity. How many entries before it blurs?
4. **Mix it**: Kimi K3 and Qwen3.8 both use 3 linear layers for every global attention layer. Why keep that one layer?

Takes about 2 minutes on a laptop CPU.

> This is a **small teaching experiment**: 4-layer models, synthetic data, a single random seed. It shows the mechanism; it does not replace the large-model results in the papers.
""", r"""
## 1 · The math first: a cache that grows and a state that doesn't

Full attention keeps the key and value of every token, so its cache is $O(N)$. Linear attention keeps only a fixed-size matrix $S \in \mathbb{R}^{d_k \times d_v}$ per head.

[Kimi K3 technical report](https://arxiv.org/abs/2607.24653): of its 93 attention layers, 69 are KDA (linear) and 24 are Gated MLA (global). That is one global layer after every 3 linear ones, plus one more global layer at the end. Only the global layers have a cache that grows with length:
""", r"""
What we save is **storage**. What does it cost? A million tokens' worth of information has to squeeze into the same fixed-size matrix. Let's look at how it writes, how it forgets, and when it blurs.

## 2 · Three ways to write

Think of the state $S$ as a whiteboard. Each new token writes "key → value" onto it; to answer a question, read it out with $S^\top q$.

| Rule | Update | Intuition |
|---|---|---|
| Add only | $S \leftarrow S + k v^\top$ | write, never erase |
| Delta | $S \leftarrow S + \beta\, k\,(v - S^\top k)^\top$ | check what is already written under this key, add only the difference |
| Gated Delta | first $S \leftarrow \alpha S$, then Delta | one more knob: let everything fade |

The third is Gated DeltaNet ([Qwen3.8-Flash-Next](https://arxiv.org/abs/2608.30320), eqs. 1–4). [Kimi Delta Attention](https://arxiv.org/abs/2510.26692) refines $\alpha$ from one number per head to one number per channel.
""", r"""
Add-only smears the 5 values together. Delta erases the old value first, so what it reads back is exactly the latest one.

## 3 · How big is the whiteboard?

A whiteboard with $d_k = 64$ has only 64 mutually orthogonal directions. Write $n$ random keys, read each one back, and see whether we can recognise the right value among the $n$ candidates:
""", r"""
A fixed-size state cannot hold unlimited **exact** memories; in the end both rules blur.

Notice a cost that is easy to miss: past capacity, Delta **forgets faster** than add-only. Every new key it writes also erases old keys that point in a similar direction, so what remains is mostly the most recent content. "Can update" and "remembers a lot" trade off against each other, which is why the model learns β itself.

## 4 · Step by step = in parallel

A recurrence has to be computed one step at a time, and GPUs dislike that. Unrolling it gives a lower-triangular system of equations. Let the write error be $e_t = v_t - \tilde S_{t-1}^\top k_t$ and the retention from step $i$ to step $t$ be $\rho_{ti} = \prod_{j=i+1}^{t} \alpha_j$:

$$e_t + \sum_{i<t} \rho_{ti}\,\beta_i\,(k_t^\top k_i)\, e_i = v_t$$

One triangular solve gives the result for the whole segment. The training code from Kimi and Qwen cuts the sequence into small chunks, uses this idea to run in parallel inside a chunk, and passes the state between chunks.
""", r"""
### An aside: why Kimi K3 puts a floor under forgetting

The parallel form divides by the cumulative retention. That product keeps shrinking, so its reciprocal can overflow. K3 requires $\log\alpha > -5$ at every step (eq. 5), so within a chunk of 16 tokens the reciprocal never exceeds $e^{80}$. That just fits the range of BF16, and the whole chunk can run on the tensor cores:
""", r"""
## 5 · Training four small models

The task is "look up the latest value": a stream of "key = value" assignments, each key written twice on average, followed by a question about the **latest** value of some key, much like tracking variables in code. More keys means more pressure on capacity.

All four models have 4 layers, width 64 and 4 heads ($d_k = 16$ each). Only the mixing differs, and none uses position encoding (K3 is NoPE too):
""", r"""
Reading the chart:

- With few keys, **erase, then write** is clearly better than add-only;
- With many keys, every purely linear model collapses, because the state cannot hold them;
- Replacing just the **last layer** with global attention recovers most of the accuracy, with only 1/4 of the growing cache;
- A gap remains between the hybrid and full attention. The savings are not free.

## 6 · How fast is each generated token?

The cost of a state update does not depend on the length of the history; full attention has to read the entire cache. Here we time only the core operation of a single layer (CPU, numbers vary by machine):
""", r"""
At long context the core operation of one layer can differ by tens to over a hundred times (at short context the state update is actually slower), but the whole system gains far less: the hybrid still has 1/4 global layers, plus MLPs and other overhead. The Kimi Linear paper reports a decoding speedup of **up to about 6×** (at 1M context).

## 7 · Don't rely on one lab's conclusion

| Source | Finding | Conditions |
|---|---|---|
| [Kimi Linear](https://arxiv.org/abs/2510.26692) | the hybrid beats full attention in a fair comparison | 48B-A3B, trained from scratch, 3:1 |
| [Qwen3.8-Flash-Next](https://arxiv.org/abs/2608.30320), table 1 | the GDN hybrid wins 8 of 9 benchmarks | 25B-A3B, 32K context, trained from scratch |
| [GLM-5](https://arxiv.org/abs/2602.15763), table 5 | GDN scores 11.3 points lower on RULER@128K | 9B, **converted from a full-attention model**, 1:1 |

The first two trained from scratch. GLM converted an existing model, and tested exactly what section 3 shows a whiteboard is worst at: precise long-range retrieval. Each lab measured its own numbers.

## Exercises

1. Move the hybrid's global layer from last to first. How does accuracy change, and why?
2. Raise the per-head dimension from 16 to 32 (doubling the state). How far does the `delta` curve shift to the right?
3. Change the forget gate $\alpha$ to one value per channel (this is KDA). Which part of the parallel formula has to change?
4. When every key is written only once (`W = K`), is there still a gap between `add` and `delta`?
"""]

CODE = {
    "# 视频里引用的实验数字都来自这里": "# every experimental number quoted in the video comes from here",
    "# 23 个 (3 KDA + 1 MLA) 块，外加末尾 1 层 MLA": "# 23 blocks of (3 KDA + 1 MLA), plus 1 final MLA layer",
    "缓存会增长的层只占 {mla/(kda+mla):.0%}；同样的单层缓存大小下，长上下文的 KV Cache 省掉约 {kda/(kda+mla):.0%}": "only {mla/(kda+mla):.0%} of the layers have a growing cache; at equal cache size per layer, long context saves about {kda/(kda+mla):.0%} of the KV cache",
    "# 举例（假设的单层配置，两种层取相同的头数和维度）：96 个头、每头 dk = dv = 64、FP16": "# Example (an assumed layer config, same heads and dims for both kinds): 96 heads, dk = dv = 64 per head, FP16",
    "一层的状态：{state_bytes/1e6:.2f} MB，固定不变": "state of one layer: {state_bytes/1e6:.2f} MB, fixed",
    "一层的 KV：{kv_bytes(N)/1e6:>9,.1f} MB   = 状态的 {kv_bytes(N)/state_bytes:,.0f} 倍": "KV of one layer: {kv_bytes(N)/1e6:>9,.1f} MB   = {kv_bytes(N)/state_bytes:,.0f}x the state",
    "超过 {state_bytes/kv_bytes(1):.0f} 个 token，状态就比 KV 小": "beyond {state_bytes/kv_bytes(1):.0f} tokens, the state is smaller than the KV cache",
    "# 同一个键连续写 5 次不同的值，再读出来：应该得到最后一次的值": "# Write 5 different values under the same key, then read it back: we should get the last one",
    "与最新值的相对误差 {err:.1%}": "relative error against the latest value {err:.1%}",
    "写入条数": "pairs written",
    "[..., L, d]；log_a": "[..., L, d]; log_a",
    "逐步 vs 并行，最大差异 {gap:.1e}": "serial vs parallel, largest difference {gap:.1e}",
    "BF16 最大值 {bf16_max:.1e}": "BF16 maximum {bf16_max:.1e}",
    "# 每个键至少写一次": "# every key is written at least once",
    "# 写入门 β 与遗忘门 α": "# write gate β and forget gate α",
    "# 4–128 个键，混着练": "# 4–128 keys, mixed during training",
    "'键的数量':>10": "'keys':>10",
    "历史 {N:>7,} token   全注意力 {full_ms:7.3f} ms   状态更新 {linear_ms:.3f} ms": "history {N:>7,} tokens   full attention {full_ms:7.3f} ms   state update {linear_ms:.3f} ms",
    "全部完成，用时 {time.time()-T_START:.0f}s；结果已写入 results.json": "All done in {time.time()-T_START:.0f}s; results written to results.json",
}
