"""English version of the episode 3 notebook: one MARKDOWN entry per text cell, CODE maps Chinese inside code cells."""

MARKDOWN = [
r"""
# Episode 3 · Extreme KV Cache Compression: where you can cut, and where you can't

Companion to episode 3 of *Frontier LLMs, Dissected*. DeepSeek-V4.1-Flash squeezes the global KV cache to 890 bytes per token, about a quarter of V4-Flash. You will do five things yourself:

1. **Split the bill**: where does that factor of four come from? One dimension actually got **more expensive**;
2. **Build a 4-bit format**: E2M1 plus one scale per 16 channels, and see where the error comes from;
3. **Stress test**: compress the same small model's cache by merging tokens, sharing across layers, or using 4 bits. Which breaks first?
4. **Causal encoder-decoder**: run only half the layers during prefill and check that the output is **bit-identical**;
5. **Bounded replay**: the sliding-window cache is gone and you replay only a short stretch. How large is the error?

Runs in about 3 minutes on a laptop CPU.

> These are **teaching experiments**: 4-layer models, synthetic data, a single random seed. They illustrate mechanisms and do not replace the papers' large-scale results.
""",
r"""
## 1 · Split the bill: where the factor of four comes from

Cache size is a **product** of three dimensions:

$$\text{bytes per token} = \underbrace{\text{bytes per entry}}_{\text{precision}} \times \underbrace{\frac{1}{\text{tokens per entry}}}_{\text{sequence}} \times \underbrace{\text{layers that store}}_{\text{layers}}$$

Configurations come from [V4](https://arxiv.org/abs/2606.19348) §4.2.1 and [V4.1-Flash](https://arxiv.org/abs/2609.19969) §2.3 and §4.2.1. V4's 64-dim RoPE part follows V3 and is an assumption; the paper only says "roughly 1/4" and gives no absolute byte count for V4.
""",
r"""
Note that the `sequence` line is **below 1**: V4 merged 4 tokens into one entry, V4.1 steps back to 2, and its decoder does not merge at all. That means more entries, more than paid for by the "layers" dimension.

Why step back? The small models in section 3 suggest an answer.

## 2 · Build your own 4-bit format

V4.1 uses E2M1: 1 sign bit, 2 exponent bits, 1 mantissa bit, so only 8 absolute values. Every 16 channels share one scale (1 byte, E4M3), for an average of 4.5 bits per number.
""",
r"""
With one scale for the whole entry, a single outlier channel makes the levels coarse for everyone else. With groups of 16, an outlier only hurts its own group: 31 extra bytes cut the error by more than half.

Floating-point levels are denser near 0, and most channel values are small, so at the same 4 bits E2M1 has a lower error than evenly spaced INT4.

V4.1 also applies **quantization-aware training** (QAT) during post-training: the forward pass uses 4-bit values, the backward pass pretends no quantization happened. The small models below do the same.

## 3 · Stress test: which breaks first?

The task is a phone book: the context holds 64 "key → value" pairs, then a few random keys are asked. Each pair is one token, and the tokens are **completely unrelated**, the worst case for merging.

The model has 4 layers, each using a 64-dim KV latent. `plan` says how each layer stores it:

- `1`: store its own, one entry per token; `2` / `4`: store its own, one entry per 2 / 4 tokens;
- `None`: store nothing and read the nearest stored cache below (Reuse in the paper; this small model has no sparse selection, so Reindex and Reuse are the same thing here).

Only the questions run from bottom to top; the context is there just to produce the cache.
""",
r"""
How to read this:

- **At the same 64 bytes**, sharing across layers loses almost nothing, while merging 4 into 1 drops to about thirty percent. The intuition: every layer looks at the same tokens and only the question changes, while the tokens here have nothing to do with each other and interfere once forced into one entry;
- merging in both the encoder and the decoder costs more than ten points; leaving the decoder's copy **unmerged** brings the score back. That is exactly what V4.1 chose;
- 4 bits are almost free on this task.

Be careful with these points:

- Training is fixed at 1000 steps. Train "merge 4" for 3000 steps and we measured about 72% (that run is not included here), so "much harder to learn" is more accurate than "impossible";
- neighboring tokens in natural language are quite redundant, so merging costs less there than here;
- a phone book needs one look. For tasks that chain several lookups across layers, sharing may not be this cheap; that is not tested here.

## 4 · Causal encoder-decoder: prefill runs only half

Look at `plan=[2, None, 1, None]` in `V4.1 style`: layer 3's cache is projected from the **output of layer 2**, and no later layer needs the context's hidden states. So while reading the input, the context can stop after two layers:
""",
r"""
This is not an approximation. The output is **bit-identical**: nobody was reading the half we skipped.

Real models have one more complication: every layer also has **sliding-window attention**, whose cache still comes from that layer's own hidden states, and the decoder needs it too. V4.1 lets only the last `n_win` input tokens continue through the decoder, which is the second term in the formula above (a window of 128 and 40 layers are the configuration in §4.2.1 of the paper).

## 5 · Bounded replay: when the sliding-window cache is gone

Layer $L$'s sliding-window cache depends on a window of layer $L-1$, and so on down. Exact recovery means replaying about $L \times n_{win}$ tokens. V4.1 replays only the last $n_{win}$ and accepts an approximation. Let's measure the error on a small, **randomly initialized** sliding-window network:
""",
r"""
Exact recovery needs $L$ windows; replaying one window leaves an error. A random network is a pessimistic case: a trained model's effective receptive field is usually far smaller than the theoretical one. The paper reports that the approximation has little effect on response quality, and **simulates the same replay** during post-training so the model adapts. It also admits that untested edge cases may still degrade.

## 6 · Look beyond the savings

| Claim | Basis | Keep in mind |
|---|---|---|
| 890 bytes of global KV, about 1/4 of V4-Flash | [V4.1 paper](https://arxiv.org/abs/2609.19969) abstract; recomputed in section 1 | excludes sliding-window KV |
| 8B active parameters in prefill, 16B in decode | same paper | the last stretch must be replayed for the sliding window |
| Base model comparable to V4-Pro | same paper, self-reported | the backbone and data changed too; compression alone cannot take the credit |
| Persistent cache down to about 1/8 | same paper, §3.2 | about half of that comes from no longer saving sliding-window KV; see the next episode |

Not every idea is new: sharing across layers, with the upper half reading the lower half's cache, comes from [YOCO](https://arxiv.org/abs/2405.05254); the 4-bit format follows NVFP4. V4.1's contribution is training them together in one large model.

## Exercises

1. Swap the two copies in `V4.1 style`: no merging in the encoder, pairs in the decoder (`plan=[1, None, 2, None]`). How does the score change, and why?
2. Make every two neighboring tokens carry the same value (add redundancy). Does `merge 2` still lose points?
3. Train `merge 4` for 3000 or 10000 steps. Does it ever fully catch up?
4. Train without quantization and switch to 4 bits afterwards (set `net.bits` to 4). Does the score drop on this task?
""",
]

CODE = {
 "# 视频里引用的实验数字都来自这里": "# every experimental number quoted in the video comes from here",
 "# 索引键：128 维 MXFP4，两代相同": "# index key: 128-dim MXFP4, same in both generations",
 "# V4 的一条：主 KV 以 FP8 为主": "# one V4 entry: main KV mostly FP8",
 "# V4.1 的一条：主 KV 用 4 比特，每 16 个通道带 1 字节缩放": "# one V4.1 entry: 4-bit main KV, 1 scale byte per 16 channels",
 "# V4-Flash：21 层 CSA，4 个 token 合一条": "# V4-Flash: 21 CSA layers, 4 tokens per entry",
 "# 外加 20 层 HCA，128 个 token 合一条": "# plus 20 HCA layers, 128 tokens per entry",
 "# V4.1：编码器 3 层在存（2 合 1），解码器 1 层在存（不合并）": "# V4.1: 3 encoder layers store (2 to 1), 1 decoder layer stores (unmerged)",
 "# 论文摘要：890 bytes per token": "# paper abstract: 890 bytes per token",
 "{'乘起来':>10}": "{'product':>12}",
 "   （V4-Flash ≈ {v4:,.0f} B -> V4.1-Flash {v41:.0f} B）": "   (V4-Flash ≈ {v4:,.0f} B -> V4.1-Flash {v41:.0f} B)",
 "# E2M1 能表示的全部绝对值": "# every absolute value E2M1 can represent",
 "# 每组的最大值对齐到 6（这里的缩放系数没有再取整）": "# align each group's maximum to 6 (the scale itself is not rounded here)",
 "# 模拟 512 维的 KV 潜变量：多数通道温和，少数通道特别大（真实模型里常见的离群通道）": "# a simulated 512-dim KV latent: most channels are mild, a few are very large (outlier channels are common in real models)",
 "每组通道数  ": "channels/group", "字节数      ": "bytes         ", "E2M1 误差   ": "E2M1 error    ", "INT4 误差   ": "INT4 error    ",
 "# 上下文的隐藏状态 -> 这一层要存的缓存": "# context hidden states -> the cache this layer stores",
 "# 每 m 个 token 按学到的权重（逐通道）合成一条": "# merge every m tokens with learned per-channel weights",
 "# 量化感知训练：前向量化，反向直通": "# QAT: quantize forward, straight-through backward",
 "# 最后一个还要存缓存的层": "# the last layer that still stores a cache",
 "# 上下文实际走过几层": "# how many layers the context actually runs through",
 "# 一条缓存要等它的最后一个 token 出现才可见": "# an entry becomes visible only after its last token",
 "# 名字: 每层怎么存、几比特": "# name: how each layer stores, how many bits",
 "# 编码器 2 合 1；解码器不合并；都跨层共用；4 比特": "# encoder 2 to 1; decoder unmerged; both shared across layers; 4-bit",
 "答对 {a:6.1%}": "correct {a:6.1%}",
 "上下文走过的层数：{a} -> {b}；输出最大差异 ": "layers the context runs through: {a} -> {b}; largest output difference ",
 "# 论文 2.2 节：": "# paper, section 2.2: ",
 "新输入 {N:>7,} token：计算量是原来的 ": "new input {N:>7,} tokens: compute relative to full prefill ",
 "# 每个 token 只看最近 W 个": "# each token sees only the latest W",
 "重放 {r} × 窗口 = {r * W:>3} token：最后一个 token 的状态误差 ": "replay {r} × window = {r * W:>3} tokens: state error of the last token ",
 "全部完成，用时 {time.time()-T_START:.0f}s；结果已写入 results.json": "Done in {time.time()-T_START:.0f}s; results written to results.json",
}
