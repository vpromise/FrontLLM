"""English version of the bonus notebook: one MARKDOWN entry per text cell, CODE maps Chinese inside code cells."""

MARKDOWN = [
r"""
# Bonus · Diffusion language models: not writing left to right

Companion to the bonus episode of *Frontier LLMs, Dissected*. Every model in the previous thirteen episodes is **autoregressive**: one token at a time, left to right. **Diffusion language models** write differently: start from a stretch that is all `[MASK]`, guess many positions at once at every step, and fill the blanks in gradually.

This episode walks through a few public papers: [LLaDA](https://arxiv.org/abs/2502.09992), trained from scratch; [Fast-dLLM](https://arxiv.org/abs/2505.22618), with its confidence threshold for parallel decoding; [Block Diffusion](https://arxiv.org/abs/2503.09573); and the deployed code models [Mercury](https://arxiv.org/abs/2506.17298) and [Seed Diffusion](https://arxiv.org/abs/2508.02193). You will do five things yourself:

1. **Watch one denoising run**: how a sequence of `[MASK]` turns into a sentence, step by step;
2. **The training objective**: why the loss is multiplied by $1/t$;
3. **Parallel decoding collides**: fill too much in one step and you write "New Diego";
4. **The confidence threshold**: only fill the positions you are sure of;
5. **Block diffusion**: left to right between blocks, parallel inside a block, and the KV cache works again.

Everything runs on a tiny toy whose probabilities can be computed exactly. No model is trained, and it finishes in a few seconds on a laptop CPU.

> These small experiments are here to **make the mechanisms described in the papers visible**. Every quality and speed figure is quoted from the original work, with the source named; there is no ranking of who is stronger.
""",
r"""
## 0 · A tiny language whose probabilities we know exactly

A sentence is made of 6 "place names". Each place name is two words, picked uniformly from six: San Diego, San Jose, San Francisco, New York, New Delhi, Los Angeles. So a sentence has 12 words and $6^6=46656$ possibilities.

Because every possible sentence can be listed, "the probability of each word in a blank, given the words already visible" can be computed **exactly** — the equivalent of a perfectly trained mask predictor. Every experiment below uses it; nothing is trained.
""",
r"""
## 1 · Watch one denoising run

LLaDA's generation process (§2.4 of the paper): start from all `[MASK]`; at every step the model predicts **all** blanks at once, then keeps only some of them and masks the rest again. Which ones are kept? LLaDA uses **low-confidence remasking**: the predictions the model is least sure of go back under the mask, and the most confident ones stay.

Below: 6 steps, 2 words per step.
""",
r"""
## 2 · The training objective: why multiply by 1/t

During training (equation 3 of LLaDA): draw a masking ratio $t\sim U(0,1)$, mask each word with probability $t$, and have the model guess the masked words:

$$\mathcal{L}=-\mathbb{E}_{t,\,x_0,\,x_t}\Big[\frac{1}{t}\sum_{i}\mathbf{1}[x_t^i=\text{M}]\log p_\theta(x_0^i\mid x_t)\Big]$$

The paper states that this loss is an **upper bound** on the negative log-likelihood, which makes it a proper generative model; the MaskGIT-style objective lacks the $1/t$ term and so loses its link to maximum likelihood.

Check it with the perfect predictor: the loss with $1/t$ should equal the true entropy of this tiny language; drop the $1/t$ and the numbers no longer match.
""",
r"""
With $1/t$, the loss lands on the true entropy (the predictor here is perfect, so the bound is tight; the small difference left is sampling noise). Without it, the value is only about sixty percent, and it is no longer a bound on the likelihood — however well the model learns, this number does not tell you how far it is from the true distribution.

## 3 · Parallel decoding collides

Diffusion models are fast because a single step fills several words. But the chosen positions each draw their word **independently** from their own predicted distribution (Fast-dLLM calls this the conditional independence assumption, §3.2 of the paper). If two strongly linked positions are filled in the same step, they can spell a place that doesn't exist, like "New Diego".

Fill all 12 words in 12, 6, 4, 3, 2 and 1 steps, and count how many generated sentences are valid. Two ways to choose positions: at random, and LLaDA's "most confident first".
""",
r"""
With random positions, the more you fill per step, the fewer valid sentences: one word per step is always valid, and all 12 in one step is almost always wrong.

"Most confident first" does much better, and its curve isn't monotonic: first words (San, New, Los) are more confident than second words, so it always fills first words first. Finishing in two steps happens to mean six first words in step one and six second words in step two — different place names don't affect each other, so every sentence is valid. Fill all 12 in a single step, though, and both words of each place name are drawn together, so they collide again.

## 4 · The confidence threshold: fill only what you're sure of

A fixed number of words per step is too rigid. Fast-dLLM's approach (§3.3 of the paper): at each step **fill every position whose confidence exceeds a threshold $\tau$**; if there are none, fill only the single most confident one. Fill a lot where the model is sure, go slowly where it isn't. The paper's default is $\tau=0.9$.
""",
r"""
The threshold is a dial:

- $\tau=0.1$: second words (confidence 1/6) pass too, so all 12 words are filled in step one, and nearly all are wrong;
- $\tau=0.2$: only first words pass. Six first words are filled in parallel in step one and six second words in step two, **valid in two steps** — the threshold found the positions that can safely go together;
- $\tau\ge0.5$: almost nothing passes, and it falls back to one word per step.

The paper gives the theory: when every chosen position is confident enough, parallel decoding gives the same result as decoding one at a time (§3.3, Theorem 1).

> In this toy every word is a real choice, and no position starts out ninety percent certain, so $\tau=0.9$ gives no speedup here. Real text has many nearly certain tokens — punctuation, the second half of a word, "York" after "New" — and those are exactly where the paper gets its speedup.

## 5 · Block diffusion: left to right between blocks

Pure diffusion has two engineering problems: attention is bidirectional, so the whole stretch is recomputed at every step and **the KV cache can't be used**; and the output length has to be fixed in advance. [Block Diffusion](https://arxiv.org/abs/2503.09573) compromises: cut the output into blocks, run **autoregressively between blocks** and diffusion within each block. Finished blocks never change, so their KV can be cached. Seed Diffusion's inference also uses block-level parallel sampling (§3 of the paper).

Below, a rough counting model compares three ways of writing on "sequential steps" (which set latency) and "tokens the network must process" (which set compute): a 512-token prompt, 256 output tokens, block size 32.
""",
r"""
Pure diffusion recomputes all 768 tokens at every step, hundreds of times the compute of autoregressive decoding. With blocks, the prefix is cached and compute drops by more than an order of magnitude, while filling several tokens per step needs fewer sequential steps than autoregressive decoding. Fast-dLLM adds an **approximate** block-wise KV cache for bidirectional models, together with the confidence threshold, and reports up to 27.6× higher throughput on LLaDA and Dream.

> This is counting, not a measurement: real speed also depends on batch size, hardware and implementation.

## 6 · Diffusion language models already deployed

| Model | Scale / use | What the paper reports |
|---|---|---|
| LLaDA 8B | trained from scratch, 2.3T tokens | in-context learning on par with its own autoregressive baselines; forward / reversed poem completion 51.8 / 45.6, close to each other |
| Mercury Coder Mini / Small | code | 1109 / 737 tokens/s on H100 |
| Seed Diffusion Preview | code | 2146 tokens/s on H20 |
| Fast-dLLM | training-free inference acceleration | up to 27.6× throughput on LLaDA and Dream |

The three speed figures use different hardware and benchmarks, so they **cannot be compared with each other**.

## 7 · Where the papers disagree

The field is young, and the papers reach noticeably different judgements. Here we only lay out what each one says:

- **Sampling**: LLaDA finds pure diffusion sampling best overall (Appendix B.4); Block Diffusion, Fast-dLLM and Seed Diffusion all keep left-to-right order between blocks, to use the cache and control latency.
- **The quality gap**: LLaDA reports parity with same-size autoregressive baselines, and Seed Diffusion and Mercury report competitive results on code; [DFlash](https://arxiv.org/abs/2602.06036) holds that current open diffusion models generally still trail autoregressive models in generation quality, and need many denoising steps to keep it. The papers differ in model size, task and evaluation.
- **A middle path**: DFlash uses a diffusion model as the **drafter** for speculative decoding, with a large autoregressive model verifying in one pass, so the output distribution is unchanged (covered in episode 10).
""",
r"""
## Exercise

1. **Add a dependency across place names**: for instance, forbid two neighbouring place names from being the same. Does "most confident first" keep its advantage in section 3?
2. **Swap the threshold for a factor**: Fast-dLLM also proposes controlling the degree of parallelism with a factor (the `factor` option in Algorithm 1). Implement it and compare its step count with the threshold.
3. **Block size**: change the block size in section 5 from 32 to 8 and to 128. How do sequential steps and compute change?
""",
]

CODE = {
 "# 视频里引用的实验数字都来自这里": "# every number quoted in the video comes from here",
 'print(f"可能的句子 {NP ** SLOTS} 种，每句 {L} 个词；真实的熵 = 6 × ln 6 = {SLOTS * math.log(NP):.3f} nats")':
 'print(f"{NP ** SLOTS} possible sentences, {L} words each; true entropy = 6 × ln 6 = {SLOTS * math.log(NP):.3f} nats")',
 '"""完美的掩码预测器：给定部分可见的序列 x（MASK 表示空位），返回每个位置上各个词的概率。\n    6 个地名彼此独立，所以逐个地名算：和已经看到的词相容的那几个地名，等概率。"""':
 '"""A perfect mask predictor: given a partly visible sequence x (MASK marks a blank), return each word\'s probability at every position.\n    The 6 place names are independent, so compute one place name at a time: the names consistent with the visible words, equally likely."""',
 "# 这个地名已经撞车（两个词都填了），没有空位要预测": "# this place name already collided (both words filled), nothing left to predict",
 "# 最有把握的先填（同分时随机）": "# most confident first (random among ties)",
 "# 随机挑位置": "# random positions",
 "# 被选中的位置各自独立地从预测分布里抽一个词": "# each chosen position draws a word independently from its predicted distribution",
 'print(f"第 {k + 1} 步：{text(x)}")': 'print(f"step {k + 1}: {text(x)}")',
 'print(f"真实的熵                {true_h:.3f} nats")': 'print(f"true entropy            {true_h:.3f} nats")',
 'print(f"带 1/t 的损失           {with_w:.3f} nats")': 'print(f"loss with 1/t           {with_w:.3f} nats")',
 'print(f"去掉 1/t 的损失         {without_w:.3f} nats")': 'print(f"loss without 1/t        {without_w:.3f} nats")',
 '''print(f"{s:2d} 步（每步 {L // s:2d} 个词）：合法比例  最有把握先填 {coll['confidence'][i]:6.1%}   随机挑 {coll['random'][i]:6.1%}")''':
 '''print(f"{s:2d} steps ({L // s:2d} words/step): valid  most confident first {coll['confidence'][i]:6.1%}   random {coll['random'][i]:6.1%}")''',
 'print(f"τ = {tau}：合法比例 {valid:6.1%}，平均 {steps:4.1f} 步（每步 {L / steps:.1f} 个词）")':
 'print(f"τ = {tau}: valid {valid:6.1%}, {steps:4.1f} steps on average ({L / steps:.1f} words/step)")',
 "# 双向注意力：每一步整段重算": "# bidirectional attention: recompute everything every step",
 "# 前缀已缓存：每步只算本块，块写完再存一次 KV": "# prefix cached: each step computes only this block, then its KV is stored once",
 '''print(f"每步 {per} 个词：  自回归 {ar['steps']:4d} 步 / {ar['tokens']:7,d} token   "''':
 '''print(f"{per} word(s)/step:  autoregressive {ar['steps']:4d} steps / {ar['tokens']:7,d} tokens   "''',
 '''f"纯扩散 {full['steps']:4d} 步 / {full['tokens']:7,d} token   分块扩散 {block['steps']:4d} 步 / {block['tokens']:7,d} token")''':
 '''f"pure diffusion {full['steps']:4d} steps / {full['tokens']:7,d} tokens   block diffusion {block['steps']:4d} steps / {block['tokens']:7,d} tokens")''',
 'print(f"总计 {time.time() - T_START:.0f} s")': 'print(f"Total {time.time() - T_START:.0f} s")',
 'print("已写入 results.json：" + "、".join(RESULTS))': 'print("Written to results.json: " + ", ".join(RESULTS))',
}
