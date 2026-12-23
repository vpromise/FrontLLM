"""English text of ../notebook.py: one MARKDOWN entry per markdown cell, CODE maps the Chinese in code cells."""

MARKDOWN = [r"""
# Episode 1 · Sparse Attention: read only what matters

Companion to episode 1 of *Frontier LLMs, Dissected*. You will do three things yourself:

1. **Do the math**: use the formula from the MiniMax paper to reproduce "attention compute drops 28.4× at 1M context";
2. **Build it**: write the indexer of DeepSeek Sparse Attention (DSA) from scratch and take it through both stages, warm-up and sparse training;
3. **Compare it**: against a sliding window, random selection, ideal selection (an oracle) and block selection, to see its strengths and its costs.

Takes about 1 minute on a laptop CPU; a GPU or Apple silicon is used automatically.

> This is a **small teaching experiment**: one attention layer, synthetic data. It shows the mechanism; it does not replace the large-model results in the papers.
""", r"""
## 1 · The math first: what makes long context expensive

Let $H_q$ be the number of query heads, $H_{kv}$ the number of KV heads, $d_h$ the head dimension and $N$ the sequence length. Eq. (12) of [MiniMax Sparse Attention](https://arxiv.org/abs/2606.13392) gives the causal attention FLOPs for the whole sequence ($kB_k$ is the total number of selected tokens):

$$F_{\text{dense}} = 2 H_q d_h N^2 \qquad F_{\text{sparse}} = \underbrace{H_{kv}\, d_{idx} N^2}_{\text{indexer}} + \underbrace{4 H_q d_h N \cdot kB_k}_{\text{attention on selected tokens only}}$$

Note that the indexer is still $O(N^2)$, just with a **much smaller constant** (fewer heads, fewer dimensions, lower precision). Sparse attention does not remove the quadratic term; it makes it cheaper.
""", r"""
## 2 · A minimal long-context task: searching through notes

The context is $L$ "notes", each one a random code (the key) plus a value. A query gives a **noisy key** and asks for the matching value.
The answer can be anywhere in the context, so "only look at the latest" is bound to fail. That is the essential difficulty of long-context retrieval.
""", r"""
## 3 · The model: ordinary attention plus a lightning indexer

The index score of [DSA](https://arxiv.org/abs/2512.02556) (eq. 1 in the paper):

$$I_{t,s}=\sum_{j=1}^{H^I} w^I_{t,j}\cdot \mathrm{ReLU}\!\left(q^I_{t,j}\cdot k^I_s\right)$$

Three key design choices, numbered in the code:

- **①** The indexer is tiny: 2 heads of 8 dims each, while the main attention has 4 heads of 16 dims;
- **②** The indexer's inputs are `detach`ed: it learns only from the KL loss and does not disturb the backbone;
- **③** The KL teacher is the main attention's own distribution (averaged over heads), also `detach`ed.
""", r"""
## 4 · Attention is already concentrated

After training, let's see how many tokens each query's attention really concentrates on.
""", r"""
So the real question is not "can we look at only a small part" but **how do we know which small part to look at, without computing full attention first?**

## 5 · Stage one: warming up the indexer

The backbone is frozen and attention stays dense; only the indexer trains, learning to imitate the main attention. DeepSeek-V3.2 used 1,000 steps; 300 are enough here.
""", r"""
Reading the same 32 tokens, the sliding window and random selection are not far from guessing, while the indexer comes close to dense attention.

Now compare with the oracle, which selects using the true attention: at small k the indexer falls clearly behind. It has only 8 dimensions and makes ranking errors, and **k is the margin left for those errors**. DeepSeek-V3.2 uses k = 2048 on 128K training sequences.

## 6 · Stage two: sparse training, and what happens without warm-up
""", r"""
**An honest observation**: on this small task, a cold start also catches up most of the way in the end. The value of warm-up is that accuracy **barely drops at the moment of switching**, which matters a great deal for a large model that is already trained.
The Qwen report ([2608.30320](https://arxiv.org/abs/2608.30320)) saw something similar: switching the indexer on right after dense distillation hurts performance noticeably, and it takes further joint training to recover.

## 7 · Select by token, or by block?

GPUs like contiguous memory. MiniMax's MSA still scores every token, then takes the maximum within each block and selects blocks of 128 tokens. Qwen's QSA first pools the keys of 4 tokens into a micro-block and then scores it, so scoring work also drops to 1/4. With the budget fixed at 64 tokens, we vary the block size:
""", r"""
Our notes are unrelated and the answers are scattered, so this is the **worst case for block selection**: the bigger the block, the more of the budget goes to tokens that are just along for the ride.
Real text has locality (related sentences tend to sit together), so the loss is much smaller, and in return memory access becomes more regular. It is a trade: accuracy for hardware efficiency.

## 8 · As context grows, is a fixed k still enough?
""", r"""
The longer the context, the more distractors there are, and the easier it is for an 8-dim indexer to rank them wrongly. When you read that "sparse attention is lossless", ask: at what context length, and on which task?

## 9 · Is it really faster? Timing one decoding step

So far we "simulated" sparsity with a mask. Here we actually gather only k KV entries and time the attention for a single token on the CPU.
""", r"""
Timings vary by machine, so look at the trend: the longer the context, the bigger the gap. At short context, the fixed cost of indexing and top-k eats most of the gain.

## 10 · Exercises

1. **IndexShare**: give the model two layers and let layer 2 reuse layer 1's top-k. How much accuracy is lost? GLM-5.2 shares one indexer across every 4 layers, while the Qwen report found that sharing the index falls below its full-attention baseline. Whom do your results support?
2. Change the indexer dimension `DI` from 8 to 16 and 32, and plot the k needed to reach 95% accuracy.
3. Remove the `detach` at ② and watch how the main task loss changes.
4. Give the notes locality (for example, each fact spans 4 consecutive tokens) and redo section 7. Is block selection still at a disadvantage?

## References

- DeepSeek-V3.2 (DSA): [arXiv 2512.02556](https://arxiv.org/abs/2512.02556)　·　DeepSeek-V4 (CSA/HCA): [2606.19348](https://arxiv.org/abs/2606.19348)
- MiniMax Sparse Attention: [2606.13392](https://arxiv.org/abs/2606.13392)　·　MSA2: [2612.07395](https://arxiv.org/abs/2612.07395)
- Qwen3.8-Next (QSA): [2608.30320](https://arxiv.org/abs/2608.30320)　·　IndexCache / IndexShare: [2603.12201](https://arxiv.org/abs/2603.12201)
""".replace("　", " ")]

CODE = {
    "# 视频里引用的实验数字都来自这里": "# every experimental number quoted in the video comes from here",
    "# 论文 109B 实验模型：选 16 个块，每块 128 个 token": "# the paper's 109B experimental model: select 16 blocks of 128 tokens",
    "# 平均到每个 token（整段除以 N）": "# averaged per token (whole sequence divided by N)",
    "# 与论文公布的 28.4x 一致": "# matches the 28.4x reported in the paper",
    "1M 时，稀疏方案里索引器自己占了 {RESULTS['index_share_1m']:.0%} 的计算量：这正是 IndexShare、QSA 的池化索引要解决的问题": "At 1M, the indexer itself takes {RESULTS['index_share_1m']:.0%} of the sparse compute: exactly what IndexShare and QSA's pooled index set out to fix",
    "# 键的维度；值的种类（瞎猜正确率 1/32 ≈ 3%）": "# key dimension; number of values (guessing scores 1/32 ≈ 3%)",
    "# 每个查询问哪条笔记": "# which note each query asks about",
    "# 密集注意力的分布：用作 oracle 和评估": "# the dense attention distribution, used for the oracle and for evaluation",
    "# 选谁？每种 mode 只是换一个打分方式": "# Whom to select? Each mode only changes how tokens are scored",
    "# dense / warmup：全部保留": "# dense / warmup: keep everything",
    "# block>1 时按块选（MSA：块分 = 块内最大值）": "# block>1 selects by block (MSA: block score = maximum inside the block)",
    "# 选中的 token 覆盖了多少注意力质量": "# how much attention mass the selected tokens cover",
    "# 预热：只训练索引器": "# warm-up: train the indexer only",
    "# 长度课程：先短后长，否则检索能力很难从零出现": "# length curriculum, short first: otherwise retrieval rarely emerges from scratch",
    "密集注意力：准确率 {acc_dense:.1%}（训练 {time.time()-t0:.0f}s）": "dense attention: accuracy {acc_dense:.1%} (trained in {time.time()-t0:.0f}s)",
    "# 视频里画的那一条真实注意力": "# the real attention row drawn in the video",
    "前 32 个 token（6%）覆盖了 {cum[31]:.0%} 的注意力": "the top 32 tokens (6%) cover {cum[31]:.0%} of the attention",
    "KL：{log_w": "KL: {log_w",
    "k=32 时：": "at k=32:",
    "块大小 {b:>2} × {64//b:>2} 块 = 64 token   准确率 {a:.1%}": "block size {b:>2} × {64//b:>2} blocks = 64 tokens   accuracy {a:.1%}",
    "# 索引器：一次小的矩阵乘 + top-k": "# indexer: one small matrix product + top-k",
    "# 取中位数": "# median",
    "全部完成，用时 {time.time()-T_START:.0f}s；结果已写入 results.json": "All done in {time.time()-T_START:.0f}s; results written to results.json",
}
