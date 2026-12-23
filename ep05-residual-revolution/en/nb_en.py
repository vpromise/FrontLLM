"""English version of the episode 5 notebook: one MARKDOWN entry per text cell, CODE maps Chinese inside code cells."""

MARKDOWN = [
r"""
# Episode 5 · Residuals, Reinvented: the line nobody touched for ten years

Companion to episode 5 of *Frontier LLMs, Dissected*. In 2026 three labs changed the same thing, almost at once — the residual connection we have used since 2015. You will do six things yourself:

1. **See the dilution**: stack PreNorm 60 layers deep; how much of what layer 1 wrote is left?
2. **Widen**: turn one residual stream into four; even the laziest version (AltUp) gives every layer room;
3. **Compound explosion**: why does training with Hyper-Connections break? Multiply 60 layers and look;
4. **Sinkhorn-Knopp**: 20 rounds twist a matrix into a doubly stochastic one, and the gain falls from thousands back to about 1 — this is mHC;
5. **Depth as a sequence**: AttnRes runs a softmax over every earlier layer with one pseudo-query; look at the weights it learns;
6. **Count the bytes**: 3d for a standard residual, 34d for mHC, 5.5d for Block AttnRes — where those numbers come from.

Runs in about two minutes on a laptop CPU.

> These small experiments are here to **make the mechanisms in the papers visible**, not to decide which one is best. Every reported effect is quoted from the original work, with the source named.
""",
r"""
## 1 · PreNorm dilution

Every Transformer layer today is written like this:

$$h_{l+1} = h_l + f_l(\mathrm{Norm}(h_l))$$

Unrolled, $h_L$ is an **equally weighted sum** of every layer's output, each with coefficient 1. The trouble is that $f_l$ reads a **normalized** input: it sees the direction, not the length. As depth grows $\|h_l\|$ keeps rising, so what was written early takes up a smaller and smaller share in the eyes of later layers.

[Attention Residuals](https://arxiv.org/abs/2603.15031) §1 calls this **PreNorm dilution**. Let's measure it: every layer writes one unit-length vector in a random direction; watch what fraction layer 1's share is left.
""",
r"""
With random directions $\|h\|$ grows as $\sqrt{L}$; in a real model the layer outputs are not independent, and the papers measure growth that is close to **linear** (AttnRes figure 5b). Either way the conclusion is the same: **deeper layers must write louder and louder to be heard**.

That brings the other effect the AttnRes paper records: the baseline's gradients pile up in the earliest layers, very unevenly across depth.

## 2 · Widening: one stream becomes four

The first family of fixes **widens the residual stream**. Instead of one $d$-dimensional vector between layers, carry $n_r$ of them:

$$R^{(l)} \in \mathbb{R}^{n_r \times d}$$

The laziest version ([Qwen3.8-Next](https://github.com/QwenLM/Qwen3.8-Next) §2.2 calls it a simplified AltUp): read a fixed weighted sum of the branches, and write into **just one** of them, taking turns by depth:

$$x^{(l)} = \sum_i h_i R^{(l)}_i, \qquad R^{(l+1)}_i = R^{(l)}_i + \mathbb{1}[i = l \bmod n_r]\, y^{(l)}$$

Now each branch only accumulates $L/n_r$ layers, so dilution is $n_r$ times slower. The price is moving $n_r$ times as much residual data — and not a single extra matrix multiply.
""",
r"""
More branches keep early information alive longer. Qwen reports that this step alone (no new matrix multiply at all) lowered the training loss of a 25B-A3B MoE model on 400B tokens by roughly 0.01 (§2.2).

The next question: should the read and the write be learned too? The three labs gave three answers.

## 3 · Hyper-Connections: add read/write matrices and training breaks

[Hyper-Connections](https://arxiv.org/abs/2409.19606) replaces that fixed read and write with three learnable maps: an input map $A_l \in \mathbb{R}^{1 \times n}$, a residual map $B_l \in \mathbb{R}^{n \times n}$, and an output map $C_l \in \mathbb{R}^{n \times 1}$:

$$X_{l+1} = B_l X_l + C_l\, \mathcal{F}_l(A_l X_l)$$

$B_l$ is the dangerous one: it re-mixes the branches at **every single layer**. So after 60 layers, how much is a signal amplified? Multiply the matrices together and find out.

The [mHC paper](https://arxiv.org/abs/2512.24880) §3 calls the metric the **Amax Gain Magnitude**: the largest absolute row sum of the composite map $\prod_l B_l$ (forward amplification), and the largest absolute column sum (backward).
""",
r"""
Any single layer looks harmless: row sums between about 1.2 and 2. But exponents accumulate — a little more drift per layer, and 60 layers of multiplication are orders of magnitude apart. The mHC dashed line stays pinned to 1 no matter how large the perturbation.

(The per-layer drift here is an **assumed** random perturbation, used to make the compounding visible; in a real model $B_l$ is trained.)

The papers measure the same thing: on a 27B model, HC's Amax Gain Magnitude **peaks at 3000**, and the loss spikes around step 12k; mHC's composite gain reaches about **1.6**, three orders of magnitude smaller ([mHC](https://arxiv.org/abs/2512.24880) §3, §5.4).

## 4 · Why a doubly stochastic matrix holds steady

mHC constrains $B_l$ to the set of **doubly stochastic matrices** (non-negative, rows and columns both summing to 1) — the Birkhoff polytope $\mathcal{M}$. Three properties line up with three needs:

| Property | What it buys |
|---|---|
| Spectral norm $\|B\|_2 \le 1$ | one step cannot amplify (non-expansive) |
| $\mathcal{M}$ is closed under multiplication | stack any depth, the composite stays in $\mathcal{M}$ |
| row sums = column sums = 1 | forward signal gain and backward gradient gain are both 1 |

How do you turn an arbitrary matrix into a doubly stochastic one? **Sinkhorn-Knopp**: exponentiate for non-negativity, then normalize by row and by column, over and over. A real implementation must cut the iterations short; V4 uses 20.
""",
r"""
The error falls exponentially with the iteration count. After 20 rounds the row and column sums are correct to several decimals — which is why the paper's composite gain only drifts to 1.6 rather than returning to exactly 1.

Two more details keep it stable: the input map $A_l$ and the output map $C_l$ are squeezed through a Sigmoid to stay non-negative and bounded, so signals cannot cancel; and all three maps are split into a **static plus a dynamic** part, the dynamic part predicted from the current input ([mHC](https://arxiv.org/abs/2512.24880) §4.1).

**The effect** (27B, zero-shot average, mHC table 4): baseline 54.3 → HC 56.3 → mHC 57.6. The engineering cost: with fused kernels, selective recomputation and a reworked DualPipe schedule, it comes to just **6.7%** of the 1F1B pipeline stage (§3.4.2 / V4 §3.4.2).

## 5 · The other road: treat depth as a sequence

Kimi's idea is completely different. They noticed a duality:

- **Along time**, the Transformer stopped doing the RNN thing — squeezing the past into one state — long ago. It uses attention, so every position picks which history to look at;
- **Along depth**, we are still using residual connections, accumulating every earlier layer's output into one state with equal weights. Isn't that an RNN?

Hence [Attention Residuals](https://arxiv.org/abs/2603.15031): give every layer a learnable **pseudo-query** $q_l = w_l$, run softmax attention over every earlier layer's output, and let it choose what to read:

$$\alpha_{i \to l} = \frac{\phi(q_l, k_i)}{\sum_j \phi(q_l, k_j)}, \qquad h_l = \sum_{i<l} \alpha_{i \to l} \cdot v_i, \qquad \phi(q,k) = \exp\big(q^\top \mathrm{RMSNorm}(k)\big)$$

where $k_i = v_i = f_i(h_i)$, and the $i = 0$ term is the token embedding. Note the RMSNorm: without it, layers with large outputs would win the weights on volume alone.

Let's run a 16-layer toy model and see what it learns. The task has to carry a **dependency along depth** to mean anything: given a starting point and 4 actions, each a permutation table, you have to walk them one at a time to know where you land.
""",
r"""
The weights are not uniform, though the margin is modest — in this 16-layer toy model the heaviest term per layer is about 1.8 times the equal-weight baseline. It is picking, but the task is shallow, so there is not much to pick between.

What the papers see in real language models is richer ([AttnRes](https://arxiv.org/abs/2603.15031) figure 8): a **dominant diagonal** (the most-read source is the layer right before), the **embedding's weight never going to zero** (especially before attention layers), and **off-diagonal bright spots** — skip connections it grew on its own. There is specialization too: inputs before attention layers read broadly, while those before MLPs lean on what is close.

## 6 · Full or Block: counting the bytes

Full AttnRes has to keep **every** layer's output alive, so memory and pipeline communication are both $O(Ld)$. Block AttnRes splits the $L$ layers into $N$ blocks, sums each block into one representative, and attends only across blocks — which brings it down to $O(Nd)$.
""",
r"""
Most of mHC's $34d$ is that $n \times n$ mixing in $B_l$: every layer reads and writes the whole widened stream. Block AttnRes needs only $5.5d$, because the one cross-block attention is **amortized** over the 16 layers inside the block.

This also explains V4.1's **Single-Pass mHC** ([V4.1-Flash](https://arxiv.org/abs/2609.19969) §2.4.1): the three original kernels have data dependencies, so they run in sequence and the residual stream is read twice. Shifting the input-mixing coefficients **one block later** (each block uses the $A_{l-1}$ the previous one produced) breaks the dependency, so everything fuses into a single Mega-mHC kernel and traffic drops from $(3n+2)d$ to $(2n+2)d$ — exactly the ideal lower bound. The paper reports the shift costs almost nothing in quality.

## 7 · Three labs, three ways to spend

All three designs are "widen plus read/write"; what differs is where the expressiveness goes:

| | Widening | Read ($H_\text{mix}$) | Write ($H_\text{combine}$) | Branch mixing ($H_\text{res}$) |
|---|---|---|---|---|
| [mHC](https://arxiv.org/abs/2512.24880) (DeepSeek-V4 / V4.1) | $n = 4$ | one scalar per branch | one scalar per branch | $n\times n$, constrained doubly stochastic |
| [Gated Residual](https://github.com/QwenLM/Qwen3.8-Next) (Qwen3.8-Next) | $n_r = 4$ | **per-channel** gating (GatedNorm) | one scalar per branch | **dropped** |
| [AttnRes](https://arxiv.org/abs/2603.15031) (Kimi K3) | none | softmax over all earlier layers | written directly | — |

Qwen's ablation leaves several concrete lessons (§2.2):

- **The read matters more than the write**: refining the read to per-channel helps; refining the write the same way gives almost nothing;
- **$H_\text{res}$ can go**: once the read and write are expressive enough it adds nothing, and dropping it saves a full read of the residual stream;
- **Gates should be Sigmoid**: more stable than tanh, which agrees with mHC;
- **Loss and downstream scores come apart**: static → dynamic lowered the loss by only 0.002, yet moved the benchmarks by 1.98 points.

That last one is worth keeping. Qwen also tried sparsifying the read (each block reading only the two highest-gated branches): **pre-training metrics barely moved, and quality clearly degraded after post-training** — pre-training metrics alone would have led to the wrong call.

## 8 · What the extra branches are actually used for

What does widening really change? Start with the simplest question: of what later layers read, how much still comes from what layer 0 wrote?
""",
r"""
Here the two curves differ only in how fast they decay. The real change comes from the **learnable write gate** $s^{(u)}_c$: it leaves a different amount of the same output on each branch, so one piece of information can **reach near and far at different strengths at the same time**. A single stream cannot express that — it has one decay rate per writer.

Qwen ran this decomposition on trained models ($\Delta_{uv}$, against a reference trained the same way but without GR):

- **one branch carries the long-range paths** while the other three stay local (typical skip 10.9 layers vs 3.4–3.9); five checkpoints all look like this, and each has exactly one such branch;
- layer 0 GDN → layer 15 attention rises from 0.020 in the reference to **0.138** (layer 15 has 30 writers, so an equal split is 0.03);
- grouped by skip: adjacent layers gain 0.96 in share, long range (skip > 12) gains 0.91, and **mid-range (skip 2–12) loses 3.21**; the weighted average skip barely moves (3.97 vs 3.91).

So widening does not push information further overall — it **moves share from mid-range to both near and far**, singling out a few paths and strengthening them. What reads most from the branches are the **softmax attention layers**: Qwen reads this as global attention acting as the hub that integrates long-range context, which the linear (GDN) layers compress away.

One more engineering detail: GR's residual stream can be stored in **FP8**. The gates on the read and the write keep values in a narrow range, which suits a low-precision format: half the bytes of BF16, with almost no loss in quality.
""",
r"""
## Exercises

1. In section 3, raise `raw` from 0.15 to 0.3. What does HC's gain become? And mHC's?
2. In section 4, drop the Sinkhorn iterations to 5. How far does the compound gain in section 3 drift? (This is why V4 uses 20.)
3. In section 5, initialize `q` randomly instead of at zero, and see whether the first layer's α is still uniform — the paper initializes it at zero precisely so training starts from plain equal-weight accumulation.
""",
]

CODE = {
 "# 视频里引用的实验数字都来自这里": "# every experimental number quoted in the video comes from here",
 "# 词嵌入": "# the token embedding",
 "# 这一层写进残差流的东西": "# what this layer writes into the residual stream",
 "第 1 层写入后 ‖h‖ = {norms[0]:.2f}，第 {L} 层之后 ‖h‖ = {norms[-1]:.2f}：涨了 {RESULTS['dilute']['grow']:.1f} 倍（≈ √L = {math.sqrt(L):.1f}）": "after layer 1, ‖h‖ = {norms[0]:.2f}; after layer {L}, ‖h‖ = {norms[-1]:.2f}: {RESULTS['dilute']['grow']:.1f}x larger (≈ √L = {math.sqrt(L):.1f})",
 "第 1 层那一份占的比例：开始 100%，到第 {L} 层只剩 {share[-1]:.1%}": "layer 1's share: 100% at the start, only {share[-1]:.1%} by layer {L}",
 '"""返回每一层读到的输入里，第 1 层那一份占的比例"""': '"""the share layer 1 holds in what each layer reads"""',
 "# 读：等权读所有分支": "# read: all branches, equally weighted",
 "# 写：轮流写一条": "# write: one branch at a time, taking turns",
 '"分支数   第 10 层   第 30 层   第 60 层"': '"branches   layer 10   layer 30   layer 60"',
 '"""复合映射的前向/反向最大增益"""': '"""largest forward / backward gain of the composite map"""',
 '"""Sinkhorn-Knopp：交替归一化行与列，把非负矩阵推向双随机"""': '"""Sinkhorn-Knopp: normalize rows and columns in turn, pushing toward doubly stochastic"""',
 '"""边连乘边记录：返回每个深度上的前向增益中位数，以及最终的前向/反向最大增益"""': '"""multiply step by step: median forward gain at each depth, plus the final forward/backward maxima"""',
 '"每层偏离单位阵   单层最大行和          HC 连乘 60 层                mHC 连乘 60 层"': '"drift per layer   max row sum       HC over 60 layers              mHC over 60 layers"',
 "# HC：单位阵附近的自由矩阵": "# HC: a free matrix near the identity",
 "# mHC：同样的随机参数，投影到双随机矩阵上": "# mHC: the same random parameters, projected onto the doubly stochastic set",
 "中位 {row['HC']['fwd_med']:>9.2f} 最大 {row['HC']['fwd_max']:>11.1f}   中位 {row['mHC']['fwd_med']:>5.2f} 最大 {row['mHC']['fwd_max']:>5.2f}": "median {row['HC']['fwd_med']:>9.2f} max {row['HC']['fwd_max']:>11.1f}   median {row['mHC']['fwd_med']:>5.2f} max {row['mHC']['fwd_max']:>5.2f}",
 '"迭代次数 ", *[f"{i:>8}" for i in its]': '"rounds     ", *[f"{i:>8}" for i in its]',
 '"行列和误差", *[f"{e:>8.1e}" for e in errs]': '"row/col err", *[f"{e:>8.1e}" for e in errs]',
 'f"\\nV4 用 {20} 次迭代，残留误差 {errs[its.index(20)]:.1e}：这点偏差就是论文里反向增益略微偏离 1 的原因"': 'f"\\nV4 uses {20} rounds, leaving an error of {errs[its.index(20)]:.1e}: that is why the paper\'s backward gain drifts slightly off 1"',
 '"""每层用一个伪查询，对之前所有层的输出做 softmax 注意力"""': '"""one pseudo-query per layer, softmax attention over every earlier layer\'s output"""',
 "# 第 k 步的动作 a：一个独立的嵌入": "# action a at step k: its own embedding",
 "# 初始化为 0：一开始权重均匀，等价于平均所有层": "# zero init: the weights start uniform, which is plain averaging",
 "# 标准残差：等权累加": "# standard residual: equally weighted accumulation",
 "# Block AttnRes：整块求和后才对外可见": "# Block AttnRes: a block becomes visible only once summed",
 '"""起点 + STEPS 个动作，每个动作是一张置换表；要一步步走才知道终点"""': '"""a start plus STEPS actions, each a permutation table; you must walk them to know the end"""',
 "Full AttnRes：答对 {acc:.1%}，loss {loss:.3f}": "Full AttnRes: {acc:.1%} correct, loss {loss:.3f}",
 "# 学出来的 α：行 = 读的层，列 = 被读的来源": "# the learned α: rows = the reading layer, columns = the source read",
 "# 紧挨着的前一层": "# the layer right before",
 "# 输入那一项": "# the input term",
 "# 等权累加时每个来源该有的权重": "# the weight each source would get under equal accumulation",
 "读紧邻前一层  ：平均 {sum(diag)/len(diag):.1%}（等权累加时平均只有 {sum(even)/len(even):.1%}）": "reading the layer right before: {sum(diag)/len(diag):.1%} on average (equal accumulation would give {sum(even)/len(even):.1%})",
 "读最初的输入  ：平均 {sum(emb)/len(emb):.1%}": "reading the original input       : {sum(emb)/len(emb):.1%} on average",
 "每层最重的那一项，是等权基准的 {sum(peak)/len(peak):.1f} 倍——它确实在挑，而不是平均": "the heaviest term per layer is {sum(peak)/len(peak):.1f}x the equal-weight baseline: it picks, rather than averaging",
 "'等权累加（标准残差）':<22} 答对 {acc_p:.1%}": "'equal accumulation (standard)':<30} {acc_p:.1%} correct",
 "'Block AttnRes（S = 4）':<22} 答对 {acc_b:.1%}": "'Block AttnRes (S = 4)':<30} {acc_b:.1%} correct",
 "'Full AttnRes':<22} 答对 {acc:.1%}": "'Full AttnRes':<30} {acc:.1%} correct",
 '"\\n（小模型只为看机制；真实规模的对比见下面引用的论文数字）"': '"\\n(the toy model is only here to show the mechanism; for real-scale comparisons see the papers quoted below)"',
 "# 每个 token 每层因为残差机制产生的访存（不含层本身的 I/O）。来源：AttnRes 表 1、mHC 表 2": "# memory traffic per token per layer caused by the residual mechanism (excluding the layer's own I/O). Source: AttnRes table 1, mHC table 2",
 '"标准残差": 3,': '"standard residual": 3,',
 'assert cost["标准残差"]': 'assert cost["standard residual"]',
 '"""第 0 层写进去的东西，占第 v 层读到内容的份额，随 v 怎么衰减"""': '"""the share of what layer 0 wrote in what layer v reads, and how it decays"""',
 "# 分支 × 写入者 × 通道：分开记账，便于分解": "# branches × writers × channels: tracked separately so the shares decompose",
 "# 第 0 层写进每一条分支": "# layer 0 writes into every branch",
 "# 写：轮流写一条": "# write: one branch at a time",
 '"读的层      一条流     四条流"': '"reader      one stream   four streams"',
 'f"第 {v:>2} 层   {one:>8.1%}   {four:>8.1%}"': 'f"layer {v:>2}      {one:>8.1%}     {four:>8.1%}"',
 "全部完成，用时 {time.time()-T_START:.0f}s；结果已写入 results.json": "Done in {time.time()-T_START:.0f}s; results written to results.json",
}
