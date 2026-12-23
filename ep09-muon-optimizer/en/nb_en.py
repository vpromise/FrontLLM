"""English version of the episode 9 notebook: one MARKDOWN entry per text cell, CODE maps Chinese inside code cells."""

MARKDOWN = [
r"""
# Episode 9 · Muon: orthogonalizing the update matrix

Companion to episode 9 of *Frontier LLMs, Dissected*. The first eight episodes changed the model. This one changes the **optimizer** — which way each training step goes, and how far.

AdamW treats a weight matrix as a bag of unrelated numbers and scales each element on its own. But a weight is a **matrix**, an operator acting on the hidden space. [Muon](https://arxiv.org/abs/2502.16982) (Momentum Orthogonalized by Newton-Schulz) orthogonalizes the momentum matrix first, and updates the weights with that. By 2026 it has run in the pre-training of [Kimi K2](https://arxiv.org/abs/2507.20534) (1T), GLM-4.5 / GLM-5 (744B) and DeepSeek-V4 (1.6T).

You will do six things yourself:

1. **Look at a spectrum**: how uneven the singular values of a momentum matrix are, and what orthogonalization really does;
2. **Newton-Schulz**: no SVD — a quintic polynomial iteration pushes every singular value to 1 in five steps;
3. **The coefficients**: why $a=3.4445,\ b=-4.7750,\ c=2.0315$;
4. **Train a small model**: put Muon in the training loop and look at the update it actually sends to the weights;
5. **The two things scaling needs**: weight decay, and matching the update RMS to AdamW (Lemma 1);
6. **QK-Clip**: exploding attention logits, and why the clip eventually stops firing.

Four small models get trained; about two minutes on a laptop CPU.

> These small experiments are here to **make the mechanisms described in the papers visible**. Every reported effect is quoted from the original work, with the source named; nothing here ranks one lab against another.
""",
r"""
## 1 · A matrix update does not move evenly in every direction

Take a momentum matrix from an actual training run. The smallest reproduction: initialize one linear layer, run a few dozen steps on a low-rank regression task, and keep the momentum $M$.

The singular values $\sigma_1 \ge \sigma_2 \ge \cdots$ say how far this update pushes along each direction. If $\sigma_1$ is two orders of magnitude above $\sigma_{100}$, the step is essentially one-dimensional.
""",
r"""
The task has rank 8, and the energy of the momentum matrix piles onto the first few directions along with it. Step along that matrix as it is, and you move almost entirely in those directions; everything the other few hundred had to say gets buried.

**Orthogonalization** sets every singular value to 1: $M = U\Sigma V^\top \Rightarrow O = UV^\top$. Every direction survives; every step length is levelled.
""",
r"""
## 2 · Newton-Schulz: five steps to push every singular value to 1

An SVD is far too expensive inside a training loop ($O(n^3)$, and awkward to parallelize on a GPU). Muon approximates the same thing with an **odd polynomial iteration**:

$$X_0 = \frac{M}{\|M\|_F},\qquad X_k = a X_{k-1} + b\,(X_{k-1}X_{k-1}^\top)X_{k-1} + c\,(X_{k-1}X_{k-1}^\top)^2 X_{k-1}$$

The point is this: the iteration is **nothing but matrix multiplies**, and what it does to $X$ is the same as applying one scalar polynomial $f(\sigma)=a\sigma+b\sigma^3+c\sigma^5$ to each of its singular values. As long as $f$ pushes everything in $(0,1]$ towards 1, a few iterations bring every singular value close to 1.

Muon uses $a=3.4445,\ b=-4.7750,\ c=2.0315$ ([Jordan 2024](https://kellerjordan.github.io/posts/muon/), kept by Moonshot) with $N=5$ steps.
""",
r"""
After five steps the singular values are not exactly 1 but spread over a band around it — which is the intent. The paper tried $N=10$: the orthogonalization is more accurate, but **the training is not any better**, so $N=5$ it is (arXiv 2502.16982, section 2.2).

Here is what each iteration does to the spectrum.
""",
r"""
## 3 · Where the coefficients come from

Everything the iteration does is contained in the scalar polynomial $f(\sigma)=a\sigma+b\sigma^3+c\sigma^5$. Two requirements:

1. $f$ has a fixed point near 1 ($f(1)\approx 1$), so large singular values do not fly off;
2. for **very small** $\sigma$, $f(\sigma)\approx a\sigma$ has to amplify fast — after $X_0=M/\|M\|_F$, the small singular values can be down around $10^{-3}$.

$a=3.4445$ is that amplification factor. Plot it against a more conservative choice ($a=1.5,b=-0.5,c=0$, the classic Newton-Schulz).
""",
r"""
Muon's curve is far steeper for small $\sigma$ (slope 3.44 against 1.5). The price is that it does **not** converge to exactly 1 near the fixed point, but oscillates in a band. As noted above, that inaccuracy is acceptable.

## 4 · Inside a training loop: a retrieval task

The task: a sequence carries several `(key, value)` pairs, then a query key, and the model has to produce the matching value. This is the archetypal job for attention, and it forces very sharp attention — which section 6 will need.
""",
r"""
Muon only handles **two-dimensional weight matrices**; embeddings, LayerNorms and the LM head stay with AdamW (arXiv 2502.16982, section 2.3). Here is the whole of Muon, together with the paper's two scaling changes — both switched off for now, section 5 turns them on one at a time.
""",
r"""
> This is a toy model, here only to confirm the optimizer is wired up and the model learns. For measured effect, see the paper: Moonlight-16B (3B active), trained with Muon, reached the quality of the AdamW version using **about 52% of the training FLOPs** (arXiv 2502.16982, figure 1 and section 3).

Now the mechanism itself: **what actually gets sent to the weights**. Take $W_q$ of the first layer and plot the singular value spectrum of Muon's update, with an AdamW-style element-wise update as a reference.
""",
r"""
## 5 · Two things to add before this scales

That works at small scale, but pushing Muon to billions of parameters and trillions of tokens turned up two problems (arXiv 2502.16982, section 2.3).

**One: weight decay.** The original Muon has none. Without it the RMS of both the weights and the layer outputs keeps growing, past the range bf16 can represent accurately. Here are 600 steps of weight norms.
""",
r"""
**Two: the update RMS follows the shape of the matrix.** After orthogonalization $O^\top O \approx I$, so its element-wise RMS depends only on the shape:

> **Lemma 1** (arXiv 2502.16982): for a full-rank matrix of shape $[A,B]$, the theoretical RMS of a Muon update is $1/\sqrt{\max(A,B)}$.

That is awkward: one learning rate applied to a $[128,128]$ and a $[128,512]$ matrix gives step sizes that differ by a factor of two. AdamW has no such problem — its update RMS sits around 0.2 to 0.4.

Check Lemma 1 first.
""",
r"""
The measurements match $1/\sqrt{\max(A,B)}$. So Moonshot multiplies the update by $0.2\sqrt{\max(A,B)}$:

$$W_t = W_{t-1} - \eta_t\left(0.2\cdot O_t\cdot\sqrt{\max(A,B)} + \lambda W_{t-1}\right)$$

The right-hand column shows the update RMS landing on 0.2 whatever the shape — right inside AdamW's 0.2–0.4 band. **The practical payoff: the learning rate and weight decay already tuned for AdamW can be reused as they are**, with no re-tuning.
""",
r"""
## 6 · QK-Clip: exploding attention logits, and why they stop

The Kimi K2 report describes a failure Muon runs into more often: **exploding attention logits** (arXiv 2507.20534, section 2.1). A MoE model with 9B active and 53B total parameters, trained with plain Muon, pushes its max logit past **1000**, and loss spikes or outright divergence follow.

Reproduce it on our retrieval task first — the task demands very sharp attention, exactly the setting where logits grow.
""",
r"""
What QK-Clip does: **after each update**, look at the largest logit $S^h_{\max}$ each head produced on this batch, and for any head above the threshold $\tau$, multiply that head's $W_q$ and $W_k$ by $\sqrt{\gamma_h}$:

$$\gamma_h = \min\left(1,\ \frac{\tau}{S^h_{\max}}\right),\qquad W_q^h \leftarrow \sqrt{\gamma_h}\,W_q^h,\qquad W_k^h \leftarrow \sqrt{\gamma_h}\,W_k^h$$

It does not touch the forward or backward pass of that step; it only scales the weights back. And it works **head by head**, touching only the heads that actually blew up. (K2 uses MLA, so the scaling applies to the unshared $q_C$, $k_C$ and $q_R$ only — the shared $k_R$ is left alone so that one head cannot affect the others.)

The interesting part is the last plot: **the number of heads being clipped rises and then falls**. Once $W_q$ and $W_k$ are scaled down, the model expresses the same attention some other way, the logits settle back near the threshold, and the clip gets called less and less.
""",
r"""
This points the same way as K2's real training run, though not as far. K2 used $\tau=100$: the max logit shoots up to that line and, after roughly **30%** of the training steps, falls back on its own and **stops firing** — QK-Clip turns out to be a purely **temporary** constraint. Our 1.6M-parameter toy only runs 1800 steps, and the clip rate falls from its peak to about half rather than to zero; seeing the full switch-off takes training at the paper's scale. With MuonClip, K2 pre-trained on **15.5 trillion tokens** with **not a single loss spike** (arXiv 2507.20534, section 2.1, figure 2).

## 7 · What it runs on in 2026

| Model | Scale | How |
|---|---|---|
| Moonlight-16B | 3B active / 16B | Muon + weight decay + RMS matching; AdamW quality at about 52% of the FLOPs |
| Kimi K2 | 32B active / 1T | MuonClip (Muon + QK-Clip, τ=100), 15.5T tokens, zero spikes |
| GLM-4.5 / GLM-5 | up to 744B | Muon, plus **Muon Split**: the MLA up-projection is split by head and each head orthogonalized on its own |
| DeepSeek-V4 | 1.6T | Muon, with a hybrid-ZeRO distributed implementation |

The distributed side is covered too: five Newton-Schulz steps cost almost nothing next to the forward and backward passes. What matters is that orthogonalization needs the **whole** matrix while the parameters live in shards, so it takes an extra round of communication. Every implementation out there (Moonshot's Distributed Muon, DeepSeek's hybrid ZeRO, DeepSpeed's Muon, DMuon) is solving that one problem.
""",
r"""
## Exercises

1. **Step count**: change `steps` in `newton_schulz` from 5 to 1, 2, 3 and 10, and watch both the spectrum and the final accuracy. The paper says 10 steps is more accurate but no better — does that hold on this toy task?
2. **Coefficients**: swap in the classic $(1.5,-0.5,0)$ and run the full training. Small singular values are amplified more slowly — does convergence suffer?
3. **Choosing τ**: move QK-Clip's $\tau$ from 15 to 5 and to 40. Too tight and you crush the sharp attention the task needs; too loose and nothing happens. Which range is safe here?
4. **Turn off RMS matching**: set `rms_match=False` and scale the learning rate by hand with a typical value of $0.2\sqrt{\max(A,B)}$. Can you recover the same curve? That is exactly the work the change is meant to save you.
""",
]

CODE = {
 # 0 setup
 "# 视频里引用的实验数字都来自这里": "# every number quoted in the video comes from here",
 # 1 spectrum
 "# 低秩的目标": "# the low-rank target",
 "# 普通动量": "# plain momentum",
 'f"动量矩阵 {tuple(mom.shape)}  奇异值：最大 {sv[0]:.4f}  中位 {sv.median():.4f}  最小 {sv[-1]:.2e}"':
 'f"momentum matrix {tuple(mom.shape)}  singular values: max {sv[0]:.4f}  median {sv.median():.4f}  min {sv[-1]:.2e}"',
 'f"条件数 σ₁/σ_min = {sv[0] / sv[-1]:.1f}        前 8 个奇异值占总能量的 {sv[:8].sum() / sv.sum():.1%}"':
 'f"condition number σ₁/σ_min = {sv[0] / sv[-1]:.1f}      top 8 singular values hold {sv[:8].sum() / sv.sum():.1%} of the energy"',
 "# 精确正交化（SVD 版，太贵，不能在训练里用）": "# exact orthogonalization (via SVD: too expensive for a training loop)",
 'f"正交化后的奇异值：最大 {torch.linalg.svdvals(O_exact)[0]:.6f}  最小 {torch.linalg.svdvals(O_exact)[-1]:.6f}"':
 'f"after orthogonalization: max {torch.linalg.svdvals(O_exact)[0]:.6f}  min {torch.linalg.svdvals(O_exact)[-1]:.6f}"',
 # 2 newton-schulz
 '"""Muon 的正交化：只用矩阵乘法，五步。短边放前面，乘法量小一些。"""':
 '"""Muon\'s orthogonalization: matrix multiplies only, five steps. Short side first, fewer multiplies."""',
 "# 奇异值全部落进 (0, 1]": "# every singular value now lands in (0, 1]",
 'f"五步之后的奇异值：最大 {sv_ns[0]:.4f}  最小 {sv_ns[-1]:.4f}  中位 {sv_ns.median():.4f}"':
 'f"after five steps: max {sv_ns[0]:.4f}  min {sv_ns[-1]:.4f}  median {sv_ns.median():.4f}"',
 'f"和精确的 UVᵀ 相比，逐元素相对误差 {((O_ns - O_exact).norm() / O_exact.norm()):.2%}"':
 'f"relative error against the exact UVᵀ: {((O_ns - O_exact).norm() / O_exact.norm()):.2%}"',
 'f"耗时对比（{D_OUT}×{D_IN}）："': 'f"timing ({D_OUT}×{D_IN}):"',
 # 3 coefficients
 'f"f(1) = {A_NS + B_NS + C_NS:.4f}        f(0.01) / 0.01 = {(A_NS * 0.01 + B_NS * 0.01**3 + C_NS * 0.01**5) / 0.01:.3f}（一步放大 {A_NS:.2f} 倍）"':
 'f"f(1) = {A_NS + B_NS + C_NS:.4f}        f(0.01) / 0.01 = {(A_NS * 0.01 + B_NS * 0.01**3 + C_NS * 0.01**5) / 0.01:.3f}  (one step amplifies by {A_NS:.2f})"',
 # 4 task and optimizer
 "# 每条序列里键不重复": "# keys do not repeat inside a sequence",
 "# 末位是查询键": "# the last position is the query key",
 "# 每头的最大 logit，QK-Clip 要用": "# per-head max logit, needed by QK-Clip",
 '"""Momentum Orthogonalized by Newton-Schulz。rms_match 和 wd 是 Moonshot 加的两个改动。"""':
 '"""Momentum Orthogonalized by Newton-Schulz. rms_match and wd are Moonshot\'s two additions."""',
 "# Nesterov 动量": "# Nesterov momentum",
 "# 式 (4)": "# equation (4)",
 "# QK-Clip，更新之后做": "# QK-Clip, applied after the update",
 'f"Muon（先不带两项改动）  loss {first[\'loss\'][0]:.3f} → {np.mean(first[\'loss\'][-20:]):.3f}   {time.time() - t0:.0f}s"':
 'f"Muon (without the two additions yet)  loss {first[\'loss\'][0]:.3f} → {np.mean(first[\'loss\'][-20:]):.3f}   {time.time() - t0:.0f}s"',
 '"""取两个优化器在同一个位置（第 1 层 W_q）真正送出去的更新矩阵。"""':
 '"""The update matrix each optimizer really sends, at the same place: W_q of layer 1."""',
 "# AdamW 的 m̂/√v̂": "# AdamW's m̂/√v̂",
 "# muon.p[0] 就是第 1 层的 W_q": "# muon.p[0] is W_q of layer 1",
 'f"更新矩阵的谱（归一化到 σ₁=1）：AdamW 的 σ_min/σ₁ = {spec_a[-1]:.4f}，Muon 的 σ_min/σ₁ = {spec_m[-1]:.4f}"':
 'f"update spectrum (normalized to σ₁=1): AdamW σ_min/σ₁ = {spec_a[-1]:.4f}, Muon σ_min/σ₁ = {spec_m[-1]:.4f}"',
 'f"有效秩（谱占总和一半所需的方向数）：AdamW {int(np.searchsorted(np.cumsum(spec_a) / spec_a.sum(), 0.5)) + 1}，Muon {int(np.searchsorted(np.cumsum(spec_m) / spec_m.sum(), 0.5)) + 1}（共 {len(spec_a)} 个方向）"':
 'f"directions needed for half the spectrum: AdamW {int(np.searchsorted(np.cumsum(spec_a) / spec_a.sum(), 0.5)) + 1}, Muon {int(np.searchsorted(np.cumsum(spec_m) / spec_m.sum(), 0.5)) + 1}  (out of {len(spec_a)})"',
 # 5 weight decay and RMS
 '("wd = 0", 0.0), ("wd = 0.1", 0.1)': '("weight decay = 0", 0.0), ("weight decay = 0.1", 0.1)',
 'f"{tag:<10}权重 RMS：起点 {seq[0]:.4f} → 600 步后 {seq[-1]:.4f}（涨了 {seq[-1] / seq[0]:.1f} 倍）"':
 'f"{tag:<20}weight RMS: {seq[0]:.4f} at the start → {seq[-1]:.4f} after 600 steps  (×{seq[-1] / seq[0]:.1f})"',
 'tag.replace("wd", "weight decay")': 'tag',
 'f"{\'形状\':<16}{\'实测 RMS\':>12}{\'1/√max(A,B)\':>16}{\'×0.2√max(A,B) 之后\':>22}"':
 'f"{\'shape\':<16}{\'measured RMS\':>14}{\'1/√max(A,B)\':>16}{\'after ×0.2√max(A,B)\':>22}"',
 "# 注意：学习率直接用 AdamW 那一个": "# note: this is AdamW's learning rate, used as is",
 'f"Muon（带权重衰减 + RMS 对齐）  最终 loss {np.mean(full[\'loss\'][-20:]):.4f}   准确率 {full[\'acc\']:.1%}"':
 'f"Muon (weight decay + RMS matching)  final loss {np.mean(full[\'loss\'][-20:]):.4f}   accuracy {full[\'acc\']:.1%}"',
 'f"该步各矩阵的更新 RMS：{\', \'.join(f\'{v:.3f}\' for v in full[\'muon\'].last_rms)}"':
 'f"update RMS per matrix on this step: {\', \'.join(f\'{v:.3f}\' for v in full[\'muon\'].last_rms)}"',
 '"（比表格里的 0.2 小：表格用的是随机满秩矩阵，而训练中的动量矩阵接近低秩，5 步 NS 不会把极小的奇异值推到 1）"':
 '"(below the 0.2 in the table: that used random full-rank matrices, while a real momentum matrix is near low-rank and five NS steps do not lift the tiniest singular values to 1)"',
 # 6 QK-Clip
 'f"裸 Muon：   max logit 峰值 {max(plain[\'logits\']):.1f}   准确率 {plain[\'acc\']:.1%}"':
 'f"plain Muon:  peak max logit {max(plain[\'logits\']):.1f}   accuracy {plain[\'acc\']:.1%}"',
 'f"MuonClip： max logit 峰值 {max(clip[\'logits\']):.1f}   准确率 {clip[\'acc\']:.1%}   （τ = {TAU:g}，{time.time() - t0:.0f}s）"':
 'f"MuonClip:    peak max logit {max(clip[\'logits\']):.1f}   accuracy {clip[\'acc\']:.1%}   (τ = {TAU:g}, {time.time() - t0:.0f}s)"',
 '"每 200 步里，平均每步被 clip 的头数（共 8 个头）："':
 '"heads clipped per step, averaged over each 200 steps (8 heads in total):"',
 'f"高峰在第 {200 * int(np.argmax(seg))}–{200 * int(np.argmax(seg)) + 200} 步（{max(seg):.2f}），最后 200 步是 {seg[-1]:.2f}"':
 'f"peak at steps {200 * int(np.argmax(seg))}–{200 * int(np.argmax(seg)) + 200} ({max(seg):.2f}); the last 200 steps sit at {seg[-1]:.2f}"',
 # tail
 'f"\\n总计 {time.time() - T_START:.0f} s"': 'f"\\nTotal {time.time() - T_START:.0f} s"',
 '"已写入 results.json：" + "、".join(RESULTS)': '"written to results.json: " + ", ".join(RESULTS)',
}
