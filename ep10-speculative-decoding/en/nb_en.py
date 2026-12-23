"""English version of the episode 10 notebook: one MARKDOWN entry per text cell, CODE maps Chinese inside code cells."""

MARKDOWN = [
r"""
# Episode 10 · Speculative decoding: guess a stretch, verify it in one go

Companion to episode 10 of *Frontier LLMs, Dissected*. A large model writes one token at a time, and each token takes a full pass through the model. **Speculative decoding** lets a small drafter guess a stretch, which the large model then checks in a single forward pass — without changing the output distribution at all.

This episode follows the open techniques in order: the built-in MTP head, [EAGLE-3](https://arxiv.org/abs/2503.01840), block-parallel [DFlash](https://arxiv.org/abs/2602.06036), and [DSpark](https://arxiv.org/abs/2607.05147), used by the DeepSeek V4 series. You will do five things yourself:

1. **Check losslessness**: however poor the drafter, the sampled distribution matches the large model;
2. **The time budget**: $L=(T_{draft}+T_{verify})/\tau$, and per-position acceptance equals $1-\mathrm{TV}$;
3. **The collision**: why guessing a whole block in parallel produces "of problem";
4. **The Markov head**: add "look at the previous token" back, and the decay flattens;
5. **Verify according to load**: a confidence head plus a scheduler.

Everything runs on tiny vocabularies, in under a minute on a laptop CPU.

> These small experiments are here to **make the mechanisms described in the papers visible**. Every speed figure is quoted from the original work, with the source named.
""",
r"""
## 1 · Why guess-then-verify is lossless

The drafter samples a token $x$ from its own distribution $q$; the large model's distribution is $p$. The rule ([Leviathan 2023](https://arxiv.org/abs/2211.17192)):

- **accept** $x$ with probability $\min(1,\ p(x)/q(x))$;
- otherwise **reject**, and resample from $\max(0,\ p-q)$ (renormalized).

Add the two paths together and each token comes out with probability exactly $p$. Below, a deliberately poor drafter and a million draws.
""",
r"""
A poor drafter only lowers the acceptance rate and the speed; it **does not change the output**. Along the way we get a fact used later: the acceptance probability at a single position is exactly $c^* = 1-\tfrac12\|p-q\|_1$ (equation 8 of the DSpark paper, which uses it to train the confidence head).

## 2 · The time budget

Each round: the drafter produces a block ($T_{draft}$), the large model verifies it in one forward pass ($T_{verify}$), and you get $\tau$ tokens. The average time per token is

$$L=\frac{T_{draft}+T_{verify}}{\tau}$$

So there are three ways to go faster: **draft faster**, **draft better**, **verify smarter**.

Autoregressive drafters (the MTP module of DeepSeek-V3, EAGLE-3) emit one token at a time, so $T_{draft}$ grows linearly with block length; a parallel drafter (DFlash) emits the whole block in one pass. The shape, with **illustrative** time units (not measurements):
""",
r"""
## 3 · The collision in parallel drafting

A parallel drafter computes every position's distribution at once, so position 2 **does not know what position 1 sampled**. The example from the DSpark paper: both "of course" and "no problem" are fine continuations.
""",
r"""
Each position is right on its own, and wrong once put together. The longer the block, the more of this there is, and the faster acceptance drops at later positions.

## 4 · Semi-autoregressive: a parallel backbone plus a very light Markov head

[DSpark](https://arxiv.org/abs/2607.05147) keeps the base logits $U_k$ from the parallel backbone and adds a bias that looks only at the **previous token**:

$$p_k(v)\propto \exp\big(U_k(v) + B(x_{k-1}, v)\big),\qquad B = W_1 W_2,\ \ W_1\in\mathbb R^{V\times r},\ W_2\in\mathbb R^{r\times V}$$

This step has to be sampled in order, so it must be very cheap: a low-rank factorization (the paper uses $r=256$ by default).

Now build a "large model" we can compute exactly: the next token depends mostly on the previous one, plus a little on the one before. The parallel drafter simply uses the **best possible marginals**, so any decay we see comes purely from positions not knowing about each other.
""",
r"""
Now let both drafters **actually sample drafts**, verify them position by position with the rule of section 1, and measure the conditional acceptance at each position (given that all earlier ones passed).
""",
r"""
The two agree at position 1, where the previous token (the anchor) is known anyway. From position 2 on, the parallel drafter does not know what it just sampled and acceptance falls; the Markov head puts that information back.

How low can the rank go?
""",
r"""
## 5 · How many to verify depends on the load

Eight drafted tokens need not all be verified. The more you verify, the larger the forward pass for the whole batch; tokens far down the block that will probably be rejected take compute and return nothing. DSpark gives each position a **confidence head** estimating $c_k$, the chance this position passes given the earlier ones did; the product $a_k=\prod_{j\le k}c_j$ is the survival probability.

The scheduler adds tokens to the batch one at a time in order of $a_k$, tracking total system throughput

$$\Theta = \tau \cdot \mathrm{SPS}(B)$$

where $\tau$ is the expected number of tokens the batch yields and $\mathrm{SPS}(B)$ is the engine's steps per second at batch size $B$. It stops as soon as $\Theta$ drops (the early stop in Algorithm 1 of the paper). The SPS curve below is **illustrative**.
""",
r"""
## 6 · Figures reported in the papers

| Method | How | Reported |
|---|---|---|
| [EAGLE-3](https://arxiv.org/abs/2503.01840) | autoregressive draft head, fuses several layers of target features | up to 6.5× speedup |
| [DFlash](https://arxiv.org/abs/2602.06036) | block-diffusion drafter, whole block in one pass | over 6×, up to 2.5× over EAGLE-3 |
| [DSpark](https://arxiv.org/abs/2607.05147) | DFlash backbone + Markov head + confidence scheduling | online, against MTP-1 at matched throughput, per-user speed +60%–85% on V4-Flash and +57%–78% on V4-Pro |
| [DeepSeek-V4.1-Flash](https://arxiv.org/abs/2609.19969) | DSpark: 3 layers, 128-token sliding window, 5 positions at a time | drafter trained separately after pre-training, backbone frozen |

Models, hardware and baselines differ between papers, so these rows **cannot be compared with each other**.
""",
r"""
## Exercises

1. **Block length**: change `G` from 8 to 4 and 16. How does $\tau$ move for the parallel drafter and with the Markov head?
2. **Longer memory**: raise `MIX` from 0.25 to 0.8 (the next token depends more on earlier ones). Is a head that sees one previous token still enough? DSpark also offers an RNN head for this — try writing it.
3. **Miscalibrated confidence**: raise the `conf` seen by the scheduler by 0.1 (overconfidence). How much throughput is lost? Why does the paper calibrate after training?
""",
]

CODE = {
 "# 视频里引用的实验数字都来自这里": "# every number quoted in the video comes from here",
 '"""对同一个位置重复做 n 次“猜—验”，返回最终的字和被接受的比例。"""': '"""Repeat guess-and-verify n times at one position; return the final tokens and the accepted share."""',
 "# 大模型": "# the large model",
 "# 一个很差的草稿器": "# a deliberately poor drafter",
 'f"草稿器和大模型的总变差距离 TV = {tv:.3f}"': 'f"total variation distance between drafter and target: TV = {tv:.3f}"',
 'f"实测接受率 {acc:.3f}      理论值 1 − TV = {1 - tv:.3f}"': 'f"measured acceptance {acc:.3f}      theory 1 − TV = {1 - tv:.3f}"',
 'f"最终采样分布与 p 的最大偏差 {np.abs(freq - p).max():.4f}   （纯抽样噪声）"': 'f"largest gap between sampled distribution and p: {np.abs(freq - p).max():.4f}   (pure sampling noise)"',
 "# 示意单位：一次验证、自回归草稿一个字、并行草稿一整块": "# illustrative units: one verify, one autoregressive draft token, one parallel block",
 "# 大模型：只有 of course / no problem": "# target: only 'of course' / 'no problem'",
 "# 并行草稿器只能给出每个位置各自的边缘分布": "# a parallel drafter only has each position's marginal",
 'f"{words1[a]:>3} {words2[b]:<8} 大模型 {joint[a, b]:.2f}   并行草稿 {drafted[a, b]:.2f}"': 'f"{words1[a]:>3} {words2[b]:<8} target {joint[a, b]:.2f}   parallel draft {drafted[a, b]:.2f}"',
 'f"\\n草稿里有 {drafted[0, 1] + drafted[1, 0]:.0%} 是大模型绝不会说的组合。"': 'f"\\n{drafted[0, 1] + drafted[1, 0]:.0%} of drafts are combinations the target would never say."',
 "# 词表、草稿块长": "# vocabulary, draft block length",
 "# 只看前一个字": "# depends on the previous token only",
 "# 看前两个字": "# depends on the previous two",
 "# P[更早, 前一个, 下一个]": "# P[earlier, previous, next]",
 '"""返回 anchor 前一个字、anchor、以及之后真实的 G 个字。"""': '"""Return the token before the anchor, the anchor, and the G true tokens that follow."""',
 '"""给定上下文，每个位置 k 的边缘分布（精确递推，不做抽样）。"""': '"""Marginal distribution of each position k given the context (exact recursion, no sampling)."""',
 "# 第 1 位不加偏置": "# no bias at position 1",
 "# 第 1 位的基础分布本来就是精确的，头从第 2 位起作用（DSpark 是主干和头联合训练）": "# position 1 is already exact here, so the head acts from position 2 (DSpark trains backbone and head jointly)",
 "# b 是草稿里的前一个字": "# b is the previous token of the draft",
 "# +1：被拒处重抽的那个字": "# +1: the token resampled at the rejection",
 '"位置          "': '"position          "',
 '"并行边缘分布  "': '"parallel draft    "',
 '"加 Markov 头  "': '"+ Markov head     "',
 'f"    每轮拿到 {tau_par:.2f} 个字"': 'f"    {tau_par:.2f} tokens per round"',
 'f"    每轮拿到 {tau_mk:.2f} 个字"': 'f"    {tau_mk:.2f} tokens per round"',
 'f"r = {r:>2}   每轮拿到 {tau:.2f} 个字   头的参数量 {2 * V * r}"': 'f"r = {r:>2}   {tau:.2f} tokens per round   head parameters {2 * V * r}"',
 '"""conf: [请求数, G] 每个位置的置信度。返回每个请求验几个字，以及吞吐轨迹。"""': '"""conf: [requests, G] per-position confidence. Returns how many tokens each request verifies, and the throughput path."""',
 "# 批越大，每秒能跑的步数越少（示意）": "# larger batch, fewer steps per second (illustrative)",
 "# 每个请求至少拿到 1 个字": "# every request gets at least one token",
 "# 下一个最值得验的字": "# the next most promising token",
 "# 有的请求好猜（代码），有的难猜（闲聊）": "# some requests are predictable (code), some are not (chat)",
 '[("空闲", 2000), ("中等", 200), ("繁忙", 40)]': '[("idle", 2000), ("medium", 200), ("busy", 40)]',
 'f"{name}：平均每个请求验 {L.mean():.2f} 个字   好猜的请求 {soft.mean():.2f}，难猜的 {hard.mean():.2f}"': 'f"{name:<7} verified per request {L.mean():.2f}   predictable {soft.mean():.2f}, unpredictable {hard.mean():.2f}"',
 '[("空闲", "light load", 2000), ("中等", "medium load", 200), ("繁忙", "heavy load", 40)]': '[("idle", "light load", 2000), ("medium", "medium load", 200), ("busy", "heavy load", 40)]',
 'f"总计 {time.time() - T_START:.0f} s"': 'f"Total {time.time() - T_START:.0f} s"',
 '"已写入 results.json：" + "、".join(RESULTS)': '"written to results.json: " + ", ".join(RESULTS)',
}
