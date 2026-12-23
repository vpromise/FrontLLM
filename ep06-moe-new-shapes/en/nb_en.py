"""English version of the episode 6 notebook: one MARKDOWN entry per text cell, CODE maps Chinese inside code cells."""

MARKDOWN = [
r"""
# Episode 6 · New Shapes of MoE: more experts, smaller, harder to manage

Companion to episode 6 of *Frontier LLMs, Dissected*. Expert counts went from dozens to nearly a thousand, and the number each token activates went from 2 to 16 — while the activated parameter count barely moved. How is that done, and what new trouble does it bring? You will do six things yourself:

1. **Count the cost**: as experts get more and smaller, which line item grows? Why "activate 16" did not multiply the traffic by eight;
2. **Latent experts**: move the routed experts into a low-dimensional space; how many can the same traffic budget afford?
3. **Activations blow up**: both factors of SwiGLU are unbounded; how much changes when you swap in the bounded SiTU-GLU;
4. **Load balancing**: a fixed-step bias update versus jumping straight to a quantile — the difference is in speed and in jitter;
5. **A histogram for the quantile**: are a few hundred buckets enough, and how large is the error;
6. **Vision tokens pile up**: how bad the hotspot gets when image patches look alike, and what it costs to let experts pick tokens instead.

Runs in a few seconds on a laptop CPU.

> These small experiments are here to **make the mechanisms described in the papers visible**. Every reported effect is quoted from the original work, with the source named; nothing here ranks one lab against another.
""",
r"""
## 1 · More experts, and smaller ones

Start with the configurations the labs have published. Sparsity = routed experts ÷ experts activated per token.

Sources: [DeepSeek-V4](https://arxiv.org/abs/2606.19348) §4.2.1, [Kimi K3](https://arxiv.org/abs/2607.24653) §2.3, [Qwen3.8-Next](https://github.com/QwenLM/Qwen3.8-Next) §1, [GLM-5](https://arxiv.org/abs/2611.xxxxx) §2.1, [MiniMax-M4](https://github.com/MiniMax-AI/MiniMax-M4) §2.4.
""",
r"""
Two things are moving at once: **the number of experts grows** (256 → 896), and **so does the number each token activates** (6 → 16).

The second one has a price. In a classic MoE every selected expert receives the full $d$-dimensional vector, so **both the all-to-all traffic and the expert-weight fetching grow linearly with the number activated**. Sixteen experts is eight times the cost of two.

## 2 · Latent experts: making "activate more" cheap

[LatentMoE](https://arxiv.org/abs/2607.24653) (used in Kimi K3 §2.3) separates the **model width** from the **width of the routed experts**:

- the **shared experts** stay at the full width $d$ and handle the transformation every token needs;
- the **routed experts** work in a compressed latent space of width $\ell \ll d$.

$$u = \sum_{i \in T_k(x)} p_i\, E_i^{\text{routed}}(W_\downarrow x), \qquad y = \sum_j E_j^{\text{shared}}(x) + W_\uparrow\, \mathrm{RMSNorm}(u)$$

Each token is projected down by $W_\downarrow$ once, and it is the **low-dimensional** $z$ that gets dispatched to the selected experts. The bytes sent fall by a factor of $\ell/d$.
""",
r"""
That is where "more experts, and smaller" comes from: once the routed experts live in a low-dimensional space, the **number activated** becomes a cheap knob to turn, and each expert's **room to specialize** grows with it.

The price shows up in the next section. The routing branch becomes $W_\downarrow \to$ a gated multi-branch expert $\to W_\uparrow$ — close to **four matrix multiplies in a row**. At the 2.8T scale, that ill-conditioned structure makes the activations inside the routing branch explode (K3 §2.3).

## 3 · Keeping activations in range: from SwiGLU to SiTU-GLU

SwiGLU is the default today: $\mathrm{Swish}(W_g x) \odot W_u x$. The problem is that **both factors are unbounded** — when large values line up on both sides, the product becomes an outlier, and in low-precision arithmetic it overflows.

K3's **SiTU-GLU** puts a smooth soft ceiling on each side, $\mathrm{softcap}(x, \beta) = \beta \tanh(x/\beta)$:

$$\mathrm{SiTU\text{-}GLU}(x) = \beta_1 \tanh\!\Big(\frac{W_g x}{\beta_1}\Big) \odot \sigma(W_g x) \odot \beta_2 \tanh\!\Big(\frac{W_u x}{\beta_2}\Big)$$

K3 takes $\beta_1 = 4$ (the gate branch) and $\beta_2 = 25$ (the up branch), so the output is pinned at $|f| \le \beta_1\beta_2 = 100$. DeepSeek went the other way — **hard clipping**: V4 clamps SwiGLU's linear component to $[-10, 10]$, with the gate component capped at 10 as well ([V4](https://arxiv.org/abs/2606.19348) §3.5).
""",
r"""
Those few outlier channels push SwiGLU's maximum very high; SiTU-GLU is capped at 100 and its output still correlates strongly with SwiGLU's — the two curves nearly coincide near the origin and only part ways out in the tail.

That is exactly the design goal: **keep the response where the values usually live, and cut off only the tail**.

## 4 · Nearly a thousand experts, and no favorites

The mainstream approach now is **auxiliary-loss-free**: give each expert a bias $b_j$ that only affects *who gets picked*, never the weights, and never the gradient:

$$T_i = \mathrm{argtopk}(s_i + b), \qquad p_{i,j} = \frac{s_{i,j}}{\sum_{r \in T_i} s_{i,r}}$$

The original update rule takes a **fixed step**: $b_j \leftarrow b_j + \gamma \cdot \mathrm{sign}(\bar\ell - \ell_j)$. Too small a $\gamma$ converges slowly; too large and it oscillates. Going from 256 experts to 896 sharpens that conflict.

K3's **Quantile Balancing** reframes it: set each expert's bias directly to the quantile that **gives it the target load**. The trick is to take Top-$(k{+}1)$ instead of Top-$k$ — the $(k{+}1)$-th score is that token's **threshold** $\alpha_i$, so "how many tokens expert $j$ receives" is the same question as "how many $s_{i,j} - \alpha_i$ exceed $-b_j$". Set it to the $(1-k/n)$ quantile of those margins, and you land in one step.
""",
r"""
With a fixed step, a small $\gamma$ is still catching up dozens of steps later, and a large one swings around the target. The quantile rule lands near the target load immediately and then only tracks the data distribution.

MiniMax sits between the two ([M4](https://github.com/MiniMax-AI/MiniMax-M4) §2.4.1): still a fixed step, but $b_e$ carries a **bounded signed imbalance counter** — stay imbalanced in the same direction and the step grows (up to a cap); flip direction and it corrects and resets. It is a way of tuning $\gamma$ from the evidence of "consistently one-sided".

Note a detail both share: the bias **only affects selection, never the weights**, and the bias computed on this batch **takes effect on the next step** — otherwise a batch would route itself using a bias derived from itself.

## 5 · Computing a quantile across thousands of GPUs

The `torch.quantile` above is fine on one machine. In real training, a global batch has millions of margins spread across every card and every gradient-accumulation step, and **the exact quantile cannot be computed**.

K3's answer is a **histogram**: each card bins its own margins into a few hundred fixed buckets, one all-reduce sums the counts, and the quantile is read out of the merged counts. Counts are additive, so however the data is sharded the histogram still represents the full global batch — the only error comes from the **bucket width**.
""",
r"""
The error stays below one bucket width — exactly the bound the paper gives. A few hundred buckets is enough, and each expert only sends a few hundred integers, so the communication cost is negligible.

## 6 · Routing can also break training

Many experts bring another class of problem: **loss spikes**. DeepSeek found during V4's training that spikes always came tied to outliers in the MoE layers, and that routing itself amplifies such outliers ([V4](https://arxiv.org/abs/2606.19348) §3.5).

Their fix is **Anticipatory Routing**: step $t$ still computes features with the current parameters $\theta_t$, but the **routing indices** are computed from the historical $\theta_{t-\Delta t}$. In practice step $t$'s data is fetched early, back at step $t-\Delta t$, and its routing indices are computed and cached — hence "anticipatory".

Two engineering details are worth noting:

- precomputing the routing indices costs one forward pass; overlap it with the expert-parallel communication and the extra wall-clock cost is about **20%**;
- they added automatic detection, so the mode is switched on **only when a loss spike appears**, runs for a while, and then switches back. The cost over a whole run is therefore negligible.

Qwen recorded a different routing pitfall ([Qwen3.8-Next](https://github.com/QwenLM/Qwen3.8-Next) §3): **do not put the router on Muon**. Muon amplifies early-training fluctuations and destabilizes the router; using it later does no harm but brings no benefit either. So their router is left to AdamW. A plausible reason: each output dimension of the router corresponds to one expert's score, and those dimensions are not interchangeable the way an ordinary weight matrix's are.

## 7 · Vision tokens pile up

MiniMax hit a problem specific to multimodal training: **vision tokens are too much alike**, so they tend to choose the same experts and form hotspots — especially pronounced in long-context training.

Their answer is **block-wise expert choice** for vision tokens: inside a vision block, flip it around and let **each expert pick tokens** — every expert takes the $c_B$ it has the highest affinity for, which puts a hard ceiling on its vision load. One more key piece of isolation: **only text tokens count toward the load statistics**, so the vision distribution cannot perturb the routing state for text.
""",
r"""
The more alike the tokens, the worse the hotspot — at similarity 0.9 the hottest expert takes more than a dozen times the average.

Let the experts pick and the load ceiling holds by definition — and, as the last column shows, the scheme is naturally immune to tokens being alike: the drop rate does not move at all across the four similarity levels. The reason is that experts rank tokens **against each other**, and the affinity all tokens share cancels inside that comparison; tokens picking experts rank experts against each other, where the shared part is precisely what decides who becomes the hotspot.

The price lands on the other side: **about 1.5% of tokens are picked by nobody**, and can only skip the layer through the residual. Image and video tokens are redundant enough that losing one and a half percent does not matter; drop a word from text and the meaning can change, which is why M4 uses expert-choice only in the vision blocks and keeps token-choice for text.

## Summary

| Problem | What they do | Source |
|---|---|---|
| Activating more experts is expensive | Routed experts move into a latent space, shared experts stay full width | LatentMoE / Kimi K3 §2.3 |
| Activations in the routing branch explode | RMSNorm after aggregation; SiTU-GLU soft cap | Kimi K3 §2.3.1–2.3.2 |
| Same | Hard-clip SwiGLU to ±10 | DeepSeek-V4 §3.5 |
| Balancing nearly a thousand experts | Jump straight to a quantile, estimated from a histogram | Quantile Balancing / K3 §2.3.3 |
| Same | A bounded signed imbalance counter tunes the step | MiniMax-M4 §2.4.1 |
| Routing causes loss spikes | Compute routing indices from historical parameters, only during spikes | DeepSeek-V4 §3.5 |
| The router trains unstably | Leave the router to AdamW, not Muon | Qwen3.8-Next §3 |
| Vision tokens pile up | Experts pick tokens inside a block; only text counts toward load | MiniMax-M4 §2.4.1 |

## Exercises

1. In section 2, drop $\ell$ from 2048 to 1024. How many experts does the same traffic budget buy, and is each one still large enough?
2. In section 4, raise the expert count from 128 to 896 (K3's scale). How many more steps does the fixed-step rule need?
3. In section 4, make the `quantile` rule take effect within the same batch (remove the one-step delay), and see whether the load gets *worse*.
""",
]

CODE = {
 # 开头
 "# 视频里引用的实验数字都来自这里": "# every number quoted in the video comes from here",
 # 1 配置表
 "# (名字, 路由专家数, 每 token 激活数, 总参数 T, 激活参数 B)": "# (name, routed experts, active per token, total params in T, active params in B)",
 "'模型'": "'model'",
 "'路由专家'": "'routed'",
 "'激活'": "'active'",
 "'稀疏度'": "'sparsity'",
 "'激活占比'": "'active %'",
 # 2 潜空间
 "# d 和 ℓ 的量级参考 K3；BF16": "# d and ℓ at roughly K3's scale; BF16",
 "# 一个 token 发出去 + 收回来的字节数": "# bytes one token sends out and gets back",
 "# 老办法激活 2 个全宽专家的预算": "# the budget for activating 2 full-width experts",
 "f\"全宽专家：一个 token 发给 1 个专家要搬 {dispatch(1, d)/1024:.0f} KB；潜空间专家只要 {dispatch(1, ell)/1024:.0f} KB（{d/ell:.1f} 倍）\"":
 "f\"full width: one token sends {dispatch(1, d)/1024:.0f} KB per expert; a latent expert takes only {dispatch(1, ell)/1024:.0f} KB ({d/ell:.1f}x less)\"",
 "f\"同样的通信预算（{budget/1024:.0f} KB，老办法激活 {k_old} 个全宽专家），潜空间里可以激活 {k_new:.0f} 个\"":
 "f\"on the same budget ({budget/1024:.0f} KB, {k_old} full-width experts the old way), the latent space affords {k_new:.0f}\"",
 "f\"\\nK3 实际用了 896 个专家激活 16 个，稀疏度 {896/16:.0f}；共享专家固定 2 个，保持全宽\"":
 "f\"\\nK3 itself runs 896 experts with 16 active, sparsity {896/16:.0f}; 2 shared experts stay at full width\"",
 "# 能多激活几倍，正好等于压缩了几倍": "# the factor you gain is exactly the factor you compressed by",
 # 3 门
 "# V4 的做法": "# what V4 does",
 "# 一批带离群通道的真实些的输入": "# a more realistic batch, with a few outlier channels",
 "# 少数通道特别大，真实模型里常见": "# a few very large channels, as in real models",
 "# FP8-E4M3 能表示的最大值；V4 和 M4 的训练都用 FP8": "# the largest value FP8-E4M3 can hold; V4 and M4 both train in FP8",
 "'最大绝对值'": "'max |y|'",
 "'超出 FP8 范围'": "'beyond FP8'",
 "'与 SwiGLU 的相关性'": "'corr. with SwiGLU'",
 # 4 均衡
 "# 专家天生有冷热：路由分数的系统性偏好": "# experts are born hot or cold: a systematic bias in the scores",
 "# Top-(k+1)：前 k 个是真正的路由，第 k+1 个是门槛": "# Top-(k+1): the first k are the actual routing, the (k+1)-th is the threshold",
 "# 最热专家的负载倍数": "# how many times the target the hottest expert takes",
 "f\"目标：每个专家 {TARGET:.0f} 个 token。下面是最热专家拿到的倍数\"":
 "f\"target: {TARGET:.0f} tokens per expert. Below is what the hottest one takes\"",
 "'第 1 步'": "'step 1'",
 "'第 5 步'": "'step 5'",
 "'第 20 步'": "'step 20'",
 "'第 60 步'": "'step 60'",
 # 5 直方图
 "f\"精确分位数：{exact:.5f}（{500_000:,} 个样本）\"": "f\"exact quantile: {exact:.5f} ({500_000:,} samples)\"",
 "# 每张卡算这个，再 all-reduce 求和": "# each card computes this, then one all-reduce sums them",
 "f\"{nb:>5} 个桶：估计 {est:>8.5f}  误差 {abs(est - exact):.5f}  桶宽 {(hi - lo) / nb:.5f}\"":
 "f\"{nb:>5} buckets: estimate {est:>8.5f}  error {abs(est - exact):.5f}  width {(hi - lo) / nb:.5f}\"",
 # 7 视觉
 '"""sim = token 之间的相似程度（0 = 互相独立，1 = 完全一样）"""': '"""sim = how alike the tokens are (0 = independent, 1 = identical)"""',
 "# 每个专家挑固定个数，负载上限由定义保证": "# each expert takes a fixed count, so the load ceiling holds by definition",
 "# 专家选 token：每个专家挑亲和度最高的 c 个": "# expert choice: each expert takes the c tokens it likes most",
 "'token 相似度'": "'similarity'",
 "'最热专家负载'": "'hottest expert'",
 "'没人选的 token'": "'picked by nobody'",
 # 收尾
 "f\"全部完成，用时 {time.time()-T_START:.0f}s；结果已写入 results.json\"":
 "f\"all done in {time.time()-T_START:.0f}s; results written to results.json\"",
}
