"""English version of the episode 8 notebook: one MARKDOWN entry per text cell, CODE maps Chinese inside code cells."""

MARKDOWN = [
r"""
# Episode 8 · Looped Transformers: running the same stack several times

Companion to episode 8 of *Frontier LLMs, Dissected*. Last episode moved **knowledge** into a lookup table; this one is about the other half: **what the model does with it**. Reasoning takes depth, and depth normally costs parameters — but [Ouro](https://arxiv.org/abs/2510.25741) (ByteDance Seed, open weights) loops one stack of layers up to four times, and its 1.4B model ties Qwen3-4B on reasoning while the 2.6B one beats Qwen3-8B. You will do six things yourself:

1. **Count the cost**: looping $T$ times versus stacking $T\times$ the layers — parameters, compute, KV cache;
2. **A memory task**: at equal parameter count, do more loops let the model memorize more facts;
3. **A manipulation task**: at equal parameter count, do more loops let it chain what it knows;
4. **Exit-distribution collapse**: with no constraint, why training pushes every token to the deepest step;
5. **Entropy regularization**: how the depth allocation spreads back out once the entropy term is added;
6. **The price of exiting early**: set a threshold on the cumulative exit probability and trade average depth against accuracy.

Eight small models get trained; about two minutes on a laptop CPU.

> These small experiments are here to **make the mechanisms described in the papers visible**. Every reported effect is quoted from the original work, with the source named; nothing here ranks one lab against another.
""",
r"""
## 1 · What looping saves, and what it does not

A looped language model (LoopLM) reuses a stack of $N$ layers $T$ times:

$$F^{(T)} = \mathrm{lmhead} \circ \underbrace{M_N \circ \cdots \circ M_N}_{T\ \text{times}} \circ \mathrm{emb}$$

Against an ordinary $N\times T$-layer model: **one $T$-th of the parameters**, **the same FLOPs**. The KV cache is the awkward part — every pass produces a fresh set of keys and values, so you either keep them all (as much as the $N\times T$-layer model) or keep only the last pass (cheaper, but attention has to be reworked).

Here is the arithmetic for Ouro-2.6B: 48 shared layers, hidden size 2048, $T_{\max}=4$.
""",
r"""
## 2 · Two tasks: one for memory, one for manipulation

Ouro §6 argues the point in two steps; we build the two smallest tasks that mirror it, on one shared backbone:

- **Memory**: 2500 random facts `(a, b) → attribute`. No structure to exploit, nothing to do but memorize. `a` and `b` each have only 50 values, so the answer cannot hide in the embeddings — the layers have to compute it. This probes **knowledge capacity**;
- **Manipulation (state tracking)**: three permutations $g_0,g_1,g_2$ acting on 5 states. Feed a string of symbols, apply them in order starting from state 0, output the final state. The three rules are trivial to memorize; the hard part is **chaining them eight times**. This probes **knowledge manipulation**.

Both tasks demand the answer **directly**, with no intermediate steps written down — so the only way to "think longer" is to loop.

> This is not the paper's Mano task; it is a substitute that shows a usable gap within two minutes of laptop CPU. Compare the shape of the result, not the absolute numbers.
""",
r"""
The backbone is a tiny decoder-only Transformer. `loops` decides how many times the same stack runs — **weights fully shared**. That is the entire architectural change behind a LoopLM.
""",
r"""
## 3 · The memory task: looping does not help

Three configurations, matched on parameters and on compute respectively:

| configuration | parameters | compute per token |
|---|---|---|
| `2 layers × 1 pass` | 1× | 1× |
| `2 layers × 4 passes` (looped) | 1× | 4× |
| `8 layers × 1 pass` (iso-FLOP) | 4× | 4× |

If looping raised **knowledge capacity**, the second row would clearly beat the first.
""",
r"""
## 4 · The manipulation task: now the gap appears

Same three configurations, now on state tracking. The model has to apply three transition rules eight times in order, with nothing written down in between.
""",
r"""
On the memory task looping did not merely fail to help — it lost ground. A reasonable reading: at equal training steps, gradients have to cross four times the depth, which is harder to optimize; and since this task needs no depth at all, looping is pure overhead. The paper puts it more carefully — looping **does not increase** knowledge capacity.

## 5 · Why the exit distribution collapses

How many loops are enough? Ouro attaches an **exit gate** $\lambda_t$ to each pass and lets the model learn "how long should this token think". The distribution over exit steps is

$$p(t) = \lambda_t \prod_{j<t}(1-\lambda_j), \qquad p(T_{\max}) = \prod_{j<T_{\max}}(1-\lambda_j)$$

and training minimizes the loss in expectation under $p(t)$. Here is the trouble: deeper steps naturally have lower loss, so the gradient pushes probability mass deeper → the deep step gets more training signal → its loss drops further → more mass follows. The paper calls this self-reinforcement **collapse onto $T_{\max}$** (Ouro §3.3), and fixes it with an entropy term under a uniform prior.

We run both: $\beta=0$ (off) and $\beta=0.3$ (on). The task switches to **mixed-length** state tracking, so that samples differ in difficulty.
""",
r"""
## 6 · Does the depth allocation follow difficulty?

Not collapsing is only the floor. What matters is **allocation by difficulty**: short chains take fewer passes, long ones take more.
""",
r"""
## 7 · The price of exiting early

At inference you need not run all $T_{\max}$ passes: pick a threshold $q$ and stop at the first step where the cumulative exit probability crosses it (Ouro follows the Q-exit rule from PALBERT). A small $q$ exits early and saves compute, a large one thinks longer. Sweeping it shows where a looped model actually saves work.
""",
r"""
## 8 · The numbers in the paper, and two caveats

| | Ouro-1.4B (4 loops) | Qwen3-4B-Base |
|---|---|---|
| BBH | **71.02** | 70.95 |
| GSM8K | **78.92** | 72.86 |
| MATH500 | **82.40** | 59.60 |

| | Ouro-2.6B (4 loops) | Qwen3-8B-Base |
|---|---|---|
| MMLU-Pro | **55.73** | 53.72 |
| BBH | **80.46** | 77.65 |
| MATH500 | **90.85** | 62.30 |

Quoted from Ouro §5.1 (arXiv 2510.25741); both models are pre-trained on 7.7T tokens with $T_{\max}=4$.

**Caveat one**: what you save is parameters, not compute. Four loops means four forward passes. What you buy is a small model's weight footprint with a large model's reasoning; the compute savings come from exiting early.

**Caveat two**: looping and explicit chain-of-thought are different roads. One more loop costs one forward pass and $T$ sets of KV; one more chain-of-thought token costs a full forward pass and has to be written into the context.
""",
r"""
## Exercises

1. **Input injection**: the Huginn line re-injects the token embedding into the hidden state at every pass ($h \leftarrow M_N(h+e)$) so the loop does not wash the input away; Ouro does not. Add that one line to `Loop.hidden` and retrain — on our setup it came out **worse** (97.6% → 91.2% at the same 1200 steps), but that is one observation on one toy, and different hyper-parameters or tasks could easily flip it. [Towards Looped Models Done Right](https://arxiv.org/abs/2610.23036) compares these topologies head to head and is worth reading alongside.
2. **Extrapolation**: trained at $T_{\max}=4$, what happens at 6 or 8 passes at inference? Ouro reports that performance keeps improving for a while past the training depth.
3. **KV reuse**: in section 1 the KV cache grows linearly with the loop count. Try keeping only the last pass's K/V (earlier passes read the previous pass's cache) and see how much accuracy you lose — this trade-off is unavoidable when deploying a looped model.
""",
]

CODE = {
 # 0 setup
 "# 视频里引用的实验数字都来自这里": "# every number quoted in the video comes from here",
 # 1 cost
 "# 一层的注意力 + FFN 参数（忽略 norm 和 bias）": "# attention + FFN parameters of one layer (norms and biases ignored)",
 "# QKVO；SwiGLU 的三个矩阵": "# QKVO; the three SwiGLU matrices",
 "# Ouro-2.6B，arXiv 2510.25741 §4": "# Ouro-2.6B, arXiv 2510.25741 section 4",
 "f\"{'配置':<30}{'参数':>10}{'每 token FLOPs':>18}{'KV 条目 / token':>18}\"":
 "f\"{'configuration':<34}{'params':>10}{'FLOPs / token':>16}{'KV entries / token':>20}\"",
 '"48 层，单遍（基线）"': '"48 layers, one pass (baseline)"',
 '"48 层，循环 4 次（Ouro）"': '"48 layers, looped 4x (Ouro)"',
 '"192 层，单遍（同算力）"': '"192 layers, one pass (iso-FLOP)"',
 'print(f"{name:<30}{p/1e9:>8.2f}B{flops/1e9:>16.1f}G{kv:>18,}")':
 'print(f"{name:<34}{p/1e9:>8.2f}B{flops/1e9:>14.1f}G{kv:>20,}")',
 "f\"\\n循环 4 次和 192 层单遍：算力一样、KV 一样，参数差 {cost['deep']['params']/cost['loop']['params']:.1f} 倍。\"":
 "f\"\\nLooped 4x versus 192 layers: same FLOPs, same KV, {cost['deep']['params']/cost['loop']['params']:.1f}x the parameters.\"",
 '"省的是参数和权重显存，不是计算——真正省算力的是后面的『早退』。"':
 '"What is saved is parameters and weight memory, not computation. The compute savings come from early exit, later on."',
 # 2 tasks
 "# 三个置换，一起能生成 S5": "# three permutations; together they generate S5",
 "# 状态跟踪：[BOS, 符号…, EOS] → 最终状态": "# state tracking: [BOS, symbols..., EOS] -> final state",
 "# 记忆：50×50 = 2500 条事实": "# memory: 50x50 = 2500 facts",
 "# 记忆：[BOS, a, b, EOS] → 查好的属性": "# memory: [BOS, a, b, EOS] -> the attribute looked up",
 '"状态跟踪样例:"': '"a state-tracking sample:"',
 "f\"记忆任务：{NA*NB} 条随机映射，{S} 个可能的属性，信息量下界 {NA*NB*math.log2(S):.0f} bit\"":
 "f\"memory task: {NA*NB} random facts over {S} possible attributes, a lower bound of {NA*NB*math.log2(S):.0f} bits\"",
 'f"两个任务的标签都接近均匀，瞎猜 {1/S:.1%}"':
 'f"labels are near-uniform in both tasks, so guessing gets {1/S:.1%}"',
 # backbone
 "# 返回每一轮循环之后的隐状态": "# hidden states after each pass",
 "# 从最后一个位置读出答案（因果掩码下它看得见全序列）":
 "# read the answer off the last position (under the causal mask it sees the whole sequence)",
 '"2 层 × 1 遍"': '"2 layers x 1 pass"',
 '"2 层 × 4 遍（循环）"': '"2 layers x 4 passes (looped)"',
 '"8 层 × 1 遍（同算力）"': '"8 layers x 1 pass (iso-FLOP)"',
 "f\"  {name:<22}参数 {sum(p.numel() for p in m.parameters())/1e3:>6.0f}k   准确率 {out[name]:>6.1%}\"":
 "f\"  {name:<28}{sum(p.numel() for p in m.parameters())/1e3:>6.0f}k params   accuracy {out[name]:>6.1%}\"",
 # 3 memory
 '"记忆任务："': '"memory task:"',
 'f"\\n同参数下多循环 3 遍：{d_loop:+.1%}；参数翻 4 倍：{d_size:+.1%}"':
 'f"\\nThree extra loops at equal parameters: {d_loop:+.1%}. Four times the parameters: {d_size:+.1%}"',
 '"Ouro §6.1 在 1M–40M 参数、2 万–50 万条合成传记上测同一件事，循环和非循环都停在约 2 bit/参数——"':
 '"Ouro section 6.1 measures the same thing on 1M-40M parameter models and 20k-500k synthetic biographies:"',
 '"知识容量由参数决定，循环改不了。"':
 '"looped and non-looped both settle at about 2 bits per parameter. Capacity is set by parameters; looping cannot move it."',
 # 4 manipulation
 '"操纵任务（状态跟踪）："': '"manipulation task (state tracking):"',
 'f"\\n同参数下循环带来的增量：记忆 {g_mem:+.1%}，操纵 {g_man:+.1%}"':
 'f"\\nWhat looping adds at equal parameters: memory {g_mem:+.1%}, manipulation {g_man:+.1%}"',
 '"Ouro §6.2 的 Mano 任务上，同参数的 3 层循环 4 次在最难一档拿到 92.2%，而算力相同的 12 层单遍只有 34.8%。"':
 '"On Ouro section 6.2\'s Mano task, 3 layers looped 4 times reaches 92.2% at the hardest level, while the iso-FLOP 12-layer model gets 34.8%."',
 # 5 collapse
 "# 每一轮的预测，和这一轮的退出概率": "# per-pass predictions, and the exit probability of that pass",
 "# 剩下的质量全给最后一步": "# whatever mass is left goes to the final step",
 "# 均匀先验下的熵，越大越铺开": "# entropy under a uniform prior; larger means more spread out",
 '"不加熵正则"': '"no entropy term"',
 '"加熵正则 β=0.3"': '"entropy term, beta=0.3"',
 "f\"   平均深度 {float((f * np.arange(1, T_MAX+1)).sum()):.2f}   最深一步占 {f[-1]:.1%}\"":
 "f\"   mean depth {float((f * np.arange(1, T_MAX+1)).sum()):.2f}   deepest step holds {f[-1]:.1%}\"",
 'print(f"{tag:<16}p(t) = "': 'print(f"{tag:<24}p(t) = "',
 # 6 difficulty
 '"加熵正则"': '"with entropy term"',
 "f\"链长 {k} → {v['depth']:.2f} 步\"": "f\"length {k} -> {v['depth']:.2f} passes\"",
 'print(f"{tag:<12}"': 'print(f"{tag:<20}"',
 # 7 q sweep
 "# 最后一步兜底，免得浮点误差让 q=1 退回第一步":
 "# pin the last step to 1 so floating point does not send q=1 back to the first step",
 "f\"{'阈值 q':>8}{'平均深度':>12}{'准确率':>10}\"":
 "f\"{'threshold q':>12}{'mean depth':>12}{'accuracy':>10}\"",
 'print(f"{q:>8.2f}{d:>12.2f}{a:>10.1%}")': 'print(f"{q:>12.2f}{d:>12.2f}{a:>10.1%}")',
 'f"\\n一律跑满 {T_MAX} 步：{full:.1%}"': 'f"\\nAlways running all {T_MAX} passes: {full:.1%}"',
 "f\"q=0.25 时平均只转 {rows[1][1]:.2f} 圈，准确率 {rows[1][2]:.1%}，和跑满的 {full:.1%} 基本持平——省下的算力是实打实的。\"":
 "f\"At q=0.25 the average is {rows[1][1]:.2f} passes at {rows[1][2]:.1%}, level with the {full:.1%} of running all of them. The compute saved is real.\"",
 '"（中间几档比跑满还高一点点，差距在千分之几，这个规模的测试集上不必当真。）"':
 '"(a couple of middle settings edge above the full run by a fraction of a percent; on a test set this size that is noise.)"',
 '"Ouro 在真实模型上报告，深度自适应解码的算力–准确率曲线 Pareto 优于固定深度（arXiv 2608.09444）。"':
 '"On real models, depth-adaptive decoding is reported to Pareto-dominate fixed depth (arXiv 2608.09444)."',
 # 8 vs CoT
 "f\"{'方式':<24}{'额外前向':>10}{'额外 KV':>16}\"":
 "f\"{'approach':<28}{'extra forwards':>16}{'extra KV':>18}\"",
 "f\"{'循环 4 次':<24}{T_MAX - 1:>10}{'3 套 / 层':>16}\"":
 "f\"{'looped 4x':<28}{T_MAX - 1:>16}{'3 sets per layer':>18}\"",
 "f\"{f'CoT 写 {cot_tokens} 个 token':<24}{cot_tokens:>10}{f'{cot_tokens} 个位置':>16}\"":
 "f\"{f'CoT, {cot_tokens} tokens':<28}{cot_tokens:>16}{f'{cot_tokens} positions':>18}\"",
 # tail
 'f"\\n总耗时 {time.time() - T_START:.0f} 秒"': 'f"\\nTotal {time.time() - T_START:.0f} s"',
 '"已写入 results.json："': '"written to results.json:"',
}
