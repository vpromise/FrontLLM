"""English version of the episode 7 notebook: one MARKDOWN entry per text cell, CODE maps Chinese inside code cells."""

MARKDOWN = [
r"""
# Episode 7 · Lookup-Table Memory: giving the Transformer a real hash table

Companion to episode 7 of *Frontier LLMs, Dissected*. MoE made **computation** sparse, but to remember a fixed phrase like "Diana, Princess of Wales" a model still has to reassemble it piece by piece through the first few layers of attention and feed-forward — using computation to simulate a lookup. [Engram](https://arxiv.org/abs/2601.07372) adds the missing primitive: **conditional memory**, one hashed table read, O(1), at zero FLOPs. You will do six things yourself:

1. **Count the cost**: to store ten thousand fixed mappings, how many parameters does an MLP need, and how many does a table need;
2. **Tokenizer compression**: why `Apple` and ` apple` have to be folded into one id first;
3. **Multi-head hashing**: how large a table, how many heads, and why prime lengths — what it does to the collision rate;
4. **Context-aware gating**: when the retrieved memory contradicts the context, does that scalar gate close by itself;
5. **The U-shaped allocation law**: with a fixed sparse-parameter budget, how to split it between *computing* and *remembering*;
6. **Switch the memory off**: factual knowledge collapses, reading comprehension barely moves — the functional dividing line from the paper.

Runs in about a minute on a laptop CPU.

> These small experiments are here to **make the mechanisms described in the papers visible**. Every reported effect is quoted from the original work, with the source named; nothing here ranks one lab against another.
""",
r"""
## 1 · What it costs to remember by computing

Start by framing the problem. Say you need to store $R$ fixed mappings ("this 3-gram → this vector". Two ways to keep them:

- **By computing**: an MLP that squeezes the one-hot N-gram through a hidden layer and reads it back out. Everything has to fit into one set of weights, capacity is bounded by the hidden width, and *every* token multiplies through the whole matrix;
- **By lookup**: an $M \times d$ table, hash to a row, take it. Parameters grow linearly with $M$, but **each token touches exactly one row** and the FLOPs do not move.

Below, the arithmetic for Engram's actual configuration in DeepSeek-V4.1-Flash (orders 2/3/4, 8 hash heads each, ~16M entries per head).
""",
r"""
## 2 · Tokenizer compression: fold the synonyms first

An N-gram is going to be the **key** of a lookup table, so the key had better be stable. But a subword tokenizer, built for lossless reconstruction, hands `Apple`, ` apple` and `APPLE` different ids — one word split across several keys, each getting only a slice of the training signal.

Engram first applies a **vocabulary projection** $P: V \to V'$ that folds raw ids into canonical ones by NFKC normalization, lowercasing and so on. The paper reports a **23%** cut in effective vocabulary size on a 128k tokenizer (§2.2). Below, the same folding on a small vocabulary.
""",
r"""
## 3 · Multi-head hashing: how big a table before collisions stop mattering

The space of N-grams is astronomical — a 128k vocabulary already has $2 \times 10^{15}$ possible 3-grams — so you cannot give each one a parameter. Engram hashes: a lightweight **multiplicative-XOR** hash $\varphi_{n,k}$ drops the N-gram into a table of $M_{n,k}$ rows, and **the table length is prime**.

A single head will collide, so each order $n$ gets $K$ heads, each with its own hash and its own prime length. Two N-grams only get genuinely confused if they collide **on all $K$ heads at once** — probability of a single head's, raised to the $K$-th power.

Let's build the multiplicative-XOR hash and count.
""",
r"""
## 4 · Context-aware gating: close the gate on a bad read

What comes back from the table is a **context-independent prior**: hashes collide, and words are ambiguous ("Apple" the fruit or the company). So Engram does not add it to the residual stream directly. The current hidden state $h_t$ acts as a Query, the memory $e_t$ as Key and Value, and the result is one scalar gate:

$$\alpha_t = \sigma\!\left(\frac{\mathrm{RMSNorm}(h_t)^\top \mathrm{RMSNorm}(k_t)}{\sqrt{d}}\right), \qquad \tilde v_t = \alpha_t \cdot v_t$$

If the memory matches the context the gate opens; if it does not, the gate goes to zero and the noise is suppressed. Three constructed cases below.
""",
r"""
## 5 · The U-shaped allocation law: part computing, part remembering

The paper's central result comes from **Sparsity Allocation**: within a fixed sparse-parameter budget, sweep the share $\rho$ given to MoE from 0 to 100% and validation loss traces a **U**. Both ends are bad — pure MoE has to rebuild static patterns with depth, pure memory has no conditional computation left. At the 10B scale the optimum sits at $\rho \approx 75\%\text{–}80\%$, with loss falling from 1.7248 to 1.7109 (§3.1).

The toy below reproduces the *shape*. Half the task is **lookup-type** (a fixed 3-gram → a fixed answer, which can only be memorized), half is **compute-type** (modular addition of two tokens, which can only be computed). The model is an MLP (computing) plus a hash table (remembering), with **total parameters held fixed** — only the split changes.

> This shows *why* the curve is U-shaped; the absolute position means nothing at this scale. The paper's $\rho^\star$ was measured at 5.7B and 9.9B.
""",
r"""
## 6 · Deterministic addressing: the indices are known in advance

Here is a hard advantage over MoE routing. Which expert MoE picks depends on the hidden state, so you have to wait for it. An Engram row number depends **only on the input tokens**: the moment a sequence arrives, every index at every layer and position is fixed, and a background RDMA transfer can fetch those rows from host memory while the earlier layers are still computing.

The paper puts a **100B-parameter table entirely in host memory** and measures an end-to-end throughput cost of only **1.9% / 2.8%** on 4B / 8B dense backbones (§6.4, table 4).

One more property helps: natural-language N-grams are Zipfian, so a small set of popular N-grams takes most of the accesses. Below, a Zipf-distributed access trace and the hit rate of a cache that holds only 1% of the table.
""",
r"""
## 7 · Switch the memory off: knowledge collapses, comprehension stays

The paper runs a blunt stress test: after training, zero out the sparse memory output at inference time, leaving the backbone untouched. The result is a sharp functional dividing line (§6.3, figure 6):

- **factual knowledge** retains only **29%–44%** (TriviaQA: 29%);
- **reading comprehension** holds **81%–93%** (C3: 93%).

So the knowledge really did move into the table, while the context-dependent abilities stayed in the backbone. Below, the same operation on a model trained in section 5: zero the hash table, then look at lookup-type and compute-type samples separately.
""",
r"""
The direction matches the paper: with the memory cut, **only the lookup-type samples drop**, while the compute-type ones are untouched (they even rise slightly — one source of noise is gone).

The magnitude is far smaller, though: the paper falls to 29%, here it loses about a tenth. The reason is worth stating. In the toy, the MLP **has nothing else to do**, so during training it happily memorizes those few thousand rules as well, and there is a substitute in place when the table is removed. A real backbone has to handle reasoning, context and generation at once, and rote memorization is pure overhead for it — the paper's mechanistic analysis shows exactly this: with Engram present, the backbone's early layers stop doing "static reconstruction", which effectively makes the network **deeper** (§6.1). That is why the dividing line there is so steep.

This is also worth remembering when reading papers: a mechanism that is "right in direction, small in magnitude" at toy scale often means its real value only shows up once resources get tight.

## Summary

| Problem | What they do | Source |
|---|---|---|
| The Transformer has no lookup primitive | Conditional memory: hash the N-gram, read one row, O(1) | Engram §2.1 |
| The N-gram space explodes | Multi-head hashing with prime table lengths; confusion needs every head to collide | Engram §2.2 |
| One word split across several keys | Vocabulary projection, NFKC + lowercase folding, −23% effective size on 128k | Engram §2.2 |
| The retrieved memory may be noise | Context-aware gating: $h$ is the Query, a bad match closes the gate | Engram §2.3 |
| How to split the sparse budget | The U-shaped law: 20%–25% to memory is optimal | Engram §3.1 |
| The table is too large for GPU memory | Indices depend only on input tokens, so prefetch; Zipfian multi-level cache | Engram §2.5, §6.4 |
| Optimizer state too large in training | Momentum + Sinkhorn balancing instead of Adam, learning rate ×5 | V4.1-Flash §2.5 |
| What it looks like in production | 196B memory parameters, orders {2,3,4}, 8 heads, 16M entries per head, FP8 | V4.1-Flash §2.4.2 |

## Exercises

1. In section 3, swap the prime 4099 for 4096 and make every input 3-gram a multiple of 16. What happens to the collision rate?
2. In section 5, drop the share of lookup-type samples from 50% to 20%. Which way does the bottom of the U move?
3. In section 5, change `idx` from hashing to "pick the top-1 slot using the hidden state" (that is, MoE-style routing). Can you still prefetch?
""",
]

CODE = {
 "# 视频里引用的实验数字都来自这里": "# every number quoted in the video comes from here",
 # 1 算账
 "# 记忆向量维度；要记住的映射条数": "# memory vector width; how many mappings to store",
 "# 一个两层 MLP 的参数量": "# parameters of a two-layer MLP",
 "# 每个 token 的乘加数": "# multiply-adds per token",
 "# 每个 token 取回的行数": "# rows fetched per token",
 "f\"Engram 一个模块：{tbl/1e9:.0f}B 参数，每个 token 只取 {look} 行，共 {look * ENGRAM['dim_per_order'] // ENGRAM['heads']:,} 个数\"":
 "f\"one Engram module: {tbl/1e9:.0f}B parameters, and each token reads just {look} rows, {look * ENGRAM['dim_per_order'] // ENGRAM['heads']:,} numbers in all\"",
 "f\"V4.1-Flash 两个模块合计 196B 记忆参数，骨干 552B，每 token 激活 8B\\n\"":
 "f\"V4.1-Flash: two modules, 196B memory parameters, a 552B backbone, 8B activated per token\\n\"",
 "'MLP 隐层'": "'MLP hidden'",
 "'参数'": "'params'",
 "'每 token 乘加'": "'mult-adds/token'",
 "\"\\n查表：参数想加多少加多少，每 token 的乘加数恒为 0——这就是“记忆与计算解耦”\"":
 "\"\\nA table: add as many parameters as you like, the per-token multiply-adds stay at zero. That is what 'decoupling memory from computation' means\"",
 # 2 压缩
 "# 子词 tokenizer 的典型产物：同一个词的多种写法各占一个 ID": "# what a subword tokenizer gives you: each spelling of one word gets its own id",
 "# 一批无需合并的普通 token": "# ordinary tokens that need no folding",
 "f\"原始词表 {len(VOCAB)} 个 ID → 规范 ID {len(uniq)} 个，缩减 {1 - len(uniq)/len(VOCAB):.1%}\"":
 "f\"raw vocabulary {len(VOCAB)} ids → {len(uniq)} canonical ids, a {1 - len(uniq)/len(VOCAB):.1%} cut\"",
 "print(\"例：\", {t: canon(t) for t in VOCAB[:6]})": "print(\"for example:\", {t: canon(t) for t in VOCAB[:6]})",
 "f\"\\n同一个词的训练信号：压缩前最多分散在 {hits_raw.max() * 6} 个键上，压缩后集中到 {hits_can.max()} 次命中同一个键\"":
 "f\"\\ntraining signal for one word: spread over up to {hits_raw.max() * 6} keys before, concentrated into {hits_can.max()} hits on a single key after\"",
 # 3 哈希
 "# 轻量乘法-异或哈希": "# a lightweight multiplicative-XOR hash",
 '"""所有头上同时相撞的 N-gram 对，占全部对数的比例"""': '"""fraction of N-gram pairs that collide on every head at once"""',
 "# 每个“全头组合”被几个 N-gram 占用": "# how many N-grams share each full combination of head indices",
 "# 一万两千个 3-gram": "# twelve thousand 3-grams",
 "# 表长取素数：拿一批“对齐到 16 的倍数”的 token ID 来试，这是实际词表里常见的结构":
 "# prime table length: try a batch of token ids aligned to multiples of 16, a structure real vocabularies do have",
 "'表长'": "'table len'",
 "'头数'": "'heads'",
 "'全撞比例'": "'all-head collisions'",
 "\"\\n每加一个头，全撞概率就再乘一次表长的倒数——撞一次没关系，要所有头一起撞才会被混为一谈\"":
 "\"\\nevery extra head multiplies the collision probability by another 1/M. One collision is harmless; being confused needs all heads to collide\"",
 "f\"\\n{'输入':<20}{'4096 = 2^12':>14}{'4099 素数':>12}\"": "f\"\\n{'input':<20}{'4096 = 2^12':>14}{'4099 prime':>12}\"",
 '(("随机 token", G), ("对齐到 16 的倍数", G_ALIGNED))': '(("random tokens", G), ("multiples of 16", G_ALIGNED))',
 # 4 门控
 "# 记忆大体上是上下文要的，但带噪声": "# memory roughly matches what the context wants, with noise",
 "# 哈希撞出来的无关记忆": "# an unrelated row, the kind a hash collision gives you",
 "# 与上下文相反": "# the opposite of what the context wants",
 "'情形'": "'case'",
 "'门的均值'": "'mean gate'",
 "'中位数'": "'median'",
 "'>0.5 的比例'": "'share > 0.5'",
 '(("一致", e_match), ("无关", e_noise), ("矛盾", e_anti))': '(("match", e_match), ("unrelated", e_noise), ("contradicting", e_anti))',
 'RESULTS["gate"]["矛盾"]': 'RESULTS["gate"]["contradicting"]',
 'RESULTS["gate"]["一致"]': 'RESULTS["gate"]["match"]',
 # 5 分配
 "# 查表型：这些 3-gram 的答案是死记的，没有任何规律": "# lookup-type: the answers to these 3-grams are arbitrary, pure memorization",
 "# 一半查表型，一半计算型": "# half lookup-type, half compute-type",
 "# 计算型：后两个 token 的模加": "# compute-type: modular addition of the last two tokens",
 '"""rho = 给 MLP（算）的参数份额，剩下的给哈希记忆表（记）。两者总参数固定"""':
 '"""rho = share of parameters given to the MLP (computing); the rest goes to the hash table (remembering). The total is fixed"""',
 "# MLP 隐层宽度随 ρ 伸缩": "# MLP hidden width scales with rho",
 "# 记忆槽数随 1−ρ 伸缩；一个槽直接存一份 logits": "# number of slots scales with 1-rho; each slot stores one set of logits",
 "# 确定性寻址：行号只看输入 token": "# deterministic addressing: the row depends only on the input tokens",
 "f\"ρ={r:.1f}  MLP 隐层 {m.hid:<5} 记忆槽 {m.M:<6} 参数 {m.params/1000:.0f}k   验证损失 {l:.4f}\"":
 "f\"rho={r:.1f}  hidden {m.hid:<5} slots {m.M:<6} params {m.params/1000:.0f}k   val loss {l:.4f}\"",
 "f\"\\n最低点在 ρ={best:.0%}；两端都更差——这就是论文那条 U 形曲线的形状\"":
 "f\"\\nthe minimum sits at rho={best:.0%}, and both ends are worse. That is the shape of the paper's U\"",
 # 6 预取
 "# 论文表 4": "# paper, table 4",
 "f\"{k:<10} 基线 {base:>9,.0f} tok/s → 挂 100B Engram（放主机内存）{off:>9,.0f} tok/s   掉 {1 - off/base:.1%}\"":
 "f\"{k:<10} baseline {base:>9,.0f} tok/s → with a 100B Engram in host memory {off:>9,.0f} tok/s   a {1 - off/base:.1%} drop\"",
 "# Zipf：少数 N-gram 占掉大部分访问": "# Zipf: a few N-grams take most of the accesses",
 "f\"\\n{'缓存容量':<16}{'命中率':>10}\"": "f\"\\n{'cache size':<16}{'hit rate':>10}\"",
 "f\"{frac:>8.1%} 的表项{hit:>14.1%}\"": "f\"{frac:>8.1%} of the table{hit:>12.1%}\"",
 "\"\\n热的那一小撮留在显存，长尾留在主机内存甚至 SSD——论文说的多级缓存\"":
 "\"\\nthe hot few stay in GPU memory, the long tail lives in host DRAM or even on SSD. That is the paper's multi-level cache\"",
 # 7 消融
 "# 取记忆占大头的那个配置：规则多到 MLP 记不下，只能靠表":
 "# the memory-heavy configuration: more rules than the MLP can hold, so the table has to carry them",
 "'样本类型'": "'sample type'",
 "'原始准确率'": "'accuracy'",
 "'关掉记忆'": "'memory off'",
 "'保留比例'": "'retained'",
 '(("查表型", Mte), ("计算型", ~Mte))': '(("lookup-type", Mte), ("compute-type", ~Mte))',
 'RESULTS["ablate"]["查表型"]': 'RESULTS["ablate"]["lookup-type"]',
 'RESULTS["ablate"]["计算型"]': 'RESULTS["ablate"]["compute-type"]',
 "f\"全部完成，用时 {time.time()-T_START:.0f}s；结果已写入 results.json\"":
 "f\"all done in {time.time()-T_START:.0f}s; results written to results.json\"",
}
