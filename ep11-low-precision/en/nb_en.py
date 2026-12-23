"""English version of the episode 11 notebook: one MARKDOWN entry per text cell, CODE maps Chinese inside code cells."""

MARKDOWN = [
r"""
# Episode 11 · Low precision and co-design: how many bits per number

Companion to episode 11 of *Frontier LLMs, Dissected*. The number of bits per value decides how much memory a model needs and how fast its weights can be moved. In a few years we went from FP16 to FP8 and on to FP4 — and it is **already in use in open models**: [gpt-oss](https://arxiv.org/abs/2508.10925) stores its expert weights in MXFP4, DeepSeek-V4 runs its expert weights and sparse-attention index in FP4, and [DeepSeek-V4.1-Flash](https://arxiv.org/abs/2609.19969) puts the main KV cache in FP4 too.

You will do five things yourself:

1. **See which numbers FP4 and FP8 can represent**;
2. **Block scaling**: how MXFP4 and NVFP4 are laid out, and why outliers hurt;
3. **Tile scaling in FP8**: what DeepSeek-V3 did during training;
4. **Lossless FP4 → FP8**: the key step in DeepSeek-V4's quantization-aware training;
5. **Quantization-aware training (QAT)**: let the model adapt to low precision while training.

Everything runs in under a minute on a laptop CPU.

> These small experiments are here to **make the mechanisms described in the papers visible**. Every effect reported on real models is quoted from the original work, with the source named.
""",
r"""
## 1 · What 4 bits can say

A float is a sign bit, exponent bits and mantissa bits.

- **FP4 (E2M1)**: 1 + 2 + 1. Only 8 non-negative values: 0, 0.5, 1, 1.5, 2, 3, 4, 6.
- **FP8 (E4M3)**: 1 + 4 + 3. Maximum 448, smallest positive $2^{-9}$.
""",
r"""
## 2 · Block scaling

With so few levels you cannot use them directly. Instead **a few numbers share one scale**: divide by it to land in the FP4 range, store 4 bits each, multiply back when you use them.

| Format | Numbers per block | Scale | Average bits / value |
|---|---|---|---|
| [MXFP4](https://arxiv.org/abs/2310.10537) (OCP standard) | 32 | 8 bit, a power of two | 4 + 8/32 = 4.25 |
| [NVFP4](https://arxiv.org/abs/2509.25149) | 16 | 8-bit float (E4M3), plus one FP32 per tensor | ≈ 4.5 |
""",
r"""
One outlier stretches the scale of the whole block, and the other numbers are squeezed towards zero. **The smaller the block, the fewer numbers one outlier drags down**, at the price of more bits spent on scales. Measured on data with outliers:
""",
r"""
The NVFP4 paper does two more things about this: a random Hadamard transform to spread outliers out, and stochastic rounding to keep gradient estimates unbiased (arXiv 2509.25149).

## 3 · FP8 training: scaling by tiles

DeepSeek-V3 used **fine-grained scaling** in FP8 training: activations in 1×128 tiles, weights in 128×128 blocks, one scale each ([arXiv 2412.19437](https://arxiv.org/abs/2412.19437), section 3.3). Again so that one large number cannot spoil the whole matrix.
""",
r"""
## 4 · Lossless FP4 → FP8

For FP4 quantization-aware training, DeepSeek-V4 quantizes the weights to FP4 and then **converts them back to FP8 to compute**, so the FP8 training framework needs no change. The paper says this step is lossless: FP8 has two more exponent bits, so as long as the ratio between the scales of the FP4 sub-blocks (1×32) inside one FP8 block (128×128) stays under a threshold, all the fine-grained scale information fits in FP8's dynamic range (DeepSeek-V4, section 5.2.1).

What is the threshold? Sweep it.
""",
r"""
This $2^{14}$ follows from the choice of scale used here (the paper only says "a certain threshold", and that current weights satisfy it empirically).

## 5 · Quantization-aware training

Quantize after training (PTQ) and the model has never seen rounding error. **QAT** keeps a high-precision master copy of the weights; the forward pass uses the quantized values; the backward pass pretends the rounding is not there and passes gradients straight to the master weights (the straight-through estimator, STE).

A very small classifier shows the mechanism.
""",
r"""
DeepSeek-V4 does its QAT in **post-training**, together with the teacher and reference models; rollouts and inference use native FP4 weights, so sampling behaves exactly like deployment.

## 6 · Where open models use it

| Model | Where low precision is used | In the report |
|---|---|---|
| DeepSeek-V3 | FP8 training with tile scaling | activations 1×128, weights 128×128 |
| gpt-oss | expert weights in MXFP4 (4.25 bit) | the 120B model fits on one 80 GB card |
| DeepSeek-V4 | expert weights and the QK path of the sparse-attention indexer in FP4 | on current hardware FP4×FP8 peaks no higher than FP8×FP8; in theory 1/3 more efficient on future hardware |
| DeepSeek-V4.1-Flash | main KV cache stored in MXFP4 | nearly half the size of the FP8 cache; the sliding-window cache is sensitive and stays in FP8 |
""",
r"""
## Exercises

1. **Hadamard transform**: multiply by a random orthogonal matrix before quantizing and undo it afterwards. What does the error on the outlier data of section 2 become?
2. **Stochastic rounding**: round up or down with probability set by distance. A single error gets larger — what about the average over many?
3. **Rounding the scale**: replace the MX-style "round up to a power of two" with "round down". What happens when the largest value is clipped?
""",
]

CODE = {
 "# 视频里引用的实验数字都来自这里": "# every number quoted in the video comes from here",
 "# 次正规数": "# subnormals",
 '"""按绝对值就近舍入到 grid（超出范围的截到最大值），符号保留。"""': '"""Round magnitudes to the nearest grid value (clipping at the top), keeping the sign."""',
 'f"E2M1 的非负取值（{len(E2M1)} 个）：{\', \'.join(f\'{v:g}\' for v in E2M1)}"': 'f"non-negative E2M1 values ({len(E2M1)}): {\', \'.join(f\'{v:g}\' for v in E2M1)}"',
 'f"E4M3 的非负取值共 {len(E4M3)} 个，最大 {E4M3[-1]:g}，最小正数 {E4M3[1]:.6f}"': 'f"E4M3 has {len(E4M3)} non-negative values, max {E4M3[-1]:g}, smallest positive {E4M3[1]:.6f}"',
 '"""按 block 个数一组做 FP4 量化再还原。pow2=True：缩放因子取 2 的整数次幂（MX 式），否则取 E4M3（NV 式）。"""':
 '"""FP4-quantize in groups of `block` and dequantize. pow2=True: power-of-two scale (MX style), else E4M3 (NV style)."""',
 "# 向上取整，避免最大值被截掉": "# round up so the largest value is not clipped",
 "# 张量级缩放": "# per-tensor scale",
 "# 塞进一个离群值": "# plant one outlier",
 '(("普通的一组", demo), ("同一组，多一个离群值", demo_out))': '(("ordinary block", demo), ("same block plus one outlier", demo_out))',
 'f"{name}：缩放因子 {2.0 ** np.ceil(np.log2(np.abs(v).max() / 6)):g}，其余 31 个数里有 {(q[others] == 0).sum()} 个被舍成 0，相对误差 {rel_err(q[others], v[others]):.0%}"':
 'f"{name:<28} scale {2.0 ** np.ceil(np.log2(np.abs(v).max() / 6)):g}; {(q[others] == 0).sum()} of the other 31 round to 0; relative error {rel_err(q[others], v[others]):.0%}"',
 "# 1% 的离群值": "# 1% outliers",
 'f"每组 {block:>2} 个   平均 {4 + 8 / block:.2f} bit   相对误差 {e:.1%}"': 'f"block {block:>2}   {4 + 8 / block:.2f} bits on average   relative error {e:.1%}"',
 '"""tile=None：整张量一个缩放因子；否则按 (行块, 列块) 缩放。"""': '"""tile=None: one scale for the whole tensor; otherwise scale per (row, column) tile."""',
 "# 3 个特别大的元素": "# three very large entries",
 '[("整张量一个缩放", None), ("按 128×128 分块", (128, 128)), ("按 32×32 分块", (32, 32))]':
 '[("one scale per tensor", None), ("128×128 tiles", (128, 128)), ("32×32 tiles", (32, 32))]',
 'f"{name:<14} 小权重里被舍成 0 的比例 {zero:6.1%}    小权重的相对误差 {err:.1%}"': 'f"{name:<22} small weights rounded to 0: {zero:6.1%}    relative error on them {err:.1%}"',
 '"""一个 FP8 块里放 16 个 FP4 子块，缩放因子最大最小相差 2^ratio_log2。返回能否逐位无损。"""':
 '"""Sixteen FP4 sub-blocks in one FP8 block, scales up to 2^ratio_log2 apart. Returns whether the round trip is bit-exact."""',
 "# FP4 子块还原出的精确值": "# exact values of the FP4 sub-blocks",
 "# FP8 块缩放（6·2^6 = 384 ≤ 448）": "# FP8 block scale (6·2^6 = 384 ≤ 448)",
 'f"缩放因子之比 ≤ 2^{max(ok)} 时逐位无损，到 2^{max(ok) + 1} 就丢精度了"': 'f"bit-exact while the scale ratio is ≤ 2^{max(ok)}; precision is lost at 2^{max(ok) + 1}"',
 "# 前向用量化值，梯度直通": "# quantized forward, straight-through gradient",
 "# 接着做一段 QAT": "# continue with some QAT",
 'f"全精度            {full:.1%}\\n直接量化成 FP4     {ptq:.1%}\\nQAT 之后（FP4）    {qat:.1%}"':
 'f"full precision        {full:.1%}\\nquantized to FP4      {ptq:.1%}\\nafter QAT (FP4)       {qat:.1%}"',
 'f"KV cache：FP8 = 8 bit/数，MXFP4 = 4.25 bit/数，体积比 {4.25 / 8:.0%}"': 'f"KV cache: FP8 = 8 bits per value, MXFP4 = 4.25, size ratio {4.25 / 8:.0%}"',
 'f"总计 {time.time() - T_START:.0f} s"': 'f"Total {time.time() - T_START:.0f} s"',
 '"已写入 results.json：" + "、".join(RESULTS)': '"written to results.json: " + ", ".join(RESULTS)',
}
