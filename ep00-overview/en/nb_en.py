"""English text of ../notebook.py: one MARKDOWN entry per markdown cell, CODE maps the Chinese in code cells."""

MARKDOWN = [r"""
# Episode 0 · The Bottleneck Moved

Companion to episode 0 of *Frontier LLMs, Dissected*. Three small calculations build the intuition for the whole series:

1. In an agent session, **input tokens outnumber output tokens by hundreds to one**;
2. Starting from public configs, we **derive the KV cache byte by byte** for four generations of DeepSeek models, and match the 890 bytes the paper reports;
3. An **adoption matrix**: which techniques five labs chose for their latest models.

Needs only numpy and matplotlib, and runs in seconds.
""", r"""
## 1 · Agents turned the workload into "almost all input"

At every step, a coding agent sends the **entire history** back to the model, plus the tool output it just received. The parameters below are **assumptions**; replace them with statistics from your own logs.
""", r"""
The takeaway: the main cost shifted from "how fast can we generate" to "**can we store the history, and can we move it**".

## 2 · Deriving the KV cache, byte by byte

How many bytes does each token leave behind? Add up what every layer has to store. All configs come from the papers:

| Model | Structure | Source |
|---|---|---|
| DeepSeek-V1 67B | 95 layers, GQA: 8 KV heads × 128 dims, BF16 | [2401.02954](https://arxiv.org/abs/2401.02954) |
| DeepSeek-V3.2 | 61 layers, MLA: 512-dim latent + 64-dim RoPE key, plus the DSA index key | [2512.02556](https://arxiv.org/abs/2512.02556) |
| DeepSeek-V4-Flash | 43 layers: sliding window in the first 2; the rest alternate CSA (4 into 1) and HCA (128 into 1) | [2606.19348](https://arxiv.org/abs/2606.19348) §4.2.1 |
| DeepSeek-V4.1-Flash | 40 layers, but only **4** produce a global KV cache and the rest reuse it; stored in FP4 | [2609.19969](https://arxiv.org/abs/2609.19969) §4.2.1 |
""", r"""
Both numbers match the paper **exactly**. For the two generations in between, the papers give no absolute byte counts. The values below are estimates, checked against the ratios the papers do report.
""", r"""
That 437× factors into several dimensions that **multiply**, and each one maps to later episodes:

- Smaller entries: GQA → MLA → FP4 (episodes 1, 3, 11)
- Several tokens merged into one entry (episode 3)
- One copy shared by several layers (episodes 1, 3)
- Not keeping it in GPU memory at all (episode 4)

## 3 · What five labs chose: convergence and divergence

`2` = adopted, `1` = partial or a variant, `0` = not mentioned in the report, or explicitly not used. This reflects the public reports I have read; not mentioned does not mean not used.
""", r"""
**Sources**: DeepSeek [2609.19969](https://arxiv.org/abs/2609.19969), [2606.19348](https://arxiv.org/abs/2606.19348); Kimi [2607.24653](https://arxiv.org/abs/2607.24653);
Qwen [2608.30320](https://arxiv.org/abs/2608.30320); GLM [2602.15763](https://arxiv.org/abs/2602.15763), [GLM-5.2 model card](https://huggingface.co/zai-org/GLM-5.2), [GLM-5.3-Flash (NVIDIA model card)](https://docs.api.nvidia.com/nim/reference/z-ai-glm-5-3-flash);
MiniMax [M4 technical report](https://github.com/MiniMax-AI/MiniMax-M4). The sparse attention change in Kimi K3.1 Pro comes from a [secondary analysis](https://sebastianraschka.com/blog/2026/kimi-k3-architecture-notes.html) and has not been checked against official material.

## Exercises

1. Replace the parameters in section 1 with your own agent logs. What share of the input could be served from cache?
2. If the V4.1-Flash encoder did not merge 2 tokens into 1, how many bytes would each token need? What if it went back to FP8?
3. Pick an open model you know, read its `config.json`, and derive its KV bytes per token.
"""]

CODE = {
    "# 步数、系统提示、每步工具输出、每步模型输出（token）": "# steps, system prompt, tool output per step, model output per step (tokens)",
    "# 每一步都要“读”完整历史": "# every step reads the full history",
    "# 真正新增、必须 prefill 的只有工具输出": "# only the tool output is new and must be prefilled",
    "累计输入 {total_in/1e6:.1f}M token，累计输出 {total_out/1e3:.0f}K token，比例 {total_in/total_out:.0f} : 1": "total input {total_in/1e6:.1f}M tokens, total output {total_out/1e3:.0f}K tokens, ratio {total_in/total_out:.0f} : 1",
    "其中 {RESULTS['agent']['cached']:.0%} 是重复读过的历史；只要 KV Cache 还在，就不必重新计算": "{RESULTS['agent']['cached']:.0%} of the input is history read before; as long as the KV cache survives, it need not be recomputed",
    "# V1：Key 和 Value 各一份": "# V1: one Key and one Value",
    "# V4.1-Flash：主 KV 是 512 维潜变量，FP4，每 16 个通道带 1 字节缩放系数；索引键 128 维，MXFP4，每 32 个通道带 1 字节指数": "# V4.1-Flash: the main KV is a 512-dim latent in FP4 with a 1-byte scale per 16 channels; the index key is 128 dims in MXFP4 with a 1-byte exponent per 32 channels",
    "# 编码器：3 个 Full 层，每 2 个 token 压成 1 条": "# encoder: 3 Full layers, every 2 tokens merged into 1 entry",
    "# 解码器：1 个 Full 层，不压缩": "# decoder: 1 Full layer, no merging",
    "V4.1-Flash：主 KV {main_kv:.0f} B + 索引键 {index_k:.0f} B = {main_kv+index_k:.0f} B/条": "V4.1-Flash: main KV {main_kv:.0f} B + index key {index_k:.0f} B = {main_kv+index_k:.0f} B/entry",
    "# 论文摘要：890 bytes per token": "# paper abstract: 890 bytes per token",
    "# 论文图 1：相对 V1 缩小 437 倍": "# paper, figure 1: 437x smaller than V1",
    "V1：{v1:,.0f} B/token，是 V4.1-Flash 的 {v1/v41:.0f} 倍": "V1: {v1:,.0f} B/token, {v1/v41:.0f}x V4.1-Flash",
    "# V4：RoPE 维度用 BF16，其余用 FP8（论文 2.3.4 节）；64 维 RoPE 是沿用 V3 的假设": "# V4: RoPE dims in BF16, the rest in FP8 (paper, section 2.3.4); 64 RoPE dims is an assumption carried over from V3",
    "# 41 层交替：21 层 CSA + 20 层 HCA": "# 41 alternating layers: 21 CSA + 20 HCA",
    "# 潜变量 FP8 + RoPE 键 BF16 + 索引键 FP8（精度为假设）": "# latent FP8 + RoPE key BF16 + index key FP8 (precisions are assumptions)",
    " 倍（论文图 1：13.7 倍）": "x (paper, figure 1: 13.7x)",
    " 倍（论文：约 4 倍）": "x (paper: about 4x)",
    "{n:<12} 100 万 token 的会话需要 {g:7.2f} GB": "{n:<12} a 1M-token session needs {g:7.2f} GB",
    "五家都采用的：": "Adopted by all five:",
}
