# %% [markdown]
# # 第 0 集 · 导论：瓶颈搬家了
#
# 配套《前沿模型拆解》第 0 集。三个小计算，建立整个系列的直觉：
#
# 1. 一个 Agent 会话里，**输入 token 比输出多几百倍**；
# 2. 从公开配置出发，**逐字节推导** DeepSeek 四代模型的 KV Cache，并对上论文公布的 890 字节；
# 3. 一张**技术采用矩阵**：五家的最新模型分别选了什么。
#
# 只用到 numpy 和 matplotlib，几秒钟跑完。

# %%
import json
import numpy as np, matplotlib.pyplot as plt
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})
RESULTS = {}

# %% [markdown]
# ## 1 · Agent 把工作负载变成了“几乎全是输入”
#
# 编程 Agent 的每一步都会把**完整历史**重新发给模型，再加上刚拿到的工具输出。下面的参数是**假设值**，请换成你自己的日志统计。

# %%
steps, system, tool_out, model_out = 60, 8_000, 3_000, 400      # 步数、系统提示、每步工具输出、每步模型输出（token）

history, total_in, fresh_in, sizes = system, 0, system, []
for _ in range(steps):
    total_in += history                     # 每一步都要“读”完整历史
    sizes.append(history)
    history += model_out + tool_out
    fresh_in += tool_out                    # 真正新增、必须 prefill 的只有工具输出
total_out = steps * model_out

RESULTS["agent"] = dict(total_in=total_in, total_out=total_out, ratio=total_in / total_out, cached=1 - fresh_in / total_in, final=history)
print(f"累计输入 {total_in/1e6:.1f}M token，累计输出 {total_out/1e3:.0f}K token，比例 {total_in/total_out:.0f} : 1")
print(f"其中 {RESULTS['agent']['cached']:.0%} 是重复读过的历史；只要 KV Cache 还在，就不必重新计算")

fig, ax = plt.subplots(figsize=(6.4, 3))
ax.bar(range(1, steps + 1), np.array(sizes) / 1e3, color="#60A5FA", label="input (re-read history)")
ax.bar(range(1, steps + 1), [model_out / 1e3] * steps, color="#F472B6", label="output")
ax.set(xlabel="agent step", ylabel="K tokens"); ax.legend(); plt.show()

# %% [markdown]
# 结论：成本的大头从“生成得快不快”变成了“**历史存不存得下、搬不搬得动**”。
#
# ## 2 · 逐字节推导 KV Cache
#
# 每个 token 要留下多少字节？把每层要存的东西加起来即可。配置全部来自论文：
#
# | 模型 | 结构 | 来源 |
# |---|---|---|
# | DeepSeek-V1 67B | 95 层，GQA：8 个 KV 头 × 128 维，BF16 | [2401.02954](https://arxiv.org/abs/2401.02954) |
# | DeepSeek-V3.2 | 61 层，MLA：512 维潜变量 + 64 维 RoPE 键，另加 DSA 索引键 | [2512.02556](https://arxiv.org/abs/2512.02556) |
# | DeepSeek-V4-Flash | 43 层：前 2 层滑窗；其余 CSA（4 合 1）与 HCA（128 合 1）交替 | [2606.19348](https://arxiv.org/abs/2606.19348) §4.2.1 |
# | DeepSeek-V4.1-Flash | 40 层，但只有 **4 层**真正产生全局 KV，其余复用；FP4 存储 | [2609.19969](https://arxiv.org/abs/2609.19969) §4.2.1 |

# %%
FP4, FP8, BF16 = 0.5, 1, 2

# V1：Key 和 Value 各一份
v1 = 95 * 2 * 8 * 128 * BF16

# V4.1-Flash：主 KV 是 512 维潜变量，FP4，每 16 个通道带 1 字节缩放系数；索引键 128 维，MXFP4，每 32 个通道带 1 字节指数
main_kv  = 512 * FP4 + 512 / 16
index_k  = 128 * FP4 + 128 / 32
encoder  = 3 * (main_kv + index_k) / 2       # 编码器：3 个 Full 层，每 2 个 token 压成 1 条
decoder  = 1 * (main_kv + index_k)           # 解码器：1 个 Full 层，不压缩
v41 = encoder + decoder
print(f"V4.1-Flash：主 KV {main_kv:.0f} B + 索引键 {index_k:.0f} B = {main_kv+index_k:.0f} B/条 -> {encoder:.0f} + {decoder:.0f} = {v41:.0f} B/token")
assert v41 == 890                             # 论文摘要：890 bytes per token
assert round(v1 / v41) == 437                 # 论文图 1：相对 V1 缩小 437 倍
print(f"V1：{v1:,.0f} B/token，是 V4.1-Flash 的 {v1/v41:.0f} 倍")

# %% [markdown]
# 两个数字都和论文**严丝合缝**。中间两代论文没有给出绝对字节数，下面是推算值，用论文给的“倍数”来检验。

# %%
latent   = 448 * FP8 + 64 * BF16             # V4：RoPE 维度用 BF16，其余用 FP8（论文 2.3.4 节）；64 维 RoPE 是沿用 V3 的假设
v4_index = 128 * FP4 + 128 / 32
csa, hca = (latent + v4_index) / 4, latent / 128
v4flash  = 21 * csa + 20 * hca               # 41 层交替：21 层 CSA + 20 层 HCA
v32      = 61 * (512 * FP8 + 64 * BF16 + 128 * FP8)   # 潜变量 FP8 + RoPE 键 BF16 + 索引键 FP8（精度为假设）
print(f"V4-Flash ≈ {v4flash:,.0f} B   V3.2 ≈ {v32:,.0f} B")
print(f"V3.2 / V4-Flash  = {v32/v4flash:.1f} 倍（论文图 1：13.7 倍）")
print(f"V4-Flash / V4.1  = {v4flash/v41:.1f} 倍（论文：约 4 倍）")
assert abs(v32 / v4flash / 13.7 - 1) < 0.03 and abs(v4flash / v41 / 4 - 1) < 0.05

names = ["V1 (2024)", "V3.2 (2025)", "V4-Flash", "V4.1-Flash"]
kv = np.array([v1, v32, v4flash, v41])
RESULTS["kv_bytes"] = dict(zip(["v1", "v32", "v4flash", "v41"], kv.tolist()))
RESULTS["kv_gb_1m"] = (kv * 1e6 / 1e9).tolist()

fig, ax = plt.subplots(figsize=(6.4, 3.2))
bars = ax.bar(names, kv, color=["#F87171", "#FBBF24", "#2DD4BF", "#4ADE80"]); ax.set(yscale="log", ylabel="bytes per token (log)", title="KV cache per token, four DeepSeek generations")
ax.bar_label(bars, [f"{v:,.0f}" for v in kv]); plt.show()
for n, g in zip(names, RESULTS["kv_gb_1m"]):
    print(f"{n:<12} 100 万 token 的会话需要 {g:7.2f} GB")

# %% [markdown]
# 这 437 倍可以拆成几个**相乘**的维度，每一个都对应后面的一集：
#
# - 每条更小：GQA → MLA → FP4（第 1、3、11 集）
# - 每几个 token 合并成一条（第 3 集）
# - 多层共用一份（第 1、3 集）
# - 干脆不放在显存里（第 4 集）
#
# ## 3 · 五家的选择：趋同与分歧
#
# `2` = 已采用，`1` = 部分 / 变体，`0` = 报告未提及或明确未采用。依据是我读到的公开报告；没提不等于没用。

# %%
labs = ["DeepSeek\nV4.1-Flash", "Kimi\nK3.1 Pro", "Qwen\n3.8-Flash-Next", "GLM\n5.2 / 5.3-Flash", "MiniMax\nM4"]
matrix = {
    "Sparse attention":        ([2, 2, 2, 2, 2], ["CSA2", "Gated DSA", "QSA", "DSA + IndexShare", "MSA2"]),
    "Linear attention hybrid": ([0, 2, 2, 2, 0], ["", "KDA", "Gated DeltaNet", "KDA", ""]),
    "New residual path":       ([2, 2, 2, 2, 0], ["mHC", "Attn Residuals", "Gated Residual", "mHC", ""]),
    "N-gram memory":           ([2, 0, 2, 0, 0], ["Engram", "", "N-gram Emb.", "", ""]),
    "Muon optimizer":          ([2, 2, 2, 2, 2], ["head-wise", "per-head", "split", "Muon Split", "Muon"]),
    "KV cache off GPU":        ([2, 1, 0, 0, 2], ["SSD", "CPU DRAM", "", "", "SSD"]),
    "Speculative decoding":    ([2, 2, 2, 2, 2], ["DSpark", "EAGLE-3 style", "MTP", "MTP", "DSpark"]),
    "On-policy distillation":  ([2, 2, 0, 2, 2], ["OPD", "MOPD", "", "OPD", "MOPD"]),
}
score = np.array([v[0] for v in matrix.values()])
RESULTS["matrix"] = {k: dict(score=v[0], label=v[1]) for k, v in matrix.items()}
fig, ax = plt.subplots(figsize=(8.2, 4.6))
ax.imshow(score, cmap="GnBu", vmin=0, vmax=3, aspect="auto")
ax.set_xticks(range(5), labs, fontsize=8); ax.set_yticks(range(len(matrix)), matrix.keys(), fontsize=9)
for i, (_, labels) in enumerate(matrix.values()):
    for j, t in enumerate(labels): ax.text(j, i, t or "–", ha="center", va="center", fontsize=8)
for s in ax.spines.values(): s.set_visible(False)
ax.tick_params(length=0); plt.show()
print("五家都采用的：", [k for k, v in matrix.items() if min(v[0]) == 2])

# %% [markdown]
# **来源**：DeepSeek [2609.19969](https://arxiv.org/abs/2609.19969)、[2606.19348](https://arxiv.org/abs/2606.19348)；Kimi [2607.24653](https://arxiv.org/abs/2607.24653)；
# Qwen [2608.30320](https://arxiv.org/abs/2608.30320)；GLM [2602.15763](https://arxiv.org/abs/2602.15763)、[GLM-5.2 模型卡](https://huggingface.co/zai-org/GLM-5.2)、[GLM-5.3-Flash（NVIDIA 模型卡）](https://docs.api.nvidia.com/nim/reference/z-ai-glm-5-3-flash)；
# MiniMax [M4 技术报告](https://github.com/MiniMax-AI/MiniMax-M4)。Kimi K3.1 Pro 的稀疏注意力改动来自[二手分析](https://sebastianraschka.com/blog/2026/kimi-k3-architecture-notes.html)，尚未核对官方材料。
#
# ## 练习
#
# 1. 用你自己的 Agent 日志替换第 1 节的参数，缓存命中的比例是多少？
# 2. 如果 V4.1-Flash 的编码器不做 2 合 1 压缩，每个 token 要多少字节？如果改回 FP8 呢？
# 3. 找一个你熟悉的开源模型，读它的 `config.json`，推导每 token 的 KV 字节数。

# %%
json.dump(RESULTS, open("results.json", "w"), indent=1)
