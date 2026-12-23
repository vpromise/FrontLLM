# %% [markdown]
# # 第 11 集 · 低精度与软硬协同：一个数用几个 bit
#
# 配套《前沿模型拆解》第 11 集。模型里的每个数占几个 bit，决定了要多少显存、每秒能搬多少权重。这几年从 FP16 走到了 FP8，再到 FP4——而且是**公开模型里已经在用的**：[gpt-oss](https://arxiv.org/abs/2508.10925) 的专家权重是 MXFP4，DeepSeek-V4 的专家权重和稀疏注意力索引走 FP4，[DeepSeek-V4.1-Flash](https://arxiv.org/abs/2609.19969) 把主 KV cache 也压到了 FP4。
#
# 你会亲手做五件事：
#
# 1. **看清 FP4 和 FP8 能表示哪些数**；
# 2. **分块共享缩放**：MXFP4 和 NVFP4 是怎么排的，离群值为什么要命；
# 3. **FP8 的分块缩放**：DeepSeek-V3 训练时的做法；
# 4. **FP4 → FP8 无损还原**：DeepSeek-V4 做量化感知训练的关键一步；
# 5. **量化感知训练（QAT）**：让模型在训练时就适应低精度。
#
# 全部在笔记本电脑 CPU 上一分钟内跑完。
#
# > 这些小实验用来**看清论文描述的机制**。模型上的效果数字都引自原文并标注出处。

# %%
import json, math, time
import matplotlib.pyplot as plt
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

T_START = time.time()
rng = np.random.default_rng(0)
torch.manual_seed(0)
torch.set_num_threads(4)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25})
RESULTS = {}          # 视频里引用的实验数字都来自这里

# %% [markdown]
# ## 1 · 4 个 bit 能表示什么
#
# 浮点数 = 符号位 + 指数位 + 尾数位。
#
# - **FP4（E2M1）**：1 + 2 + 1。非负值只有 8 个：0, 0.5, 1, 1.5, 2, 3, 4, 6。
# - **FP8（E4M3）**：1 + 4 + 3。最大 448，最小正数 $2^{-9}$。

# %%
def e4m3_values():
    sub = [m * 2.0 ** -9 for m in range(8)]                                   # 次正规数
    nor = [(1 + m / 8) * 2.0 ** (e - 7) for e in range(1, 16) for m in range(8) if not (e == 15 and m == 7)]
    return np.array(sorted(sub + nor))

E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6.0])
E4M3 = e4m3_values()

def to_grid(x, grid):
    """按绝对值就近舍入到 grid（超出范围的截到最大值），符号保留。"""
    a = np.minimum(np.abs(x), grid[-1])
    i = np.clip(np.searchsorted(grid, a), 1, len(grid) - 1)
    lo, hi = grid[i - 1], grid[i]
    return np.sign(x) * np.where(a - lo <= hi - a, lo, hi)

print(f"E2M1 的非负取值（{len(E2M1)} 个）：{', '.join(f'{v:g}' for v in E2M1)}")
print(f"E4M3 的非负取值共 {len(E4M3)} 个，最大 {E4M3[-1]:g}，最小正数 {E4M3[1]:.6f}")

fig, ax = plt.subplots(2, 1, figsize=(8, 2.6), sharex=True)
for a, g, name in ((ax[0], E2M1, "FP4 (E2M1)"), (ax[1], E4M3[E4M3 <= 6], "FP8 (E4M3)")):
    a.vlines(np.r_[-g[::-1], g], 0, 1, lw=0.8); a.set_yticks([]); a.set_title(name, fontsize=9)
ax[1].set_xlabel("representable values between -6 and 6")
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 2 · 分块共享缩放
#
# 只有这几档，直接用是不行的。办法是**几个数共享一个缩放因子**：先除以缩放因子落进 FP4 的范围，存 4 bit，用的时候再乘回来。
#
# | 格式 | 多少个数一组 | 缩放因子 | 平均 bit / 数 |
# |---|---|---|---|
# | [MXFP4](https://arxiv.org/abs/2310.10537)（OCP 标准） | 32 | 8 bit，2 的整数次幂 | 4 + 8/32 = 4.25 |
# | [NVFP4](https://arxiv.org/abs/2509.25149) | 16 | 8 bit 浮点（E4M3），外加每个张量一个 FP32 | ≈ 4.5 |

# %%
def fp4_blocks(x, block, pow2):
    """按 block 个数一组做 FP4 量化再还原。pow2=True：缩放因子取 2 的整数次幂（MX 式），否则取 E4M3（NV 式）。"""
    b = x.reshape(-1, block)
    amax = np.abs(b).max(1, keepdims=True) + 1e-30
    if pow2:
        s = 2.0 ** np.ceil(np.log2(amax / 6.0))                               # 向上取整，避免最大值被截掉
    else:
        g = np.abs(x).max() / (6.0 * 448.0)                                   # 张量级缩放
        s = g * to_grid(amax / 6.0 / g, E4M3)
        s = np.maximum(s, g * E4M3[1])
    return (to_grid(b / s, E2M1) * s).reshape(x.shape)

def rel_err(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))

x = rng.standard_normal(32 * 4096)
demo = rng.standard_normal(32) * 0.3
demo_out = demo.copy(); demo_out[5] = 9.0                                     # 塞进一个离群值
for name, v in (("普通的一组", demo), ("同一组，多一个离群值", demo_out)):
    q = fp4_blocks(np.tile(v, 1), 32, True)
    others = np.delete(np.arange(32), 5)
    print(f"{name}：缩放因子 {2.0 ** np.ceil(np.log2(np.abs(v).max() / 6)):g}，其余 31 个数里有 {(q[others] == 0).sum()} 个被舍成 0，相对误差 {rel_err(q[others], v[others]):.0%}")
RESULTS["outlier"] = {"clean_zeros": int((np.delete(fp4_blocks(demo, 32, True), 5) == 0).sum()),
                      "outlier_zeros": int((np.delete(fp4_blocks(demo_out, 32, True), 5) == 0).sum())}

# %% [markdown]
# 一个离群值把整组的缩放因子撑大，别的数就被挤到 0 附近。**组越小，一个离群值牵连的数越少**，代价是缩放因子本身占的 bit 变多。下面在带离群值的数据上量一量。

# %%
y = rng.standard_normal(32 * 8192)
y[rng.random(y.size) < 0.01] *= 12                                            # 1% 的离群值
rows = []
for block in (64, 32, 16, 8):
    e = rel_err(fp4_blocks(y, block, True), y)
    rows.append({"block": block, "err": e, "bits": 4 + 8 / block})
    print(f"每组 {block:>2} 个   平均 {4 + 8 / block:.2f} bit   相对误差 {e:.1%}")
RESULTS["block"] = rows

plt.figure(figsize=(6, 3.2))
plt.plot([r["bits"] for r in rows], [r["err"] for r in rows], "o-")
for r in rows:
    plt.annotate(f"block {r['block']}", (r["bits"], r["err"]), fontsize=8, textcoords="offset points", xytext=(6, 4))
plt.xlabel("bits per value (including the shared scale)"); plt.ylabel("relative error"); plt.title("smaller blocks: more scale bits, less damage")
plt.tight_layout(); plt.show()

# %% [markdown]
# NVFP4 的论文还做了两件事对付这个问题：随机 Hadamard 变换把离群值摊开，随机舍入让梯度估计无偏（arXiv 2509.25149）。
#
# ## 3 · FP8 训练：按小块缩放
#
# DeepSeek-V3 在 FP8 训练里用的是**细粒度缩放**：激活按 1×128、权重按 128×128 分块，每块一个缩放因子（[arXiv 2412.19437](https://arxiv.org/abs/2412.19437) §3.3）。同样是为了不让一个大数连累整张矩阵。

# %%
def fp8_scaled(M, tile):
    """tile=None：整张量一个缩放因子；否则按 (行块, 列块) 缩放。"""
    r, c = M.shape
    tr, tc = tile or (r, c)
    out = np.empty_like(M)
    for i in range(0, r, tr):
        for j in range(0, c, tc):
            b = M[i:i + tr, j:j + tc]
            s = np.abs(b).max() / 448.0 + 1e-30
            out[i:i + tr, j:j + tc] = to_grid(b / s, E4M3) * s
    return out

n = 512
W = rng.standard_normal((n, n)) * 0.02
W[rng.integers(0, n, 3), rng.integers(0, n, 3)] = 4000.0                      # 3 个特别大的元素
small = np.abs(W) < 1
tiles = [("整张量一个缩放", None), ("按 128×128 分块", (128, 128)), ("按 32×32 分块", (32, 32))]
RESULTS["fp8_tile"] = []
for name, t in tiles:
    Wq = fp8_scaled(W, t)
    zero = float((Wq[small] == 0).mean())
    err = rel_err(Wq[small], W[small])
    print(f"{name:<14} 小权重里被舍成 0 的比例 {zero:6.1%}    小权重的相对误差 {err:.1%}")
    RESULTS["fp8_tile"].append({"tile": name, "zero": zero, "err": err})

# %% [markdown]
# ## 4 · FP4 → FP8 无损还原
#
# DeepSeek-V4 做 FP4 量化感知训练时，先把权重量化成 FP4，**再还原成 FP8 去算**，整套 FP8 训练框架一行不用改。论文说这一步是无损的：FP8 多两个指数位，只要同一个 FP8 块（128×128）里各个 FP4 子块（1×32）缩放因子的比值不超过某个阈值，细粒度缩放的信息就能全部装进 FP8 的动态范围（arXiv DeepSeek-V4 §5.2.1）。
#
# 阈值是多少？扫一遍看看。

# %%
def lossless(ratio_log2, trials=200):
    """一个 FP8 块里放 16 个 FP4 子块，缩放因子最大最小相差 2^ratio_log2。返回能否逐位无损。"""
    k = rng.integers(0, ratio_log2 + 1, size=(trials, 16)); k[:, 0], k[:, 1] = 0, ratio_log2
    v = rng.choice(np.r_[-E2M1[1:], E2M1], size=(trials, 16, 32)); v[:, :, 0], v[:, :, 1] = 6.0, 0.5
    fp4 = v * (2.0 ** k)[:, :, None]                                          # FP4 子块还原出的精确值
    S = np.abs(fp4).max((1, 2), keepdims=True) / 384.0                        # FP8 块缩放（6·2^6 = 384 ≤ 448）
    return bool(np.array_equal(to_grid(fp4 / S, E4M3) * S, fp4))

ok = [r for r in range(0, 21) if lossless(r)]
print(f"缩放因子之比 ≤ 2^{max(ok)} 时逐位无损，到 2^{max(ok) + 1} 就丢精度了")
RESULTS["lossless_log2"] = max(ok)

# %% [markdown]
# 这个 $2^{14}$ 是按这里的缩放取法算出来的（论文只说"某个阈值"，并说经验上现有权重都满足）。
#
# ## 5 · 量化感知训练
#
# 训练完直接量化（PTQ），模型从没见过舍入误差。**QAT** 的做法是：保留一份高精度的主权重；前向时用量化后的权重算；反向时假装舍入不存在，把梯度原样传回主权重（直通估计，STE）。
#
# 下面用一个很小的分类网络看这个机制。

# %%
E2 = torch.tensor(E2M1, dtype=torch.float32)

def fp4_torch(w, block=32):
    b = w.reshape(-1, block)
    s = 2.0 ** torch.ceil(torch.log2(b.abs().amax(1, keepdim=True).clamp_min(1e-30) / 6.0))
    a = (b / s).abs()
    q = E2[(a[..., None] - E2).abs().argmin(-1)] * torch.sign(b) * s
    return q.reshape(w.shape)

class QLinear(nn.Linear):
    quant = False
    def forward(self, x):
        w = self.weight
        if self.quant:
            w = w + (fp4_torch(w) - w).detach()                               # 前向用量化值，梯度直通
        return F.linear(x, w, self.bias)

def data(n):
    x = torch.randn(n, 32)
    y = ((x[:, :8] @ A1).relu() @ A2).argmax(1)
    return x, y

torch.manual_seed(1)
A1, A2 = torch.randn(8, 16), torch.randn(16, 10)
Xte, Yte = data(4000)

def run(model, steps, lr):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(steps):
        x, y = data(256)
        loss = F.cross_entropy(model(x), y)
        opt.zero_grad(); loss.backward(); opt.step()

@torch.no_grad()
def accuracy(model, quant):
    for m in model.modules():
        if isinstance(m, QLinear): m.quant = quant
    return float((model(Xte).argmax(1) == Yte).float().mean())

torch.manual_seed(2)
net = nn.Sequential(QLinear(32, 64), nn.ReLU(), QLinear(64, 64), nn.ReLU(), QLinear(64, 10))
run(net, 1500, 3e-3)
full, ptq = accuracy(net, False), accuracy(net, True)
for m in net.modules():
    if isinstance(m, QLinear): m.quant = True
run(net, 500, 1e-3)                                                           # 接着做一段 QAT
qat = accuracy(net, True)
print(f"全精度            {full:.1%}\n直接量化成 FP4     {ptq:.1%}\nQAT 之后（FP4）    {qat:.1%}")
RESULTS["qat"] = {"full": full, "ptq": ptq, "qat": qat}

# %% [markdown]
# DeepSeek-V4 的 QAT 放在**后训练阶段**，教师和参考模型也一起做；rollout 和推理时直接用原生 FP4 权重，保证采样时的行为和线上部署一致。
#
# ## 6 · 公开模型里用在哪
#
# | 模型 | 低精度用在哪 | 原文说法 |
# |---|---|---|
# | DeepSeek-V3 | FP8 训练，分块缩放 | 激活 1×128、权重 128×128 |
# | gpt-oss | 专家权重 MXFP4（4.25 bit） | 120B 放进一张 80GB 的卡 |
# | DeepSeek-V4 | 专家权重、稀疏注意力索引的 QK 通路用 FP4 | 现有硬件上 FP4×FP8 的峰值算力和 FP8×FP8 一样，未来硬件理论上可高 1/3 |
# | DeepSeek-V4.1-Flash | 主 KV cache 存成 MXFP4 | 比 FP8 缓存几乎减半；滑动窗口缓存对量化敏感，仍用 FP8 |

# %%
print(f"KV cache：FP8 = 8 bit/数，MXFP4 = 4.25 bit/数，体积比 {4.25 / 8:.0%}")
RESULTS["kv_ratio"] = 4.25 / 8
json.dump(RESULTS, open("results.json", "w"), ensure_ascii=False, indent=1)
print(f"总计 {time.time() - T_START:.0f} s")
print("已写入 results.json：" + "、".join(RESULTS))

# %% [markdown]
# ## 练习
#
# 1. **Hadamard 变换**：量化前先乘一个随机正交矩阵，量化后再乘回来。第 2 节带离群值数据的误差变成多少？
# 2. **随机舍入**：把就近舍入换成按距离概率舍入。单次误差变大，但很多次的平均呢？
# 3. **缩放因子取整**：把 MX 式的"向上取整到 2 的幂"换成"向下取整"。最大值被截掉会怎样？
