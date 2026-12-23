# %% [markdown]
# # 第 3 集 · KV Cache 极限压缩：能省的地方，和不能省的地方
#
# 配套《前沿模型拆解》第 3 集。DeepSeek-V4.1-Flash 把每个 token 的全局 KV 缓存压到 890 字节，约为 V4-Flash 的 1/4。你会亲手做五件事：
#
# 1. **拆账**：这 1/4 到底是从哪里省出来的？有一个维度其实**变贵了**；
# 2. **造一个 4 比特格式**：E2M1 加上每 16 个通道一个缩放系数，看误差从哪来；
# 3. **压测**：同一个小模型，用合并 token、跨层共用、4 比特三种办法压缓存，谁先坏？
# 4. **因果编码器-解码器**：预填充只算一半的层，验证输出**逐位相同**；
# 5. **有界重放**：滑窗缓存丢了，只重放一小段，误差有多大？
#
# 笔记本电脑 CPU 上约 3 分钟跑完。
#
# > 这是**教学用的小实验**：4 层小模型、合成数据、单个随机种子。它说明机制，不能替代论文里的大模型结论。

# %%
import json, time
import matplotlib.pyplot as plt
import torch, torch.nn as nn, torch.nn.functional as F

T_START = time.time()
torch.manual_seed(0)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25})
RESULTS = {}          # 视频里引用的实验数字都来自这里
print("torch", torch.__version__)

# %% [markdown]
# ## 1 · 拆账：1/4 从哪里来
#
# 缓存大小是三个维度的**乘积**：
#
# $$\text{每个 token 的字节数} = \underbrace{\text{每条多少字节}}_{\text{精度}} \times \underbrace{\text{几个 token 合一条的倒数}}_{\text{序列}} \times \underbrace{\text{几层真正在存}}_{\text{层}}$$
#
# 配置来自 [V4](https://arxiv.org/abs/2606.19348) §4.2.1 和 [V4.1-Flash](https://arxiv.org/abs/2609.19969) §2.3、§4.2.1。V4 的 64 维 RoPE 沿用 V3，是假设；论文只给出“约 1/4”，没有给 V4 的绝对字节数。

# %%
FP4, FP8, BF16 = 0.5, 1, 2
index  = 128 * FP4 + 128 / 32                     # 索引键：128 维 MXFP4，两代相同
entry4 = 448 * FP8 + 64 * BF16 + index            # V4 的一条：主 KV 以 FP8 为主
entry5 = 512 * FP4 + 512 / 16 + index             # V4.1 的一条：主 KV 用 4 比特，每 16 个通道带 1 字节缩放
csa    = 21 * entry4 / 4                          # V4-Flash：21 层 CSA，4 个 token 合一条
hca    = 20 * (entry4 - index) / 128              # 外加 20 层 HCA，128 个 token 合一条
v4, v41 = csa + hca, entry5 * (3 / 2 + 1)         # V4.1：编码器 3 层在存（2 合 1），解码器 1 层在存（不合并）
assert v41 == 890                                 # 论文摘要：890 bytes per token

parts = {"entry size": entry4 / entry5, "layers": 21 / 4, "sequence": (1 / 4) / (2.5 / 4), "drop HCA": v4 / csa}
total = 1
for k, f in parts.items(): total *= f; print(f"{k:>12}: ×{f:.2f}")
print(f"{'乘起来':>10}: ×{total:.2f}   （V4-Flash ≈ {v4:,.0f} B -> V4.1-Flash {v41:.0f} B）")
assert abs(total - v4 / v41) < 1e-9
RESULTS["account"] = dict(v4=v4, v41=v41, entry4=entry4, entry5=entry5, **{k.replace(" ", "_"): v for k, v in parts.items()})

# %% [markdown]
# 注意 `sequence` 这一行**小于 1**：V4 把 4 个 token 合成一条，V4.1 反而退回到 2 合 1，解码器干脆不合并。每条变多了，但靠“层”这个维度大幅赚了回来。
#
# 为什么要退？第 3 节的小模型会给出一个答案。
#
# ## 2 · 自己造一个 4 比特格式
#
# V4.1 用的是 E2M1：1 位符号、2 位指数、1 位尾数，只能表示 8 种绝对值。每 16 个通道共用一个缩放系数（1 字节，E4M3），所以平均每个数 4.5 比特。

# %%
LEVELS = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])          # E2M1 能表示的全部绝对值

def fp4(x, group=16):
    g = x.unflatten(-1, (-1, group))
    s = g.abs().amax(-1, keepdim=True).clamp_min(1e-6) / 6     # 每组的最大值对齐到 6（这里的缩放系数没有再取整）
    q = LEVELS[((g / s).abs()[..., None] - LEVELS).abs().argmin(-1)]
    return (q * g.sign() * s).flatten(-2)

def int4(x, group=16):
    g = x.unflatten(-1, (-1, group)); s = g.abs().amax(-1, keepdim=True).clamp_min(1e-6) / 7
    return ((g / s).round() * s).flatten(-2)

# 模拟 512 维的 KV 潜变量：多数通道温和，少数通道特别大（真实模型里常见的离群通道）
scale = torch.exp(0.6 * torch.randn(512)); scale[torch.randperm(512)[:8]] *= 6
x = F.rms_norm(torch.randn(2000, 512) * scale, (512,))
err = lambda f, g: ((f(x, g) - x).norm(dim=-1) / x.norm(dim=-1)).mean().item()
groups = [512, 128, 64, 32, 16, 8]
RESULTS["fp4"] = dict(groups=groups, e2m1=[err(fp4, g) for g in groups], int4=[err(int4, g) for g in groups], bytes=[256 + 512 // g for g in groups])
print("每组通道数  ", *[f"{g:>6}" for g in groups])
print("字节数      ", *[f"{b:>6}" for b in RESULTS["fp4"]["bytes"]])
print("E2M1 误差   ", *[f"{e:>6.1%}" for e in RESULTS["fp4"]["e2m1"]])
print("INT4 误差   ", *[f"{e:>6.1%}" for e in RESULTS["fp4"]["int4"]])

plt.figure(figsize=(6, 3.2))
for k, n in (("e2m1", "E2M1 (float)"), ("int4", "INT4 (evenly spaced)")):
    plt.plot(RESULTS["fp4"]["bytes"], RESULTS["fp4"][k], "o-", label=n)
plt.annotate("16 channels per scale", (288, RESULTS["fp4"]["e2m1"][4]), (292, 0.14), arrowprops=dict(arrowstyle="->")); plt.xlabel("bytes per 512-dim latent"); plt.ylabel("relative error"); plt.legend(); plt.show()
assert RESULTS["fp4"]["e2m1"][4] < RESULTS["fp4"]["int4"][4] and RESULTS["fp4"]["e2m1"][4] < 0.6 * RESULTS["fp4"]["e2m1"][0]

# %% [markdown]
# 整条只用一个缩放系数时，一个离群通道就会把其余通道的刻度撑粗。分成 16 个一组，离群的影响只留在自己那组里：多花 31 字节，误差降到不足一半。
#
# 浮点刻度在 0 附近更密，而大多数通道的值都不大，所以同样 4 比特，E2M1 的误差比均匀刻度的 INT4 小。
#
# V4.1 还在后训练阶段做**量化感知训练**（QAT）：前向用 4 比特的值，反向当作没有量化。下面的小模型用同一个办法。
#
# ## 3 · 压测：谁先坏？
#
# 任务“查电话本”：上下文里有 64 对“键 → 值”，最后随机问其中几个键。每个键值对就是一个 token，**彼此毫无关联**，对合并来说是最坏的情况。
#
# 小模型有 4 层，每层都用一个 64 维的 KV 潜变量。`plan` 描述每一层怎么存：
#
# - `1`：自己存，每个 token 一条；`2` / `4`：自己存，每 2 / 4 个 token 合成一条；
# - `None`：什么都不存，直接读下面最近一层存的（对应论文里的 Reuse：这个小模型没有稀疏选择，所以没有 Reindex 和 Reuse 的区别）。
#
# 只有问题会从头走到尾；上下文只负责产生缓存。

# %%
KEYS, D, C, H = 256, 64, 64, 4

class Net(nn.Module):
    def __init__(s, plan, bits=8):
        super().__init__(); s.plan, s.bits, L = plan, bits, len(plan)
        lin = lambda a, b: nn.ModuleList(nn.Linear(a, b, bias=False) for _ in range(L))
        s.key, s.val, s.ask, s.out = nn.Embedding(KEYS, D), nn.Embedding(KEYS, D), nn.Parameter(torch.randn(D)), nn.Linear(D, KEYS)
        s.c, s.z, s.q, s.kv, s.o = lin(D, C), lin(D, C), lin(D, D), lin(C, 2 * D), lin(D, D)
        s.n1, s.n2 = (nn.ModuleList(nn.RMSNorm(D) for _ in range(L)) for _ in "12")
        s.ff = nn.ModuleList(nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D)) for _ in range(L))

    def store(s, i, h):                                         # 上下文的隐藏状态 -> 这一层要存的缓存
        c, m = s.c[i](h), s.plan[i]
        if m > 1:                                               # 每 m 个 token 按学到的权重（逐通道）合成一条
            c = (s.z[i](h).unflatten(1, (-1, m)).softmax(2) * c.unflatten(1, (-1, m))).sum(2)
        c = F.rms_norm(c, (C,))
        return c + (fp4(c) - c).detach() if s.bits == 4 else c  # 量化感知训练：前向量化，反向直通

    def layer(s, i, x, c, mask=None):
        B, T, _ = x.shape
        k, v = s.kv[i](c).view(B, -1, 2, H, D // H).permute(2, 0, 3, 1, 4)
        q = s.q[i](s.n1[i](x)).view(B, T, H, -1).transpose(1, 2)
        x = x + s.o[i](F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).flatten(2))
        return x + s.ff[i](s.n2[i](x))

    def forward(s, key, val, ask, early_stop=False):
        ctx, x, N = s.key(key) + s.val(val), s.key(ask) + s.ask, key.shape[1]
        last = max(i for i, m in enumerate(s.plan) if m)        # 最后一个还要存缓存的层
        s.ctx_layers = 0                                        # 上下文实际走过几层
        for i, m in enumerate(s.plan):
            if m: cache, step = s.store(i, s.n1[i](ctx)), m
            x = s.layer(i, x, cache)
            if i < last or not early_stop:
                end = torch.arange(step, N + 1, step) - 1       # 一条缓存要等它的最后一个 token 出现才可见
                mask = end[None] <= torch.arange(N)[:, None]; mask[:step - 1, 0] = True
                ctx = s.layer(i, ctx, cache, mask); s.ctx_layers += 1
        return s.out(x)

    def bytes(s): return C * sum(1 / m for m in s.plan if m) * (4.5 / 8 if s.bits == 4 else 1)


def batch(B, N, Q=16):
    key = torch.stack([torch.randperm(KEYS)[:N] for _ in range(B)]); val, q = torch.randint(0, KEYS, (B, N)), torch.randint(0, N, (B, Q))
    return key, val, key.gather(1, q), val.gather(1, q)

@torch.no_grad()
def accuracy(net, N=64, n=16):
    hit = 0
    for _ in range(n):
        *x, y = batch(32, N, 32); hit += (net(*x).argmax(-1) == y).float().mean().item() / n
    return hit

def train(steps=1000, **kw):
    torch.manual_seed(0); net = Net(**kw); opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=0.01)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps, pct_start=0.1)
    for i in range(steps):
        *x, y = batch(32, [16, 32, 64][i % 3])
        loss = F.cross_entropy(net(*x).flatten(0, 1), y.flatten())
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step()
    return net

_ = None
CASES = {                                                       # 名字: 每层怎么存、几比特
    "baseline":           dict(plan=[1, 1, 1, 1]),
    "4-bit":              dict(plan=[1, 1, 1, 1], bits=4),
    "merge 2":            dict(plan=[2, 2, 2, 2]),
    "merge 4":            dict(plan=[4, 4, 4, 4]),
    "share across layers":dict(plan=[1, _, _, _]),
    "all merged":         dict(plan=[2, _, 2, _], bits=4),
    "V4.1 style":         dict(plan=[2, _, 1, _], bits=4),      # 编码器 2 合 1；解码器不合并；都跨层共用；4 比特
}
nets, RESULTS["stress"] = {}, {}
for name, kw in CASES.items():
    t = time.time(); net = nets[name] = train(**kw); a = accuracy(net)
    RESULTS["stress"][name] = dict(bytes=net.bytes(), acc=a)
    print(f"{name:>20}  {net.bytes():>5.0f} B / token   答对 {a:6.1%}   ({time.time()-t:.0f}s)")

# %%
plt.figure(figsize=(6.6, 3.6))
for name, r in RESULTS["stress"].items():
    plt.scatter(r["bytes"], r["acc"], s=60); plt.annotate(name, (r["bytes"], r["acc"]), (6, -14 if r["acc"] > 0.95 else 4), textcoords="offset points", fontsize=8, rotation=-20 if r["acc"] > 0.95 else 0)
plt.xscale("log", base=2); plt.xlabel("cache bytes per token (log)"); plt.ylabel("accuracy, 64 pairs"); plt.ylim(0, 1.06); plt.show()
s = RESULTS["stress"]
assert s["share across layers"]["bytes"] == s["merge 4"]["bytes"] and s["share across layers"]["acc"] > s["merge 4"]["acc"] + 0.4
assert s["V4.1 style"]["acc"] > s["all merged"]["acc"] + 0.05

# %% [markdown]
# 读图：
#
# - **同样是 64 字节**，跨层共用几乎不掉分，4 合 1 却掉到三成左右。直觉是：每一层看的都是同一批 token，变的只是提问方式；而这里的 token 与 token 毫无关联，硬合成一条就会互相干扰；
# - 编码器、解码器都合并时会掉一成多；只要解码器那一份**不合并**，分数就回来了。这正是 V4.1 的选择；
# - 4 比特在这个任务上几乎免费。
#
# 需要小心的地方：
#
# - 训练步数固定为 1000。把“4 合 1”加到 3000 步，我们测到约 72%（这里没有包含那次运行），所以它更准确的说法是“难学得多”，而不是“学不会”；
# - 自然语言里相邻 token 有很多冗余，合并的代价会比这里小；
# - 查电话本只需要“看一眼”。需要多层接力推理的任务，跨层共用可能没有这么便宜，这里没有测到。
#
# ## 4 · 因果编码器-解码器：预填充只算一半
#
# 看 `V4.1 style` 的 `plan=[2, None, 1, None]`：第 3 层的缓存由**第 2 层的输出**投影而来，之后再没有任何一层需要上下文的隐藏状态。所以处理输入时，上下文走完前两层就可以停了：

# %%
net, (*x, _y) = nets["V4.1 style"], batch(8, 64)
with torch.no_grad():
    full = net(*x); a = net.ctx_layers
    half = net(*x, early_stop=True); b = net.ctx_layers
print(f"上下文走过的层数：{a} -> {b}；输出最大差异 {(full - half).abs().max().item():.1e}")
assert b * 2 == a and torch.equal(full, half)
RESULTS["early_stop"] = [a, b]

L, n_win = 40, 128
for N in (1_000, 10_000, 100_000):                             # 论文 2.2 节：O(N·L) -> O(N·L/2 + n_win·L/2)
    print(f"新输入 {N:>7,} token：计算量是原来的 {(N * L / 2 + n_win * L / 2) / (N * L):.1%}")

# %% [markdown]
# 不是近似，输出**逐位相同**：省掉的那一半，本来就没有人读。
#
# 真实模型多一个麻烦：每层还有**滑动窗口注意力**，它的缓存仍由各层自己的隐藏状态产生，解码器也需要。V4.1 的办法是只让输入的最后 `n_win` 个 token 继续走完解码器，这就是上面公式里的第二项（窗口大小 128、40 层都是论文 §4.2.1 的配置）。
#
# ## 5 · 有界重放：丢了滑窗缓存怎么办
#
# 第 $L$ 层的滑窗缓存依赖第 $L-1$ 层的窗口，一层层往回追溯。要精确恢复，得重放约 $L \times n_{win}$ 个 token。V4.1 只重放最后 $n_{win}$ 个，接受近似。用一个**随机初始化**的滑窗小网络看看误差：

# %%
torch.manual_seed(0)
LAYERS, W, d = 8, 32, 64
Q, K, V, O = (torch.randn(LAYERS, d, d) / d**0.5 for _ in range(4))

def swa(x):                                                     # 每个 token 只看最近 W 个
    T = x.shape[0]; age = torch.arange(T)[:, None] - torch.arange(T)[None]; mask = (age >= 0) & (age < W)
    for i in range(LAYERS):
        h = F.rms_norm(x, (d,)); x = x + F.scaled_dot_product_attention(h @ Q[i], h @ K[i], h @ V[i], attn_mask=mask) @ O[i]
    return x

seq = torch.randn(1000, d); exact = swa(seq)
RESULTS["replay"] = {}
for r in (1, 2, 4, 8):
    e = ((swa(seq[-r * W:])[-1] - exact[-1]).norm() / exact[-1].norm()).item()
    RESULTS["replay"][r] = e; print(f"重放 {r} × 窗口 = {r * W:>3} token：最后一个 token 的状态误差 {e:.1e}")
assert RESULTS["replay"][8] < 1e-5

# %% [markdown]
# 重放 $L$ 个窗口才能精确恢复，而只重放 1 个窗口会留下误差。随机网络是偏悲观的情况：训练好的模型，有效感受野通常远小于理论值。论文报告这个近似对回答质量影响很小，并在后训练里**模拟同样的重放**让模型适应。但论文也承认，未测试到的边界情况仍可能退化。
#
# ## 6 · 别只看省了多少
#
# | 说法 | 依据 | 要注意 |
# |---|---|---|
# | 全局 KV 890 字节，约为 V4-Flash 的 1/4 | [V4.1 论文](https://arxiv.org/abs/2609.19969) 摘要，第 1 节可复算 | 不含滑窗 KV |
# | 预填充激活 8B、解码激活 16B 参数 | 同上 | 滑窗需要重放最后一段 |
# | 基座成绩与 V4-Pro 相当 | 同上，自测 | 模型主干、数据也都换了，不能单独归因于缓存压缩 |
# | 持久化缓存降到约 1/8 | 同上 §3.2 | 其中一半来自“不再保存滑窗 KV”，下一集细讲 |
#
# 思路并不全是新的：跨层共用、上半部分读下半部分的缓存，来自 [YOCO](https://arxiv.org/abs/2405.05254)；4 比特格式沿用 NVFP4。V4.1 的贡献是把它们一起训进一个大模型。
#
# ## 练习
#
# 1. 把 `V4.1 style` 的两份缓存对调：编码器不合并、解码器 2 合 1（`plan=[1, None, 2, None]`），分数怎么变？为什么？
# 2. 让相邻两个 token 的值总是相同（制造冗余），`merge 2` 还会掉分吗？
# 3. 把 `merge 4` 的训练步数加到 3000、10000，它最后能追平吗？
# 4. 训练时不量化、训练完再直接换成 4 比特（把 `net.bits` 改成 4），在这个任务上会掉分吗？

# %%
json.dump(RESULTS, open("results.json", "w"), ensure_ascii=False, indent=1)
print(f"全部完成，用时 {time.time()-T_START:.0f}s；结果已写入 results.json")
