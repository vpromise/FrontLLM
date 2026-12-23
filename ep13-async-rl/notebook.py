# %% [markdown]
# # 第 13 集 · 长程 Agent 的异步 RL：别等最慢的那条轨迹
#
# 配套《前沿模型拆解》第 13 集。强化学习训练 Agent 时，一批任务里总有几条轨迹特别长——写代码、跑测试、读长文档。**同步训练**要等一批里最慢的那条轨迹跑完才能更新一次参数，GPU 大半时间在空等。公开报告里，GLM-5、Kimi K2/K3、DeepSeek-V4.1-Flash、MiniMax M4 都把训练和生成**解耦成异步**的两件事，但这样做会带来新麻烦：轨迹横跨好几个参数版本，变得"过时"。
#
# 你会亲手做四件事：
#
# 1. **量出同步训练的长尾代价**：GPU 有多少时间在空等最慢的那条；
# 2. **部分轨迹（partial rollout）**：不等全部跑完，凑够一批就先训，剩下的留到下一轮；
# 3. **过时有多过时**：一条轨迹跨越的参数版本数，为什么必须限制；
# 4. **怎么稳住过时的梯度**：按新旧程度遮罩或双边裁剪。
#
# 全部是排队和优化的玩具模拟，笔记本电脑 CPU 上几秒跑完。
#
# > 这些小实验用来**看清论文描述的机制**，不训练任何真实模型，也不比较哪家的工程更强。数字都引自原文并标注出处。

# %%
import json, time
import matplotlib.pyplot as plt
import numpy as np

T_START = time.time()
rng = np.random.default_rng(0)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25})
RESULTS = {}          # 视频里引用的实验数字都来自这里


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))

# %% [markdown]
# ## 1 · 长尾有多长
#
# Agent 任务的耗时不是均匀的：大多数轨迹几步就完事，少数要反复调工具、读很长的上下文。用对数正态分布模拟一批 256 条轨迹的耗时——大多数短，一条尾巴很长。

# %%
N = 256
DUR = rng.lognormal(mean=0.0, sigma=1.1, size=N)                              # 任务耗时，重尾
order = np.sort(DUR)
median, p99, worst = np.median(DUR), np.percentile(DUR, 99), DUR.max()
print(f"一批 {N} 条轨迹：中位耗时 {median:.2f}， 第 99 百分位 {p99:.2f}， 最慢一条 {worst:.2f}（是中位的 {worst / median:.1f} 倍）")
RESULTS["tail"] = {"median": float(median), "p99": float(p99), "worst": float(worst), "ratio": float(worst / median)}

fig, ax = plt.subplots(figsize=(7, 2.4))
ax.plot(np.arange(1, N + 1), order, lw=1.6)
ax.axhline(median, ls="--", lw=0.8, color="gray")
ax.set_xlabel("trajectories, sorted shortest to longest"); ax.set_ylabel("duration"); ax.set_title("A few trajectories take up most of the time")
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 2 · 同步训练：GPU 在等最慢的那条
#
# **同步**的做法是：发一批任务，等**全部**跑完，训一步，再发下一批。这一步的用时就是这一批里最慢那条的耗时，但大多数 GPU 早就跑完自己那条、在空闲。

# %%
def sync_round(dur):
    """同步：这一轮的用时 = 最慢的那条；每条轨迹的空闲时间 = 轮时长 - 它自己的耗时"""
    round_time = dur.max()
    idle = round_time - dur
    return round_time, idle.sum() / (len(dur) * round_time)

round_time, idle_frac = sync_round(DUR)
print(f"同步：一轮用时 {round_time:.2f}（= 最慢的那条），GPU 平均空闲 {idle_frac:.1%}")
RESULTS["sync"] = {"round_time": float(round_time), "idle_frac": float(idle_frac)}

# %% [markdown]
# ## 3 · 部分轨迹（partial rollout）：凑够了就先训
#
# **异步**的做法是：训练和生成用不同的设备，生成这边源源不断地产出完成的轨迹。凑够一批（比如全部 $N$ 条里完成了 $\lambda N$ 条）就立刻训一步，没完成的那些**暂停、排队**，留到下一轮接着跑（[Kimi K2](https://arxiv.org/abs/2507.20534) §4、[Kimi K3](https://arxiv.org/abs/2602.10189) 把这个比例记作 $\lambda$）。
#
# 模拟很多轮：每轮开始时把上一轮没跑完的任务（进度已经攒了一部分）和新任务放在一起跑，凑够 $\lambda N$ 条就停表、送去训练，用稳态下"每单位时间训练了多少条轨迹"衡量吞吐。

# %%
def simulate(lam, rounds=4000, n=64):
    """λ：这一轮凑够这个比例的新完成就停。返回吞吐（条/时间）和每条完成轨迹跨越的轮数（稳态下采样）。"""
    remain = rng.lognormal(0.0, 1.1, size=n)                                  # 每条任务剩余要跑的时长
    span = np.ones(n, dtype=int)                                              # 这条轨迹已经跨了几轮
    done_count, total_time, finished_spans = 0, 0.0, []
    for rd in range(rounds):
        target = max(1, int(lam * n))
        order_idx = np.argsort(remain)[:target]                              # 这一轮凑够的那批（剩余时长最短的那些）
        done = np.zeros(n, dtype=bool)
        done[order_idx] = True
        budget = remain[done].max() if done.any() else 0.0                    # 这一轮用时 = 凑够这批里最慢的那条
        remain[~done] = np.maximum(remain[~done] - budget, 1e-3)             # 没跑完的轨迹进度往前推，下一轮续跑
        span[~done] += 1
        if rd > rounds // 2:                                                 # 只在稳态之后采样，去掉热身
            finished_spans += list(span[done])
        span[done] = 1
        remain[done] = rng.lognormal(0.0, 1.1, size=done.sum())              # 跑完的轨迹换成新任务
        done_count += done.sum()
        total_time += budget
    return done_count / total_time, np.array(finished_spans)

for lam in (1.0, 0.75, 0.5, 0.25):
    thr, spans = simulate(lam)
    tag = "同步（λ=1）" if lam == 1.0 else f"异步 λ={lam:g}"
    print(f"{tag}：稳态吞吐 {thr:.2f} 条/单位时间")
    RESULTS.setdefault("partial", []).append({"lambda": lam, "throughput": float(thr)})

speedup = RESULTS["partial"][-1]["throughput"] / RESULTS["partial"][0]["throughput"]
print(f"λ=0.25 比同步快 {speedup:.2f} 倍")
RESULTS["partial_speedup"] = float(speedup)

# %% [markdown]
# 越不等，吞吐越高——但没跑完就被打断的轨迹，剩下的部分要留到下一轮接着跑，一条长轨迹就可能横跨好几轮。这正是下一节的麻烦。
#
# ## 4 · 一条轨迹，跨了几个参数版本
#
# 解耦之后，参数每隔几步就更新一次，生成那边会定期同步新权重。一条横跨多轮的轨迹，开头几个字是用旧版本的参数生成的，后面几个字是新版本——**同一条轨迹里混着不同版本的策略**。记 $w'-w_0$ 为"轨迹里最旧的那个版本，和当前版本差了几步"（[DeepSeek-V4.1-Flash](https://arxiv.org/abs/2609.19969) §5.2.2 的记法）。

# %%
_, spans = simulate(0.5)
print(f"λ=0.5 时，轨迹跨越的轮数：中位 {np.median(spans):.0f}， 第 99 百分位 {np.percentile(spans, 99):.0f}， 有 {np.mean(spans > 1):.0%} 的轨迹跨了不止一轮")
RESULTS["staleness_spans"] = {"median": float(np.median(spans)), "p99": float(np.percentile(spans, 99)), "multi_round_frac": float(np.mean(spans > 1))}

# %% [markdown]
# ## 5 · 过时得越久，要扔掉的也越多
#
# 跨版本意味着：算梯度用的"这个字是用什么概率抽出来的"，和当前参数算出来的概率对不上。这个比值就是重要性采样比 $r=\pi_\theta(a)/\pi_{\text{rollout}}(a)$。版本差得越多（记作滞后 $\tau$），$r$ 越可能偏离 1。
#
# 先跑一条真实会变化的"策略"序列 $\theta(t)$（一个简单的伯努利分类器，慢慢学会把动作的概率从低推到高）。然后对每个滞后 $\tau$：用 $\tau$ 步之前的旧策略采样动作，拿当前策略去算这个动作的概率比。滞后越久，$r$ 偏离 1 越多——超出 $[1-\epsilon_\ell,\ 1+\epsilon_h]$ 的部分，就是会被**双边裁剪掉**（[GLM-5](https://arxiv.org/abs/2508.06471) §4.1.2）或因为版本差超过阈值 $\tau$ 而被**整条丢弃**（[DeepSeek-V4.1-Flash](https://arxiv.org/abs/2609.19969) §5.2.2）的那部分数据。

# %%
steps = 800
theta = np.zeros(steps)
th = -1.0
for t in range(steps):                                                        # 一条真实变化的策略：概率慢慢从低学到高
    p = sigmoid(th)
    a = 1.0 if rng.random() < p else 0.0
    th += 0.05 * ((1.0 if a == 1 else -1.0) * (a - p))
    theta[t] = th

clip_lo, clip_hi = 0.8, 1.2
taus = (1, 5, 20, 60)
spread, masked = [], []
for tau in taus:
    rs = []
    for t in range(tau, steps):
        p_old, p_cur = sigmoid(theta[t - tau]), sigmoid(theta[t])
        a = 1.0 if rng.random() < p_old else 0.0                              # 动作是按 τ 步之前的旧策略采样的
        pi_old = p_old if a == 1 else 1 - p_old
        pi_cur = p_cur if a == 1 else 1 - p_cur
        rs.append(pi_cur / pi_old)
    rs = np.array(rs)
    spread.append(float(rs.std()))
    masked.append(float(np.mean((rs < clip_lo) | (rs > clip_hi))))
    print(f"滞后 {tau:2d} 步：重要性比值标准差 {rs.std():.3f}， 超出 [{clip_lo}, {clip_hi}] 被裁掉的比例 {masked[-1]:.1%}")
RESULTS["staleness_ratio"] = {"tau": list(taus), "spread": spread, "masked": masked}

fig, ax = plt.subplots(1, 2, figsize=(7, 2.4))
ax[0].plot(taus, spread, "o-"); ax[0].set_xlabel("lag τ, in rounds"); ax[0].set_ylabel("std of r"); ax[0].set_title("The more stale, the wider the spread")
ax[1].plot(taus, masked, "o-", color="#c0622a"); ax[1].set_xlabel("lag τ, in rounds"); ax[1].set_ylabel("fraction thrown away"); ax[1].set_title("More gets thrown away too")
plt.tight_layout(); plt.show()

# %% [markdown]
# 这就是为什么滞后不能无限大：版本差一旦超过几十步，重要性比值的分布就散得很开，裁剪或丢弃会扔掉训练数据里相当一部分的梯度信号。这正是 GLM-5、Kimi K3、DeepSeek-V4.1-Flash 都要给"最多滞后几步"设一个阈值的原因——阈值定得越松，吞吐越高，但被扔掉的数据也越多。
#
# ## 6 · 谁家怎么做的
#
# | 做法 | 用在哪 | 原文说法 |
# |---|---|---|
# | 训练和生成解耦，权重定期同步 | GLM-5 Agentic RL | 同步训练在长尾任务上产生大量 GPU 空闲 |
# | 部分轨迹，凑够比例 λ 就停，剩下的下一轮续跑 | Kimi K2、K3 | K3：按 token 粒度的正则，容忍"极端的过时数据" |
# | 异步生成 + 限制最大滞后 + 按滞后程度遮罩 | DeepSeek-V4.1-Flash | 长尾问题"一直是训练效率的主要瓶颈" |
# | 重要性比值双边裁剪，超出区间整条遮罩 | GLM-5 | 类似 IcePop 机制，但去掉了旧策略的显式追踪 |
# | 预测哪条轨迹会拖尾，提前转到低延迟引擎 | MiniMax M4 Fast MegaEngine | 长尾路由：预测的长尾轨迹提前走快速通道 |

# %%
print(f"总计 {time.time() - T_START:.0f} s")
json.dump(RESULTS, open("results.json", "w"), ensure_ascii=False, indent=1)
print("已写入 results.json：" + "、".join(RESULTS))

# %% [markdown]
# ## 练习
#
# 1. **把 λ 换成按时间定(而不是按比例)**：固定每轮最多等 $T$ 个时间单位，没跑完的下一轮续跑，吞吐和 λ 方式比怎么样？
# 2. **变长尾**：把对数正态的 $\sigma$ 调大调小，同步训练的空闲比例怎么变？
# 3. **滞后阈值**：把第 5 节的裁剪区间收紧或放宽，误差曲线怎么变？是不是越严越好？
