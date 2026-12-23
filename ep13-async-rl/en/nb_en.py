"""English version of the episode 13 notebook: one MARKDOWN entry per text cell, CODE maps Chinese inside code cells."""

MARKDOWN = [
r"""
# Episode 13 · Asynchronous RL for long-horizon agents: don't wait for the slowest trajectory

Companion to episode 13 of *Frontier LLMs, Dissected*. When an RL run trains an agent, every batch of tasks has a few trajectories that run much longer — writing code, running tests, reading a long document. **Synchronous training** must wait for the slowest trajectory in the batch before it can take one update step, so the GPU spends much of its time idle. In public reports, GLM-5, Kimi K2/K3, DeepSeek-V4.1-Flash and MiniMax M4 all **decouple training from generation and run them asynchronously** — but that creates a new problem: a trajectory can span several parameter versions and become "stale".

You will do four things yourself:

1. **Measure the long-tail cost of synchronous training**: how much of the GPU's time is spent waiting for the slowest one;
2. **Partial rollout**: don't wait for everything to finish — train once enough has completed, and leave the rest for the next round;
3. **How stale is stale**: how many parameter versions a trajectory spans, and why that has to be bounded;
4. **How to keep a stale gradient from misleading training**: masking or clipping by how out of date it is.

Everything is a toy simulation of queueing and optimization, running in a few seconds on a laptop CPU.

> These small experiments are here to **make the mechanisms described in the papers visible**, not to train any real model or compare whose engineering is stronger. Every number is quoted from the original work, with the source named.
""",
r"""
## 1 · How long is the long tail

Agent task duration is not uniform: most trajectories finish in a few steps, while a few call tools repeatedly or read a very long context. A log-normal distribution simulates the durations of a batch of 256 trajectories — most are short, with one long tail.
""",
r"""
## 2 · Synchronous training: the GPU waits for the slowest one

The **synchronous** approach: send out a batch, wait for **all** of it to finish, take one training step, send the next batch. The time this step takes is set by the slowest trajectory in the batch, while most of the GPU finished its own trajectory long ago and sits idle.
""",
r"""
## 3 · Partial rollout: train as soon as enough is done

The **asynchronous** approach: training and generation run on different devices, and the generation side keeps streaming out finished trajectories. Once enough have completed (say $\lambda N$ out of $N$), a training step fires immediately; the unfinished ones are **paused and queued**, to resume in the next round ([Kimi K2](https://arxiv.org/abs/2507.20534) §4, [Kimi K3](https://arxiv.org/abs/2602.10189) calls this fraction $\lambda$).

Simulate many rounds: at the start of each round, the tasks left over from last round (already partway through) run alongside new ones; once $\lambda N$ complete, the clock stops and they go to training. Throughput is measured, at steady state, as "trajectories trained per unit time".
""",
r"""
The less you wait, the higher the throughput — but a trajectory cut off before finishing has to resume next round, so a long trajectory can end up spanning several rounds. That is the trouble in the next section.

## 4 · How many parameter versions does one trajectory span

Once decoupled, the parameters update every few steps, and the generation side periodically syncs the new weights. A trajectory that spans several rounds has its first tokens generated under an old version and its last tokens under a new one — **one trajectory, mixing policy versions**. Write $w'-w_0$ for "how many steps separate the oldest version in the trajectory from the current one" (the notation used in [DeepSeek-V4.1-Flash](https://arxiv.org/abs/2609.19969) §5.2.2).
""",
r"""
## 5 · The longer it's stale, the more you have to throw away

Spanning versions means the probability used to compute the gradient — "what probability was this token sampled with" — no longer matches what the current parameters would give. That ratio is the importance-sampling ratio $r=\pi_\theta(a)/\pi_{\text{rollout}}(a)$. The more versions apart (write the lag as $\tau$), the more $r$ tends to drift from 1.

First run one real, changing "policy" sequence $\theta(t)$ (a simple Bernoulli classifier slowly learning to push an action's probability up). Then, for each lag $\tau$: sample the action under the policy from $\tau$ steps ago, and compute the probability ratio against the current policy. The longer the lag, the further $r$ drifts from 1 — whatever falls outside $[1-\epsilon_\ell,\ 1+\epsilon_h]$ is exactly the part that gets **clipped on both sides** ([GLM-5](https://arxiv.org/abs/2508.06471) §4.1.2), or **discarded entirely** once the version gap exceeds a threshold $\tau$ ([DeepSeek-V4.1-Flash](https://arxiv.org/abs/2609.19969) §5.2.2).
""",
r"""
This is why the lag can't be unbounded: once the version gap passes a few dozen steps, the spread of the importance ratio widens a lot, and clipping or discarding throws away a sizeable share of the gradient signal in the training data. That is exactly why GLM-5, Kimi K3 and DeepSeek-V4.1-Flash each set a threshold on "how many steps of lag at most" — loosen it and throughput goes up, but so does the share of data thrown away.

## 6 · Who does what

| Technique | Used in | What the paper says |
|---|---|---|
| Decouple training from generation, sync weights periodically | GLM-5 Agentic RL | synchronous training produces large GPU idle time on long-tail tasks |
| Partial rollout: stop once a fraction λ completes, resume the rest next round | Kimi K2, K3 | K3: token-granular regularization tolerates "extremely stale data" |
| Asynchronous generation + a cap on maximum lag + masking by staleness | DeepSeek-V4.1-Flash | the long-tail problem "has consistently been a major bottleneck" |
| Double-sided clipping of the importance ratio, masking whatever falls outside the range | GLM-5 | similar to the IcePop mechanism, but drops the explicit tracking of the old policy |
| Predict which trajectory will straggle and route it early to a low-latency engine | MiniMax M4 Fast MegaEngine | long-tail routing: predicted long-tail trajectories are routed early to the fast lane |
""",
r"""
## Exercise

1. **Replace λ with a time budget**: cap each round at $T$ time units instead of a fraction, and resume unfinished tasks next round — how does throughput compare to the λ scheme?
2. **Change the tail**: make the log-normal $\sigma$ bigger or smaller — how does the idle fraction of synchronous training change?
3. **The staleness threshold**: tighten or loosen the clipping range in section 5 — how does the ratio spread change? Is stricter always better?
""",
]

CODE = {
 "import json, time": "import json, time",
 "RESULTS = {}          # 视频里引用的实验数字都来自这里": "RESULTS = {}          # every number quoted in the video comes from here",
 "# 任务耗时，重尾": "# task durations, heavy tail",
 'print(f"一批 {N} 条轨迹：中位耗时 {median:.2f}， 第 99 百分位 {p99:.2f}， 最慢一条 {worst:.2f}（是中位的 {worst / median:.1f} 倍）")':
 'print(f"A batch of {N} trajectories: median {median:.2f}, 99th percentile {p99:.2f}, slowest {worst:.2f} ({worst / median:.1f}x the median)")',
 '"""同步：这一轮的用时 = 最慢的那条；每条轨迹的空闲时间 = 轮时长 - 它自己的耗时"""':
 '"""Synchronous: this round\'s time = the slowest one; each trajectory\'s idle time = round time - its own duration"""',
 'print(f"同步：一轮用时 {round_time:.2f}（= 最慢的那条），GPU 平均空闲 {idle_frac:.1%}")':
 'print(f"Synchronous: one round takes {round_time:.2f} (= the slowest one), GPU idle on average {idle_frac:.1%}")',
 '"""λ：这一轮凑够这个比例的新完成就停。返回吞吐（条/时间）和每条完成轨迹跨越的轮数（稳态下采样）。"""':
 '"""λ: stop once this fraction of new completions is reached this round. Returns throughput (trajectories/time) and, sampled at steady state, how many rounds each finished trajectory spanned."""',
 "# 每条任务剩余要跑的时长": "# remaining duration left to run for each task",
 "# 这条轨迹已经跨了几轮": "# how many rounds this trajectory has spanned so far",
 "# 这一轮凑够的那批（剩余时长最短的那些）": "# the batch that fills this round (the ones with the least remaining time)",
 "# 这一轮用时 = 凑够这批里最慢的那条": "# this round's time = the slowest one in the batch that just filled",
 "# 没跑完的轨迹进度往前推，下一轮续跑": "# unfinished trajectories carry their progress forward to the next round",
 "# 只在稳态之后采样，去掉热身": "# only sample after steady state, to drop the warm-up",
 "# 跑完的轨迹换成新任务": "# finished trajectories are replaced with a fresh task",
 '''tag = "同步（λ=1）" if lam == 1.0 else f"异步 λ={lam:g}"
    print(f"{tag}：稳态吞吐 {thr:.2f} 条/单位时间")''':
 '''tag = "synchronous (λ=1)" if lam == 1.0 else f"asynchronous λ={lam:g}"
    print(f"{tag}: steady-state throughput {thr:.2f} trajectories/unit time")''',
 'print(f"λ=0.25 比同步快 {speedup:.2f} 倍")': 'print(f"λ=0.25 is {speedup:.2f}x faster than synchronous")',
 'print(f"λ=0.5 时，轨迹跨越的轮数：中位 {np.median(spans):.0f}， 第 99 百分位 {np.percentile(spans, 99):.0f}， 有 {np.mean(spans > 1):.0%} 的轨迹跨了不止一轮")':
 'print(f"At λ=0.5, rounds spanned per trajectory: median {np.median(spans):.0f}, 99th percentile {np.percentile(spans, 99):.0f}, {np.mean(spans > 1):.0%} of trajectories span more than one round")',
 "# 一条真实变化的策略：概率慢慢从低学到高": "# one real, changing policy: probability learns from low to high, slowly",
 "# 动作是按 τ 步之前的旧策略采样的": "# the action is sampled under the policy from τ steps ago",
 'print(f"滞后 {tau:2d} 步：重要性比值标准差 {rs.std():.3f}， 超出 [{clip_lo}, {clip_hi}] 被裁掉的比例 {masked[-1]:.1%}")':
 'print(f"Lag {tau:2d} steps: importance-ratio std {rs.std():.3f}, fraction clipped outside [{clip_lo}, {clip_hi}] {masked[-1]:.1%}")',
 'print(f"总计 {time.time() - T_START:.0f} s")': 'print(f"Total {time.time() - T_START:.0f} s")',
 'print("已写入 results.json：" + "、".join(RESULTS))': 'print("Written to results.json: " + ", ".join(RESULTS))',
}
