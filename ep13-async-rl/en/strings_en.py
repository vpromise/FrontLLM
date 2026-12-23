"""第 13 集台词：中文 → 英文。film/speak.py 会把两边都念出来。"""

STRINGS = {
 # 1 长尾
 "欢迎收看《前沿模型拆解》第十三集， 长程 Agent 的异步 RL。": "Welcome to Frontier L L Ms, Dissected. This is episode thirteen: asynchronous R L for long-horizon agents.",
 "强化学习训练 Agent 时， 一批任务里总有几条特别长的轨迹—— 写代码， 跑测试， 读很长的文档。": "When reinforcement learning trains an agent, every batch of tasks has a few trajectories that run much longer: writing code, running tests, reading a long document.",
 "在我们的模拟里， 两百五十六条轨迹中位耗时不到一秒， 最慢的一条是中位的三十倍。": "In our simulation, two hundred fifty six trajectories have a median duration under one second, and the slowest one is thirty times the median.",
 # 2 同步
 "同步训练要等一批里最慢的那条跑完， 才能更新一次参数。": "Synchronous training has to wait for the slowest trajectory in the batch to finish before it can take one update step.",
 "模拟里， 等它跑完的时候， G P U 平均有九成四的时间在空闲。": "In the simulation, by the time it finishes, the G P U has spent an average of ninety four percent of its time idle.",
 # 3 部分轨迹
 "办法是把训练和生成解耦， 变成异步的两件事。": "The fix is to decouple training from generation, and run them as two asynchronous things.",
 "生成那边源源不断地产出轨迹， 凑够一个比例就立刻训一步， 没跑完的留到下一轮—— 这叫部分轨迹。": "The generation side keeps streaming out finished trajectories. Once a fraction of them is done, a training step fires right away, and the unfinished ones wait for the next round. This is called a partial rollout.",
 "Kimi 把这个比例记作 lambda。": "Kimi writes this fraction as lambda.",
 "模拟里， lambda 降到四分之一， 稳态吞吐比同步快七倍多。": "In the simulation, dropping lambda to one quarter makes steady-state throughput more than seven times faster than synchronous.",
 # 4 轨迹跨版本
 "但代价是， 没跑完就被打断的轨迹， 要跨好几轮才能收尾。": "But the cost is that a trajectory cut off before finishing can take several rounds to wind up.",
 "参数每隔几步就更新一次。 一条横跨多轮的轨迹， 前面几个字是旧版本生成的， 后面是新版本。": "The parameters update every few steps. A trajectory spanning several rounds has its early tokens generated under an old version, and its later tokens under a new one.",
 "同一条轨迹里， 混着不同版本的策略， 这就是过时。": "The same trajectory mixes different policy versions. This is what it means to be stale.",
 # 5 重要性比值
 "过时意味着： 算梯度用的概率， 和当前参数算出来的概率对不上。 这个比值叫重要性采样比。": "Staleness means the probability used to compute the gradient no longer matches what the current parameters give. That ratio is called the importance sampling ratio.",
 "我们模拟一条真实在学习的策略， 看滞后几步之后， 这个比值会偏到哪去。": "We simulate one real policy that is actually learning, and see how far this ratio drifts after a given lag.",
 "滞后一步时几乎不偏。 滞后六十步， 标准差涨了四十多倍， 有一成五会被裁掉。": "At a lag of one step it barely drifts. At sixty steps, the standard deviation grows more than forty times over, and fifteen percent gets clipped away.",
 "版本差一旦大了， 要扔掉的数据也跟着变多。": "Once the version gap grows large, the amount of data you have to throw away grows with it.",
 # 6 各家做法
 "智谱的做法是： 比值落在一个区间之外， 整条遮罩掉， 不参与梯度。": "GLM 5's approach: if the ratio falls outside a range, the whole token is masked out and does not contribute to the gradient.",
 "DeepSeek V4.1 Flash 直接设一个滞后阈值， 超过就整条丢弃。": "DeepSeek V4.1 Flash sets a hard threshold on the lag, and discards the sample entirely once it is exceeded.",
 "Kimi K3 按 token 粒度做正则， 让算法能够容忍极端过时的数据。": "Kimi K3 regularizes at the token level, so the algorithm can tolerate extremely stale data.",
 "阈值定得越松， 吞吐越高， 但扔掉的数据也越多。 这是工程上的权衡， 不是免费的午餐。": "The looser the threshold, the higher the throughput, but the more data gets thrown away. It's an engineering trade-off, not a free lunch.",
 "还有一招是预判： MiniMax M4 预测哪条轨迹会拖成长尾， 提前把它转到一个低延迟的快速引擎上。": "There is also prediction: MiniMax M4 forecasts which trajectory will straggle into the long tail, and routes it early to a low-latency fast engine.",
 # 7 小结
 "记住三件事。": "Remember three things.",
 "同步训练会被最慢的那条拖累。": "Synchronous training gets dragged down by the slowest trajectory.",
 "部分轨迹不等全部跑完， 但轨迹会跨版本， 变得过时。": "Partial rollouts don't wait for everything to finish, but a trajectory can then span versions and go stale.",
 "过时要么按区间裁剪， 要么按版本差丢弃—— 这是异步训练绕不开的权衡。": "Staleness gets clipped by range, or discarded by version gap — a trade-off asynchronous training cannot avoid.",
 "给你留一道题： 把裁剪区间收紧一半， 被扔掉的数据会涨多少？ 换成按时间定预算呢？": "Here is an exercise: tighten the clipping range by half. How much more data gets thrown away? And what if the budget were set by time instead?",
}
