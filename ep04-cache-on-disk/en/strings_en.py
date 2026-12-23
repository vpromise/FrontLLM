"""第 4 集台词：中文 → 英文。film/speak.py 会把两边都念出来。"""

STRINGS = {
 # 1 一次请求
 "欢迎收看《前沿模型拆解》第四集， 缓存住进硬盘。": "Welcome to Frontier L L Ms, Dissected. This is episode four: The Cache Moves to Disk.",
 "一个编程 Agent 发来请求。 前面四十万个 token 是历史， 真正新增的， 只有四千个。": "A coding agent sends a request. Four hundred thousand tokens are history. Only four thousand are new.",
 "历史的缓存还在， 就只算这四千个。 要是丢了， 全部重来， 多算一百倍。": "If the cached history is still there, we compute just those four thousand. If it is gone, we start over, and compute a hundred times more.",
 "所以问题变成了， 这么多历史， 该放在哪里？": "So the question becomes: where do we keep all that history?",
 # 2 三层存储
 "显存最快，也最贵。 内存大一些。 硬盘最大，也最慢。": "GPU memory is the fastest, and the most expensive. Main memory is larger. The disk is the largest, and the slowest.",
 "用 V 三点二的格式， 这段历史有十九个 GB， 搬来搬去太慢。 压到三百多 MB， 就搬得动了。": "In the V three point two format, this history takes nineteen gigabytes, too slow to move around. At about three hundred fifty megabytes, it moves easily.",
 # 3 命中率曲线
 "压得小，还有一个好处。 同一块硬盘， 能记住更多。 我们模拟了一千五百个 Agent 会话。": "A smaller cache has another benefit: the same disk remembers more. We simulated fifteen hundred agent sessions.",
 "存储不变， 只换缓存格式， 命中率从五成， 升到九成， 再到九成五。": "With the same storage, just changing the cache format raises the hit rate from fifty percent, to ninety, to ninety-five.",
 "曲线中间最陡， 右边是平台。 过了拐点再压， 命中率几乎不涨， 却可能伤到质量。": "The curve is steepest in the middle, and flat on the right. Past the knee, more compression barely helps, and may hurt quality.",
 "MiniMax 就是这样定预算的。 先找到拐点， 再倒推每个 token， 能花多少字节。": "This is how MiniMax sets its budget. Find the knee first, then work backwards to the bytes each token can afford.",
 # 4 两种寿命
 "DeepSeek 还发现， 缓存有两种寿命。 全局缓存， 三天后回来还有用。 滑动窗口的缓存， 几分钟就作废。": "DeepSeek also noticed that caches have two lifetimes. The global cache is still useful three days later. The sliding window cache expires within minutes.",
 "可后者没有压缩， 每轮对话还要存两份， 占了将近一半的硬盘。": "But the second kind is not compressed, and every turn saves two copies. It took up nearly half of the disk.",
 "于是 V 四点一把它们分开。 全局的进硬盘， 滑窗的只在内存里留几分钟， 丢了，就重放最后一小段。": "So V four point one splits them up. The global cache goes to disk. The sliding window stays in memory for a few minutes. If it is lost, replay the last short stretch.",
 "两项相乘， 硬盘上的缓存， 只剩原来的八分之一。": "Multiply the two savings, and the cache on disk shrinks to one eighth.",
 # 5 每个 token 都读盘
 "到这里， 硬盘只在请求开始时读一次。 MiniMax M 四走得更远， 每生成一个 token， 都从硬盘里取。": "So far, the disk is read once, when a request begins. MiniMax M four goes further: it reads from disk for every token it generates.",
 "硬盘一次至少读一页，四 KB。 十六个 token 的缓存， 正好是一页。": "A disk reads at least one page at a time: four kilobytes. The cache of sixteen tokens fills exactly one page.",
 "在我们的电脑上， 同样是两千个 token， 按页读只要一毫秒多， 零散地读，要将近二十毫秒。": "On our computer, for the same two thousand tokens, reading by page takes just over one millisecond. Reading them scattered takes nearly twenty.",
 # 6 提前两层
 "可就算只读一毫秒， 也得等。 先选，再读，再算， 每一层都卡在硬盘上。": "But even one millisecond means waiting. Select, read, then compute: every layer gets stuck on the disk.",
 "办法是， 提前两层就选好。 前面的层还在算， 数据已经在路上。": "The fix is to select two layers early. While the earlier layers are still computing, the data is already on its way.",
 "在我们的模拟里， 每层的耗时从零点九五毫秒， 降到零点五二， 几乎和不读盘一样。": "In our simulation, the time per layer drops from zero point nine five milliseconds to zero point five two, almost as if there were no disk at all.",
 "但要是读一层， 比算一层还慢， 提前再多也没用。": "But if reading a layer takes longer than computing one, no amount of planning ahead will help.",
 # 7 选得准吗
 "提前选，选得准吗？ 最省事的， 是直接抄前面那层的答案。": "Is an early selection accurate? The lazy way is to copy the answer from the earlier layer.",
 "论文发现， 两层的选择有六成重合， 听起来不错。 可漏掉的， 恰好是这一层独有的目标。 多键检索， 几乎归零。": "The paper found that the two selections overlap by sixty percent. That sounds fine. But what gets missed is exactly what only this layer needs. Multi-key retrieval drops to almost zero.",
 "正确的做法， 是用前面层的状态， 但由自己的索引器来问。 重合率超过八成， 再训练一段， 检索就追平了。": "The right way is to take the earlier layer's state, but ask with this layer's own indexer. The overlap passes eighty percent, and with more training, retrieval catches up.",
 # 8 三家
 "三家的取舍不一样。 DeepSeek， 开头整段读回。 MiniMax， 边生成边取。 Kimi 先放内存， 再把请求送回缓存所在的集群。": "The three labs chose differently. DeepSeek reads everything back at the start. MiniMax fetches while generating. Kimi uses main memory first, and routes each request to the cluster that holds its cache.",
 "这些都是各家自己的说法， 我们还没有见到， 同一套负载上的对比。": "These are all their own reports. We have not seen a comparison on the same workload.",
 # 9 小结
 "记住三件事。 压缩的目标是够用。 寿命不同，就分开放。 慢的事，提前做。": "Remember three things. Compress until it is enough. Store by lifetime. And start slow work early.",
 "给你留一道练习。 让硬盘偶尔卡一下， 慢上五倍， 看看提前一层和两层， 差多少。": "Here is an exercise. Let the disk stall now and then, five times slower, and compare looking one layer ahead with two.",
}
