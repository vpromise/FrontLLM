"""第 6 集台词：中文 → 英文。film/speak.py 会把两边都念出来。"""

STRINGS = {
 # 1 更多、更小
 "欢迎收看《前沿模型拆解》第六集， MoE 新形态。": "Welcome to Frontier L L Ms, Dissected. This is episode six: New Shapes of MoE.",
 "去年的混合专家， 两百五十六个专家， 每个 token 激活八个。 今年的 Kimi K3， 八百九十六个专家， 激活十六个。": "Last year, a mixture of experts had two hundred fifty six experts, and each token activated eight. This year, Kimi K three has eight hundred ninety six, and activates sixteen.",
 "专家在变多， 也在变小。 真正在变的是这个比值： 总数除以激活数。 从三十二， 一路到五十六。": "Experts are getting more numerous, and smaller. What really changes is one ratio: total over active. From thirty two, all the way to fifty six.",
 "为什么要更稀疏？ 同样的算力下， 专家越小越多， 装得下的知识越多， 分工也越细。": "Why sparser? At the same compute, more and smaller experts hold more knowledge, and divide the work more finely.",
 "可激活十六个， 就得从十六个地方把参数取回来。 贵的不是乘法， 是搬运。": "But activating sixteen means fetching parameters from sixteen places. The expensive part is not the multiply. It is the moving.",
 # 2 潜空间专家
 "K3 的办法是， 别让专家在那条又宽又贵的残差流上干活。": "K three's answer is to stop making experts work on that wide, expensive residual stream.",
 "先把七千一百六十八维压到两千零四十八维， 在这个潜空间里过专家， 再升回去。": "First squeeze seven thousand one hundred sixty eight dimensions down to two thousand forty eight, run the experts in there, then lift back up.",
 "单个专家从二十八千字节掉到八千字节， 小了三点五倍。": "One expert drops from twenty eight kilobytes to eight, three and a half times smaller.",
 "同样的搬运预算， 原来只够激活两个专家， 现在够激活七个。": "On the same traffic budget, you could afford two experts before. Now you can afford seven.",
 # 3 激活要有上界
 "专家一多， 第二个问题就来了： 激活值会炸。": "With many experts, the second problem shows up: activations blow up.",
 "SwiGLU 是两个线性层相乘， 输出没有上界。 模拟里最大能到九百三十六。": "SwiGLU multiplies two linear layers, so its output has no upper bound. In our simulation it reaches nine hundred thirty six.",
 "而现在的训练跑在 FP8 上， 它能表示的最大值是四百四十八。 超出去的只有百万分之几， 可一次就够让 loss 跳起来。": "And training now runs in F P eight, whose largest value is four hundred forty eight. Only a few in a million go past it, but one is enough to make the loss spike.",
 "K3 换了一个有界的门， 叫 SiTU-GLU。 两边各自封顶， 乘起来不超过一百。": "K three swapped in a bounded gate called SiTU-GLU. Each side is capped, so the product never passes one hundred.",
 "封顶之后， 它和 SwiGLU 的输出仍然有零点八五的相关性。 该表达的还在。": "Even capped, its output still correlates with SwiGLU at zero point eight five. What it needed to express is still there.",
 "DeepSeek V4 用的是更省事的一招： 直接把输入截在正负十以内。": "DeepSeek V four uses something simpler: clamp the input to plus or minus ten.",
 # 4 一步拉平
 "第三个问题最烦人： 近千个专家， 怎么让它们不偏食。": "The third problem is the annoying one: with nearly a thousand experts, how do you keep them from playing favorites?",
 "老办法是给每个专家挂一个偏置。 太忙就减一点， 太闲就加一点， 每步走固定的一小步。": "The old way hangs a bias on each expert. Too busy, subtract a little; too idle, add a little, a fixed small step each time.",
 "步子小了， 六十步过去， 最热的专家还拿着平均值的七倍。": "Make the step small, and after sixty steps the hottest expert still takes seven times the average.",
 "步子大了， 它追得上， 可是一路在抖。": "Make it big, and it catches up, but it jitters the whole way.",
 "K3 不走固定步长。 它直接算出这一批里负载的分位数落在哪， 一步把偏置挪到位。": "K three does not take fixed steps. It works out where this batch's load sits in the distribution, and moves the bias there in one shot.",
 "到第五步， 最热的专家就只剩一点二倍了。": "By step five, the hottest expert is down to one point two times the average.",
 # 5 分位数怎么算
 "可分位数是个全局的量。 几千张卡， 每张只看得见自己那一小片。": "But a quantile is a global quantity, and each of thousands of cards only sees its own small slice.",
 "办法是每张卡只报一个直方图， 加起来， 在桶里头找分位数。": "So each card reports just a histogram. Sum them up, and find the quantile inside a bucket.",
 "通信量从几十万个数变成几百个桶， 而误差永远小于一个桶的宽度。": "Traffic drops from hundreds of thousands of numbers to a few hundred buckets, and the error is always smaller than one bucket.",
 # 6 路由会把训练带崩
 "路由还会从另一个方向把训练带崩。": "Routing can also break training from another direction.",
 "参数一更新， 同一个 token 可能被送到完全不同的专家手里。 loss 就跳一下。": "The moment the parameters update, the same token can be sent to completely different experts. And the loss jumps.",
 "DeepSeek 的做法是， 路由的索引用上一步的参数来算， 真正的计算还是用新参数。": "DeepSeek computes the routing indices with the previous step's parameters, while the math itself still uses the new ones.",
 "这要多花两成的开销， 所以只在 loss 真的冒出尖峰的时候才打开。": "That costs about twenty percent more, so they switch it on only when a spike actually appears.",
 "还有一个细节： Qwen 的路由器不交给 Muon， 单独用 AdamW。 路由对更新的方向太敏感了。": "One more detail: Qwen keeps the router out of Muon, and gives it its own AdamW. Routing is too sensitive to how it gets updated.",
 # 7 视觉 token 扎堆
 "最后一个问题只在多模态里出现： 相邻的图像块， 长得太像了。": "The last problem only shows up in multimodal models: neighboring image patches look too much alike.",
 "token 越像， 它们挑的专家就越一致。 模拟里， 最热的专家拿到了平均值的十六倍。": "The more alike the tokens are, the more they agree on experts. In our simulation, the hottest expert takes sixteen times the average.",
 "MiniMax M4 把这件事反了过来： 视觉块里不是 token 挑专家， 而是专家挑 token。": "MiniMax M four turns it around: inside the vision blocks, experts pick tokens, instead of tokens picking experts.",
 "每个专家挑固定的个数， 负载上限就是定死的。 而且它对 token 像不像完全免疫。": "Each expert takes a fixed number, so the ceiling on its load holds by definition. And it is completely immune to how alike the tokens are.",
 "代价出在另一头： 总有百分之一点五的 token， 一个专家都没选中它。 图像丢得起， 文字丢不起。": "The cost lands on the other side: about one and a half percent of tokens are picked by nobody. Images can afford that. Text cannot.",
 # 8 小结
 "记住三件事。 专家在变多变小， 瓶颈是搬运不是算。 激活必须有上界。 负载要一步拉平， 不是慢慢挪。": "Remember three things. Experts get more and smaller, and the bottleneck is traffic, not math. Activations must have an upper bound. And load should be flattened in one shot, not nudged.",
 "给你留一道题。 把直方图的桶数从两千零四十八减到十六， 看看估出来的分位数偏多远， 负载还能不能拉平。": "Here is one exercise. Cut the histogram from two thousand forty eight buckets down to sixteen, then see how far the estimated quantile drifts, and whether the load still flattens.",
}
