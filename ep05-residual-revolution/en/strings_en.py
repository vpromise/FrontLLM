"""第 5 集台词：中文 → 英文。film/speak.py 会把两边都念出来。"""

STRINGS = {
 # 1 那根线
 "欢迎收看《前沿模型拆解》第五集， 残差连接革命。": "Welcome to Frontier L L Ms, Dissected. This is episode five: Residuals, Reinvented.",
 "二零一五年， 一根跳过去的连线， 让深层网络第一次训得起来。 十年过去， 它几乎没变过。": "In twenty fifteen, a line that skips ahead made deep networks trainable for the first time. Ten years later, it has barely changed.",
 "今年， 三家几乎同时动了它。": "This year, three labs changed it, almost at the same time.",
 # 2 稀释
 "先看它出了什么问题。 每一层都往同一条流里加东西， 系数全是一。": "First, what went wrong. Every layer adds to the same stream, and every coefficient is one.",
 "可每层读到的是归一化之后的输入。 它只看得见方向， 看不见长度。": "But each layer reads a normalized input. It sees the direction, not the length.",
 "流越攒越长。 六十层之后， 第一层写进去的那一份， 只剩一成三。": "The stream keeps growing. After sixty layers, what the first layer wrote is down to thirteen percent.",
 "深层要被听见， 就得喊得越来越大声。 Kimi 把这个现象叫做稀释。": "To be heard, deeper layers must shout louder and louder. Kimi calls this dilution.",
 # 3 加宽
 "第一种改法是加宽。 原来层与层之间只传一个向量， 现在传四个。": "The first fix is to widen. Instead of one vector between layers, pass four.",
 "读的时候全读， 写的时候只写一条， 轮着来。": "Read all of them, but write into just one, taking turns.",
 "每条只攒四分之一的层。 同样是六十层， 第一层还剩四成七。": "Each branch collects only a quarter of the layers. At layer sixty, the first layer still holds forty-seven percent.",
 "没有多一次矩阵乘法， 只是多搬了几份数据。": "No extra matrix multiply. Just more data to move.",
 # 4 连乘爆炸
 "那读和写要不要也学出来？ Hyper-Connections 加了三个可学习的映射。": "Should the reading and writing be learned too? Hyper-Connections added three learnable maps.",
 "问题出在中间那个。 它在每一层都把几条分支重新搅一遍。": "The trouble is the middle one. It re-mixes the branches at every single layer.",
 "单看一层， 放大系数只有一点二。 可六十层是连乘的。": "One layer alone amplifies by just one point two. But sixty layers multiply.",
 "每层多偏一点点， 到最后就是几百倍、 几万倍。 训练到一万两千步， 损失突然飙了上去。": "A little more drift per layer becomes hundreds, then tens of thousands. Twelve thousand steps in, the loss spiked.",
 # 5 双随机
 "DeepSeek 的修法， 是把那个矩阵按住。": "DeepSeek's fix is to pin that matrix down.",
 "按在双随机矩阵上面： 每一行加起来是一， 每一列加起来也是一。": "Pin it to the doubly stochastic matrices: every row sums to one, and every column too.",
 "这样它的谱范数不超过一， 这一步就放不大信号。 而且相乘之后， 还在这个集合里。": "Then its spectral norm is at most one, so one step cannot amplify. And products stay inside the set.",
 "怎么按？ Sinkhorn-Knopp： 轮流按行、 按列归一化。 二十次之后， 行列和已经准到千分之三。": "How? Sinkhorn-Knopp: normalize by row, then by column, over and over. After twenty rounds the sums are within three thousandths.",
 "于是复合增益从峰值三千， 回到一点六。 小了三个数量级。": "The compound gain drops from a peak of three thousand to one point six. Three orders of magnitude.",
 "这就是 mHC。 二百七十亿参数上， 平均分从五十四点三， 到五十七点六。": "This is mHC. On a twenty-seven-billion model, the average score goes from fifty-four point three to fifty-seven point six.",
 # 6 深度即序列
 "Kimi 的想法完全不同。 他们看到一个对偶。": "Kimi took a different path. They saw a duality.",
 "时间方向上， 我们早就不把过去压成一个状态了， 而是用注意力去挑。": "Along time, we stopped squeezing the past into one state long ago. We use attention to pick.",
 "深度方向上呢？ 还在等权累加。 那不就是 RNN 吗？": "But along depth? We still accumulate with equal weights. Isn't that an RNN?",
 "于是每一层配一个伪查询， 对前面所有层做 softmax， 自己决定读谁。": "So give each layer a pseudo-query, run a softmax over all earlier layers, and let it choose what to read.",
 "学出来的权重图上， 对角最亮， 词嵌入那一列始终不灭， 还有几处亮点， 是自己长出来的跳连。": "In the learned weight map, the diagonal is brightest, the embedding column never goes dark, and a few bright spots are skip connections it grew on its own.",
 # 7 访存账
 "代价是要把每层的输出都留着。 办法是分块： 块内求和， 块间才做注意力。": "The price is keeping every layer's output. The fix is blocks: sum inside a block, attend only across blocks.",
 "每层每个 token 的访存： 标准残差三份， mHC 三十四份， 分块之后只要五点五份。": "Memory traffic per token per layer: three for a standard residual, thirty-four for mHC, and just five point five with blocks.",
 "同样的算力， 损失相当于多训了四分之一。": "At the same compute, the loss matches a baseline trained a quarter longer.",
 # 8 Qwen 的取舍
 "Qwen 做了第三种选择。 加宽照做， 但把力气全花在读上。": "Qwen made a third choice. Widen, yes, but spend everything on the read.",
 "读细化到每个通道都有自己的门， 写还是每条分支一个系数， 中间那个混合矩阵， 干脆去掉。": "The read gets a gate per channel, the write stays one number per branch, and the mixing matrix is dropped entirely.",
 "他们的消融还留下一句提醒： 把读稀疏化之后， 预训练指标几乎没变， 后训练才露出问题。": "Their ablation left a warning: sparsifying the read barely moved the pre-training metrics, and the damage only showed after post-training.",
 # 9 小结
 "记住三件事。 残差流是会稀释的。 加宽很便宜， 搅拌很危险。 读比写重要。": "Remember three things. The residual stream dilutes. Widening is cheap, mixing is dangerous. The read matters more than the write.",
 "给你留一道练习。 把 Sinkhorn 的迭代次数从二十降到五， 看看六十层之后的增益漂多远。": "Here is an exercise. Drop the Sinkhorn iterations from twenty to five, and see how far the gain drifts after sixty layers.",
}
