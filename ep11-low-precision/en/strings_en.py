"""第 11 集台词：中文 → 英文。film/speak.py 会把两边都念出来。"""

STRINGS = {
 # 1 一个数几个 bit
 "欢迎收看《前沿模型拆解》第十一集， 低精度与软硬协同。": "Welcome to Frontier L L Ms, Dissected. This is episode eleven: low precision, and co-design with the hardware.",
 "模型里每个数占几个 bit， 决定了要多少显存， 每秒能搬动多少权重。": "How many bits each number takes decides how much memory a model needs, and how fast its weights can be moved.",
 "这几年从十六位走到八位， 现在到了四位。 而且公开的模型已经在用了。": "In a few years we went from sixteen bits to eight, and now to four. And open models already use it.",
 "八位浮点最大能到四百四十八。 四位浮点的非负取值只有八个： 零， 零点五， 一， 一点五， 二， 三， 四， 六。": "Eight-bit floating point reaches four hundred and forty eight. Four-bit floating point has only eight non-negative values: zero, a half, one, one and a half, two, three, four, and six.",
 # 2 分块缩放
 "只有八档， 直接用是不行的。 办法是几个数共享一个缩放因子。": "Eight levels are not enough on their own. The answer is to let a small group of numbers share one scale.",
 "开放计算组织定了一个微缩放标准： 三十二个数一组， 缩放因子是二的整数次幂。 平均每个数四点二五 bit。": "The Open Compute microscaling standard uses groups of thirty two, with a power-of-two scale. That averages four point two five bits per number.",
 "英伟达的版本把组缩到十六个， 缩放因子也更精细， 大约四点五 bit。": "NVIDIA's version shrinks the group to sixteen and uses a finer scale, at about four and a half bits.",
 "为什么组要小？ 因为离群值。 组里一个特别大的数， 会把缩放因子撑大， 别的数就被挤成零。": "Why keep groups small? Outliers. One very large number in a group stretches the scale, and the rest get squashed to zero.",
 "在小例子里， 加进一个离群值， 同组三十一个数里， 有二十八个变成了零。": "In a small example, adding one outlier turns twenty eight of the other thirty one numbers in the group into zero.",
 "组越小， 被它牵连的数越少。 代价是缩放因子本身占的 bit 变多。": "The smaller the group, the fewer numbers it drags down. The price is more bits spent on the scales themselves.",
 # 3 FP8 训练
 "DeepSeek V3 用八位浮点训练的时候， 用的是同一个思路。 激活每一百二十八个数一组缩放， 权重按一百二十八乘一百二十八分块。": "DeepSeek V3 used the same idea to train in eight-bit floating point. Activations are scaled in groups of one hundred and twenty eight, and weights in blocks of one hundred and twenty eight by one hundred and twenty eight.",
 "我们的实验里： 整张矩阵用一个缩放， 三分之一的小权重直接变成零。 分成小块， 几乎一个不丢。": "In our experiment, one scale for the whole matrix turns a third of the small weights into zero. Split into small blocks, almost none are lost.",
 # 4 QAT
 "光有格式还不够。 训练完直接量化， 模型从没见过这种舍入误差。": "A format alone is not enough. Quantize after training, and the model has never seen this kind of rounding error.",
 "量化感知训练的办法是： 保留一份高精度的主权重， 前向用量化后的值去算。": "Quantization-aware training keeps a high-precision master copy of the weights, but computes the forward pass with the quantized values.",
 "反向传播时假装舍入不存在， 梯度原样传回主权重。 这叫直通估计。": "In the backward pass it pretends the rounding never happened, and passes the gradient straight to the master weights. This is called the straight-through estimator.",
 "我们的小模型： 全精度百分之九十三点九， 直接量化掉到九十一点九， 做完量化感知训练回到九十二点九。": "In our small model, full precision scores ninety three point nine percent, quantizing directly drops it to ninety one point nine, and after quantization-aware training it recovers to ninety two point nine.",
 "DeepSeek V4 把它放在后训练阶段做。": "DeepSeek V4 does this during post-training.",
 "而且有个巧妙的地方： 量化成四位之后， 再还原成八位去计算。 整套八位训练框架一行都不用改。": "And there is a neat trick: after quantizing to four bits, it converts back to eight bits to compute. The whole eight-bit training framework needs no changes at all.",
 "这一步是无损的。 八位浮点多两个指数位， 装得下每个小块各自的缩放。": "That step is lossless. Eight-bit has two more exponent bits, enough to absorb each small block's own scale.",
 "到了推理和强化学习采样的时候， 就直接用原生的四位权重， 保证和线上部署的行为一致。": "For inference and for sampling during reinforcement learning, it uses the native four-bit weights, so behaviour matches what is deployed.",
 # 5 用在哪
 "公开模型里， OpenAI 开源的模型把专家权重压成四点二五 bit， 一千两百亿参数的模型放进一张八十 G B 的卡。": "Among open models, the one OpenAI released stores its expert weights at four point two five bits, which fits the hundred and twenty billion parameter model on a single eighty gigabyte card.",
 "DeepSeek V4 的专家权重， 还有稀疏注意力里查索引的那一路， 都走四位。": "In DeepSeek V4, both the expert weights and the index lookup path of sparse attention run in four bits.",
 "V4 点一 Flash 更进一步， 把主 K V cache 也存成四位， 体积几乎减半。": "V4 point one Flash goes further and stores the main K V cache in four bits too, nearly halving its size.",
 "但滑动窗口那部分缓存对量化很敏感， 仍然保留八位。": "The sliding-window part of the cache is sensitive to quantization, though, and stays at eight bits.",
 # 6 软硬协同
 "这就是软硬协同。 格式要跟着硬件走。": "This is co-design: the number format follows the hardware.",
 "V4 的报告说得很直白： 现有硬件上， 四位乘八位的峰值算力， 和八位乘八位一样。 未来的硬件理论上能快三分之一。": "The V4 report is frank about it: on current hardware, four by eight bit multiplication peaks no higher than eight by eight. Future hardware could in theory be a third more efficient.",
 "所以今天四位省下的， 主要是显存和搬运， 不一定是乘法本身。": "So what four bits save today is mostly memory and data movement, not necessarily the multiplications themselves.",
 "V4 点一的缓存就是这样： 只用四位存， 读出来先还原， 再做注意力。": "The V4 point one cache works exactly like that: stored in four bits, converted back when read, then used for attention.",
 # 7 小结
 "记住三件事。 四位浮点靠分块缩放才能用。 量化感知训练让模型适应舍入误差。 省什么， 取决于硬件支持什么。": "Remember three things. Four-bit floating point works only with block scaling. Quantization-aware training lets the model adapt to rounding error. And what you save depends on what the hardware supports.",
 "给你留一道题。 量化前先做一次随机 Hadamard 变换， 把离群值摊开， 误差会变成多少？": "Here is an exercise. Apply a random Hadamard transform before quantizing, to spread the outliers out. What does the error become?",
}
