"""第 9 集台词：中文 → 英文。film/speak.py 会把两边都念出来。"""

STRINGS = {
 # 1 权重是矩阵，不是一袋数
 "欢迎收看《前沿模型拆解》第九集， Muon 优化器。": "Welcome to Frontier L L Ms, Dissected. This is episode nine: the Muon optimizer.",
 "前八集改的都是模型。 这一集改的是训练时， 每一步往哪儿走， 走多远。": "The first eight episodes changed the model. This one changes the optimizer: which way each training step goes, and how far.",
 "Adam W 把一个权重矩阵看成一袋互不相干的数， 逐个元素算缩放。": "Adam W treats a weight matrix as a bag of unrelated numbers, and scales each element on its own.",
 "可权重是矩阵。 它是作用在隐空间上的算子。": "But a weight is a matrix. It is an operator acting on the hidden space.",
 "把动量矩阵做个奇异值分解看看。 能量全压在最前面几个方向上。 我们这个小例子里， 前八个方向就占了一半以上。": "Take the singular values of the momentum matrix. The energy is piled onto the first few directions. In our small example, the top eight directions hold more than half of it.",
 "按它原样更新， 这一步几乎只在那几个方向上走。 剩下几百个方向被盖过去了。": "Step along that matrix as it is, and you move almost entirely in those few directions. The other few hundred get buried.",
 # 2 正交化
 "Muon 的想法很直接。 先把动量矩阵正交化， 再拿去更新权重。": "The idea behind Muon is direct. Orthogonalize the momentum matrix first, then use that to update the weights.",
 "奇异值分解之后， 把所有奇异值都设成一， 只留下 U 乘 V 转置。 方向全部保留， 步长全部拉平。": "Decompose it, set every singular value to one, and keep only U times V transpose. Every direction survives, and every step length is levelled.",
 "可是奇异值分解在训练循环里太贵了。": "But a singular value decomposition is far too expensive to run inside a training loop.",
 "Muon 用一个五次多项式迭代来近似同一件事。 里面只有矩阵乘法。": "Muon approximates the same thing with a quintic polynomial iteration. It is nothing but matrix multiplies.",
 "这个迭代对矩阵做的事， 等价于对它每一个奇异值作用同一个标量多项式。": "What that iteration does to the matrix is the same as applying one scalar polynomial to each of its singular values.",
 "系数是三点四四四五， 负四点七七五， 二点零三一五。": "The coefficients are three point four four four five, minus four point seven seven five, and two point zero three one five.",
 "为什么是这三个数。 一， 它在一附近有不动点， 大的奇异值不会跑飞。 二， 对很小的奇异值， 一步就放大三点四倍。": "Why those three. First, the polynomial has a fixed point near one, so large singular values do not fly off. Second, for very small ones, a single step amplifies them by a factor of three point four.",
 "五步就够。 论文试过十步， 正交化更准， 但训练效果并没有更好。": "Five steps is enough. The paper tried ten: the orthogonalization is more accurate, but the training is not any better.",
 "Moonshot 用它训了 Moonlight， 只用大约百分之五十二的训练算力， 就达到了 Adam W 版本的同等水平。": "Moonshot trained Moonlight with it, and reached the same quality as the Adam W version using about fifty two percent of the training compute.",
 # 3 放大要补的两件事
 "但要把它推到十亿参数、 万亿 token， 论文说还得补两件事。": "But to push it to billions of parameters and trillions of tokens, the paper says two things have to be added.",
 "第一件是权重衰减。 原版 Muon 没有它。 权重和层输出的尺度会一直涨， 涨出半精度能精确表示的范围。": "The first is weight decay. The original Muon has none, and both the weights and the layer outputs keep growing, past the range half precision can represent accurately.",
 "我们跑六百步。 不加权重衰减， 权重尺度涨了二点九倍。 加上之后是一点七倍。": "We ran six hundred steps. Without weight decay the weight scale grew by a factor of two point nine; with it, one point seven.",
 "第二件是更新的尺度。 正交化之后的矩阵， 它的逐元素尺度只取决于形状。": "The second is the size of the update. After orthogonalization, the element-wise scale of the matrix depends only on its shape.",
 "论文的引理一： 形状 A 乘 B 的满秩矩阵， Muon 更新的理论尺度是一， 除以根号下 A 和 B 里较大的那个。": "Lemma one in the paper: for a full-rank matrix of shape A by B, the theoretical scale of a Muon update is one over the square root of the larger of A and B.",
 "这很麻烦。 同一个学习率， 作用在不同形状的矩阵上， 实际步长就不一样。": "That is awkward. One learning rate, applied to matrices of different shapes, gives you different real step sizes.",
 "所以把更新乘上零点二， 再乘根号下较大的那一边。 结果落进零点二到零点四， 正好是 Adam W 的那一段。": "So the update is multiplied by zero point two, and by the square root of the larger side. The result lands between zero point two and zero point four, exactly where Adam W sits.",
 "这一步最实在的好处是， 为 Adam W 调好的学习率和权重衰减， 可以直接拿来用。": "The practical payoff is that the learning rate and weight decay you already tuned for Adam W can be reused as they are.",
 # 4 QK-Clip
 "还有一个坑， 是 Kimi K2 报告里讲的： 注意力分数爆炸。": "There is one more pitfall, reported in the Kimi K2 paper: exploding attention logits.",
 "一个九 B 激活、 五十三 B 总参数的模型， 用裸 Muon 训练， 最大的注意力分数很快冲过一千。 接着就是 loss 尖峰， 甚至发散。": "A model with nine billion active and fifty three billion total parameters, trained with plain Muon, pushes its maximum attention logit past a thousand. What follows is loss spikes, and sometimes divergence.",
 "我们在一个检索任务上也把它复现了出来。 峰值冲到一百八十七。": "We reproduced it on a small retrieval task. The peak reached a hundred and eighty seven.",
 "Q K Clip 的做法是： 每一步更新完之后， 看每个头在这一批里的最大分数。": "Here is what Q K Clip does. After each update, it looks at the largest logit each head produced on this batch.",
 "超过阈值的头， 就把它的 Q 和 K 两个投影矩阵， 各乘上根号 gamma。 gamma 是阈值除以那个最大分数。": "For any head above the threshold, it multiplies that head's query and key projections by the square root of gamma, where gamma is the threshold divided by that maximum.",
 "它不改这一步的前向和反向， 只是把权重缩回去。 而且是按头做的， 只动真正超标的那几个头。": "It does not touch the forward or backward pass of that step; it just scales the weights back. And it works head by head, so only the heads that actually blew up are touched.",
 "K2 用的阈值是一百。 靠它在十五点五万亿 token 上预训练， 一次 loss 尖峰都没有。": "K2 used a threshold of one hundred. With it, fifteen point five trillion tokens of pre-training went by without a single loss spike.",
 "更有意思的是， 它会自己停。 走完大约百分之三十的训练步之后， 最大分数自己掉下来， 不再触发。": "The interesting part is that it switches itself off. After roughly thirty percent of the training steps, the maximum logit falls back on its own and the clip stops firing.",
 "我们的玩具模型上也是同一个方向。 触发次数从高峰回落到一半。": "Our toy model moves the same way. The number of clips falls from its peak to about half.",
 # 5 它跑在哪儿
 "二零二六年， Muon 已经在 Kimi K2 的一万亿、 GLM 五的七千四百四十亿、 DeepSeek V4 的一点六万亿参数预训练里跑过。": "By twenty twenty six, Muon has run in the pre-training of Kimi K2 at one trillion parameters, Zhipu's flagship at seven hundred forty four billion, and DeepSeek V4 at one point six trillion.",
 "GLM 还加了一个 Muon Split。 按头拆开多头潜在注意力的上投影矩阵， 每个头各自正交化。": "Zhipu added one more trick, Muon Split: it splits the up-projection of multi-head latent attention by head, and orthogonalizes each head on its own.",
 "分布式这一侧， 五步迭代本身的耗时可以忽略。 麻烦的是正交化需要完整的矩阵， 而参数是切片存在各张卡上的。": "On the distributed side, the five-step iteration costs almost nothing. The awkward part is that orthogonalization needs the whole matrix, while the parameters live in shards across the devices.",
 # 6 小结
 "记住三件事。 正交化把一步里各个方向的步长拉平。 权重衰减和尺度对齐让它能放大。 Q K Clip 按头把注意力分数摁住。": "Remember three things. Orthogonalization levels the step length across directions. Weight decay and scale matching are what let it scale up. And Q K Clip holds the attention logits down, head by head.",
 "给你留一道题。 把 Newton Schulz 的步数从五改成一、 二、 三、 十， 看谱和准确率怎么变。 论文说十步更准但没更好， 在你的任务上也成立吗？": "Here is an exercise. Change the Newton Schulz step count from five to one, two, three, and ten, and watch both the spectrum and the accuracy. The paper says ten steps is more accurate but no better. Does that hold on your task?",
}
