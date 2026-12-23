"""第 3 集台词：中文 → 英文。film/speak.py 会把两边都念出来。方括号只是断句提示，不会念。"""

STRINGS = {
 # 1 电话本
 "欢迎收看《前沿模型拆解》第三集， KV Cache 极限压缩。": "Welcome to Frontier L L Ms, Dissected. This is episode three: Extreme KV Cache Compression.",
 "想象一本电话本： 六十四个名字， 每人一个号码。 模型读过一遍， 就把它们记进 KV Cache。": "Picture a phone book: sixty-four names, one number each. The model reads it once, and keeps it in the KV cache.",
 "现在，要把缓存压到四分之一， 你会从哪里下手？": "Now shrink that cache to a quarter. Where would you cut?",
 "压错了地方， 同样的大小， 答对的比例会从百分之百， 掉到三成。": "Cut in the wrong place, and at the very same size, accuracy falls from one hundred percent to thirty.",
 # 2 三个数相乘
 "缓存的大小， 是三个数相乘： 每条有多大， 几个 token 共用一条， 还有几层真正在存。": "Cache size is three numbers multiplied: how big each entry is, how many tokens share an entry, and how many layers actually store one.",
 "DeepSeek V 四点一 Flash 三个方向都动了， 每个 token 只剩八百九十个字节， 大约是上一代的四分之一。": "DeepSeek V four point one Flash works on all three. Each token now takes eight hundred ninety bytes, about a quarter of the previous generation.",
 # 3 合并
 "先看第一刀，合并。 把相邻的四个 token， 压成一条。": "The first cut is merging. Take four neighboring tokens, and squeeze them into one entry.",
 "如果内容本来就重复， 没什么损失。 可电话号码彼此无关， 四个挤进一条， 就容易混在一起。": "If they repeat each other, little is lost. But phone numbers have nothing in common, and four of them in one entry easily blur together.",
 # 4 共用
 "第二刀， 让几层共用一份。 下面的层存好， 上面的层直接读。": "The second cut is sharing across layers. A lower layer stores the cache, and the layers above simply read it.",
 "直觉是， 每一层看的都是同一批 token， 变的只是提问的方式。": "The intuition is that every layer looks at the same tokens. Only the question changes.",
 "论文给每层定了三种角色。 完整层，自己存，自己选。 重选层，借用缓存，但重新挑选重点。 复用层，连挑好的结果也一起用。": "The paper gives each layer one of three roles. A full layer stores and selects for itself. A reindex layer borrows the cache, but makes its own selection. And a reuse layer borrows the selection too.",
 "整个模型四十层， 真正在存全局缓存的， 只有四层。": "The model has forty layers, and only four of them store a global cache.",
 # 5 四比特
 "第三刀， 每个数只用四个比特。 去掉正负号， 只剩八个刻度。": "The third cut is precision: four bits per number. Leaving out the sign, that gives just eight levels.",
 "麻烦的是离群值。 只要有一个特别大， 刻度就被撑粗， 其他数全都读不准。": "The trouble is outliers. A single huge value stretches the scale, and every other number is read badly.",
 "办法是每十六个数一组， 各用各的缩放。 在我们的测试里， 误差从百分之二十一， 降到了百分之九。": "The fix is to scale every sixteen numbers separately. In our test, the error drops from twenty-one percent to nine.",
 "再加上量化感知训练， 让模型提前适应这种粗糙。": "Then quantization-aware training lets the model get used to the coarse numbers in advance.",
 # 6 对账
 "现在来对账。 先看精度， 省了一点八倍。 再看层数， 省了五倍多。": "Now let's check the bill. Precision saves a factor of one point eight. Layers save more than five.",
 "但有一项是反过来的。 上一代是四个 token 合一条， 这一代退回到两个， 解码器干脆不合并。": "But one item goes the other way. The previous generation merged four tokens into one. This one steps back to two, and the decoder does not merge at all.",
 "也就是说， 它宁可少合并， 换成多共用。 为什么？ 我们做个实验。": "In other words, it chose to merge less, and share more. Why? Let's run an experiment.",
 # 7 实验
 "我们训练了一组小模型， 任务就是查电话本。 不压缩的时候， 基本全对。": "We trained a set of small models on one task: looking up the phone book. Without compression, they get almost everything right.",
 "同样压到六十四字节， 跨层共用， 还是基本全对。 四合一， 只剩三成。": "Squeeze both to sixty-four bytes. Sharing across layers still gets almost everything right. Merging four into one gets only thirty percent.",
 "再照着 V 四点一的搭法， 前半两个合一， 后半不合并， 加上四比特。 只要五十四字节， 照样几乎全对。": "Now copy the V four point one recipe: merge pairs in the first half, no merging in the second, plus four bits. Just fifty-four bytes, and still almost perfect.",
 "要说明的是， 这里的 token 毫无关联， 是合并最吃亏的情况。 而且训练得更久， 四合一还会涨上来。": "To be fair, these tokens are completely unrelated, the worst case for merging. And with longer training, the merged model does improve.",
 # 8 编码器-解码器
 "共用还带来一个好处。 解码器这二十层的全局缓存， 都来自编码器的输出。": "Sharing brings one more benefit. The global cache for all twenty decoder layers comes from the encoder's output.",
 "所以读输入的时候， 走完一半就可以停。 在小模型上验证， 输出一个比特都不差。": "So while reading the input, the model can stop halfway. In our small model, the output is identical, bit for bit.",
 "预填充的计算量， 差不多砍掉一半。 对动不动就读几十万 token 的 Agent， 这很值钱。": "That cuts prefill compute nearly in half. For agents that read hundreds of thousands of tokens, this is worth a lot.",
 "只有一个尾巴。 滑动窗口的缓存， 还得每层自己算， 所以最后一小段输入， 仍然要走完全程。": "There is one loose end. Each layer still computes its own sliding window cache, so the last short stretch of input has to go all the way.",
 # 9 代价
 "代价是什么？ 只重放一小段， 得到的是近似。 论文说影响很小， 但也承认， 没测过的边界情况， 可能会退化。": "What does it cost? Replaying only a short stretch gives an approximation. The paper reports little impact, but admits that untested edge cases may degrade.",
 "另外， 它的基座成绩和更大的 V 四 Pro 相当， 可模型和数据也一起换了， 不能都算在压缩头上。": "Also, its base model matches the larger V four Pro, but the architecture and the data changed too. Compression alone cannot take the credit.",
 # 10 小结
 "记住三件事。 缓存是三个数相乘。 多共用，少合并。 存得巧，还能少算一半。": "Remember three things. The cache is three numbers multiplied. Share more, merge less. And clever storage can also halve the compute.",
 "给你留一道练习。 让相邻两个 token 的内容完全相同， 看看二合一还会不会掉分。": "Here is an exercise. Make every two neighboring tokens identical, and see whether merging pairs still costs accuracy.",
}
