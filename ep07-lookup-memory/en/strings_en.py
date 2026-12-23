"""第 7 集台词：中文 → 英文。film/speak.py 会把两边都念出来。"""

STRINGS = {
 # 1 缺一个原语
 "欢迎收看《前沿模型拆解》第七集， 查表式记忆。": "Welcome to Frontier L L Ms, Dissected. This is episode seven: Lookup-Table Memory.",
 "模型要认出“黛安娜王妃”是一个人， 它没有别的办法， 只能用前几层的注意力和前馈网络， 把这几个词一点点拼出来。": "To recognize that Diana, Princess of Wales is one person, a model has no other option. It reassembles those words, piece by piece, through the first few layers of attention and feed-forward.",
 "这是在用计算模拟查表。 Transformer 从来就没有一个真正的查找原语。": "That is computation simulating a lookup. The Transformer has never had a real lookup primitive.",
 "MoE 解决的是计算的稀疏。 DeepSeek 补上的这一个， 叫条件记忆。": "MoE made computation sparse. What DeepSeek added is the other one: conditional memory.",
 "名字叫 Engram。 一次哈希， 查一行表， 常数时间， 不花一个浮点运算。": "It is called Engram. One hash, one row of a table, constant time, and not a single floating-point operation.",
 # 2 怎么查
 "键是什么？ 是最近的几个 token， 也就是 N-gram。": "What is the key? The last few tokens. An N-gram.",
 "可子词分词器为了无损还原， 会把“苹果”、“ 苹果”、“苹果”的大写形式分成不同的 ID。": "But a subword tokenizer, built for lossless reconstruction, hands Apple, space-apple, and the all-caps version three different ids.",
 "同一个词被拆成好几把钥匙， 每把只分到一部分训练信号。": "One word, split across several keys, each getting only a slice of the training signal.",
 "所以第一步是词表投影： 规范化、转小写， 把它们折叠成同一个 ID。 十二万八千的词表， 有效规模掉两成三。": "So the first step is a vocabulary projection: normalize, lowercase, fold them into one id. On a one hundred twenty eight thousand token vocabulary, the effective size drops by twenty three percent.",
 "第二步是哈希。 N-gram 的组合空间是天文数字， 不可能逐个开参数。": "The second step is hashing. The space of N-grams is astronomical; you cannot give each one its own parameters.",
 "一个轻量的乘法异或哈希， 把 N-gram 砸进一张表。 表的长度取素数。": "A lightweight multiplicative-XOR hash drops the N-gram into a table, and the table length is a prime number.",
 "单头一定会撞车。 所以每个阶开八个头， 各用各的哈希、各用各的素数。": "A single head will always collide. So each order gets eight heads, each with its own hash and its own prime.",
 "两个 N-gram 要在八个头上同时相撞， 才会被模型真的混为一谈。 概率是单头的八次方。": "Two N-grams are only truly confused if they collide on all eight heads at once. That is the single-head probability, raised to the eighth power.",
 # 3 门控
 "查出来的东西是个与上下文无关的先验。 哈希会撞， 词也会有歧义。": "What comes back is a context-independent prior. Hashes collide, and words are ambiguous.",
 "所以它不直接加进残差流。 当前的隐状态当查询， 查出来的记忆当键和值， 算出一个标量门。": "So it is not added to the residual stream directly. The current hidden state is the Query, the retrieved memory is the Key and the Value, and out comes one scalar gate.",
 "对得上， 门开。 对不上， 门趋近零， 噪声就被摁住了。": "A good match opens the gate. A bad one drives it toward zero, and the noise is suppressed.",
 "模拟里这三种情形分得很干脆： 一致的门是一， 无关的门是零点五， 矛盾的门是零。": "In simulation the three cases separate cleanly: a match gives one, an unrelated read gives zero point five, a contradiction gives zero.",
 # 4 U 形
 "那么问题来了。 同样一笔稀疏参数预算， 多少给专家， 多少给记忆？": "Which raises the question. Given one budget of sparse parameters, how much goes to experts, and how much to memory?",
 "论文把这个比例从零扫到百分之百。 验证损失画出来是一条 U 形。": "The paper sweeps that ratio from zero to one hundred percent, and the validation loss traces a U.",
 "全给专家不好： 静态的东西只能靠深度一层层重建。": "All to the experts is bad: static patterns have to be rebuilt layer by layer, with depth.",
 "全给记忆也不好： 没有了条件计算， 要动脑子的事就做不了。": "All to memory is also bad: with no conditional computation left, anything that needs thinking falls apart.",
 "最低点在百分之七十五到八十。 也就是说， 两成到两成五的稀疏参数， 应该拿去做记忆。": "The bottom sits between seventy five and eighty percent. In other words, twenty to twenty five percent of the sparse budget should go to memory.",
 "十B 的规模上， 损失从一点七二四八降到一点七一零九。": "At the ten B scale, the loss falls from one point seven two four eight to one point seven one zero nine.",
 "Notebook 里的玩具模型也跑出了同样的形状， 最低点同样落在百分之八十。": "The toy model in the notebook reproduces the same shape, and its minimum also lands at eighty percent.",
 # 5 预取
 "这件事还有一个工程上的好处， 而且是 MoE 给不了的。": "There is an engineering payoff here too, and it is one MoE cannot give you.",
 "MoE 选哪个专家， 要等隐状态算出来。 Engram 查哪一行， 只取决于输入的 token。": "Which expert MoE picks depends on the hidden state, so you have to wait for it. Which row Engram reads depends only on the input tokens.",
 "序列一进来， 所有层所有位置的行号就全定了。": "The moment a sequence arrives, every row number, at every layer and every position, is already fixed.",
 "于是可以在前面几层还在算的时候， 用后台传输把那几行从主机内存搬过来。": "So while the earlier layers are still computing, a background transfer can bring those rows over from host memory.",
 "论文把一千亿参数的表整个放在主机内存上， 端到端吞吐只掉百分之一点九到二点八。": "The paper puts a hundred-billion-parameter table entirely in host memory, and end-to-end throughput drops by only one point nine to two point eight percent.",
 "还有一个帮忙的性质： N-gram 服从 Zipf 分布。 百分之一的表项， 挡掉了九成的慢速读取。": "One more property helps: N-grams follow a Zipf distribution. One percent of the table absorbs ninety percent of the slow reads.",
 "热的留在显存， 长尾留在内存， 再长的尾放硬盘。": "The hot rows stay in GPU memory, the long tail in host memory, and the very long tail on disk.",
 # 6 功能二分
 "最有意思的证据来自一个很粗暴的实验。": "The most interesting evidence comes from a very blunt experiment.",
 "训练完之后， 推理时直接把记忆的输出清零， 骨干一个字不改。": "After training, they zero out the memory output at inference time, leaving the backbone untouched.",
 "事实知识塌了， 只剩原来的三成到四成四。 TriviaQA 只剩两成九。": "Factual knowledge collapses, retaining twenty nine to forty four percent. TriviaQA keeps only twenty nine.",
 "可阅读理解几乎没动， 保住八成一到九成三。": "But reading comprehension barely moves, holding eighty one to ninety three percent.",
 "知识真的被搬进了那张表， 而依赖上下文的能力， 还留在骨干里。": "The knowledge really did move into the table, while the context-dependent abilities stayed in the backbone.",
 # 7 小结
 "记住三件事。 模型缺的是一个查表原语。 查表的键必须先规范化再哈希。 两成的参数拿去记忆， 比全部拿去计算更划算。": "Remember three things. What the model lacked was a lookup primitive. The key has to be normalized before it is hashed. And twenty percent of your parameters spent on memory beats spending all of it on computation.",
 "给你留一道题。 把记忆表的寻址从哈希改成“用隐状态选槽位”， 也就是 MoE 那种路由。 然后问自己： 还能不能提前预取？": "Here is an exercise. Change the table's addressing from a hash to picking a slot with the hidden state, the way MoE routes. Then ask yourself: can you still prefetch?",
}
