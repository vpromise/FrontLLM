"""第 10 集台词：中文 → 英文。film/speak.py 会把两边都念出来。"""

STRINGS = {
 # 1 猜了再验
 "欢迎收看《前沿模型拆解》第十集， 新一代投机解码。": "Welcome to Frontier L L Ms, Dissected. This is episode ten: the new generation of speculative decoding.",
 "大模型写字是一个一个往外吐的。 每吐一个字， 都要把整个模型过一遍。": "A large model writes one token at a time, and every single token takes a full pass through the whole model.",
 "投机解码的办法是： 让一个很小的草稿器先猜一段， 大模型一次前向， 把这一段全验了。": "Speculative decoding lets a much smaller drafter guess a whole stretch first, and then the large model checks all of it in one forward pass.",
 "猜对几个就收几个。 第一个猜错的地方， 由大模型重新给一个字。": "Every correct guess is kept. At the first wrong one, the large model supplies its own token instead.",
 "关键是， 它是无损的。 按大模型和草稿器的概率比来决定收不收， 最后的输出分布， 和只用大模型一模一样。": "The key point is that it is lossless. Accept or reject by the ratio of the two probabilities, and the output distribution is exactly what the large model alone would produce.",
 "草稿器再差， 也只是变慢， 不会答错。": "A poor drafter only makes it slower. It never changes the answers.",
 # 2 时间账
 "时间账很简单。 一轮的时间是猜加验， 再除以这一轮拿到的字数。": "The arithmetic is simple. Add the drafting time to the verification time, and divide by the number of tokens that round produced.",
 "要更快， 只有三条路： 猜得快， 猜得准， 验得巧。": "To go faster there are only three routes: draft faster, draft better, or verify smarter.",
 # 3 自回归草稿与并行草稿
 "第一代做法， 是给模型接一个小头， 一个字接一个字地猜。 DeepSeek V3 的 M T P， 还有 Eagle 三， 都是这一类。": "The first approach attaches a small head to the model and guesses one token after another. The M T P module in DeepSeek V3, and Eagle three, both work this way.",
 "问题是， 猜八个字就要跑八遍。 草稿块长不起来。": "The catch is that eight guesses take eight passes, so the draft block cannot get long.",
 "D Flash 换了个思路。 用一个小的块扩散模型， 一次前向， 整块一起出。": "D Flash takes another route: a small block diffusion model that produces the whole block in a single pass.",
 "它还直接读大模型的隐藏特征。 论文报告最高超过六倍的无损加速。": "It also reads the large model's hidden features directly. The paper reports more than a six times lossless speedup.",
 # 4 撞车
 "但一次并行猜出来， 有个先天的毛病。": "But guessing everything in parallel has a built-in flaw.",
 "猜第二个字的时候， 它不知道第一个字抽到了什么。": "When it guesses the second word, it does not know what was sampled for the first.",
 "比如后面可以接 of course， 也可以接 no problem。 并行草稿器会拼出 of problem， 这种大模型绝不会说的话。": "Say the text could continue with, of course, or with, no problem. A parallel drafter will happily produce, of problem, something the large model would never say.",
 "在我们这个小例子里， 一半的草稿都是这样撞车的。": "In our tiny example, half of all drafts collide like this.",
 "所以越往后， 接受率掉得越快。": "So the further into the block you go, the faster acceptance drops.",
 # 5 DSpark
 "DeepSeek 的 D Spark 是这么解的： 保留并行主干， 再加一个很轻的 Markov 头。": "DeepSeek's D Spark solves it like this: keep the parallel backbone, and add a very light Markov head.",
 "这个头只看一件事， 前一个字抽到了什么， 然后给下一个字的分数加一个偏置。": "The head looks at one thing only, the token just sampled, and adds a bias to the scores of the next one.",
 "抽到了 of， 就抬高 course， 压低 problem。": "If it sampled, of, it lifts, course, and pushes down, problem.",
 "这一步必须按顺序做， 所以它得非常轻。 一张很大的转移表， 用两个低秩矩阵来近似。": "This step has to run in order, so it must be tiny. A huge transition table is approximated by two low-rank matrices.",
 "在我们的小实验里， 并行草稿的接受率很快掉到三成左右。 加上这个头， 稳在八成上下。": "In our small experiment, acceptance for the parallel draft soon falls to around thirty percent. With the head, it holds near eighty.",
 "每一轮拿到的字数， 从两点八个涨到五点二个。": "Tokens per round go from two point eight to five point two.",
 # 6 调度
 "还有最后一问： 猜出来的字， 要不要全部验？": "One last question: should every drafted token be verified?",
 "服务器空闲的时候， 多验几个没什么代价。 繁忙的时候， 多验一个大概率被拒的字， 就是在挤占别人。": "When the server is idle, checking a few extra costs little. When it is busy, checking a token that will probably be rejected takes room from someone else.",
 "D Spark 给每个位置配一个置信度头， 估计这一位能过的概率。": "D Spark gives each position a confidence head, estimating the chance that it survives.",
 "调度器按存活概率， 把最值得验的字一个个放进批里。 系统总吞吐一往下掉， 就停手。": "A scheduler adds the most promising tokens to the batch one by one, ranked by survival probability, and stops as soon as total throughput starts to fall.",
 "于是好猜的请求多验， 难猜的少验。 越忙， 整体验得越短。": "So predictable requests get longer checks and hard ones shorter. The busier the server, the shorter everything gets.",
 # 7 部署
 "D Spark 已经用在 DeepSeek V4 的线上服务里。": "D Spark is already running in the production serving of DeepSeek V4.",
 "论文报告： 和原来的 M T P 相比， 总吞吐相同时， V4 Flash 上每个用户的生成速度快了百分之六十到八十五。": "The paper reports that against the previous M T P baseline, at the same total throughput, per-user generation on V4 Flash got sixty to eighty five percent faster.",
 "到了 DeepSeek V4 点一 Flash， 草稿器只有三层， 只看最近一百二十八个字， 一次提议五个位置。": "In DeepSeek V4 point one Flash, the drafter is just three layers, looks at only the last hundred and twenty eight tokens, and proposes five positions at once.",
 "而且它是预训练结束之后单独训的。 训它的时候， 大模型冻住不动。": "And it is trained separately, after pre-training has finished, with the large model frozen.",
 # 8 小结
 "记住三件事。 投机解码不改输出分布。 并行成块猜得快， 但位置之间要补上依赖。 验几个字， 要看服务器忙不忙。": "Remember three things. Speculative decoding does not change the output distribution. Parallel blocks draft fast, but the dependency between positions has to be restored. And how much to verify depends on how busy the server is.",
 "给你留一道题。 让下一个字更依赖更早的字， 只看前一个字的 Markov 头还够用吗？ 去试试论文里的另一个版本， R N N 头。": "Here is an exercise. Make the next token depend more on earlier ones. Is a head that sees only the previous token still enough? Try the paper's other variant, the R N N head.",
}
