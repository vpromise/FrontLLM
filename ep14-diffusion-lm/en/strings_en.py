"""番外篇台词：中文 → 英文。film/speak.py 会把两边都念出来。"""

STRINGS = {
 # 1 开场
 "欢迎收看《前沿模型拆解》番外篇， 扩散语言模型。": "Welcome to Frontier L L Ms, Dissected. This is a bonus episode: diffusion language models.",
 "前面十三集里的模型都是自回归的： 一个字一个字， 从左往右写。": "Every model in the last thirteen episodes is autoregressive: one token at a time, left to right.",
 "扩散语言模型换了一种写法： 先摆出一整段空白， 每一步同时猜很多个位置， 慢慢把空白填满。": "Diffusion language models write differently: lay out a whole stretch of blanks, guess many positions at once at every step, and fill them in gradually.",
 "我们用一个小玩具来看： 一句话六个地名， 每个地名两个词。 所有可能都能列出来， 概率可以精确算。": "We use a small toy: a sentence of six place names, two words each. Every possibility can be listed, so the probabilities are exact.",
 # 2 去噪
 "人民大学和蚂蚁集团从头训练了一个八十亿参数的扩散模型， 用了两万三千亿个 token。": "Renmin University and Ant Group trained an eight billion parameter diffusion model from scratch, on two point three trillion tokens.",
 "它每一步把所有空位一起猜一遍， 只留下最有把握的几个， 其余重新盖回去。": "At each step it guesses every blank at once, keeps only the most confident few, and masks the rest again.",
 "六步之后， 十二个词就全部填好了。": "After six steps, all twelve words are in place.",
 # 3 训练目标
 "训练时， 随机挑一个比例 t， 把这么多词盖住， 让模型去猜。": "During training, pick a random fraction t, mask that many words, and have the model guess them.",
 "损失要乘上一除以 t。 这样它才是负对数似然的上界。": "The loss is multiplied by one over t. That is what makes it an upper bound on the negative log likelihood.",
 "用完美的预测器验证： 乘了一除以 t， 损失落在真实的熵上， 十点八。 不乘， 只有六点四， 和似然对不上了。": "Checked with the perfect predictor: with one over t, the loss lands on the true entropy, ten point eight. Without it, only six point four, no longer tied to the likelihood.",
 # 4 撞车
 "扩散模型快， 是因为一步能填好几个词。": "Diffusion models are fast because one step can fill several words.",
 "但被选中的位置， 是各自独立地抽词的。 两个强相关的位置在同一步被填， 就可能拼出 New Diego。": "But the chosen positions each draw their word independently. Fill two strongly linked positions in the same step, and you can get New Diego.",
 "随机挑位置， 每步填两个词， 合法的只剩七成二； 每步填六个， 只剩一成七。": "With random positions, two words per step leaves only seventy two percent valid; six per step, only seventeen percent.",
 "改成最有把握的先填， 就好得多： 每步两个词， 几乎全对。 因为它会先填 San、 New 这样的首词。": "Filling the most confident first does much better: two words per step is almost always right, because it fills first words like San and New first.",
 # 5 阈值
 "英伟达和港大的一项加速工作更进一步： 每一步， 把置信度超过阈值的位置全部填上。": "A speed-up from NVIDIA and the University of Hong Kong goes further: at each step, fill every position whose confidence passes a threshold.",
 "阈值是个旋钮。 设成零点二， 两步就填完， 全部合法。 设成零点一， 一步填完， 几乎全错。": "The threshold is a dial. At zero point two, it finishes in two steps and every sentence is valid. At zero point one, it finishes in one step, and nearly all are wrong.",
 "原文的定理说： 被选中的位置都足够有把握时， 并行和逐个填的结果一样。": "The paper's theorem says: when every chosen position is confident enough, filling in parallel gives the same result as one at a time.",
 "真实文本里有大量几乎确定的词， 加速就来自这些位置。": "Real text has plenty of nearly certain tokens, and that is where the speedup comes from.",
 # 6 分块
 "纯扩散还有个麻烦： 注意力是双向的， 每一步整段都要重算， K V cache 用不上。": "Pure diffusion has another problem: attention is bidirectional, so the whole stretch is recomputed every step, and the K V cache can't be used.",
 "分块扩散的折中是： 块和块之间从左往右， 块内并行。 写完的块不再变， 就能缓存。": "Block diffusion compromises: left to right between blocks, parallel inside a block. Finished blocks never change, so they can be cached.",
 "粗略算一笔账： 输出两百五十六个词， 纯扩散要处理将近二十万个 token， 分块之后不到九千。": "A rough count: for two hundred fifty six output tokens, pure diffusion processes nearly two hundred thousand tokens; with blocks, under nine thousand.",
 "那项加速工作配上近似缓存和阈值， 报告了最高二十七点六倍的吞吐提升。": "With an approximate cache and the threshold, that speed-up work reports up to twenty seven point six times higher throughput.",
 # 7 已上线
 "已经上线的有 Inception 的 Mercury， 和字节的 Seed Diffusion， 都是写代码的模型。": "Deployed models include Inception's Mercury and ByteDance's Seed Diffusion, both for code.",
 "Mercury 报告每秒一千一百多个 token， Seed Diffusion 报告每秒两千一百多个。 显卡和测试都不一样， 不能直接比。": "Mercury reports over eleven hundred tokens per second, and Seed Diffusion over twenty one hundred. The hardware and tests differ, so they can't be compared directly.",
 # 8 说法不一
 "这个方向还新， 论文之间的判断并不一致。": "The field is young, and the papers don't agree.",
 "有的发现纯扩散采样最好； 更多工作在块之间保留从左往右， 为了用上缓存。": "One finds pure diffusion sampling works best; more of them keep left-to-right order between blocks, to use the cache.",
 "有的报告质量和自回归相当； 也有工作认为， 开源的扩散模型普遍还不如自回归。": "Some report quality on par with autoregressive models; others hold that open diffusion models generally still trail them.",
 "一个折中是第十集讲过的： 拿扩散模型当草稿器， 再让自回归大模型一次验完， 输出不变。": "One middle path came up in episode ten: use a diffusion model as the drafter, and let the large autoregressive model verify in one pass, with the output unchanged.",
 # 9 小结
 "记住三件事。": "Remember three things.",
 "扩散模型一步填很多个位置， 训练目标要乘一除以 t。": "Diffusion models fill many positions per step, and the training loss carries one over t.",
 "并行会撞车， 只填有把握的位置才安全。": "Parallel steps can collide; it is only safe to commit confident positions.",
 "分块让缓存回来， 也让长度变得灵活。": "Blocks bring the cache back, and make the length flexible.",
 "给你留一道题： 规定相邻两个地名不能相同， 最有把握先填的办法还管用吗？": "Here is an exercise: forbid two neighbouring place names from being the same. Does filling the most confident first still help?",
}
