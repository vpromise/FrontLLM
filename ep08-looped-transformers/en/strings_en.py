"""第 8 集台词：中文 → 英文。film/speak.py 会把两边都念出来。"""

STRINGS = {
 # 1 深度是用参数买的
 "欢迎收看《前沿模型拆解》第八集， 循环 Transformer。": "Welcome to Frontier L L Ms, Dissected. This is episode eight: Looped Transformers.",
 "上一集我们把知识搬进了一张查找表。 这一集管另一半： 查出来的东西， 怎么用。": "Last episode we moved knowledge into a lookup table. This one is about the other half: what the model does with what it looked up.",
 "用知识需要深度。 一道题要分三步想， 模型就得有三层接力着想。": "Using knowledge takes depth. A question that needs three steps of thought needs three layers to pass it along.",
 "可深度在今天是用参数买的。 想多十层， 就得多十层的权重。": "But today, depth is bought with parameters. Ten more layers means ten more layers of weights.",
 "有没有办法， 只付一层的参数， 拿到十层的深度？": "Is there a way to pay for one stack of weights and get ten stacks of depth?",
 # 2 把同一摞层跑几遍
 "有。 把同一摞层， 跑几遍。": "There is. Run the same stack of layers several times.",
 "这就是循环 Transformer。 四十八层算完一轮， 把输出再喂回这四十八层， 再算一轮。": "That is a looped Transformer. Forty-eight layers finish a pass, and the output goes straight back into the same forty-eight layers for another pass.",
 "权重完全共享。 四轮下来， 等效深度一百九十二层， 参数还是四十八层的。": "The weights are fully shared. After four passes the effective depth is a hundred and ninety-two layers, while the parameter count is still that of forty-eight.",
 "字节跳动 Seed 开源的 Ouro 就是这么做的。 七点七万亿 token 的预训练， 最多循环四次。": "Ouro, open-sourced by ByteDance Seed, does exactly this. Seven point seven trillion tokens of pre-training, up to four recurrent steps.",
 "一点四 B 的模型在推理基准上追平了四 B 的基线。 两点六 B 的在数学基准上拿到九十点八五， 而八 B 的基线是六十二点三。": "The one point four billion model ties a four billion baseline on reasoning. The two point six billion model scores ninety point eight five on math, where the eight billion baseline gets sixty two point three.",
 # 3 它到底哪里变强了
 "这里要问一句： 它到底哪里变强了？": "Which raises the question: what exactly got better?",
 "一种可能是记得更多。 同样的参数， 多转几圈， 能塞进去更多事实。": "One possibility is that it remembers more. Same parameters, more passes, more facts packed in.",
 "另一种可能是更会用。 记住的还是那些， 但组合得更好。": "The other is that it uses them better. The same facts, combined more skilfully.",
 "论文做了一组对照。 我们在 Notebook 里用两个最小的任务复现了它的形态。": "The paper runs a controlled comparison. In the notebook we reproduce the shape of it with two minimal tasks.",
 "先看记忆。 两千五百条随机映射， 没有任何规律可循， 只能硬背。": "Memory first. Two thousand five hundred random facts, no structure to exploit, nothing to do but memorize.",
 "同样的参数， 循环四遍， 准确率从七成一掉到六成二。 不但没帮上忙， 还更差了。": "With the same parameters, looping four times takes accuracy from seventy one percent down to sixty two. It did not help. It hurt.",
 "换成参数翻四倍， 准确率就上去了。 记忆这件事， 只认参数。": "Four times the parameters, and accuracy goes up. Memory only answers to parameter count.",
 "再看操纵。 三条状态转移规则， 规则本身一背就会， 难的是按顺序串八次。": "Now manipulation. Three state transition rules, trivial to memorize. The hard part is chaining them eight times in order.",
 "同样的参数， 循环四遍， 从六成九跳到九成一。": "Same parameters, four loops, and it jumps from sixty nine percent to ninety one.",
 "论文在更难的任务上测到同一件事。 循环不增加知识容量， 大约两 bit 每参数， 和不循环的一样。 它提升的是把知识组合起来的能力。": "The paper measures the same thing on harder tasks. Looping does not raise knowledge capacity, about two bits per parameter either way. What it raises is the ability to compose that knowledge.",
 # 4 循环几次才够
 "那循环几次才够？": "So how many loops are enough?",
 "简单的 token 转一圈就够， 难的要转四圈。 Ouro 的做法是让模型自己学。": "An easy token needs one pass, a hard one needs four. Ouro lets the model learn this for itself.",
 "每一轮后面挂一个退出门， 输出一个概率： 现在就停， 还是再转一圈。": "Each pass gets an exit gate that outputs one probability: stop here, or go around again.",
 # 5 坍缩和熵正则
 "但这里有个陷阱。": "But there is a trap.",
 "转得越深损失越低。 梯度就把概率往深处推。 深的那一步拿到更多训练信号， 损失更低， 概率又往深处推。": "Deeper passes have lower loss, so the gradient pushes probability mass toward the deep end. The deep step then gets more training signal, its loss drops further, and more mass follows.",
 "这是个正反馈。 最后所有 token 都挤在最深一步， 自适应深度退化成固定深度。": "That is a feedback loop. In the end every token piles up on the deepest step, and adaptive depth collapses into fixed depth.",
 "我们把熵项拿掉跑了一遍。 七成三的概率质量压在第四步。": "We ran it once with the entropy term removed. Seventy three percent of the probability mass sat on step four.",
 "Ouro 的解法是在均匀先验下加一个熵正则， 不让分布塌下去。 加上之后， 最深一步只占两成九， 平均深度从三点五降到二点七。": "Ouro's fix is an entropy regularizer under a uniform prior, which keeps the distribution from collapsing. With it, the deepest step holds only twenty nine percent, and average depth falls from three point five to two point seven.",
 # 6 早退，以及省的到底是什么
 "推理的时候就不用跑满了。 给一个阈值， 累计退出概率第一次越过它就停。": "At inference you no longer have to run all four. Pick a threshold, and stop at the first step where the cumulative exit probability crosses it.",
 "阈值零点二五， 平均只转一点七七圈， 准确率九成一点九。 跑满四圈是九成二点一。": "At a threshold of zero point two five the average is one point seven seven passes, at ninety one point nine percent accuracy. Running all four gives ninety two point one.",
 "但要说清楚： 循环省的是参数， 不是算力。": "One thing has to be said plainly. Looping saves parameters, not computation.",
 "转四圈就要跑四遍前向。 它买到的是小模型的显存占用加上大模型的推理表现。 真正省算力的是早退。": "Four passes means four forward passes. What you buy is a small model's memory footprint with a large model's reasoning. The compute savings come from exiting early.",
 "KV cache 也一样。 每转一圈都会生出一套新的 K 和 V。 全都存下来， 就和一百九十二层一样多。": "The K V cache is the same story. Every pass produces a fresh set of keys and values. Keep them all, and you are back to a hundred and ninety-two layers' worth.",
 "最后和思维链比一下。 循环多想一步只要一次前向。 思维链多想一个 token， 要一次完整前向， 还要把它写进上下文。": "Finally, compare this to chain of thought. One more loop costs one forward pass. One more chain of thought token costs a full forward pass, and it has to be written into the context.",
 "两条路并不冲突。 Ouro 的推理版两样都用。": "The two are not in conflict. Ouro's reasoning models use both.",
 # 7 小结
 "记住三件事。 循环是拿时间换参数。 它不增加知识容量， 增加的是知识操纵。 退出分布一定要防坍缩。": "Remember three things. Looping trades time for parameters. It does not add knowledge capacity, it adds knowledge manipulation. And the exit distribution has to be kept from collapsing.",
 "给你留一道题。 另一派的做法是每一轮都把输入向量重新加回隐状态， 免得循环把输入冲掉。 我们在玩具上试了， 反而更差。 换个超参、换个任务， 看你能不能把它翻过来。": "Here is an exercise. Another line of work re-injects the input embedding into the hidden state at every pass, so the loop does not wash the input away. On our toy setup it made things worse. Change the hyper-parameters, change the task, and see whether you can turn that around.",
}
