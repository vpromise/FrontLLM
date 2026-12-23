"""Episode 12 · Shared lecturer, one pair per slide."""
STRINGS = {
    "欢迎收看《前沿模型拆解》第十二集， 多教师在线蒸馏。": "Welcome to episode twelve of Frontier Language Models, Dissected. Today we'll explore multi-teacher on-policy distillation.",
    "请学生写一段程序， 返回两个数里较大的那个。": "Ask a student to write a function that returns the larger of two numbers.",
    "参考答案直接调用求最大值的函数。 学生却自己写了个条件。": "The reference solution calls a built-in function. The student writes a condition instead.",
    "如果左边比右边小， 就返回左边。 看出问题了吗？": "If the number on the left is smaller, return the one on the left. See the mistake?",
    "只看参考答案， 老师就没机会教学生， 走到这个分支该怎么选。": "If the teacher only reads the reference solution, the student gets no feedback on that branch.",

    "在线蒸馏让学生先用自己当前的策略， 写出整段回答。": "In on-policy distillation, the student generates a whole answer using its current policy.",
    "老师沿着学生写过的每一步， 给出下一步的建议。": "The teacher looks at each step the student took and suggests what should come next.",
    "可要是同一个学生还得学数学， 该请谁来教呢？": "Now suppose the same student also needs to learn math. Who should teach it?",

    "论文里的做法是， 从同一个模型出发， 分头做强化学习。": "In this paper, the researchers start with copies of the same model and train them separately with reinforcement learning.",
    "一个练编程， 一个练数学。 练好以后， 就把老师的参数固定下来。": "One specializes in coding, another in math. Then the researchers freeze the teachers.",
    "学生也从原来的模型起步。 编程题交给编程老师， 数学题交给数学老师。": "The student starts from the original model too. Coding tasks go to the coding teacher, and math problems to the math teacher.",
    "每道题只请一位老师， 更新的始终是同一个学生。": "Each task goes to just one teacher. Every update goes to the same student.",

    "回到刚才的程序。 把学生写到一半的代码， 叫作前缀。": "Back to our function. The code the student has written so far is called the prefix.",
    "读到返回这个词， 老师看得见前面的条件， 还看不见学生最后选了谁。": "At the word return, the teacher sees the condition, but the student's final choice is still hidden.",
    "既然左边更小， 这里就该返回右边。": "Since the number on the left is smaller, the function should return the one on the right.",
    "给每个位置都挡住后面的词， 老师就能一次读完整篇， 同时给每一步打分。": "Hide future words at each position, and the teacher can score every step in a single pass.",

    "具体怎么打分？ 先看老师和学生给同一个词的概率。": "How does the scoring work? Compare the two probabilities for the same token, one from the teacher and one from the student.",
    "假设学生选了左边， 而老师给这个选择的概率更低。": "Suppose the student chose left, and the teacher gave that choice a lower probability.",
    "把老师的对数概率， 减去学生生成时的对数概率， 结果就是负数。": "Take the teacher's log probability and subtract the student's log probability at generation time. The result is negative.",
    "这会抑制刚才的选择。 如果老师给的概率更高， 信号就反过来。": "That discourages the choice. If the teacher gives it a higher probability, the signal goes the other way.",

    "屏幕上这份报告， 介绍了二十八条专家训练路线。": "The report on screen describes twenty eight specialist training tracks.",
    "这里老师只需要传回选中那个词的分数。 训练时再把过大的差值限制住。": "Here the teacher only needs to send back a score for the sampled token. Training clips extreme gaps.",
    "另一份报告里， 十多位老师教一个学生， 每一步都比较整个词表上的概率分布。": "In another report, more than ten teachers train one student. Each step compares distributions over the entire vocabulary.",
    "这些分数太占空间， 所以先存下老师最后一层的隐藏状态。": "All those scores take up space. So the system saves the hidden states from the teacher's final layer.",
    "等训练用到的时候， 再接上对应的输出层， 还原所有候选词的分数。": "When training needs the scores, the matching output layer reconstructs them for every candidate.",

    "还有个容易忽略的细节。 编程和数学各出一道题， 分量就一样吗？": "Here's a subtle point. Give the student one coding task and one math problem. Do they carry equal weight?",
    "如果把所有词放在一起取平均， 写得更长的那份回答， 占的份额就更大。": "If you average over all the tokens together, the longer answer gets a larger share.",
    "记住这条流程。 学生自己写， 按题目选老师， 老师沿着学生的思路逐步反馈。": "Remember the sequence. The student writes, the task picks the teacher, and the teacher gives feedback along the student's own path.",
    "最后留道题。 把程序里的小于号改成大于号， 现在该返回哪边？ 为什么要再问一次老师？": "Try reversing the comparison in the code. Which side should you return now, and why ask the teacher again?",
}
