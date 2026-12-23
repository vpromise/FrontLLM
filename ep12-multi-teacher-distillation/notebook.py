# %% [markdown]
# # 第 12 集 · 多教师在线蒸馏
#
# 让模型写一个函数，返回两个数里较大的那个。参考答案直接调用 `max`。学生却写了 `if left < right: return left`。这时，哪位老师该来看？老师该读谁写的代码？该给最后一个词什么反馈？
#
# 下面按 [Ma 等，MOPD，arXiv:2606.30406，§3 图 1](https://arxiv.org/abs/2606.30406) 拆开这三个问题。代码只回放一份手写草稿，用符号推导反馈。没有模型训练或实测分数。文中的专家数量来自各自的技术报告。

# %%
import json
import numpy as np
import sympy as sp
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import io
from IPython.display import Image, display

RESULTS = {}
TEAL, ORANGE = "#108579", "#d96b26"

# %% [markdown]
# ## 1 · 谁写前缀
#
# **前缀**是给定题目后，在当前位置之前已经生成的内容。只跟着参考答案学，学生就看不到自己写出条件分支后会遇到的选择。在线蒸馏让当前学生策略生成回答，老师在这条路径上提供反馈。这里的“在线”指采样策略，老师可以等学生写完再批。
#
# [Agarwal 等，GKD，arXiv:2306.13649，§3.1 算法 1](https://arxiv.org/abs/2306.13649) 允许混用固定回答和学生回答。把学生采样比例设为 $\lambda=1$，就得到全在线的情形。下面把每个代码片段当成一个词元，省略换行和缩进。

# %%
reference = "return max ( left , right )".split()
draft = "if left < right : return left".split()

def replay(tokens):
    for t, token in enumerate(tokens):
        yield tokens[:t], token

prefix, chosen = list(replay(draft))[-1]
assert prefix not in [part for part, _ in replay(reference)]
print("参考答案", " ".join(reference))
print("学生前缀", " ".join(prefix), "→", chosen)
RESULTS["example"] = dict(reference=reference, draft=draft, correct="right")

# %% [markdown]
# ## 2 · 谁来批改
#
# MOPD §3.1 从同一个监督微调检查点出发，各领域独立做强化学习。蒸馏时冻结这些专家，从原来的检查点初始化一个学生。每道题按领域选一位老师，所有领域更新同一个学生。这里假设训练数据已经带有领域标签。
#
# 代码题交给编程老师。换成“证明较大值的公式”，虽然也涉及大小关系，任务标签却变成了数学。这个路由规则作用于整道题。

# %%
teachers = {"code": "software", "math": "mathematics"}
tasks = [("code", "Implement max"), ("math", "Prove the identity for max")]
for domain, task in tasks:
    print(task, "→", teachers[domain], "→", "同一个学生")
RESULTS["routing"] = teachers

# %% [markdown]
# ## 3 · 一次读完整篇，怎么防止偷看答案
#
# 老师用一次带因果掩码的前向计算（prefill）同时给出各位置的预测。第 $t$ 个目标的条件是题目 $x$ 和学生的 $y_{<t}$。图中每一行是一次预测，青色格子是可见输入。最左列代表完整题目，图中把题目压成一格。最后一行可以看到 `return`，还看不到学生选的 `left`。
#
# 真正的模型用上一个位置的输出预测下一个词元。若把输入和目标错开的位置弄反，就会把要预测的词泄露给老师。

# %%
n = len(draft)
visible = np.arange(n + 1)[None, :] <= np.arange(n)[:, None]
for row, (part, _) in zip(visible, replay(draft)):
    assert list(np.array(["prompt", *draft])[row]) == ["prompt", *part]

fig, ax = plt.subplots(figsize=(7.8, 3.8), layout="constrained")
ax.imshow(visible, cmap=ListedColormap(["#edf1f3", TEAL]), aspect="auto")
ax.set_xticks(range(n + 1), ["prompt", *draft])
ax.set_yticks(range(n), [f"{i+1}   {v}" for i, v in enumerate(draft)])
ax.set(xlabel="Input in the student trace", ylabel="Target to predict",
       title="What the teacher can read at each prediction")
ax.text(n, n-1, "hidden", ha="center", va="center", color=ORANGE)
for edge in ax.spines.values():
    edge.set_visible(False)
buffer = io.BytesIO()
fig.savefig(buffer, format="png", dpi=130)
display(Image(data=buffer.getvalue()))
plt.close(fig)

# %% [markdown]
# ## 4 · 同一个前缀，两种反馈
#
# **全词表。** 固定上面的前缀，令 $S$ 为学生分布，$T$ 为所选老师的分布。假设词表对齐且概率为正。[MOPD §3.2 式 (1)](https://arxiv.org/abs/2606.30406) 在学生访问的位置上平均反向散度
#
# $$D_{\rm KL}(S\Vert T)=\sum_v S(v)\log\frac{S(v)}{T(v)}.$$
#
# **只看选中的词。** [MiniMax-M4，arXiv:2612.11484，§6.3.1 式 (32)–(34)](https://arxiv.org/abs/2612.11484) 先取 $\Delta(y)=\log T(y)-\log S_{\rm roll}(y)$，再裁剪，作为策略更新里的优势信号。分母用生成时的学生概率。老师给这个词的概率更低，信号就为负。老师也可能判断失误，符号只能说明两者的相对偏好。
#
# 把候选简化成 `left` 和 `right`。设学生和老师给 `left` 的概率分别为 $p,q$，且 $0<q<p<1$。学生刚选了 `left`，所以 $\log(q/p)<0$。若选了 `right`，则 $\log((1-q)/(1-p))>0$。用符号计算核对期望的符号。

# %%
p, q = sp.symbols("p q", positive=True)
S = sp.Matrix([p, 1-p])
T = sp.Matrix([q, 1-q])
gap = T.applyfunc(sp.log) - S.applyfunc(sp.log)
reverse_kl = -S.dot(gap)
for word, delta in zip(("left", "right"), gap):
    print(word, "对数概率差", delta)
print("反向散度", reverse_kl)
direct = sum(s * sp.log(s / t) for s, t in zip(S, T))
assert sp.simplify(sp.expand_log(direct, force=True) - reverse_kl) == 0
assert reverse_kl.subs(q, p).simplify() == 0

# %% [markdown]
# 固定前缀且 $S=S_{\rm roll}$ 时，按学生概率对**未裁剪**的差值求期望，得到 $-D_{\rm KL}(S\Vert T)$。单次抽到的差值可正可负，散度总是非负。裁剪会改变这个期望，实际训练还涉及梯度处理和采样权重，不能据此认定两套更新等价。
#
# ## 5 · 训练系统要保存什么
#
# | 报告 | 教师规模 | 如何传递反馈 |
# |---|---|---|
# | [DeepSeek-V4，arXiv:2606.19348，§5.1.2 式 (29)、§5.2.2](https://arxiv.org/abs/2606.19348) | 超过 10 位老师 | 对专家损失加权。缓存教师最后一层隐藏状态，在训练时用对应的输出头还原全词表分数。 |
# | [MiniMax-M4，arXiv:2612.11484，§6.2 表 1、§6.3.1–2](https://arxiv.org/abs/2612.11484) | 28 条专家训练路线 | 每条轨迹由对应专家打分。传递所选词的反馈即可。按词元聚合时，较长的回答占更多位置。 |
#
# **别把题目比例当成词元比例。** 若每个领域各留下一条回答，长度分别为 $m,n$，按词元平均时第一条占 $m/(m+n)$。只有等长时，两条回答才各占一半。这里数的是损失项，无法据此推断梯度大小。

# %%
m, n_tokens = sp.symbols("m n", positive=True, integer=True)
share = m / (m + n_tokens)
print("编程题的词元占比", share, "等长时", share.subs(n_tokens, m))
RESULTS["reports"] = {
    "v4": {"teachers_gt": 10, "source": "arXiv 2606.19348 §5.1.2, §5.2.2"},
    "m4": {"tracks": 28, "source": "arXiv 2612.11484 §6.2 Table 1, §6.3.1–2"},
}
with open("results.json", "w", encoding="utf-8") as f:
    json.dump(RESULTS, f, ensure_ascii=False, indent=2)

# %% [markdown]
# ## 练习
#
# 1. 只把草稿里的小于号改成大于号。最后该返回哪个变量？为什么需要重新查询老师？原来对 $p,q$ 的假设还成立吗？
# 2. 删掉因果掩码里的题目列。若要保持原来的可见范围，应把比较符改成什么？用第 3 节的断言检查。
# 3. 若先在每条回答内部平均，再对回答平均，编程题的损失权重如何变化？对照 MiniMax-M4 §6.3.2，列出影响保留长度的因素。
