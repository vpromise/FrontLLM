"""English text cells and code translations for episode 12."""
MARKDOWN = [
r"""
# Episode 12 · Multi-Teacher On-Policy Distillation

Ask a model for a function that returns the larger of two numbers. The reference solution calls `max`. The student writes `if left < right: return left`. Which teacher should review this? Whose code should the teacher read? What feedback should the last word get?

We will work through these questions using [Ma et al., MOPD, arXiv:2606.30406, §3, Figure 1](https://arxiv.org/abs/2606.30406). The code replays a handwritten draft and derives the feedback symbolically. It trains no model and produces no benchmark scores. Expert counts come from the respective technical reports.
""",
r"""
## 1 · Who writes the prefix?

Given a prompt, the **prefix** is everything the model has written before the current position. The reference solution never reaches the decision the student faces inside its conditional branch. In on-policy distillation, the current student generates the response and the teacher gives feedback along that path. The teacher can wait until the student finishes writing.

[Agarwal et al., GKD, arXiv:2306.13649, §3.1, Algorithm 1](https://arxiv.org/abs/2306.13649) mix fixed responses and student samples. Setting the student sampling fraction $\lambda=1$ gives the fully on-policy case. Here we treat each code fragment as a token and omit newlines and indentation.
""",
r"""
## 2 · Who reviews the draft?

In MOPD §3.1, each domain starts from the same supervised checkpoint and trains its own expert with reinforcement learning. During distillation the experts stay frozen. One student starts from the original checkpoint. Each prompt goes to one domain teacher and every domain updates the same student. We assume the dataset supplies the domain labels.

The coding teacher gets the implementation. A request to prove an identity for the maximum also involves ordering, but its domain label is mathematics. Routing applies to the entire task.
""",
r"""
## 3 · How can the teacher read the draft without seeing the answer?

A single forward pass with a causal mask (prefill) produces predictions at every position. For target $t$, the teacher sees the prompt $x$ and the student's $y_{<t}$. Each row represents a prediction. Teal cells mark visible inputs. The first column stands for the entire prompt. In the last row the teacher sees `return`, while the student's choice of `left` remains hidden.

A real model predicts the next token from the previous position's output. Shifting targets the wrong way leaks the answer into the input.
""",
r"""
## 4 · Two ways to give feedback on the same prefix

**Full vocabulary.** Fix the prefix above. Let $S$ be the student distribution and $T$ the chosen teacher distribution. Assume aligned vocabularies and positive probabilities. [MOPD §3.2, Equation (1)](https://arxiv.org/abs/2606.30406) averages the following reverse divergence over positions visited by the student.

$$D_{\rm KL}(S\Vert T)=\sum_v S(v)\log\frac{S(v)}{T(v)}.$$

**Sampled token.** [MiniMax-M4, arXiv:2612.11484, §6.3.1, Equations (32)–(34)](https://arxiv.org/abs/2612.11484) computes $\Delta(y)=\log T(y)-\log S_{\rm roll}(y)$, then clips it to obtain an advantage for the policy update. The denominator uses the student's probability at generation time. A lower teacher probability gives a negative signal. Teachers can make mistakes too, so the sign only indicates relative preference.

Reduce the choices to `left` and `right`. Let $p,q$ be the student and teacher probabilities for `left`, with $0<q<p<1$. The student picked `left`, giving $\log(q/p)<0$. Picking `right` would give $\log((1-q)/(1-p))>0$. Check the sign of the expectation symbolically.
""",
r"""
At a fixed prefix with $S=S_{\rm roll}$, the student-weighted mean of the **unclipped** gaps is $-D_{\rm KL}(S\Vert T)$. A single gap can have either sign. The divergence is always nonnegative. Clipping can change the expectation, and training also involves gradient handling and sample weights. The identity does not establish equivalent updates.

## 5 · What does the training system need to store?

| Report | Teachers | How feedback travels |
|---|---|---|
| [DeepSeek-V4, arXiv:2606.19348, §5.1.2 Eq. (29), §5.2.2](https://arxiv.org/abs/2606.19348) | More than 10 teachers | The objective weights expert losses. The system caches final teacher hidden states and reconstructs full vocabulary scores with the matching output head during training. |
| [MiniMax-M4, arXiv:2612.11484, §6.2 Table 1, §6.3.1–2](https://arxiv.org/abs/2612.11484) | 28 expert training tracks | One expert scores each trajectory. Only the sampled token's feedback needs to travel. Longer responses contribute more positions under token averaging. |

**Check token shares separately from prompt shares.** If each domain retains one response of length $m$ and $n$ respectively, the first gets weight $m/(m+n)$ under token averaging. The weights are equal only at equal lengths. This counts loss terms, which alone cannot tell us the gradient magnitude.
""",
r"""
## Exercises

1. Change only the less-than sign in the draft to a greater-than sign. Which variable should the branch return now? Why query the teacher again? Does the original assumption about $p,q$ still hold?
2. Remove the prompt column from the causal mask. Which comparison operator preserves the visible prefix? Adapt the assertion in section 3 to check.
3. What happens to the coding task's weight if you average within each response first, then across responses? Use MiniMax-M4 §6.3.2 to identify factors that affect retained lengths.
""",
]
CODE = {
    "参考答案": "Reference", "学生前缀": "Student prefix",
    "同一个学生": "shared student", "对数概率差": "log probability gap",
    "反向散度": "Reverse KL", "编程题的词元占比": "Coding token share",
    "等长时": "at equal lengths",
}
