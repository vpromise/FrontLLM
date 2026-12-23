"""第 8 集《循环 Transformer》。贯穿全集的问题：深度能不能不用参数买。"""
import json
import math

import numpy as np

import stage as S
from stage import ease, ramp
from story import ROOT, Story
from world import INK, LIGHT, Tube, World, clamp, pop, show, end_card

EP = "ep08-looped-transformers"
R = json.loads((ROOT / EP / "results.json").read_text())
LINES = [
    ("title", "欢迎收看", 0.7, [("第八集", "This is episode"), ("循环 Transformer", "Looped Transformers")]),
    ("half", "上一集我们把知识", 0.5, [("这一集管另一半", "This one is about the other half")]),
    ("depth", "用知识需要深度", 0.5, [("三层接力", "three layers to pass")]),
    ("buy", "可深度在今天", 0.5, [("十层的权重", "ten more layers of weights")]),
    ("ask1", "有没有办法", 0.6, [("十层的深度", "ten stacks of depth")]),
    ("yes", "有。 把同一摞层", 0.5, [("跑几遍", "Run the same stack")]),
    ("loop", "这就是循环", 0.5, [("再喂回", "goes straight back")]),
    ("share", "权重完全共享", 0.5, [("一百九十二层", "a hundred and ninety-two layers")]),
    ("ouro", "字节跳动", 0.5, [("七点七万亿", "Seven point seven trillion")]),
    ("bench", "一点四 B 的模型", 1.1, [("追平了四 B", "ties a four billion"), ("九十点八五", "ninety point eight five")]),
    ("what", "这里要问一句", 0.5, [("哪里变强", "what exactly got better")]),
    ("more", "一种可能是记得更多", 0.5, [("更多事实", "more facts packed")]),
    ("better", "另一种可能是更会用", 0.5, [("组合得更好", "combined more skilfully")]),
    ("two", "论文做了一组对照", 0.6, [("两个最小的任务", "two minimal tasks")]),
    ("mem1", "先看记忆", 0.5, [("只能硬背", "nothing to do but memorize")]),
    ("mem2", "同样的参数， 循环四遍， 准确率", 0.6, [("掉到六成二", "down to sixty two"), ("还更差了", "It hurt")]),
    ("mem3", "换成参数翻四倍", 0.5, [("只认参数", "only answers to parameter")]),
    ("man1", "再看操纵", 0.5, [("串八次", "chaining them eight times")]),
    ("man2", "同样的参数， 循环四遍， 从六成九", 0.6, [("跳到九成一", "to ninety one")]),
    ("paper", "论文在更难的任务上", 1.1, [("两 bit 每参数", "two bits per parameter"), ("知识组合起来", "compose that knowledge")]),
    ("howmany", "那循环几次才够", 0.5, [("几次才够", "how many loops")]),
    ("learn", "简单的 token 转一圈", 0.5, [("自己学", "learn this for itself")]),
    ("gate", "每一轮后面挂一个退出门", 0.6, [("再转一圈", "go around again")]),
    ("trap", "但这里有个陷阱", 0.5, [("有个陷阱", "there is a trap")]),
    ("push", "转得越深损失越低", 0.5, [("往深处推", "pushes probability mass")]),
    ("feedback", "这是个正反馈", 0.5, [("固定深度", "into fixed depth")]),
    ("noreg", "我们把熵项拿掉", 0.5, [("七成三", "Seventy three percent")]),
    ("fix", "Ouro 的解法", 1.1, [("加一个熵正则", "an entropy regularizer"), ("只占两成九", "only twenty nine percent")]),
    ("thresh", "推理的时候就不用跑满", 0.5, [("越过它就停", "crosses it")]),
    ("sweep", "阈值零点二五", 0.6, [("一点七七圈", "one point seven seven")]),
    ("plain", "但要说清楚", 0.5, [("不是算力", "not computation")]),
    ("early", "转四圈就要跑四遍", 0.6, [("真正省算力的是早退", "compute savings come from exiting early")]),
    ("kv", "KV cache 也一样", 0.5, [("一百九十二层一样多", "ninety-two layers' worth")]),
    ("cot", "最后和思维链比一下", 0.6, [("写进上下文", "written into the context")]),
    ("both", "两条路并不冲突", 0.5, [("两样都用", "use both")]),
    ("recap", "记住三件事", 0.6, [("拿时间换参数", "trades time for parameters"), ("增加的是知识操纵", "adds knowledge manipulation"), ("防坍缩", "from collapsing")]),
    ("exercise", "给你留一道题", 3.8, [("重新加回隐状态", "re-injects the input embedding"), ("反而更差", "made things worse")]),
]
SOFT = (("key", (-9, -16, 17), (0, 0, 0), (9, 3), 2600, "#DDE6FF", 0.25), ("rim", (10, 22, 9), (0, 2, 0), (16, 1.6), 1500, "#9DB8FF", 0.0), ("kick", (-22, 8, 6), (0, 0, 1), (8, 1.2), 1100, "#FFC9A0", 0.0))


# ── 开场：深度是用参数买的 ─────────────────────────────────────────
class Deep(World):
    dark_at_start = False
    TALL, WIDE = 16, 4

    def __init__(self, s):
        c = s.c
        super().__init__(s, "deep", 0.0, s.end("ask1") + 0.7)
        A, HALF, DEP, HOP, BUY, WEI, ASK, TEN, b = c("half"), c("half", "这一集管另一半"), c("depth"), c("depth", "三层接力"), c("buy"), c("buy", "十层的权重"), c("ask1"), c("ask1", "十层的深度"), self.b
        self.real = [(A - 0.2, A + 2.0, True)]
        self.cams = [
            (0.0, (-3.4, -14.0, 7.2), (-0.4, 0, 2.6), 34), (A - 0.3, (-5.0, -13.4, 6.8), (-0.6, 0, 2.6), 34), (A + 1.6, (-6.8, -13.0, 6.0), (-0.8, 0, 2.6), 33),
            (DEP + 0.8, (-1.4, -13.6, 7.0), (0, 0, 2.8), 33), (HOP + 1.0, (3.0, -13.0, 6.4), (0.6, 0, 2.6), 32), (BUY + 0.8, (-2.6, -14.2, 7.6), (-0.2, 0, 3.0), 32),
            (WEI + 1.0, (2.4, -14.6, 7.0), (0.6, 0, 2.6), 32), (ASK + 0.8, (-1.0, -14.8, 6.8), (0, 0, 2.5), 31), (TEN + 1.0, (1.6, -15.2, 7.0), (0.4, 0, 2.6), 31), (b, (-0.6, -15.4, 7.0), (0, 0, 2.6), 31)]
        self.fstops = [(0, 30), (A + 1.2, 10), (DEP, 15)]
        self.sfx = [*[(0.5 + 0.06 * k, "tick", 0.02) for k in range(7)], (A - 0.3, "whoosh", 0.18), (DEP, "scan", 0.1), *[(HOP + 0.1 + 0.22 * k, "tick", 0.05) for k in range(3)],
                    (BUY, "boom", 0.28), *[(WEI + 0.08 * k, "tick", 0.03) for k in range(10)], (WEI + 0.9, "sink", 0.3), (ASK, "whoosh", 0.18), (TEN, "boom", 0.3)]

    def build(self):
        self.stack = self.pool(self.TALL, (1.8, 0.5, 0.17), name="dl", line=0.014)
        self.hop = self.pool(3, (0.46, 0.46, 0.46), name="dh", line=0.012, notes=False)
        self.weight = self.pool(self.WIDE * 10, (0.34, 0.34, 0.11), name="dw", line=0.007, notes=False)

    def zz(self, i):
        return 0.18 + i * 0.32

    def update(self, t):
        c = self.s.c
        A, HALF, DEP, HOP, BUY, WEI, ASK, TEN = c("half"), c("half", "这一集管另一半"), c("depth"), c("depth", "三层接力"), c("buy"), c("buy", "十层的权重"), c("ask1"), c("ask1", "十层的深度")
        grow = ramp(t, BUY + 0.1, WEI + 1.1)                         # 想要更深，就得往上堆
        for i, o in enumerate(self.stack):
            base = ease((t - self.a + 0.5 - 0.09 * i) / 0.7) if i < 6 else 0.0
            g = max(base, ramp(t, BUY + 0.1 * (i - 6), BUY + 0.5 + 0.1 * (i - 6)) if i >= 6 else 0.0)
            work = ramp(t, HOP + 0.22 * min(i, 2), HOP + 0.6 + 0.22 * min(i, 2)) * (i < 3) * (1 - ramp(t, BUY - 0.3, BUY + 0.2))
            show(o, (0, 0, self.zz(i)), (0.11 + 0.26 * work, 1, 0.0, 1 - g))
        for k, o in enumerate(self.hop):                             # 一道题分三步，三层接力
            g = ease((t - HOP + 0.2 - 0.22 * k) / 0.5) * (1 - ramp(t, BUY - 0.3, BUY + 0.2))
            rise = ease((t - HOP - 0.1 - 0.22 * k) / 0.6)
            show(o, (0, -1.75, self.zz(k) + 0.34 * rise), (0.18 + 0.30 * rise, 1, 1.0, 1 - g))
        for n, o in enumerate(self.weight):                          # 每多一层，就多一层的权重
            row, col = divmod(n, self.WIDE)
            g = ease((t - WEI + 0.2 - 0.022 * n) / 0.5) * grow
            show(o, (4.4 + (col - (self.WIDE - 1) / 2) * 0.52, 0.4, 0.2 + row * 0.50), (0.20 + 0.14 * math.sin(2.0 * t + n), 1, 0.0, 1 - g))

    def tags(self, t):
        c = self.s.c
        HOP, WEI, TEN = c("depth", "三层接力"), c("buy", "十层的权重"), c("ask1", "十层的深度")
        return [
            (0, -1.75, self.zz(2) + 1.3, T("三步想 → 三层接力", "three steps of thought, three layers"), -28, ramp(t, HOP + 0.4, HOP + 0.9) * (1 - ramp(t, WEI - 0.4, WEI)), LIGHT),
            (4.4, 0.4, 5.4, T("深度是用参数买的", "depth is bought with parameters"), -28, ramp(t, WEI + 0.4, WEI + 0.9) * (1 - ramp(t, TEN - 0.3, TEN + 0.1)), LIGHT),
            (0, 0, self.zz(self.TALL - 1) + 0.9, T("只付一层的参数，拿到十层的深度？", "one stack of weights, ten stacks of depth?"), -30, ramp(t, TEN + 0.3, TEN + 0.8), LIGHT)]


# ── 循环：同一摞层跑几遍 ───────────────────────────────────────────
class Loop(World):
    lights = SOFT
    N, DOTS, GHOST = 4, 22, 16

    def __init__(self, s):
        c = s.c
        super().__init__(s, "loop", s.end("ask1") + 0.6, s.end("bench") + 0.7)
        A, RUN, LP, BACK, SH, DEEP, OU, TRIL, BE, EIGHTY, b = c("yes"), c("yes", "跑几遍"), c("loop"), c("loop", "再喂回"), c("share"), c("share", "一百九十二层"), c("ouro"), c("ouro", "七点七万亿"), c("bench"), c("bench", "九十点八五"), self.b
        self.cams = [
            (self.a, (-9.6, -11.4, 5.4), (-1.2, 0, 2.0), 33), (RUN + 0.8, (-2.6, -12.0, 5.8), (0, 0, 2.1), 33), (LP + 0.8, (3.2, -11.2, 5.2), (0.7, 0, 2.0), 32), (BACK + 1.0, (0.4, -10.4, 4.6), (0, 0, 2.0), 32),
            (SH + 0.8, (-3.8, -12.2, 5.8), (-0.6, 0, 2.2), 32), (DEEP + 1.0, (2.4, -13.0, 6.6), (0.8, 0, 2.6), 31), (OU + 0.8, (-1.6, -12.4, 5.6), (0, 0, 2.2), 31), (TRIL + 1.0, (2.8, -12.0, 5.2), (0.6, 0, 2.0), 31),
            (BE + 0.8, (-2.4, -13.0, 6.0), (-0.4, 0, 2.2), 31), (EIGHTY + 1.0, (0.8, -13.4, 6.2), (0.2, 0, 2.2), 31), (b, (-0.6, -13.6, 6.4), (0, 0, 2.2), 31)]
        self.fstops = [(0, 9), (DEEP, 16)]
        self.sfx = [(self.a, "whoosh", 0.16), (RUN, "tick", 0.06), (LP, "whoosh", 0.2), (BACK, "sink", 0.3), *[(SH + 0.1 + 0.14 * k, "tick", 0.03) for k in range(4)], (DEEP, "boom", 0.34),
                    (OU, "whoosh", 0.16), (TRIL, "scan", 0.1), (BE, "tick", 0.06), (EIGHTY, "boom", 0.32)]

    def build(self):
        self.layers = self.pool(self.N, (1.6, 0.5, 0.17), name="ll", line=0.014, notes=False)
        self.dots = self.pool(self.DOTS, (0.13, 0.13, 0.13), name="ld", line=0.005, notes=False)
        self.ghost = self.pool(self.GHOST, (1.5, 0.46, 0.07), name="lg", line=0.006, notes=False)
        self.chip = self.pool(4, (0.30, 0.30, 0.11), name="lc", line=0.008, notes=False)

    def update(self, t):
        c = self.s.c
        A, RUN, LP, BACK, SH, DEEP, OU, TRIL, BE = c("yes"), c("yes", "跑几遍"), c("loop"), c("loop", "再喂回"), c("share"), c("share", "一百九十二层"), c("ouro"), c("ouro", "七点七万亿"), c("bench")
        spin = ramp(t, BACK - 0.2, BACK + 0.6)                       # 环流起来
        for i, o in enumerate(self.layers):                          # 共享的那一摞
            g = ease((t - self.a + 0.5 - 0.10 * i) / 0.7)
            pass_lit = 0.0
            if t > BACK - 0.5:
                u = ((t - BACK + 0.5) * 0.46) % 1.0                  # 一圈一圈往上扫
                pass_lit = max(0.0, 1 - 4.0 * abs(u - (i + 0.5) / self.N))
            show(o, (-2.4, 0, 0.22 + i * 0.62), (0.12 + 0.30 * pass_lit, 1, 1.0, 1 - g))
        for k, o in enumerate(self.dots):                            # 输出绕回输入的那条环
            g = ease((t - BACK + 0.3 - 0.03 * k) / 0.6)
            u = ((t * 0.45 + k / self.DOTS) % 1.0)
            show(o, (-1.72 + 1.95 * math.sin(math.pi * u), -1.25, 2.55 - 2.3 * u), (0.12 + 0.26 * math.sin(math.pi * u), 1, 1.0, max(1 - g, 1 - spin, 1 - 4 * u * (1 - u))))
        for n, o in enumerate(self.ghost):                           # 右边：等效的一百九十二层
            g = ease((t - SH + 0.2 - 0.035 * n) / 0.6)
            show(o, (3.3, 0, 0.16 + n * 0.33), (0.07 + 0.05 * math.sin(1.6 * t + n), 1, 1.0, 1 - g))
        for k, o in enumerate(self.chip):                            # 参数还是四层的
            g = ease((t - DEEP + 0.2 - 0.07 * k) / 0.5)
            show(o, (-2.4, -1.5, 0.2 + k * 0.36), (0.12 + 0.22 * ramp(t, DEEP, DEEP + 0.6), 1, 0.0, 1 - g))

    def tags(self, t):
        c = self.s.c
        BACK, SH, DEEP, TRIL, BE, EIGHTY = c("loop", "再喂回"), c("share"), c("share", "一百九十二层"), c("ouro", "七点七万亿"), c("bench"), c("bench", "九十点八五")
        off = 1 - ramp(t, TRIL - 0.4, TRIL)
        return [
            (-2.4, 0, 3.4, T("48 层，权重共享", "48 layers, weights shared"), -28, ramp(t, BACK + 0.4, BACK + 0.9) * off, LIGHT),
            (3.3, 0, 0.16 + self.GHOST * 0.33 + 0.5, T("等效深度 192 层", "effective depth: 192 layers"), -28, ramp(t, DEEP + 0.3, DEEP + 0.8), LIGHT),
            (-2.4, -1.5, -0.3, T("参数还是 48 层的", "parameters: still 48 layers' worth"), -26, ramp(t, DEEP + 0.6, DEEP + 1.1), LIGHT),
            (0.4, 0, 5.6, T("Ouro（ByteDance Seed）· 7.7T token · 最多 4 次", "Ouro (ByteDance Seed) · 7.7T tokens · up to 4 steps"), -26, ramp(t, TRIL + 0.3, TRIL + 0.8) * (1 - ramp(t, BE, BE + 0.4)), LIGHT),
            (0.4, 0, 5.6, T("1.4B ≈ 4B 基线 · 2.6B 数学 90.85 vs 62.30", "1.4B ties the 4B baseline · 2.6B math 90.85 vs 62.30"), -26, ramp(t, EIGHTY + 0.3, EIGHTY + 0.8), LIGHT),
            (0.4, 0, 5.0, T("Ouro，arXiv 2510.25741 §5.1", "Ouro, arXiv 2510.25741 §5.1"), -21, ramp(t, EIGHTY + 0.6, EIGHTY + 1.1), LIGHT)]


# ── 记忆 vs 操纵 ───────────────────────────────────────────────────
class Two(World):
    lights = SOFT
    KEYS = ("2 层 × 1 遍", "2 层 × 4 遍（循环）", "8 层 × 1 遍（同算力）")

    def __init__(self, s):
        c = s.c
        super().__init__(s, "two", s.end("bench") + 0.6, s.end("paper") + 0.7)
        A, WHAT, MORE, FACTS, BET, COMB, TWO, MIN, M1, ROTE, M2, DOWN, HURT, M3, ONLY, N1, CHAIN, N2, JUMP, PA, BITS, COMPOSE, b = (
            c("what"), c("what", "哪里变强"), c("more"), c("more", "更多事实"), c("better"), c("better", "组合得更好"), c("two"), c("two", "两个最小的任务"),
            c("mem1"), c("mem1", "只能硬背"), c("mem2"), c("mem2", "掉到六成二"), c("mem2", "还更差了"), c("mem3"), c("mem3", "只认参数"),
            c("man1"), c("man1", "串八次"), c("man2"), c("man2", "跳到九成一"), c("paper"), c("paper", "两 bit 每参数"), c("paper", "知识组合起来"), self.b)
        self.cams = [
            (self.a, (-10.2, -11.0, 5.0), (-1.4, 0, 1.8), 33), (WHAT + 0.8, (-2.6, -11.6, 5.4), (0, 0, 1.9), 33), (MORE + 0.8, (-4.6, -10.6, 4.6), (-1.0, 0, 1.7), 32), (BET + 0.8, (4.2, -10.8, 4.8), (1.0, 0, 1.7), 32),
            (TWO + 0.8, (0.0, -12.6, 6.2), (0, 0, 2.0), 31), (M1 + 0.8, (-4.4, -11.0, 4.8), (-2.6, 0, 1.6), 32), (M2 + 0.8, (-3.4, -10.2, 4.2), (-2.6, 0, 1.4), 32), (M3 + 0.8, (-2.6, -11.4, 5.0), (-2.4, 0, 1.6), 32),
            (N1 + 0.8, (4.6, -11.0, 4.8), (2.6, 0, 1.6), 32), (N2 + 0.8, (3.6, -10.4, 4.2), (2.6, 0, 1.4), 32), (PA + 0.8, (0.0, -13.0, 6.4), (0, 0, 2.0), 31), (BITS + 1.0, (-1.6, -13.4, 6.6), (-0.4, 0, 2.0), 31),
            (COMPOSE + 1.0, (1.6, -13.2, 6.4), (0.4, 0, 2.0), 31), (b, (0.0, -13.6, 6.6), (0, 0, 2.0), 31)]
        self.fstops = [(0, 9), (TWO, 16)]
        self.sfx = [(self.a, "whoosh", 0.16), (WHAT, "tick", 0.06), (MORE, "scan", 0.1), (BET, "scan", 0.1), (TWO, "whoosh", 0.2),
                    (M1, "tick", 0.06), (M2, "sink", 0.3), (HURT, "boom", 0.26), (M3, "tick", 0.06), (N1, "tick", 0.06), (N2, "boom", 0.34), (PA, "whoosh", 0.16), (BITS, "tick", 0.06), (COMPOSE, "boom", 0.3)]
        self.mem = [R["memory"][k] for k in self.KEYS]
        self.man = [R["manipulation"][k] for k in self.KEYS]

    def build(self):
        self.mbar = self.pool(3, (0.60, 0.60, 0.5), name="tm", line=0.010, notes=False)
        self.nbar = self.pool(3, (0.60, 0.60, 0.5), name="tn", line=0.010, notes=False)
        self.facts = self.pool(24, (0.17, 0.17, 0.07), name="tf", line=0.005, notes=False)
        self.chain = self.pool(8, (0.26, 0.26, 0.12), name="tc", line=0.007, notes=False)

    def h(self, v):
        return 0.35 + 3.0 * v

    def update(self, t):
        c = self.s.c
        A, WHAT, MORE, BET, TWO, M1, M2, DOWN, HURT, M3, ONLY, N1, N2, JUMP, PA = (
            c("what"), c("what", "哪里变强"), c("more"), c("better"), c("two"), c("mem1"), c("mem2"), c("mem2", "掉到六成二"), c("mem2", "还更差了"),
            c("mem3"), c("mem3", "只认参数"), c("man1"), c("man2"), c("man2", "跳到九成一"), c("paper"))
        for i, o in enumerate(self.mbar):                            # 左：记忆任务
            g = ease((t - self.a + 0.5 - 0.12 * i) / 0.7)
            lit = (ramp(t, M1 + 0.2, M1 + 0.7), ramp(t, DOWN, DOWN + 0.5), ramp(t, ONLY - 0.3, ONLY + 0.2))[i]
            hv = 0.4 + (self.h(self.mem[i]) - 0.4) * ramp(t, M1 - 0.5 + 0.1 * i, M1 + 0.3 + 0.1 * i)
            hue = 0.0 if i == 1 else 1.0                             # 循环那根变差，用暖色
            show(o, (-3.5 + (i - 1) * 1.1, 0, hv * 0.5), (0.10 + 0.30 * lit, 1, hue, 1 - g), scale=(1, 1, max(hv, 0.001)))
        for i, o in enumerate(self.nbar):                            # 右：操纵任务
            g = ease((t - self.a + 0.5 - 0.12 * i) / 0.7)
            lit = (ramp(t, N1 + 0.2, N1 + 0.7), ramp(t, JUMP, JUMP + 0.5), ramp(t, JUMP + 0.6, JUMP + 1.1))[i]
            hv = 0.4 + (self.h(self.man[i]) - 0.4) * ramp(t, N1 - 0.5 + 0.1 * i, N1 + 0.3 + 0.1 * i)
            show(o, (3.5 + (i - 1) * 1.1, 0, hv * 0.5), (0.10 + 0.32 * lit, 1, 1.0, 1 - g), scale=(1, 1, max(hv, 0.001)))
        for n, o in enumerate(self.facts):                           # 左上：一堆互不相干的事实
            row, col = divmod(n, 8)
            g = ease((t - MORE + 0.2 - 0.03 * n) / 0.6) * (1 - ramp(t, M2 - 0.4, M2 + 0.1))
            show(o, (-3.5 + (col - 3.5) * 0.42, 2.0, 3.15 + row * 0.34), (0.09 + 0.12 * math.sin(2.3 * t + 1.7 * n), 1, 0.0, 1 - g))
        for k, o in enumerate(self.chain):                           # 右上：要按顺序串起来的八步
            g = ease((t - BET + 0.2 - 0.05 * k) / 0.6) * (1 - ramp(t, N2 - 0.4, N2 + 0.1))
            wave = max(0.0, 1 - 3.2 * abs(((t - BET) * 0.4 % 1.0) - k / 8))
            show(o, (3.5 + (k - 3.5) * 0.50, 2.0, 3.55), (0.10 + 0.30 * wave, 1, 1.0, 1 - g))

    def tags(self, t):
        c = self.s.c
        MORE, BET, M1, ROTE, M2, DOWN, HURT, ONLY, N1, CHAIN, N2, JUMP, PA, BITS, COMPOSE = (
            c("more"), c("better"), c("mem1"), c("mem1", "只能硬背"), c("mem2"), c("mem2", "掉到六成二"), c("mem2", "还更差了"), c("mem3", "只认参数"),
            c("man1"), c("man1", "串八次"), c("man2"), c("man2", "跳到九成一"), c("paper"), c("paper", "两 bit 每参数"), c("paper", "知识组合起来"))
        xs = lambda side, i: side * 3.5 + (i - 1) * 1.1
        out = []
        for i, k in enumerate(("2×1", "2×4", "8×1")):
            out.append((xs(-1, i), 0, -0.35, k, -22, ramp(t, M1 + 0.5 + 0.1 * i, M1 + 0.9 + 0.1 * i), LIGHT))
            out.append((xs(1, i), 0, -0.35, k, -22, ramp(t, N1 + 0.5 + 0.1 * i, N1 + 0.9 + 0.1 * i), LIGHT))
            out.append((xs(-1, i), 0, self.h(self.mem[i]) + 0.42, f"{self.mem[i]:.0%}", -24, ramp(t, (ROTE, DOWN, ONLY)[i] + 0.3, (ROTE, DOWN, ONLY)[i] + 0.8), LIGHT))
            out.append((xs(1, i), 0, self.h(self.man[i]) + 0.42, f"{self.man[i]:.0%}", -24, ramp(t, (CHAIN, JUMP, JUMP + 0.6)[i] + 0.3, (CHAIN, JUMP, JUMP + 0.6)[i] + 0.8), LIGHT))
        return out + [
            (-3.5, 2.0, 4.6, T("2500 条随机事实：只能背", "2500 random facts: nothing but memorizing"), -26, ramp(t, MORE + 0.4, MORE + 0.9) * (1 - ramp(t, M2 - 0.4, M2)), LIGHT),
            (3.5, 2.0, 4.4, T("把三条规则按顺序串 8 次", "chain three rules eight times"), -26, ramp(t, BET + 0.4, BET + 0.9) * (1 - ramp(t, N2 - 0.4, N2)), LIGHT),
            (-3.5, 0, 3.6, T("记忆", "memory"), -30, ramp(t, M1 + 0.3, M1 + 0.8) * (1 - ramp(t, PA + 0.6, PA + 1.0)), LIGHT),
            (3.5, 0, 3.6, T("操纵", "manipulation"), -30, ramp(t, N1 + 0.3, N1 + 0.8) * (1 - ramp(t, PA + 0.6, PA + 1.0)), LIGHT),
            (0, 0, 5.4, T("循环不增加容量：约 2 bit / 参数", "capacity unchanged: about 2 bits per parameter"), -27, ramp(t, BITS + 0.3, BITS + 0.8) * (1 - ramp(t, COMPOSE, COMPOSE + 0.4)), LIGHT),
            (0, 0, 5.4, T("它增加的是把知识组合起来的能力", "what it adds is the ability to compose"), -27, ramp(t, COMPOSE + 0.3, COMPOSE + 0.8), LIGHT),
            (0, 0, 4.8, T("Ouro §6.1 / §6.2；柱子来自 Notebook 第 3、4 节", "Ouro §6.1 / §6.2; bars from notebook sections 3 and 4"), -21, ramp(t, COMPOSE + 0.6, COMPOSE + 1.1), LIGHT)]


# ── 退出门 ─────────────────────────────────────────────────────────
class Gate(World):
    lights = SOFT
    N = 4

    def __init__(self, s):
        c = s.c
        super().__init__(s, "gate", s.end("paper") + 0.6, s.end("gate") + 0.7)
        A, HOW, LEARN, SELF, GA, AGAIN, b = c("howmany"), c("howmany", "几次才够"), c("learn"), c("learn", "自己学"), c("gate"), c("gate", "再转一圈"), self.b
        self.cams = [
            (self.a, (-9.0, -10.6, 4.6), (-1.0, 0, 1.8), 33), (HOW + 0.8, (-2.0, -11.2, 5.0), (0, 0, 1.9), 33), (LEARN + 0.8, (3.0, -10.4, 4.4), (0.8, 0, 1.8), 32),
            (SELF + 1.0, (0.2, -11.8, 5.4), (0, 0, 2.0), 32), (GA + 0.8, (-2.2, -11.2, 4.8), (0.4, 0, 1.8), 31), (AGAIN + 1.0, (3.0, -12.0, 5.2), (1.6, 0, 1.9), 31), (b, (1.2, -12.4, 5.4), (1.2, 0, 1.9), 31)]
        self.fstops = [(0, 9), (GA, 14)]
        self.sfx = [(self.a, "whoosh", 0.16), (HOW, "tick", 0.06), (LEARN, "scan", 0.1), (SELF, "boom", 0.26), *[(GA + 0.1 + 0.18 * k, "tick", 0.04) for k in range(4)], (AGAIN, "sink", 0.28)]

    def build(self):
        self.layers = self.pool(self.N, (1.4, 0.46, 0.17), name="gl", line=0.012, notes=False)
        self.door = self.pool(self.N, (0.78, 0.14, 0.13), name="gd", line=0.009, notes=False)
        self.bar = self.pool(self.N, (1.0, 0.42, 0.20), name="gb", line=0.007, notes=False)

    def zz(self, i):
        return 0.24 + i * 0.86

    def update(self, t):
        c = self.s.c
        A, HOW, LEARN, SELF, GA, AGAIN = c("howmany"), c("howmany", "几次才够"), c("learn"), c("learn", "自己学"), c("gate"), c("gate", "再转一圈")
        for i, o in enumerate(self.layers):
            g = ease((t - self.a + 0.5 - 0.10 * i) / 0.7)
            wave = max(0.0, 1 - 3.0 * abs(((t - self.a) * 0.4 % 1.0) - (i + 0.5) / self.N))
            show(o, (0, 0, self.zz(i)), (0.11 + 0.24 * wave, 1, 1.0, 1 - g))
        for i, o in enumerate(self.door):                            # 每一轮后面一扇小门
            g = ease((t - GA + 0.4 - 0.14 * i) / 0.5)
            open_frac = (0.25, 0.45, 0.65, 1.0)[i] * ramp(t, GA + 0.5 + 0.12 * i, AGAIN + 0.3)
            show(o, (1.6, 0, self.zz(i) + 0.22 + 0.34 * open_frac), (0.16 + 0.34 * open_frac, 1, 1.0, 1 - g), scale=(1, 1, max(0.35 + 3.0 * open_frac, 0.001)))
            bg = ease((t - GA + 0.4 - 0.12 * i) / 0.5)
            w = 0.25 + 2.4 * open_frac
            show(self.bar[i], (2.55 + 0.5 * w, 0, self.zz(i) + 0.22), (0.11 + 0.26 * open_frac, 1, 0.0, 1 - bg), scale=(max(w, 0.001), 1, 1))

    def tags(self, t):
        c = self.s.c
        HOW, SELF, GA, AGAIN = c("howmany", "几次才够"), c("learn", "自己学"), c("gate"), c("gate", "再转一圈")
        return [
            (0, 0, self.zz(self.N - 1) + 0.9, T("循环几次才够？", "how many loops are enough?"), -30, ramp(t, HOW + 0.3, HOW + 0.8) * (1 - ramp(t, GA, GA + 0.4)), LIGHT),
            (-1.6, 0, self.zz(self.N - 1) + 0.2, T("简单的转一圈，难的转四圈", "easy tokens once, hard tokens four times"), "R26", ramp(t, SELF + 0.3, SELF + 0.8) * (1 - ramp(t, AGAIN, AGAIN + 0.4)), LIGHT),
            (3.0, 0, self.zz(self.N - 1) + 1.0, T("退出门 λ：现在停，还是再转一圈", "exit gate λ: stop, or go around again"), "L26", ramp(t, AGAIN + 0.3, AGAIN + 0.8), LIGHT)]


# ── 坍缩与熵正则 ───────────────────────────────────────────────────
class Collapse(World):
    lights = SOFT
    N = 4

    def __init__(self, s):
        c = s.c
        super().__init__(s, "collapse", s.end("gate") + 0.6, s.end("fix") + 0.7)
        A, TRAP, PU, DEEPER, FB, FIXED, NO, SEVEN, FI, REG, TWENTY, b = (
            c("trap"), c("trap", "有个陷阱"), c("push"), c("push", "往深处推"), c("feedback"), c("feedback", "固定深度"),
            c("noreg"), c("noreg", "七成三"), c("fix"), c("fix", "加一个熵正则"), c("fix", "只占两成九"), self.b)
        self.cams = [
            (self.a, (-9.4, -11.0, 5.0), (-1.2, 0, 1.6), 33), (TRAP + 0.6, (-2.2, -11.6, 5.4), (0, 0, 1.7), 33), (PU + 0.8, (2.8, -10.8, 4.8), (0.7, 0, 1.6), 32), (DEEPER + 1.0, (0.4, -11.4, 5.2), (0.2, 0, 1.7), 32),
            (FB + 0.8, (-3.4, -11.2, 5.0), (-0.6, 0, 1.6), 32), (NO + 0.8, (1.6, -12.0, 5.6), (0.3, 0, 1.8), 31), (SEVEN + 1.0, (2.6, -11.0, 4.6), (1.2, 0, 1.5), 31),
            (FI + 0.8, (-2.0, -12.2, 5.6), (-0.2, 0, 1.7), 31), (REG + 1.0, (0.6, -12.6, 6.0), (0.2, 0, 1.8), 31), (TWENTY + 1.0, (-0.8, -12.4, 5.8), (0, 0, 1.7), 31), (b, (0.4, -12.8, 6.0), (0, 0, 1.8), 31)]
        self.fstops = [(0, 9), (SEVEN, 14)]
        self.sfx = [(self.a, "whoosh", 0.16), (TRAP, "tick", 0.07), (PU, "scan", 0.12), *[(DEEPER + 0.1 + 0.14 * k, "tick", 0.03) for k in range(5)], (FB, "sink", 0.34),
                    (NO, "whoosh", 0.16), (SEVEN, "boom", 0.36), (FI, "whoosh", 0.18), (REG, "tick", 0.06), (TWENTY, "boom", 0.3)]
        self.plain = R["collapse"]["plain"]
        self.reg = R["collapse"]["regularized"]

    def build(self):
        self.bars = self.pool(self.N, (0.62, 0.62, 0.5), name="cb", line=0.010, notes=False)
        self.flow = self.pool(16, (0.12, 0.12, 0.12), name="cf", line=0.005, notes=False)
        self.cap = self.pool(1, (3.1, 0.5, 0.05), name="cc", line=0.008, notes=False)[0]

    def update(self, t):
        c = self.s.c
        A, TRAP, PU, DEEPER, FB, NO, SEVEN, FI, REG, TWENTY = (
            c("trap"), c("trap", "有个陷阱"), c("push"), c("push", "往深处推"), c("feedback"), c("noreg"), c("noreg", "七成三"), c("fix"), c("fix", "加一个熵正则"), c("fix", "只占两成九"))
        mix = ramp(t, TWENTY - 0.4, TWENTY + 0.6)                    # 从坍缩的分布过渡到铺开的分布
        for i, o in enumerate(self.bars):
            g = ease((t - self.a + 0.5 - 0.09 * i) / 0.7)
            seed = 0.25 * (1 - ramp(t, DEEPER - 0.3, DEEPER + 0.3))  # 一开始四根差不多高
            v = seed + (1 - ramp(t, DEEPER - 0.3, DEEPER + 0.3)) * 0 + ramp(t, DEEPER - 0.3, SEVEN + 0.4) * (self.plain[i] - 0.25)
            v = v * (1 - mix) + self.reg[i] * mix
            hv = 0.3 + 3.4 * max(v, 0.0)
            hot = (i == self.N - 1) * ramp(t, SEVEN, SEVEN + 0.5) * (1 - mix)
            show(o, ((i - (self.N - 1) / 2) * 1.25, 0, hv * 0.5), (0.11 + 0.30 * hot + 0.22 * mix, 1, 0.0 if hot > 0.25 else 1.0, 1 - g), scale=(1.5, 1.5, max(hv, 0.001)))
        for n, o in enumerate(self.flow):                            # 概率质量一股股往深处走
            g = ease((t - PU + 0.2 - 0.03 * n) / 0.6) * (1 - ramp(t, FI - 0.4, FI + 0.2))
            u = ((t * 0.65 + n / 16) % 1.0)
            show(o, (-2.4 + 4.8 * u, 1.4, 2.9 + 0.5 * math.sin(3.2 * u + n)), (0.10 + 0.26 * u, 1, 0.0, max(1 - g, 1 - 4 * u * (1 - u))))
        cg = ease((t - REG + 0.2) / 0.6)                             # 熵正则：一块压在上面的盖子
        show(self.cap, (0, 0, 2.95 - 1.35 * mix), (0.09 + 0.14 * ramp(t, REG, REG + 0.6), 1, 1.0, 1 - cg))

    def tags(self, t):
        c = self.s.c
        TRAP, DEEPER, FB, SEVEN, REG, TWENTY = c("trap", "有个陷阱"), c("push", "往深处推"), c("feedback", "固定深度"), c("noreg", "七成三"), c("fix", "加一个熵正则"), c("fix", "只占两成九")
        xs = lambda i: (i - (self.N - 1) / 2) * 1.25
        out = [(xs(i), 0, -0.35, f"t={i+1}", -22, ramp(t, TRAP + 0.4 + 0.08 * i, TRAP + 0.8 + 0.08 * i), LIGHT) for i in range(self.N)]
        return out + [
            (0, 1.4, 4.0, T("深的一步损失更低 → 概率往深处跑", "deeper steps have lower loss, so mass moves deeper"), -26, ramp(t, DEEPER + 0.3, DEEPER + 0.8) * (1 - ramp(t, SEVEN - 0.3, SEVEN + 0.1)), LIGHT),
            (xs(self.N - 1), 0, 0.3 + 3.4 * self.plain[-1] + 0.5, f"{self.plain[-1]:.0%}", -30, ramp(t, SEVEN + 0.3, SEVEN + 0.8) * (1 - ramp(t, TWENTY - 0.2, TWENTY + 0.2)), LIGHT),
            (0, 0, 3.4, T("自适应深度退化成固定深度", "adaptive depth collapses into fixed depth"), -27, ramp(t, FB + 0.3, FB + 0.8) * (1 - ramp(t, SEVEN, SEVEN + 0.4)), LIGHT),
            (0, 0, 3.45 - 1.35 * ramp(t, c("fix", "只占两成九") - 0.4, c("fix", "只占两成九") + 0.6), T("熵正则（均匀先验）", "entropy regularizer, uniform prior"), -26, ramp(t, REG + 0.4, REG + 0.9), LIGHT),
            (xs(self.N - 1), 0, 0.3 + 3.4 * self.reg[-1] + 0.5, f"{self.reg[-1]:.0%}", -28, ramp(t, TWENTY + 0.4, TWENTY + 0.9), LIGHT),
            (0, 0, -0.95, T("Notebook 第 5 节：平均深度 3.53 → 2.68", "notebook section 5: mean depth 3.53 → 2.68"), -22, ramp(t, TWENTY + 0.7, TWENTY + 1.2), LIGHT)]


# ── 早退，以及省的到底是什么 ───────────────────────────────────────
class Early(World):
    lights = SOFT

    def __init__(self, s):
        c = s.c
        super().__init__(s, "early", s.end("fix") + 0.6, s.end("early") + 0.7)
        A, STOP, SW, SEV, PL, NOTC, EA, EXIT, b = (
            c("thresh"), c("thresh", "越过它就停"), c("sweep"), c("sweep", "一点七七圈"), c("plain"), c("plain", "不是算力"), c("early"), c("early", "真正省算力的是早退"), self.b)
        self.cams = [
            (self.a, (-9.8, -11.6, 6.8), (-1.2, 0, 1.4), 33), (STOP + 0.8, (-2.4, -12.2, 7.2), (0, 0, 1.5), 33), (SW + 0.8, (2.6, -12.8, 7.8), (0.5, 0, 1.6), 32), (SEV + 1.0, (0.0, -13.2, 8.0), (0, 0, 1.6), 31),
            (PL + 0.8, (-3.2, -11.4, 5.0), (-0.6, 0, 1.6), 31), (NOTC + 1.0, (1.8, -11.6, 5.2), (0.4, 0, 1.7), 31), (EA + 0.8, (-1.4, -12.0, 5.4), (0, 0, 1.7), 31), (EXIT + 1.0, (1.2, -12.4, 5.6), (0.3, 0, 1.7), 31), (b, (-0.4, -12.6, 5.6), (0, 0, 1.7), 31)]
        self.fstops = [(0, 9), (SEV, 15)]
        self.sfx = [(self.a, "whoosh", 0.16), (STOP, "tick", 0.06), *[(SW + 0.1 + 0.12 * k, "tick", 0.03) for k in range(6)], (SEV, "boom", 0.3),
                    (PL, "whoosh", 0.16), (NOTC, "sink", 0.26), (EA, "tick", 0.06), (EXIT, "boom", 0.32)]
        self.rows = R["q_sweep"]

    def build(self):
        self.dep = self.pool(len(self.rows), (0.42, 0.42, 0.5), name="ed", line=0.008, notes=False)
        self.acc = self.pool(len(self.rows), (0.42, 0.42, 0.5), name="ea", line=0.008, notes=False)
        self.fwd = self.pool(4, (0.9, 0.5, 0.20), name="ef", line=0.010, notes=False)

    def update(self, t):
        c = self.s.c
        A, STOP, SW, SEV, PL, NOTC, EA, EXIT = (
            c("thresh"), c("thresh", "越过它就停"), c("sweep"), c("sweep", "一点七七圈"), c("plain"), c("plain", "不是算力"), c("early"), c("early", "真正省算力的是早退"))
        fade = ramp(t, PL - 0.3, PL + 0.4)                           # 后半段换成"四遍前向"的账
        grow = ramp(t, SW - 0.5, SW + 0.5)
        for i, r in enumerate(self.rows):
            g = ease((t - self.a + 0.5 - 0.09 * i) / 0.7)
            x = (i - (len(self.rows) - 1) / 2) * 0.66
            hv = 0.3 + (0.25 + 0.60 * r["depth"] - 0.3) * grow
            win = (i == 1) * ramp(t, SEV, SEV + 0.5)
            show(self.dep[i], (x - 3.1, 0, hv * 0.5), (0.09 + 0.30 * win, 1, 1.0 if win > 0.3 else 0.0, max(1 - g, fade)), scale=(0.78, 1.5, max(hv, 0.001)))
            av = 0.3 + (0.25 + 2.5 * (r["acc"] - 0.86) / 0.08 - 0.3) * grow      # 纵轴自 86% 起
            show(self.acc[i], (x + 3.1, 0, max(av, 0.1) * 0.5), (0.09 + 0.26 * win, 1, 1.0, max(1 - g, fade)), scale=(0.78, 1.5, max(av, 0.001)))
        for k, o in enumerate(self.fwd):                             # 转四圈 = 跑四遍前向
            g = ease((t - NOTC + 0.2 - 0.14 * k) / 0.5)
            lit = ramp(t, NOTC + 0.14 * k, NOTC + 0.5 + 0.14 * k) * (1 - ramp(t, EXIT, EXIT + 0.5) * (k >= 2))
            show(o, ((k - 1.5) * 1.15, 0, 0.42), (0.11 + 0.28 * lit, 1, 0.0, 1 - g))

    def tags(self, t):
        c = self.s.c
        STOP, SW, SEV, PL, NOTC, EXIT = c("thresh", "越过它就停"), c("sweep"), c("sweep", "一点七七圈"), c("plain"), c("plain", "不是算力"), c("early", "真正省算力的是早退")
        n = len(self.rows)
        xs = lambda i: (i - (n - 1) / 2) * 0.66
        out = [(xs(i) + 3.1 * sd, 0, -0.34, f"{r['q']:.2f}", -19, ramp(t, SW + 0.4 + 0.08 * i, SW + 0.8 + 0.08 * i) * (1 - ramp(t, PL - 0.5, PL + 0.2)), LIGHT) for sd in (-1, 1) for i, r in enumerate(self.rows)]
        one = self.rows[1]
        return out + [
            (-3.1, 0, 3.6, T("平均跑几圈", "mean passes"), -26, ramp(t, SW + 0.6, SW + 1.1) * (1 - ramp(t, PL - 0.5, PL + 0.2)), LIGHT),
            (3.1, 0, 3.6, T("准确率（纵轴自 86% 起）", "accuracy (axis from 86%)"), -26, ramp(t, SW + 0.6, SW + 1.1) * (1 - ramp(t, PL - 0.5, PL + 0.2)), LIGHT),
            (xs(1) - 3.1, 0, 0.25 + 0.60 * one["depth"] + 0.5, T(f"{one['depth']:.2f} 圈", f"{one['depth']:.2f}"), -26, ramp(t, SEV + 0.3, SEV + 0.8) * (1 - ramp(t, PL - 0.5, PL + 0.2)), LIGHT),
            (xs(1) + 3.1, 0, 0.25 + 2.5 * (one["acc"] - 0.86) / 0.08 + 0.5, T(f"{one['acc']:.1%}", f"{one['acc']:.1%}"), -26, ramp(t, SEV + 0.3, SEV + 0.8) * (1 - ramp(t, PL - 0.5, PL + 0.2)), LIGHT),
            (0, 0, 2.6, T("循环省的是参数，不是算力", "looping saves parameters, not computation"), -28, ramp(t, NOTC + 0.4, NOTC + 0.9) * (1 - ramp(t, EXIT, EXIT + 0.4)), LIGHT),
            (0, 0, 2.6, T("真正省算力的是早退", "the compute savings come from exiting early"), -28, ramp(t, EXIT + 0.3, EXIT + 0.8), LIGHT),
            (0, 0, -0.95, T("Notebook 第 7 节", "notebook section 7"), -21, ramp(t, SEV + 0.6, SEV + 1.1) * (1 - ramp(t, NOTC - 0.4, NOTC)), LIGHT)]


# ── KV 的账，以及和思维链的区别 ────────────────────────────────────
class Kv(World):
    lights = SOFT
    LAYERS, COT = 6, 40

    def __init__(self, s):
        c = s.c
        super().__init__(s, "kv", s.end("early") + 0.6, s.end("both") + 0.7)
        A, SAME, CO, CTX, BO, USE, b = c("kv"), c("kv", "一百九十二层一样多"), c("cot"), c("cot", "写进上下文"), c("both"), c("both", "两样都用"), self.b
        self.cams = [
            (self.a, (-9.2, -11.0, 5.0), (-1.0, 0, 1.8), 33), (SAME + 0.8, (-2.0, -11.8, 5.6), (0, 0, 2.0), 33), (CO + 0.8, (3.4, -12.0, 5.6), (0.8, 0, 1.9), 32),
            (CTX + 1.0, (0.6, -12.8, 6.2), (0.2, 0, 2.0), 31), (BO + 0.8, (-2.4, -12.2, 5.6), (-0.4, 0, 1.9), 31), (USE + 1.0, (0.8, -12.6, 5.8), (0.2, 0, 1.9), 31), (b, (-0.2, -13.0, 6.0), (0, 0, 2.0), 31)]
        self.fstops = [(0, 9), (CTX, 15)]
        self.sfx = [(self.a, "whoosh", 0.16), *[(SAME + 0.07 * k, "tick", 0.025) for k in range(8)], (SAME + 0.8, "sink", 0.32), (CO, "whoosh", 0.18), *[(CTX + 0.02 * k, "tick", 0.012) for k in range(16)], (CTX + 0.7, "boom", 0.34), (BO, "tick", 0.06), (USE, "boom", 0.28)]

    def build(self):
        self.kvs = self.pool(self.LAYERS * 4, (0.62, 0.16, 0.07), name="kk", line=0.005, notes=False)
        self.cot = self.pool(self.COT, (0.17, 0.17, 0.07), name="kc", line=0.004, notes=False)
        self.loopbox = self.pool(1, (0.8, 0.5, 0.22), name="kb", line=0.010, notes=False)[0]

    def update(self, t):
        c = self.s.c
        A, SAME, CO, CTX, BO, USE = c("kv"), c("kv", "一百九十二层一样多"), c("cot"), c("cot", "写进上下文"), c("both"), c("both", "两样都用")
        for n, o in enumerate(self.kvs):                             # 每转一圈，多一套 K/V
            lap, lay = divmod(n, self.LAYERS)
            g = ease((t - self.a + 0.4 - 0.26 * lap - 0.03 * lay) / 0.6)
            show(o, (-4.6 + lap * 1.05, 0, 0.22 + lay * 0.36), (0.09 + 0.16 * ramp(t, SAME + 0.07 * n, SAME + 0.4 + 0.07 * n), 1, 0.0, 1 - g))
        lg = ease((t - self.a + 0.5) / 0.7)
        show(self.loopbox, (-4.6 + 1.5 * 1.05, -1.8, 0.3), (0.12 + 0.18 * ramp(t, SAME, SAME + 0.6), 1, 1.0, 1 - lg))
        for k, o in enumerate(self.cot):                             # 思维链：一个 token 一次完整前向
            row, col = divmod(k, 20)
            g = ease((t - CO + 0.3 - 0.015 * k) / 0.5)
            show(o, (4.0 + (col - 9.5) * 0.31, 0, 0.2 + row * 0.34), (0.09 + 0.20 * ramp(t, CTX + 0.02 * k, CTX + 0.3 + 0.02 * k), 1, 1.0, 1 - g))

    def tags(self, t):
        c = self.s.c
        SAME, CO, CTX, USE = c("kv", "一百九十二层一样多"), c("cot"), c("cot", "写进上下文"), c("both", "两样都用")
        return [
            (-3.03, -1.8, 1.2, T("循环 4 次：4 套 K/V", "4 loops: 4 sets of K/V"), -26, ramp(t, SAME + 0.4, SAME + 0.9), LIGHT),
            (-3.03, 0, 2.9, T("全存下来 = 192 层那么多", "keep them all = 192 layers' worth"), -26, ramp(t, SAME + 0.8, SAME + 1.3) * (1 - ramp(t, CTX + 0.8, CTX + 1.2)), LIGHT),
            (4.0, 0, 1.4, T("思维链：每个 token 一次完整前向", "CoT: a full forward pass per token"), -26, ramp(t, CTX + 0.3, CTX + 0.8), LIGHT),
            (0, 0, 3.8, T("两条路不冲突：Ouro 的推理版两样都用", "not in conflict: Ouro's reasoning models use both"), -27, ramp(t, USE + 0.3, USE + 0.8), LIGHT)]


# ── 小结 ───────────────────────────────────────────────────────────
class Recap(World):
    lights = SOFT

    def __init__(self, s):
        c = s.c
        super().__init__(s, "recap", s.end("both") + 0.6, s.ref_total)
        A, R1, R2, R3, E, INJ, WORSE, b = c("recap"), c("recap", "拿时间换参数"), c("recap", "增加的是知识操纵"), c("recap", "防坍缩"), c("exercise"), c("exercise", "重新加回隐状态"), c("exercise", "反而更差"), self.b
        end = s.end("exercise")
        self.cams = [
            (self.a, (-11.0, -11.2, 5.0), (-2.0, 0, 1.4), 32), (R1 + 0.6, (-4.4, -12.0, 5.4), (-0.6, 0, 1.4), 32), (R2 + 0.8, (0.8, -12.6, 5.2), (0.2, 0, 1.4), 32), (R3 + 0.8, (3.8, -12.2, 5.4), (0.8, 0, 1.4), 32),
            (E + 0.4, (-1.0, -13.6, 6.0), (0, 0, 1.5), 32), (INJ + 1.0, (-3.0, -12.8, 5.6), (-0.4, 0, 1.4), 32), (WORSE + 1.0, (1.6, -13.2, 5.8), (0.3, 0, 1.4), 32), (end + 0.6, (0.0, -14.0, 6.0), (0, 0, 1.5), 32), (b, (-1.0, -14.6, 6.2), (0, 0, 1.5), 32)]
        self.fstops = [(0, 8), (E, 14)]
        self.sfx = [(self.a, "whoosh", 0.14), (R1, "sink", 0.2), (R2, "boom", 0.25), (R3, "boom", 0.3), (E, "whoosh", 0.16), (INJ, "tick", 0.05), (WORSE, "sink", 0.3), (end - 0.2, "whoosh", 0.2)]
        self.end = end

    def build(self):
        self.stack = self.pool(4, (1.1, 0.4, 0.16), name="rs", line=0.010, notes=False)
        self.pair = self.pool(6, (0.28, 0.28, 0.4), name="rp", line=0.008, notes=False)
        self.guard = self.pool(4, (0.5, 0.42, 0.10), name="rg", line=0.008, notes=False)
        self.inject = self.pool(5, (0.16, 0.16, 0.16), name="ri", line=0.005, notes=False)

    def update(self, t):
        c = self.s.c
        A, R1, R2, R3, E, INJ, WORSE = c("recap"), c("recap", "拿时间换参数"), c("recap", "增加的是知识操纵"), c("recap", "防坍缩"), c("exercise"), c("exercise", "重新加回隐状态"), c("exercise", "反而更差")
        for i, o in enumerate(self.stack):                           # 左：时间换参数
            g = ease((t - self.a + 0.5 - 0.08 * i) / 0.7)
            wave = max(0.0, 1 - 3.0 * abs(((t - R1) * 0.42 % 1.0) - (i + 0.5) / 4)) * ramp(t, R1, R1 + 0.5)
            show(o, (-4.2, 0, 0.2 + i * 0.5), (0.09 + 0.26 * wave, 1, 1.0, 1 - g))
        for k, o in enumerate(self.pair):                            # 中：容量不变，操纵变强
            g = ease((t - self.a + 0.5 - 0.05 * k) / 0.7)
            mem = k < 3
            lit = ramp(t, R2 + 0.1 * k, R2 + 0.5 + 0.1 * k)
            hv = 1.1 if mem else 1.1 + 1.0 * lit
            show(o, (-0.5 + (k % 3) * 0.6 + (0 if mem else 2.3), 0, hv * 0.5), (0.09 + 0.22 * lit * (not mem), 1, 0.0 if mem else 1.0, 1 - g), scale=(1, 1, max(hv, 0.001)))
        for i, o in enumerate(self.guard):                           # 右：退出分布不塌
            g = ease((t - self.a + 0.5 - 0.05 * i) / 0.7)
            flat = ramp(t, R3, R3 + 0.7)
            hv = (0.45 + 1.7 * (i == 3)) * (1 - flat) + 0.95 * flat
            show(o, (5.4 + (i - 1.5) * 0.52, 0, hv * 0.5), (0.09 + 0.22 * flat, 1, 0.0 if flat < 0.4 else 1.0, 1 - g), scale=(1.3, 1.3, max(hv, 0.001)))
        for k, o in enumerate(self.inject):                          # 练习：把输入重新打回去
            g = ease((t - INJ + 0.2 - 0.06 * k) / 0.5)
            u = ((t * 0.7 + k / 5) % 1.0)
            show(o, (-4.2 - 1.2 * math.sin(math.pi * u), 0.0, 0.3 + 1.8 * u), (0.10 + 0.2 * math.sin(3 * t + k), 1, 0.0, max(1 - g, 1 - 4 * u * (1 - u))))

    def tags(self, t):
        c = self.s.c
        R1, R2, R3, INJ = c("recap", "拿时间换参数"), c("recap", "增加的是知识操纵"), c("recap", "防坍缩"), c("exercise", "重新加回隐状态")
        return [
            (-4.2, 0, 2.7, T("同一摞层多跑几遍", "run the same stack again"), -24, ramp(t, R1 + 0.4, R1 + 0.9) * (1 - ramp(t, INJ - 0.4, INJ)), LIGHT),
            (1.25, 0, 3.0, T("记忆不变 · 操纵变强", "memory flat · manipulation up"), -24, ramp(t, R2 + 0.4, R2 + 0.9) * (1 - ramp(t, INJ - 0.4, INJ)), LIGHT),
            (5.4, 0, 2.3, T("退出分布不塌", "the exit distribution stays spread"), -24, ramp(t, R3 + 0.4, R3 + 0.9) * (1 - ramp(t, INJ - 0.4, INJ)), LIGHT),
            (-4.2, 0, 3.4, T("练习：每一轮把输入重新打回去", "exercise: re-inject the input every pass"), -24, ramp(t, INJ + 0.3, INJ + 0.8), LIGHT)]


T = None


def film(lang):
    global T
    T = (lambda zh, en: zh) if lang == "zh" else (lambda zh, en: en)
    s = Story(EP, lang, LINES)
    c, e = s.c, s.end
    worlds = [Deep(s), Loop(s), Two(s), Gate(s), Collapse(s), Early(s), Kv(s), Recap(s)]
    end_card(worlds[-1], s.end("exercise"))
    B, M, G = "Semibold", "Medium", "Regular"
    cap = lambda text, at: (28, G, [(text, at)])
    X, Y = 0.06, 0.08
    big = lambda key, end, *rows: (c(key), end, X, Y, LIGHT, list(rows))
    src = T("Ouro，arXiv 2510.25741", "Ouro, arXiv 2510.25741")
    nb = lambda n: T(f"模拟，Notebook 第 {n} 节", f"Simulation, notebook section {n}")
    texts = [
        (1.2, c("half") - 0.5, 0.07, 0.36, INK, [(34, M, [(T("前沿模型拆解  ·  第八集", "Frontier LLMs, Dissected  ·  Episode 8"), 1.4)]), (T(112, 92), B, [(T("循环", "Looped"), c("title", "循环 Transformer"))]), (T(112, 92), B, [("Transformer", c("title", "循环 Transformer") + 0.6)])]),
        (c("half") + 1.0, c("depth") - 0.05, X, Y, INK, [(72, B, [(T("查出来的东西，怎么用", "What the model does with what it looked up"), c("half", "这一集管另一半"))])]),
        big("depth", c("buy") - 0.05, (72, B, [(T("用知识需要深度", "Using knowledge takes depth"), c("depth"))]), cap(T("三步的推理，要三层接力", "three steps of thought need three layers"), c("depth", "三层接力"))),
        big("buy", c("ask1") - 0.05, (72, B, [(T("深度是用参数买的", "Depth is bought with parameters"), c("buy", "十层的权重"))])),
        big("ask1", e("ask1") + 0.4, (72, B, [(T("能不能只付一层的参数？", "Can you pay for just one stack of weights?"), c("ask1", "十层的深度"))])),
        big("yes", c("loop") - 0.05, (72, B, [(T("把同一摞层，跑几遍", "Run the same stack several times"), c("yes", "跑几遍"))])),
        big("loop", c("share") - 0.05, (72, B, [(T("输出再喂回同一摞层", "The output goes straight back in"), c("loop", "再喂回"))])),
        big("share", c("ouro") - 0.05, (72, B, [(T("48 层 × 4 轮 = 192 层的深度", "48 layers × 4 passes = 192 layers of depth"), c("share", "一百九十二层"))])),
        big("ouro", c("bench") - 0.05, (72, B, [("Ouro", c("ouro")), (T("：ByteDance Seed，已开源", ": ByteDance Seed, open weights"), c("ouro", "七点七万亿"))]), cap(T(src + " §4", src + " §4"), c("ouro", "七点七万亿") + 0.4)),
        big("bench", e("bench") + 0.4, (72, B, [(T("1.4B 追平 4B，2.6B 超过 8B", "1.4B ties 4B; 2.6B beats 8B"), c("bench", "追平了四 B"))]), cap(T(src + " §5.1", src + " §5.1"), c("bench", "九十点八五"))),
        big("what", c("more") - 0.05, (72, B, [(T("它到底哪里变强了？", "What exactly got better?"), c("what", "哪里变强"))])),
        big("more", c("better") - 0.05, (72, B, [(T("是记得更多？", "Does it remember more?"), c("more", "更多事实"))])),
        big("better", c("two") - 0.05, (72, B, [(T("还是更会用？", "Or does it use what it knows better?"), c("better", "组合得更好"))])),
        big("two", c("mem1") - 0.05, (72, B, [(T("两个最小的任务", "Two minimal tasks"), c("two", "两个最小的任务"))]), cap(nb(T("3、4", "3 and 4")), c("two", "两个最小的任务") + 0.4)),
        big("mem1", c("mem2") - 0.05, (72, B, [(T("记忆：2500 条随机事实", "Memory: 2500 random facts"), c("mem1", "只能硬背"))])),
        big("mem2", c("mem3") - 0.05, (72, B, [(T("同参数循环四遍：71% → 62%", "Same parameters, four loops: 71% → 62%"), c("mem2", "掉到六成二"))])),
        big("mem3", c("man1") - 0.05, (72, B, [(T("参数翻四倍才涨。记忆只认参数", "Only more parameters help. Memory answers to parameters"), c("mem3", "只认参数"))])),
        big("man1", c("man2") - 0.05, (72, B, [(T("操纵：把三条规则串 8 次", "Manipulation: chain three rules eight times"), c("man1", "串八次"))])),
        big("man2", c("paper") - 0.05, (72, B, [(T("同参数循环四遍：69% → 91%", "Same parameters, four loops: 69% → 91%"), c("man2", "跳到九成一"))])),
        big("paper", e("paper") + 0.4, (72, B, [(T("容量不变，操纵变强", "Capacity unchanged, manipulation stronger"), c("paper", "两 bit 每参数"))]), cap(T(src + " §6.1 / §6.2", src + " §6.1 / §6.2"), c("paper", "知识组合起来"))),
        big("howmany", c("learn") - 0.05, (72, B, [(T("循环几次才够？", "How many loops are enough?"), c("howmany", "几次才够"))])),
        big("learn", c("gate") - 0.05, (72, B, [(T("让模型自己学", "Let the model learn it"), c("learn", "自己学"))])),
        big("gate", e("gate") + 0.4, (72, B, [(T("每一轮挂一个退出门 λ", "An exit gate λ on every pass"), c("gate", "再转一圈"))])),
        big("trap", c("push") - 0.05, (72, B, [(T("但这里有个陷阱", "But there is a trap"), c("trap", "有个陷阱"))])),
        big("push", c("feedback") - 0.05, (72, B, [(T("深的一步损失更低 → 概率往深处跑", "Deeper steps have lower loss, so mass moves deeper"), c("push", "往深处推"))])),
        big("feedback", c("noreg") - 0.05, (72, B, [(T("正反馈：自适应退化成固定深度", "A feedback loop: adaptive collapses into fixed"), c("feedback", "固定深度"))])),
        big("noreg", c("fix") - 0.05, (72, B, [(T("拿掉熵项：73% 压在最深一步", "Entropy term removed: 73% on the deepest step"), c("noreg", "七成三"))]), cap(nb(5), c("noreg", "七成三") + 0.4)),
        big("fix", e("fix") + 0.4, (72, B, [(T("均匀先验下的熵正则", "An entropy regularizer under a uniform prior"), c("fix", "加一个熵正则"))]), (40, M, [(T("最深一步只剩 29%", "the deepest step holds only 29%"), c("fix", "只占两成九"))])),
        big("thresh", c("sweep") - 0.05, (72, B, [(T("累计退出概率越过阈值就停", "Stop once the cumulative exit probability crosses q"), c("thresh", "越过它就停"))])),
        big("sweep", c("plain") - 0.05, (72, B, [(T("1.77 圈拿到 91.9%，跑满是 92.1%", "1.77 passes gives 91.9%; all four gives 92.1%"), c("sweep", "一点七七圈"))]), cap(nb(7), c("sweep", "一点七七圈") + 0.4)),
        big("plain", c("early") - 0.05, (72, B, [(T("循环省的是参数，不是算力", "Looping saves parameters, not computation"), c("plain", "不是算力"))])),
        big("early", e("early") + 0.4, (72, B, [(T("真正省算力的是早退", "The compute savings come from exiting early"), c("early", "真正省算力的是早退"))])),
        big("kv", c("cot") - 0.05, (72, B, [(T("KV cache 跟着圈数涨", "The KV cache grows with the loop count"), c("kv", "一百九十二层一样多"))])),
        big("cot", c("both") - 0.05, (72, B, [(T("循环一步 = 一次前向；CoT 一个 token = 一次前向", "One loop = one forward pass. One CoT token = one too"), c("cot", "写进上下文"))])),
        big("both", e("both") + 0.4, (72, B, [(T("两条路不冲突", "The two are not in conflict"), c("both", "两样都用"))])),
        big("recap", c("exercise") - 0.05, (60, B, [(T("时间换参数 ", "Time for parameters "), c("recap", "拿时间换参数")), (T("· 容量不变，操纵变强 ", "· capacity flat, manipulation up "), c("recap", "增加的是知识操纵")), (T("· 防止退出分布坍缩", "· keep the exits from collapsing"), c("recap", "防坍缩"))])),
        big("exercise", e("exercise") - 0.1, (60, B, [(T("练习：每一轮把输入重新加回去", "Exercise: re-inject the input on every pass"), c("exercise", "重新加回隐状态"))]), (40, M, [(T("我们试出来是更差的，你能不能翻过来？", "It came out worse for us. Can you turn that around?"), c("exercise", "反而更差"))])),
        (e("exercise") + 1.4, s.ref_total + 2, 0.07, 0.38, INK, [(34, M, [(T("下一集", "Next"), e("exercise") + 1.5)]), (T(100, 88), B, [("Muon", e("exercise") + 1.7)]), (T(100, 88), B, [(T("优化器", "Optimizer"), e("exercise") + 1.9)])]),
    ]
    return s, worlds, texts
