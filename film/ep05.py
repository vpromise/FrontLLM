"""第 5 集《残差连接革命》。贯穿全集的例子：一条从下往上的残差流，每层往里丢一块砖。"""
import json
import math

import numpy as np

import stage as S
from stage import ease, ramp
from story import ROOT, Story
from world import INK, LIGHT, Ring, Tube, World, clamp, pop, show, end_card

EP = "ep05-residual-revolution"
R = json.loads((ROOT / EP / "results.json").read_text())
LINES = [
    ("title", "欢迎收看", 0.7, [("第五集", "This is episode"), ("残差连接", "Residuals")]),
    ("born", "二零一五年", 0.5, [("一根跳过去", "a line that"), ("让深层网络", "made deep"), ("十年过去", "Ten years"), ("它几乎没变", "it has barely")]),
    ("three", "今年", 1.1, [("三家几乎", "three labs")]),
    ("sum", "先看它出了", 0.6, [("每一层都往", "Every layer adds"), ("系数全是一", "every coefficient")]),
    ("norm", "可每层读到的", 0.6, [("它只看得见", "It sees the")]),
    ("grow", "流越攒越长", 0.6, [("六十层之后", "After sixty"), ("只剩一成三", "is down to")]),
    ("loud", "深层要被听见", 1.1, [("就得喊得", "must shout"), ("Kimi 把这个", "Kimi calls")]),
    ("wide", "第一种改法", 0.6, [("原来层与层", "Instead of one"), ("现在传四个", "pass four")]),
    ("turn", "读的时候全读", 0.6, [("写的时候", "but write into")]),
    ("keep", "每条只攒", 0.6, [("同样是六十层", "At layer sixty"), ("还剩四成七", "still holds")]),
    ("cheap", "没有多一次", 1.1, [("只是多搬了", "Just more data")]),
    ("learn", "那读和写", 0.6, [("Hyper-Connections", "Hyper-Connections")]),
    ("mix", "问题出在", 0.6, [("它在每一层", "It re-mixes")]),
    ("one", "单看一层", 0.6, [("可六十层", "But sixty layers")]),
    ("boom", "每层多偏", 0.7, [("到最后就是", "becomes hundreds"), ("训练到一万", "Twelve thousand")]),
    ("pin", "DeepSeek 的修法", 0.6, [("是把那个矩阵", "is to pin")]),
    ("doubly", "按在双随机", 0.6, [("每一行加起来", "every row"), ("每一列加起来", "and every column")]),
    ("norm1", "这样它的谱范数", 0.6, [("这一步就放不大", "so one step"), ("而且相乘之后", "And products")]),
    ("sink", "怎么按", 0.6, [("轮流按行", "normalize by row"), ("二十次之后", "After twenty")]),
    ("back", "于是复合增益", 0.6, [("回到一点六", "to one point six"), ("小了三个", "Three orders")]),
    ("mhc", "这就是 mHC", 1.1, [("平均分从", "the average score"), ("到五十七点六", "to fifty-seven")]),
    ("dual", "Kimi 的想法", 0.6, [("他们看到", "They saw")]),
    ("time", "时间方向上", 0.6, [("而是用注意力", "We use attention")]),
    ("depth", "深度方向上呢", 0.6, [("还在等权累加", "We still accumulate"), ("那不就是", "Isn't that")]),
    ("query", "于是每一层", 0.6, [("对前面所有层", "run a softmax"), ("自己决定读谁", "and let it")]),
    ("map", "学出来的权重图", 1.1, [("词嵌入那一列", "the embedding column"), ("还有几处亮点", "and a few bright")]),
    ("block", "代价是要把", 0.6, [("办法是分块", "The fix is blocks")]),
    ("io", "每层每个 token", 0.6, [("mHC 三十四份", "thirty-four for"), ("分块之后", "and just five")]),
    ("gain", "同样的算力", 1.1, [("损失相当于", "the loss matches")]),
    ("qwen", "Qwen 做了", 0.6, [("加宽照做", "Widen, yes"), ("但把力气", "but spend")]),
    ("read", "读细化到", 0.6, [("写还是每条", "the write stays"), ("干脆去掉", "is dropped")]),
    ("warn", "他们的消融", 1.0, [("把读稀疏化", "sparsifying the"), ("后训练才露出", "and the damage")]),
    ("recap", "记住三件事", 0.6, [("残差流是会", "The residual stream"), ("加宽很便宜", "Widening is cheap"), ("读比写重要", "The read matters")]),
    ("exercise", "给你留一道", 3.8, [("把 Sinkhorn", "Drop the Sinkhorn"), ("看看六十层", "and see how")]),
]
gauss = lambda x: math.exp(-x * x)
rnd = np.random.default_rng(11)
SOFT = (("key", (-9, -16, 17), (0, 0, 0), (9, 3), 2600, "#DDE6FF", 0.25), ("rim", (10, 22, 9), (0, 2, 0), (16, 1.6), 1500, "#9DB8FF", 0.0), ("kick", (-22, 8, 6), (0, 0, 1), (8, 1.2), 1100, "#FFC9A0", 0.0))


# ── 开场：一根跳过去的连线 ───────────────────────────────────────────
class Born(World):
    dark_at_start = False
    N = 24
    P = 0.62

    def __init__(self, s):
        c = s.c
        super().__init__(s, "born", 0.0, s.end("three") + 0.6)
        A, SKIP, DEEP, TEN, SAME, T3, b = c("born"), c("born", "一根跳过去"), c("born", "让深层网络"), c("born", "十年过去"), c("born", "它几乎没变"), c("three"), self.b
        self.real = [(DEEP - 0.2, DEEP + 1.9, True)]
        self.cams = [
            (0.0, (0.0, -1.0, 26.0), (0.0, 0, 0), 40), (A - 0.3, (0.2, -1.2, 25.0), (0.2, 0, 0), 40), (A + 1.4, (-7.4, -13.0, 5.6), (-0.6, 0, 3.4), 34), (SKIP + 1.0, (-5.0, -12.6, 6.4), (0.0, 0, 4.2), 34),
            (DEEP + 1.2, (2.2, -14.0, 7.6), (0.4, 0, 4.6), 33), (TEN + 0.8, (5.0, -13.4, 6.8), (0.6, 0, 4.4), 33), (SAME + 1.0, (-1.0, -15.0, 7.2), (0, 0, 4.6), 33), (T3 + 0.6, (-4.0, -16.0, 7.0), (0, 0, 4.4), 33), (b, (-5.4, -15.6, 6.8), (0, 0, 4.4), 33)]
        self.fstops = [(0, 30), (A + 1, 9), (TEN, 13)]
        self.sfx = [*[(0.5 + 0.03 * k, "tick", 0.02) for k in range(0, 24, 2)], (A - 0.3, "whoosh", 0.18), (SKIP, "whoosh", 0.25), (SKIP + 0.9, "boom", 0.3), (DEEP, "boom", 0.28), (TEN, "scan", 0.09), (T3, "whoosh", 0.2)]

    def z(self, i):
        return 0.35 + i * self.P

    def build(self):
        self.bricks = self.pool(self.N, (0.86, 0.5, 0.24), name="brick", line=0.016)
        white = S.glow_material("skipline", "#FFFFFF", 2.2)
        self.skip = Tube(self, [(1.26, 0, self.z(3)), (3.1, 0, self.z(3)), (3.1, 0, self.z(7)), (1.26, 0, self.z(7))], 0.045, white)

    def update(self, t):
        c = self.s.c
        A, SKIP, DEEP, TEN, SAME, T3 = c("born"), c("born", "一根跳过去"), c("born", "让深层网络"), c("born", "十年过去"), c("born", "它几乎没变"), c("three")
        for i, o in enumerate(self.bricks):
            g = ease((t - 0.4 - 0.02 * i) / 0.7)
            up = ease((t - A + 0.2 - 0.05 * i) / 1.1)
            deep = ramp(t, DEEP - 0.1 + 0.04 * i, DEEP + 0.4 + 0.04 * i)          # 一层层亮上去
            age = 0.22 * gauss((t - TEN - 0.4 - 0.03 * i) / 0.25)                  # 十年：一道光扫过
            b = 0.14 + 0.26 * deep * (1 - 0.4 * ramp(t, SAME, SAME + 0.6)) + age
            x = (i % 6 - 2.5) * 1.9 * (1 - up)
            y = (i // 6 - 1.5) * 1.3 * (1 - up)
            show(o, (x, y, self.z(i) * up + 0.3 * (1 - up)), (b, self.realness(x, y), 0.0, 1 - min(1, 2.2 * g)), (0, 0, 0.5 * (1 - up)))
        self.skip.set(ramp(t, SKIP - 0.2, SKIP + 0.8), 0.9, 1 - ramp(t, SKIP - 0.3, SKIP - 0.1))

    def tags(self, t):
        c = self.s.c
        SKIP, T3 = c("born", "一根跳过去"), c("three")
        return [(3.1, 0, self.z(5) + 0.1, T("跳过去", "skip"), "L30", ramp(t, SKIP + 0.5, SKIP + 0.9) * (1 - ramp(t, T3 - 0.3, T3)), LIGHT)]


# ── 稀释：等权累加，越攒越长 ─────────────────────────────────────────
class Dilute(World):
    N = 60
    lights = SOFT

    def __init__(self, s):
        c = s.c
        super().__init__(s, "dilute", s.end("three") + 0.6, s.end("loud") + 0.7)
        A, ONE, NM, ONLY, GR, SIX, LEFT, LOUD, SH, DIL, b = c("sum"), c("sum", "系数全是一"), c("norm"), c("norm", "它只看得见"), c("grow"), c("grow", "六十层之后"), c("grow", "只剩一成三"), c("loud"), c("loud", "就得喊得"), c("loud", "Kimi 把这个"), self.b
        self.cams = [
            (self.a, (-12.0, -11.0, 3.6), (-3.0, 0, 3.0), 32), (ONE + 0.6, (-7.0, -12.6, 5.0), (-1.0, 0, 3.6), 32), (NM + 0.6, (-2.6, -13.4, 5.6), (0.2, 0, 4.0), 32), (ONLY + 1.0, (1.6, -12.6, 5.2), (0.6, 0, 3.8), 32),
            (GR + 0.6, (3.0, -17.0, 8.0), (0.4, 0, 5.4), 32), (SIX + 0.8, (0.0, -19.0, 9.4), (0, 0, 6.2), 32), (LEFT + 0.8, (-3.4, -18.0, 8.6), (-0.4, 0, 5.8), 32), (SH + 1.0, (2.4, -17.4, 8.2), (0.4, 0, 5.6), 32), (DIL + 0.8, (-1.6, -18.6, 9.0), (0, 0, 6.0), 32), (b, (-3.0, -18.2, 8.8), (0, 0, 5.8), 32)]
        self.fstops = [(0, 7), (GR, 15)]
        self.sfx = [(self.a, "whoosh", 0.14), *[(A + 0.3 + 0.05 * k, "tick", 0.025) for k in range(12)], (ONE, "boom", 0.25), (NM, "scan", 0.09), (GR, "whoosh", 0.2), *[(GR + 0.4 + 0.02 * k, "tick", 0.015) for k in range(40)], (SIX, "boom", 0.35), (LEFT, "sink", 0.22), (SH, "boom", 0.3), (DIL, "whoosh", 0.16)]
        self.share = R["dilute"]["share"]
        self.norms = R["dilute"]["norms"]

    U = 0.145                                                      # 每一份的高度

    def build(self):
        self.slabs = self.pool(self.N, (1.15, 0.72, self.U / 2), name="slab", line=0.012, notes=False)
        self.first = self.pool(1, (1.22, 0.78, self.U / 2 + 0.01), name="first", line=0.014, notes=False)[0]
        self.lens = self.pool(1, (1.5, 0.06, 0.95), name="lens", line=0.02, notes=False)[0]

    def update(self, t):
        c = self.s.c
        A, ONE, NM, ONLY, GR, SIX, LEFT, SH = c("sum"), c("sum", "系数全是一"), c("norm"), c("norm", "它只看得见"), c("grow"), c("grow", "六十层之后"), c("grow", "只剩一成三"), c("loud", "就得喊得")
        for i, o in enumerate(self.slabs):
            early = i < 12
            a = (A + 0.3 + 0.10 * i) if early else (GR + 0.4 + 0.02 * i)           # 先慢慢摞 12 层，再快速摞到 60
            g = ease((t - a) / (0.5 if early else 0.3))
            loud = 0.45 * ramp(t, SH - 0.1 + 0.012 * i, SH + 0.3 + 0.012 * i) * (i / self.N) ** 2
            b = 0.13 + 0.22 * ramp(t, ONE - 0.1, ONE + 0.5) * (1 - 0.5 * ramp(t, GR, GR + 0.6)) + loud
            s = 1 + 0.5 * loud
            show(o, (0, 0, self.U * (i + 0.5) * g), (b, 1, 0, 1 - g), scale=(s, s, max(g, 0.001)))
        g0 = ease((t - A - 0.2) / 0.5)
        dim = ramp(t, LEFT - 0.2, LEFT + 0.5)
        show(self.first, (0, 0, self.U * 0.5 * g0), (0.22 + 0.42 * ramp(t, LEFT - 0.3, LEFT + 0.2) + 0.2 * gauss((t - SIX - 0.4) / 0.3), 1, 1, 1 - g0), scale=(1, 1, max(g0, 0.001)))
        v = ramp(t, NM - 0.2, NM + 0.4) * (1 - ramp(t, GR - 0.4, GR))
        h = self.U * 12
        show(self.lens, (0, 0, h + 0.95 + 0.25 * math.sin(1.6 * t)), (0.30 + 0.25 * ramp(t, ONLY, ONLY + 0.5), 1, 0.5, 1 - v))

    def tags(self, t):
        c = self.s.c
        NM, GR, SIX, LEFT, DIL = c("norm"), c("grow"), c("grow", "六十层之后"), c("grow", "只剩一成三"), c("loud", "Kimi 把这个")
        sh = self.share[-1]
        return [(1.5, 0, self.U * 12 + 1.0, T("只看方向，不看长度", "direction only, not length"), -28, ramp(t, NM + 0.4, NM + 0.8) * (1 - ramp(t, GR - 0.4, GR)), LIGHT),
                (1.6, 0, self.U * self.N + 0.5, T(f"{self.N} 层", f"{self.N} layers"), -40, ramp(t, SIX, SIX + 0.4) * (1 - ramp(t, DIL - 0.3, DIL)), LIGHT),
                (1.6, 0, self.U * 1.2, T(f"第 1 层只剩 {sh:.0%}", f"layer 1: {sh:.0%} left"), -34, ramp(t, LEFT + 0.2, LEFT + 0.6) * (1 - ramp(t, DIL - 0.3, DIL)), LIGHT),
                (0, 0, -0.5, T("稀释", "dilution"), -44, ramp(t, DIL + 0.4, DIL + 0.8), LIGHT)]


# ── 加宽：一条变四条 ─────────────────────────────────────────────────
class Widen(World):
    N, NR = 60, 4
    U = 0.145
    XS = (-2.7, -0.9, 0.9, 2.7)
    lights = SOFT

    def __init__(self, s):
        c = s.c
        super().__init__(s, "widen", s.end("loud") + 0.7, s.end("cheap") + 0.7)
        A, ONE, FOUR, RD, WR, EACH, SIX, HOLD, CH, MOVE, b = c("wide"), c("wide", "原来层与层"), c("wide", "现在传四个"), c("turn"), c("turn", "写的时候"), c("keep"), c("keep", "同样是六十层"), c("keep", "还剩四成七"), c("cheap"), c("cheap", "只是多搬了"), self.b
        self.cams = [
            (self.a, (-11.0, -11.0, 3.2), (-2.6, 0, 2.6), 32), (ONE + 0.6, (-5.4, -11.0, 4.0), (-0.6, 0, 3.0), 32), (FOUR + 0.6, (0.0, -13.6, 5.0), (0, 0, 3.4), 32), (RD + 0.8, (-3.6, -12.0, 4.4), (-0.4, 0, 3.2), 32), (WR + 1.0, (3.2, -12.4, 4.6), (0.4, 0, 3.2), 32),
            (EACH + 0.8, (1.0, -17.0, 7.4), (0, 0, 5.0), 32), (SIX + 1.0, (-2.0, -19.4, 9.0), (0, 0, 6.0), 32), (HOLD + 1.0, (2.6, -18.4, 8.4), (0.2, 0, 5.6), 32), (CH + 0.8, (-3.4, -17.0, 7.6), (-0.2, 0, 5.0), 32), (b, (-1.0, -18.0, 8.0), (0, 0, 5.2), 32)]
        self.fstops = [(0, 7), (EACH, 15)]
        self.sfx = [(self.a, "whoosh", 0.14), (FOUR, "boom", 0.3), *[(RD + 0.2 + 0.1 * k, "tick", 0.03) for k in range(8)], (WR, "whoosh", 0.16), *[(EACH + 0.3 + 0.02 * k, "tick", 0.015) for k in range(40)], (SIX, "boom", 0.3), (HOLD, "boom", 0.35), (MOVE, "whoosh", 0.2)]
        self.share4 = R["width"]["4"][-1]

    def build(self):
        self.slabs = [self.pool(self.N // self.NR + 1, (0.52, 0.52, self.U / 2), name=f"w{k}", line=0.012, notes=False) for k in range(self.NR)]
        self.first = [self.pool(1, (0.56, 0.56, self.U / 2 + 0.01), name=f"f{k}", line=0.014, notes=False)[0] for k in range(self.NR)]
        white = S.glow_material("readline", "#FFFFFF", 1.8)
        self.reads = [Tube(self, [(x, 0, 0.1), (x, -1.5, 0.1), (0, -1.5, 0.1)], 0.028, white) for x in self.XS]

    def update(self, t):
        c = self.s.c
        A, ONE, FOUR, RD, WR, EACH, SIX, HOLD, MOVE = c("wide"), c("wide", "原来层与层"), c("wide", "现在传四个"), c("turn"), c("turn", "写的时候"), c("keep"), c("keep", "同样是六十层"), c("keep", "还剩四成七"), c("cheap", "只是多搬了")
        split = ease((t - FOUR + 0.2) / 1.0)                        # 一条裂成四条
        for k in range(self.NR):
            x = self.XS[k] * split
            for i, o in enumerate(self.slabs[k]):
                n = i * self.NR + k                                 # 轮流写：第 n 层写进第 n%NR 条
                if n >= self.N:
                    show(o, (0, 0, 0), (0, 1, 1, 1)); continue
                g = ease((t - self.a + 0.4 - 0.004 * n) / 0.6)      # 承接上一幕：一开场整摞就在
                hit = 0.5 * gauss((t - WR - 0.3 - 0.06 * n) / 0.16) * (WR - 0.5 < t < EACH)   # 轮流写：一下一下点亮
                scan = 0.42 * gauss((t - EACH - 0.3 - 0.022 * n) / 0.22) * (EACH - 0.4 < t < SIX + 1.0)
                sc = 1 - 0.55 * (1 - split)
                hue = 0.0 if t < FOUR else 1.0                      # 裂开之后变成"改进态"
                show(o, (x, 0, self.U * (i + 0.5) * g * self.NR), (0.13 + 0.18 * ramp(t, WR, WR + 0.5) + hit + scan, 1, hue, 1 - g), scale=(sc, sc, max(g * self.NR, 0.001)))
            g0 = ease((t - self.a + 0.4) / 0.6)
            keep = ramp(t, HOLD - 0.3, HOLD + 0.3)
            sc = 1 - 0.55 * (1 - split)
            show(self.first[k], (x, 0, self.U * 0.5 * g0 * self.NR), (0.24 + 0.40 * keep, 1, 1.0 if t > FOUR else 0.0, 1 - g0), scale=(sc, sc, max(g0 * self.NR, 0.001)))
        for k, tube in enumerate(self.reads):
            q = ramp(t, RD - 0.2 + 0.10 * k, RD + 0.5 + 0.10 * k) * (1 - ramp(t, EACH - 0.4, EACH))
            tube.set(q, 0.8, 1 - q)

    def tags(self, t):
        c = self.s.c
        FOUR, RD, WR, HOLD, MOVE = c("wide", "现在传四个"), c("turn"), c("turn", "写的时候"), c("keep", "还剩四成七"), c("cheap", "只是多搬了")
        off = 1 - ramp(t, c("keep") - 0.3, c("keep"))
        return [(0, -1.9, -0.05, T("读：四条全读", "read: all four"), -28, ramp(t, RD + 0.3, RD + 0.7) * off, LIGHT),
                (self.XS[-1] + 0.9, 0, self.U * 10, T("写：轮流写一条", "write: one at a time"), "L28", ramp(t, WR + 0.3, WR + 0.7) * off, LIGHT),
                (self.XS[-1] + 0.9, 0, self.U * 2.4, T(f"第 1 层还剩 {self.share4:.0%}", f"layer 1: {self.share4:.0%} left"), "L34", ramp(t, HOLD + 0.2, HOLD + 0.6) * (1 - ramp(t, MOVE - 0.3, MOVE)), LIGHT)]


# ── 连乘爆炸 ─────────────────────────────────────────────────────────
class Blow(World):
    N = 60
    lights = SOFT

    def __init__(self, s):
        c = s.c
        super().__init__(s, "blow", s.end("cheap") + 0.7, s.end("boom") + 0.7)
        A, HC, MIX, EVERY, ONE, SIXTY, BM, LAST, SPIKE, b = c("learn"), c("learn", "Hyper-Connections"), c("mix"), c("mix", "它在每一层"), c("one"), c("one", "可六十层"), c("boom"), c("boom", "到最后就是"), c("boom", "训练到一万"), self.b
        self.cams = [
            (self.a, (-11.0, -10.0, 4.0), (-2.4, 0, 2.0), 32), (HC + 0.6, (-5.0, -11.0, 4.6), (-0.6, 0, 2.4), 32), (MIX + 0.6, (0.4, -10.0, 4.2), (0.2, 0, 2.2), 32), (EVERY + 1.0, (3.4, -11.4, 4.8), (0.6, 0, 2.4), 32),
            (ONE + 0.6, (-2.0, -9.6, 3.8), (-0.2, 0, 2.0), 32), (SIXTY + 0.8, (-4.0, -16.0, 7.0), (-0.6, 0, 3.6), 32), (BM + 0.8, (1.0, -21.0, 10.0), (0, 0, 5.4), 32), (LAST + 1.2, (3.0, -24.0, 12.0), (0, 0, 6.4), 32), (SPIKE + 1.0, (-2.0, -22.0, 10.6), (0, 0, 5.8), 32), (b, (-4.0, -21.0, 10.0), (0, 0, 5.4), 32)]
        self.fstops = [(0, 7), (SIXTY, 15)]
        self.sfx = [(self.a, "whoosh", 0.14), (HC, "boom", 0.25), *[(EVERY + 0.1 * k, "tick", 0.03) for k in range(10)], (ONE, "boom", 0.2), *[(SIXTY + 0.3 + 0.022 * k, "tick", 0.02) for k in range(45)], (LAST, "boom", 0.45), (SPIKE, "sink", 0.3), (SPIKE + 0.7, "boom", 0.4)]
        g = R["gain"]["0.2"]["HC"]["curve"]
        self.curve = [math.log10(max(v, 1.0)) for v in g]
        self.top = max(self.curve)

    H = 7.4

    def build(self):
        self.cells = self.pool(16, (0.30, 0.30, 0.06), name="cell", line=0.014, notes=False)
        self.cols = self.pool(self.N, (0.11, 0.30, 0.06), name="gcol", line=0.010, notes=False)
        self.loss = self.pool(40, (0.07, 0.07, 0.07), name="loss", line=0.008, notes=False)

    def update(self, t):
        c = self.s.c
        A, HC, MIX, EVERY, ONE, SIXTY, LAST, SPIKE = c("learn"), c("learn", "Hyper-Connections"), c("mix"), c("mix", "它在每一层"), c("one"), c("one", "可六十层"), c("boom", "到最后就是"), c("boom", "训练到一万")
        off = ramp(t, SIXTY - 0.4, SIXTY + 0.2)
        for n, o in enumerate(self.cells):                          # 4×4 的混合矩阵
            i, j = n % 4, n // 4
            g = ease((t - self.a + 0.4 - 0.02 * n) / 0.6)
            churn = 0.45 * abs(math.sin(2.2 * t + 1.7 * n)) * ramp(t, EVERY - 0.2, EVERY + 0.3)
            show(o, ((i - 1.5) * 0.74, (j - 1.5) * 0.74, 1.9 + 0.5 * churn), (0.12 + 0.12 * ramp(t, HC, HC + 0.5) + 0.26 * ramp(t, MIX, MIX + 0.5) + churn, 1, 0, max(1 - g, off)))
        for n, o in enumerate(self.cols):                           # 增益曲线：对数高度
            g = ease((t - SIXTY - 0.3 - 0.022 * n) / 0.35)
            h = self.curve[n] / self.top * self.H
            hot = n > self.N * 0.7
            show(o, ((n - (self.N - 1) / 2) * 0.33, 0, h * g / 2), (0.16 + 0.38 * hot * ramp(t, LAST - 0.2, LAST + 0.4), 1, 0.0 if hot and t > LAST else 1.0, 1 - g), scale=(1, 1, max(h * g / 0.12, 0.001)))
        for n, o in enumerate(self.loss):                           # 训练损失：末尾飙起来
            q = n / (len(self.loss) - 1)
            g = ease((t - SPIKE + 0.3 - 0.02 * n) / 0.4)
            y = 1.0 - 0.55 * q + (2.6 * (q - 0.72) ** 2 * 14 if q > 0.72 else 0)
            show(o, ((q - 0.5) * 11.0, 4.6, 0.3 + y * 0.9), (0.22 + 0.5 * (q > 0.72) * ramp(t, SPIKE + 0.5, SPIKE + 0.9), 1, 0.0 if q > 0.72 else 1.0, 1 - g))

    def tags(self, t):
        c = self.s.c
        MIX, ONE, LAST, SPIKE = c("mix"), c("one"), c("boom", "到最后就是"), c("boom", "训练到一万")
        off = 1 - ramp(t, c("one", "可六十层") - 0.3, c("one", "可六十层"))
        big = R["gain"]["0.2"]["HC"]["fwd_max"]
        return [(0, 0, 3.6, T("每层重新搅拌一次", "re-mixed at every layer"), -30, ramp(t, MIX + 0.4, MIX + 0.8) * off, LIGHT),
                (0, 0, 2.9, T("单层：×1.2", "one layer: ×1.2"), -34, ramp(t, ONE + 0.3, ONE + 0.7) * off, LIGHT),
                (9.6, 0, self.H + 0.6, T(f"连乘 60 层：×{big:,.0f}", f"60 layers: ×{big:,.0f}"), "R36", ramp(t, LAST + 0.3, LAST + 0.7), LIGHT),
                (5.6, 4.6, 3.4, T("训练崩了", "training broke"), "L32", ramp(t, SPIKE + 0.8, SPIKE + 1.2), LIGHT)]


# ── 双随机：Sinkhorn ─────────────────────────────────────────────────
class Pin(World):
    lights = SOFT
    P = 0.92

    def __init__(self, s):
        c = s.c
        super().__init__(s, "pin", s.end("boom") + 0.7, s.end("mhc") + 0.7)
        A, PIN, DB, ROW, COL, SP, PROD, SK, TURN, TW, BK, SIX, MH, SC, b = c("pin"), c("pin", "是把那个矩阵"), c("doubly"), c("doubly", "每一行加起来"), c("doubly", "每一列加起来"), c("norm1"), c("norm1", "而且相乘之后"), c("sink"), c("sink", "轮流按行"), c("sink", "二十次之后"), c("back"), c("back", "小了三个"), c("mhc"), c("mhc", "平均分从"), self.b
        self.cams = [
            (self.a, (-10.0, -10.0, 5.0), (-2.0, 0, 1.6), 32), (PIN + 0.8, (-4.0, -9.0, 5.4), (0, 0, 1.8), 32), (DB + 0.6, (0.0, -9.6, 6.6), (0, 0, 1.8), 32), (ROW + 0.6, (-2.6, -8.4, 6.0), (-0.3, 0, 1.7), 32), (COL + 0.8, (2.6, -8.6, 6.2), (0.3, 0, 1.7), 32),
            (SP + 0.6, (-1.0, -10.6, 5.6), (0, 0, 2.0), 32), (SK + 0.6, (-3.0, -9.0, 6.4), (-0.2, 0, 1.8), 32), (TW + 1.0, (1.6, -9.4, 6.6), (0.2, 0, 1.8), 32), (BK + 0.8, (-1.0, -16.0, 8.0), (0, 0, 3.4), 32), (MH + 0.8, (0.6, -17.6, 8.6), (0, 0, 3.8), 32), (b, (-2.4, -17.0, 8.4), (0, 0, 3.6), 32)]
        self.fstops = [(0, 7), (BK, 15)]
        self.sfx = [(self.a, "whoosh", 0.14), (PIN, "boom", 0.3), (ROW, "whoosh", 0.16), (COL, "whoosh", 0.16), (SP, "boom", 0.22), *[(TURN + 0.12 * k, "tick", 0.035) for k in range(14)], (TW, "boom", 0.3), (BK, "sink", 0.25), (c("back", "回到一点六"), "boom", 0.4), (MH, "whoosh", 0.18), (SC, "boom", 0.3)]
        self.err = R["sinkhorn"]
        g = rnd.random((4, 4)) * 0.8 + 0.2
        self.raw = g / g.sum()
        self.bars = R["gain"]["0.2"]

    def build(self):
        self.cells = self.pool(16, (0.38, 0.38, 0.30), name="pc", line=0.014, notes=False)
        self.rows = self.pool(4, (2.0, 0.06, 0.06), name="rowbar", line=0.012, notes=False)
        self.cols = self.pool(4, (0.06, 2.0, 0.06), name="colbar", line=0.012, notes=False)
        self.two = self.pool(2, (0.9, 0.9, 2.6), name="two", line=0.02, notes=False)

    def mat(self, t):
        """按 Sinkhorn 迭代进度返回当前矩阵"""
        c = self.s.c
        k = clamp((t - c("sink", "轮流按行") + 0.2) / 1.7) * 20
        M = self.raw * 16
        for i in range(int(k)):
            M = M / M.sum(1, keepdims=True)
            M = M / M.sum(0, keepdims=True)
        return M

    def update(self, t):
        c = self.s.c
        A, PIN, DB, ROW, COL, SP, TURN, TW, BK, MH, SC = c("pin"), c("pin", "是把那个矩阵"), c("doubly"), c("doubly", "每一行加起来"), c("doubly", "每一列加起来"), c("norm1"), c("sink", "轮流按行"), c("sink", "二十次之后"), c("back"), c("mhc"), c("mhc", "平均分从")
        M = self.mat(t)
        off = ramp(t, BK + 0.4, BK + 1.0)
        for n, o in enumerate(self.cells):
            i, j = n % 4, n // 4
            g = ease((t - self.a - 0.2 - 0.02 * n) / 0.7)
            h = 0.12 + 1.5 * float(M[j, i])
            spin = 0.18 * gauss((t - TURN - 0.1 * (i + j)) / 0.5) * (TURN - 0.2 < t < TW)
            show(o, ((i - 1.5) * self.P, (j - 1.5) * self.P, h / 2), (0.13 + 0.20 * float(M[j, i]) * 4 * ramp(t, DB, DB + 0.5) + spin, 1, 1, max(1 - g, off)), scale=(1, 1, max(h / 0.30, 0.001)))
        for k in range(4):
            vr = ramp(t, ROW - 0.1 + 0.08 * k, ROW + 0.4 + 0.08 * k) * (1 - ramp(t, COL - 0.2, COL + 0.2)) * (1 - off)
            vc = ramp(t, COL - 0.1 + 0.08 * k, COL + 0.4 + 0.08 * k) * (1 - ramp(t, SP - 0.2, SP + 0.2)) * (1 - off)
            show(self.rows[k], (0, (k - 1.5) * self.P, 2.1), (0.7, 1, 0, 1 - vr))
            show(self.cols[k], ((k - 1.5) * self.P, 0, 2.1), (0.7, 1, 0, 1 - vc))
        for k, o in enumerate(self.two):                            # 两根柱子：HC 的增益 vs mHC
            g = ease((t - BK + 0.5 - 0.3 * k) / 0.7)
            v = (math.log10(self.bars["HC"]["fwd_max"]) / 5, math.log10(self.bars["mHC"]["fwd_max"] * 6) / 5)[k]
            show(o, ((k - 0.5) * 4.2, 0, 2.6 * v * g), (0.20 + 0.3 * (k == 1) * ramp(t, c("back", "回到一点六"), c("back", "回到一点六") + 0.5), 1, float(k), 1 - g), scale=(1, 1, max(v * g, 0.001)))

    def tags(self, t):
        c = self.s.c
        ROW, COL, TW, BK, SC = c("doubly", "每一行加起来"), c("doubly", "每一列加起来"), c("sink", "二十次之后"), c("back"), c("mhc", "平均分从")
        off = 1 - ramp(t, BK + 0.4, BK + 0.7)
        e20 = self.err["err"][self.err["iters"].index(20)]
        return [(2.4, 0, 2.3, T("每行 = 1", "each row = 1"), "L30", ramp(t, ROW + 0.3, ROW + 0.7) * (1 - ramp(t, COL, COL + 0.3)) * off, LIGHT),
                (0, 2.4, 2.3, T("每列 = 1", "each column = 1"), -30, ramp(t, COL + 0.3, COL + 0.7) * off, LIGHT),
                (0, 0, 3.4, T(f"20 次迭代，误差 {e20:.4f}", f"20 rounds, error {e20:.4f}"), -30, ramp(t, TW + 0.2, TW + 0.6) * off, LIGHT),
                (-2.1, 0, 3.0, "HC ×3,000", -34, ramp(t, BK + 0.3, BK + 0.7), LIGHT),
                (2.1, 0, 1.5, "mHC ×1.6", -34, ramp(t, c("back", "回到一点六") + 0.2, c("back", "回到一点六") + 0.6), LIGHT),
                (0, 0, -0.9, T("54.3 → 57.6", "54.3 → 57.6"), -40, ramp(t, SC + 0.3, SC + 0.7), LIGHT)]


# ── 把深度当序列 ─────────────────────────────────────────────────────
class Depth(World):
    N = 16
    P = 0.70
    lights = SOFT

    def __init__(self, s):
        c = s.c
        super().__init__(s, "depth", s.end("mhc") + 0.7, s.end("map") + 0.7)
        A, SAW, TIME, ATT, DEP, EQ, RNN, Q, SM, PICK, MAP, EMB, SPOT, b = c("dual"), c("dual", "他们看到"), c("time"), c("time", "而是用注意力"), c("depth"), c("depth", "还在等权累加"), c("depth", "那不就是"), c("query"), c("query", "对前面所有层"), c("query", "自己决定读谁"), c("map"), c("map", "词嵌入那一列"), c("map", "还有几处亮点"), self.b
        self.cams = [
            (self.a, (-10.0, -10.4, 3.6), (-2.4, 3.0, 1.0), 32), (TIME + 0.4, (-4.6, -9.4, 2.8), (-0.6, 3.2, 0.6), 32), (ATT + 1.0, (0.0, -9.0, 3.0), (0, 3.2, 0.5), 32), (DEP + 0.4, (-6.6, -10.0, 5.0), (-1.4, 0, 3.0), 32), (RNN + 0.8, (-2.0, -11.0, 5.6), (0, 0, 3.2), 32),
            (Q + 0.6, (2.6, -12.0, 5.8), (0.4, 0, 3.2), 32), (SM + 1.0, (-1.0, -13.6, 6.4), (0, 0, 3.4), 32), (MAP + 0.6, (0.4, -7.4, 14.6), (0.4, -0.4, 0.0), 30), (EMB + 0.8, (-0.8, -6.8, 13.8), (-0.4, -0.4, 0.0), 30), (SPOT + 1.0, (1.6, -7.2, 14.2), (1.0, -0.4, 0.0), 30), (b, (0.4, -7.8, 14.8), (0.4, -0.4, 0.0), 30)]
        self.fstops = [(0, 7), (MAP, 10)]
        self.sfx = [(self.a, "whoosh", 0.14), *[(TIME + 0.1 * k, "tick", 0.025) for k in range(8)], (ATT, "scan", 0.1), (DEP, "whoosh", 0.18), (EQ, "sink", 0.18), (RNN, "boom", 0.22), (Q, "whoosh", 0.16), (SM, "scan", 0.12), (PICK, "boom", 0.3), (MAP, "whoosh", 0.2), *[(MAP + 0.4 + 0.02 * k, "tick", 0.012) for k in range(30)], (SPOT, "boom", 0.3)]
        self.alpha = R["alpha"]
        self.rowmax = [max(row[:j + 1]) if j else 1.0 for j, row in enumerate(self.alpha)]   # 按行归一化，看清每层最看重谁

    def build(self):
        self.seq = self.pool(10, (0.26, 0.26, 0.26), name="seq", line=0.012, notes=False)
        self.layers = self.pool(self.N, (0.78, 0.46, 0.14), name="dl", line=0.014, notes=False)
        self.ring = Ring(self, 0.80)
        self.heat = self.pool((self.N + 1) * (self.N + 1), (0.21, 0.21, 0.035), name="hm", line=0.008, notes=False)

    def z(self, i):
        return 0.4 + i * self.P * 0.42

    def update(self, t):
        c = self.s.c
        A, TIME, ATT, DEP, EQ, RNN, Q, SM, PICK, MAP, EMB, SPOT = c("dual"), c("time"), c("time", "而是用注意力"), c("depth"), c("depth", "还在等权累加"), c("depth", "那不就是"), c("query"), c("query", "对前面所有层"), c("query", "自己决定读谁"), c("map"), c("map", "词嵌入那一列"), c("map", "还有几处亮点")
        gone = ramp(t, MAP - 0.2, MAP + 0.4)      # 热力图先起来，柱子再走，中间不能空
        for n, o in enumerate(self.seq):                            # 时间方向：一排 token
            g = ease((t - self.a + 0.4 - 0.1 * n) / 0.5)
            sel = 0.45 * (n in (1, 4, 8)) * ramp(t, ATT - 0.1, ATT + 0.5)
            show(o, ((n - 4.5) * 0.74, 3.4, 0.26), (0.14 + sel, 1, 0, max(1 - g, ramp(t, DEP - 0.3, DEP + 0.2))))
        for i, o in enumerate(self.layers):                         # 深度方向：一摞层
            g = ease((t - DEP + 0.3 - 0.04 * i) / 0.7)
            even = 0.22 * ramp(t, EQ - 0.1, EQ + 0.4) * (1 - ramp(t, Q - 0.3, Q))
            pick = 0.45 * (i in (0, 3, 9, 14)) * ramp(t, PICK - 0.2, PICK + 0.4)
            show(o, (0, 0, self.z(i)), (0.13 + even + pick, 1, 1.0 if t < Q else 0.0, max(1 - g, gone)))
        v = ramp(t, Q - 0.2, Q + 0.4) * (1 - gone)
        self.ring.set((0, 0, self.z(self.N) + 0.5), (0, math.pi / 2, 0.7 * t), 0.9, 1.0, 1 - v)
        for n, o in enumerate(self.heat):                           # 学出来的权重图
            i, j = n % (self.N + 1), n // (self.N + 1)              # i = 来源，j = 读的层
            if i > j or j == 0:                                     # 第 0 行只有一个来源，不画
                show(o, (0, 0, 0), (0, 1, 1, 1)); continue
            a = float(self.alpha[j][i]) if j < len(self.alpha) and i < len(self.alpha[j]) else 0.0
            g = ease((t - MAP + 0.35 - 0.02 * (i + j)) / 0.4)
            lit = 0.62 * a / self.rowmax[j] if j < len(self.rowmax) else 0.0
            flash = 0.26 * gauss((t - EMB - 0.3) / 0.3) * (i == 0) + 0.30 * gauss((t - SPOT - 0.3) / 0.3) * (i < j - 3 and a > 0.06)
            show(o, ((i - self.N / 2) * 0.46 + 0.9, (self.N / 2 - j) * 0.46 - 0.9, 0.04), (0.08 + lit + flash, 1, 1, 1 - g))

    def tags(self, t):
        c = self.s.c
        TIME, DEP, Q, MAP, EMB = c("time"), c("depth"), c("query"), c("map"), c("map", "词嵌入那一列")
        off = 1 - ramp(t, MAP - 0.5, MAP - 0.2)
        return [(-4.4, 3.4, 0.6, T("时间：挑着看", "time: it picks"), "R28", ramp(t, c("time", "而是用注意力"), c("time", "而是用注意力") + 0.5) * (1 - ramp(t, DEP, DEP + 0.4)), LIGHT),
                (1.0, 0, self.z(self.N) - 0.3, T("深度：全加起来", "depth: all summed"), "L28", ramp(t, c("depth", "还在等权累加") + 0.2, c("depth", "还在等权累加") + 0.6) * (1 - ramp(t, Q - 0.3, Q)) * off, LIGHT),
                (1.0, 0, self.z(self.N) + 0.5, T("伪查询", "pseudo-query"), "L28", ramp(t, Q + 0.4, Q + 0.8) * off, LIGHT),
                (0.9, -self.N / 2 * 0.46 - 1.6, 0.05, T("← 来源（0 = 输入）", "← source (0 = input)"), -26, ramp(t, MAP + 0.6, MAP + 1.0) * 0.8, LIGHT)]


# ── 分块与访存账 ─────────────────────────────────────────────────────
class Cost(World):
    lights = SOFT
    KEYS = ("标准残差", "mHC (n=4)", "Full AttnRes (L=128)", "Block AttnRes (S=16)")
    EN = ("standard", "mHC", "Full AttnRes", "Block AttnRes")

    def __init__(self, s):
        c = s.c
        super().__init__(s, "cost", s.end("map") + 0.7, s.end("gain") + 0.7)
        A, BLK, IO, M34, B55, G, QUART, b = c("block"), c("block", "办法是分块"), c("io"), c("io", "mHC 三十四份"), c("io", "分块之后"), c("gain"), c("gain", "损失相当于"), self.b
        self.cams = [
            (self.a, (-12.0, -11.0, 4.0), (-3.0, 0, 2.0), 32), (BLK + 0.6, (-4.0, -13.0, 5.4), (-0.4, 0, 2.4), 32), (IO + 0.8, (0.6, -16.0, 6.6), (0, 0, 2.8), 32), (M34 + 0.8, (3.0, -15.0, 6.2), (0.8, 0, 2.8), 32),
            (B55 + 1.0, (-2.4, -15.6, 6.0), (-0.6, 0, 2.6), 32), (G + 0.6, (-0.4, -17.0, 7.0), (0, 0, 3.0), 32), (QUART + 1.0, (2.0, -17.6, 7.2), (0.4, 0, 3.0), 32), (b, (-1.6, -17.2, 7.0), (0, 0, 2.9), 32)]
        self.fstops = [(0, 7), (IO, 14)]
        self.sfx = [(self.a, "whoosh", 0.14), *[(BLK + 0.2 + 0.12 * k, "tick", 0.03) for k in range(8)], (BLK + 1.1, "boom", 0.25), (IO, "whoosh", 0.18), (M34, "sink", 0.22), (B55, "boom", 0.35), (G, "whoosh", 0.16), (QUART, "boom", 0.3)]
        self.io = [R["io"][k] for k in self.KEYS]
        self.top = max(self.io)

    XS = (-5.4, -1.8, 1.8, 5.4)

    def build(self):
        self.layers = self.pool(16, (0.70, 0.42, 0.10), name="cl", line=0.012, notes=False)
        self.reps = self.pool(4, (0.80, 0.50, 0.16), name="rep", line=0.016, notes=False)
        self.bars = self.pool(4, (0.70, 0.70, 2.3), name="iobar", line=0.016, notes=False)
        self.gainb = self.pool(2, (1.0, 0.7, 1.4), name="gb", line=0.018, notes=False)

    def update(self, t):
        c = self.s.c
        A, BLK, IO, M34, B55, G, QUART = c("block"), c("block", "办法是分块"), c("io"), c("io", "mHC 三十四份"), c("io", "分块之后"), c("gain"), c("gain", "损失相当于")
        gone = ramp(t, IO - 0.5, IO)
        for i, o in enumerate(self.layers):
            g = ease((t - self.a - 0.2 - 0.03 * i) / 0.6)
            k = i // 4
            fold = ease((t - BLK - 0.2 - 0.12 * k) / 0.6)           # 块内四层合成一个代表
            z = 0.4 + i * 0.30
            tz = 0.6 + k * 1.25
            show(o, (0, (i % 4 - 1.5) * 0.5 * (1 - fold), z * (1 - fold) + tz * fold), (0.14 + 0.2 * (1 - fold), 1, 1, max(1 - g, fold * 0.9, gone)))
        for k, o in enumerate(self.reps):
            f = ease((t - BLK - 0.2 - 0.12 * k) / 0.6)
            show(o, (0, 0, 0.6 + k * 1.25), (0.16 + 0.30 * f, 1, 0, max(1 - f, gone)))
        for i, o in enumerate(self.bars):
            g = ease((t - IO + 0.2 - 0.25 * i) / 0.6)
            v = self.io[i] / self.top
            hot = 0.4 * (i == 1) * ramp(t, M34 - 0.1, M34 + 0.4) * (1 - ramp(t, B55 - 0.2, B55)) + 0.45 * (i == 3) * ramp(t, B55, B55 + 0.5)
            show(o, (self.XS[i], 0, 2.3 * v * g), (0.16 + hot, 1, 0.0 if i == 3 and t > B55 else 1.0, max(1 - g, ramp(t, G - 0.4, G))), scale=(1, 1, max(v * g, 0.001)))
        for k, o in enumerate(self.gainb):                          # 1.25 倍算力
            g = ease((t - G - 0.2 - 0.3 * k) / 0.7)
            v = (1.0, 1.25)[k]
            show(o, ((k - 0.5) * 3.4, 0, 1.4 * v * g), (0.18 + 0.35 * (k == 1) * ramp(t, QUART, QUART + 0.5), 1, float(k), 1 - g), scale=(1, 1, max(v * g, 0.001)))

    def tags(self, t):
        c = self.s.c
        IO, G, QUART = c("io"), c("gain"), c("gain", "损失相当于")
        off = 1 - ramp(t, G - 0.4, G - 0.1)
        out = [(self.XS[i], 0, -0.3, T(self.KEYS[i].split(" (")[0], self.EN[i]), -24, ramp(t, IO + 0.1 + 0.25 * i, IO + 0.5 + 0.25 * i) * off * 0.9, LIGHT) for i in range(4)]
        out += [(self.XS[i], 0, 2.3 * self.io[i] / self.top + 0.5, f"{self.io[i]:g}d", -34, ramp(t, IO + 0.2 + 0.25 * i, IO + 0.6 + 0.25 * i) * off, LIGHT) for i in range(4)]
        return out + [(1.7, 0, 2.4, T("同样算力，多训 1/4", "same compute, 1.25× longer"), "L30", ramp(t, QUART + 0.3, QUART + 0.7), LIGHT)]


# ── Qwen：把力气花在读上 ─────────────────────────────────────────────
class Spend(World):
    lights = SOFT
    NR = 4

    def __init__(self, s):
        c = s.c
        super().__init__(s, "spend", s.end("gain") + 0.7, s.end("warn") + 0.6)
        A, WIDE, SPEND, RD, WR, DROP, W, SPARSE, POST, b = c("qwen"), c("qwen", "加宽照做"), c("qwen", "但把力气"), c("read"), c("read", "写还是每条"), c("read", "干脆去掉"), c("warn"), c("warn", "把读稀疏化"), c("warn", "后训练才露出"), self.b
        self.cams = [
            (self.a, (-11.0, -10.0, 4.4), (-2.6, 0, 1.8), 32), (WIDE + 0.6, (-5.0, -11.0, 4.8), (-0.6, 0, 2.0), 32), (SPEND + 0.8, (0.0, -10.0, 4.4), (0, 0, 1.8), 32), (RD + 0.8, (-3.0, -8.6, 4.0), (-0.4, 0, 1.6), 31), (WR + 0.8, (3.0, -9.6, 4.4), (0.6, 0, 1.8), 32),
            (DROP + 1.0, (0.6, -12.6, 5.4), (0, 0, 2.2), 32), (W + 0.6, (-2.0, -13.4, 5.6), (0, 0, 2.3), 32), (SPARSE + 1.0, (2.4, -12.6, 5.2), (0.4, 0, 2.2), 32), (POST + 1.0, (-1.4, -13.6, 5.6), (0, 0, 2.3), 32), (b, (-3.0, -13.0, 5.4), (0, 0, 2.2), 32)]
        self.fstops = [(0, 7), (DROP, 13)]
        self.sfx = [(self.a, "whoosh", 0.14), (WIDE, "boom", 0.25), *[(RD + 0.1 + 0.03 * k, "tick", 0.012) for k in range(16)], (WR, "whoosh", 0.16), (DROP, "sink", 0.28), (W, "whoosh", 0.14), (SPARSE, "boom", 0.22), (POST, "sink", 0.3), (POST + 0.8, "boom", 0.35)]

    XS = (-2.7, -0.9, 0.9, 2.7)

    def build(self):
        self.branch = self.pool(self.NR, (0.42, 0.42, 1.5), name="br", line=0.016, notes=False)
        self.gates = self.pool(self.NR * 10, (0.085, 0.085, 0.085), name="gt", line=0.008, notes=False)
        self.wnums = self.pool(self.NR, (0.26, 0.26, 0.26), name="wn", line=0.012, notes=False)
        self.mixer = self.pool(16, (0.26, 0.26, 0.07), name="mx", line=0.012, notes=False)
        self.score = self.pool(2, (0.9, 0.6, 1.2), name="sc", line=0.018, notes=False)

    def update(self, t):
        c = self.s.c
        A, WIDE, SPEND, RD, WR, DROP, W, SPARSE, POST = c("qwen"), c("qwen", "加宽照做"), c("qwen", "但把力气"), c("read"), c("read", "写还是每条"), c("read", "干脆去掉"), c("warn"), c("warn", "把读稀疏化"), c("warn", "后训练才露出")
        gone = ramp(t, W - 0.4, W + 0.1)
        for k, o in enumerate(self.branch):
            g = ease((t - self.a + 0.4 - 0.1 * k) / 0.6)
            show(o, (self.XS[k], 0, 1.5), (0.13 + 0.14 * ramp(t, SPEND, SPEND + 0.5), 1, 1, max(1 - g, gone)))
        for n, o in enumerate(self.gates):                          # 逐通道的门
            k, j = n % self.NR, n // self.NR
            g = ease((t - RD + 0.1 - 0.03 * n) / 0.4)
            lv = 0.5 + 0.5 * math.sin(2.0 * t + 0.9 * n)
            show(o, (self.XS[k] + ((j % 2) - 0.5) * 0.30, -0.5, 0.45 + j * 0.26), (0.18 + 0.45 * lv * ramp(t, RD, RD + 0.5), 1, 0, max(1 - g, gone)))
        for k, o in enumerate(self.wnums):                          # 写：每条一个数
            g = ease((t - WR + 0.2 - 0.08 * k) / 0.5)
            show(o, (self.XS[k], 0.8, 3.3), (0.22 + 0.32 * ramp(t, WR, WR + 0.5), 1, 1, max(1 - g, gone)))
        for n, o in enumerate(self.mixer):                          # 中间的混合矩阵：被划掉
            i, j = n % 4, n // 4
            g = ease((t - self.a - 0.2 - 0.02 * n) / 0.6)
            kill = ramp(t, DROP - 0.1 + 0.02 * n, DROP + 0.5 + 0.02 * n)
            show(o, ((i - 1.5) * 0.46, 2.6, 4.3 + (j - 1.5) * 0.46 - 2.0 * kill), (0.14 + 0.2 * (1 - kill), 1, 1, max(1 - g, kill, gone)))
        for k, o in enumerate(self.score):                          # 预训练看着没事，后训练掉下来
            g = ease((t - SPARSE - 0.2 - 0.3 * k) / 0.6)
            drop = ramp(t, POST + 0.2, POST + 1.0) * (k == 1)
            v = 1.0 - 0.55 * drop
            show(o, ((k - 0.5) * 3.0, 0, 1.2 * v * g), (0.18 + 0.4 * drop, 1, 0.0 if drop > 0.3 else 1.0, 1 - g), scale=(1, 1, max(v * g, 0.001)))

    def tags(self, t):
        c = self.s.c
        RD, WR, DROP, SPARSE, POST = c("read"), c("read", "写还是每条"), c("read", "干脆去掉"), c("warn", "把读稀疏化"), c("warn", "后训练才露出")
        off = 1 - ramp(t, c("warn") - 0.4, c("warn") - 0.1)
        return [(0, -0.5, 3.4, T("读：每个通道一个门", "read: a gate per channel"), -28, ramp(t, RD + 0.4, RD + 0.8) * off, LIGHT),
                (self.XS[-1] + 0.9, 0.8, 3.5, T("写：每条一个数", "write: one number each"), "L28", ramp(t, WR + 0.3, WR + 0.7) * off, LIGHT),
                (0, 2.6, 5.1, T("混合矩阵：去掉", "mixing: dropped"), -30, ramp(t, DROP + 0.4, DROP + 0.8) * off, LIGHT),
                (-1.5, 0, 1.5, T("预训练", "pre-training"), -28, ramp(t, SPARSE + 0.4, SPARSE + 0.8) * 0.9, LIGHT),
                (1.5, 0, 1.5, T("后训练", "post-training"), -28, ramp(t, POST + 0.4, POST + 0.8) * 0.9, LIGHT)]


# ── 小结 ─────────────────────────────────────────────────────────────
class Recap(World):
    N = 18
    lights = SOFT

    def __init__(self, s):
        c = s.c
        super().__init__(s, "recap", s.end("warn") + 0.6, s.ref_total)
        A, R1, R2, R3, E, SK, SEE, b = c("recap"), c("recap", "残差流是会"), c("recap", "加宽很便宜"), c("recap", "读比写重要"), c("exercise"), c("exercise", "把 Sinkhorn"), c("exercise", "看看六十层"), self.b
        end = s.end("exercise")
        self.cams = [
            (self.a, (-11.0, -11.0, 4.2), (-2.0, 0, 2.0), 32), (R1 + 0.6, (-4.0, -12.0, 4.6), (-0.4, 0, 2.2), 32), (R2 + 0.8, (1.0, -13.0, 5.0), (0.2, 0, 2.3), 32), (R3 + 0.8, (3.6, -12.4, 4.8), (0.6, 0, 2.2), 32),
            (E + 0.4, (-1.0, -14.6, 5.6), (0, 0, 2.4), 32), (SK + 1.0, (-3.0, -13.6, 5.2), (-0.4, 0, 2.3), 32), (SEE + 1.0, (1.6, -14.0, 5.4), (0.2, 0, 2.3), 32), (end + 0.6, (0.0, -15.0, 5.6), (0, 0, 2.4), 32), (b, (-1.0, -15.6, 5.8), (0, 0, 2.4), 32)]
        self.fstops = [(0, 7), (E, 13)]
        self.sfx = [(self.a, "whoosh", 0.14), (R1, "sink", 0.2), (R2, "boom", 0.25), (R3, "boom", 0.3), (E, "whoosh", 0.16), (SK, "tick", 0.05), (SEE, "boom", 0.3), (end - 0.2, "whoosh", 0.2)]
        self.end = end

    def build(self):
        self.stack = self.pool(self.N, (0.9, 0.55, 0.11), name="rs", line=0.012, notes=False)
        self.four = self.pool(self.N, (0.34, 0.34, 0.11), name="r4", line=0.010, notes=False)
        self.gate = self.pool(8, (0.11, 0.11, 0.11), name="rg", line=0.008, notes=False)

    def update(self, t):
        c = self.s.c
        A, R1, R2, R3, E, SK, SEE = c("recap"), c("recap", "残差流是会"), c("recap", "加宽很便宜"), c("recap", "读比写重要"), c("exercise"), c("exercise", "把 Sinkhorn"), c("exercise", "看看六十层")
        split = ease((t - R2 + 0.1) / 0.9)
        drift = ramp(t, SEE - 0.2, SEE + 1.2)
        for i, o in enumerate(self.stack):
            g = ease((t - self.a - 0.2 - 0.03 * i) / 0.6)
            fade = 0.35 * ramp(t, R1 - 0.1 + 0.03 * i, R1 + 0.5 + 0.03 * i) * (i / self.N)
            show(o, (0, 0, 0.3 + i * 0.26), (0.16 - 0.08 * fade + 0.2 * (1 - split), 1, 1, max(1 - g, split)))
            for k in range(1):
                pass
        for i, o in enumerate(self.four):
            k = i % 4
            g = ease((t - R2 + 0.1 - 0.02 * i) / 0.5) * split
            z = 0.3 + (i // 4) * 0.30
            show(o, ((k - 1.5) * 0.92, 0, z), (0.15 + 0.25 * ramp(t, R2, R2 + 0.6) * (1 - 0.4 * ramp(t, R3, R3 + 0.4)), 1, 1, 1 - g))
        for n, o in enumerate(self.gate):
            g = ease((t - R3 + 0.1 - 0.04 * n) / 0.5)
            lv = 0.5 + 0.5 * math.sin(2.4 * t + 0.8 * n)
            wob = 0.5 * drift * math.sin(3.0 * t + n)               # 练习：迭代少了，开始飘
            show(o, ((n % 4 - 1.5) * 0.92 + 0.3 * wob, -0.7, 0.9 + (n // 4) * 0.5), (0.2 + 0.45 * lv * ramp(t, R3, R3 + 0.5) + 0.3 * drift, 1, 0.0 if drift > 0.3 else 1.0, 1 - g))

    def tags(self, t):
        return []


T = None


def film(lang):
    global T
    T = (lambda zh, en: zh) if lang == "zh" else (lambda zh, en: en)
    s = Story(EP, lang, LINES)
    c, e = s.c, s.end
    worlds = [Born(s), Dilute(s), Widen(s), Blow(s), Pin(s), Depth(s), Cost(s), Spend(s), Recap(s)]
    end_card(worlds[-1], s.end("exercise"))
    B, M, G = "Semibold", "Medium", "Regular"
    cap = lambda text, at: (28, G, [(text, at)])
    X, Y = 0.06, 0.08
    big = lambda key, end, *rows: (c(key), end, X, Y, LIGHT, list(rows))
    mhc_src = T("mHC，arXiv 2512.24880", "mHC, arXiv 2512.24880")
    attn_src = T("Attention Residuals，arXiv 2603.15031", "Attention Residuals, arXiv 2603.15031")
    qwen_src = T("Qwen3.8-Next 技术报告 §2.2", "Qwen3.8-Next technical report, section 2.2")
    sim = T("模拟：每层写入一个随机方向的单位向量（Notebook 第 1 节）", "Simulation: each layer writes one unit vector in a random direction (notebook section 1)")
    texts = [
        (1.2, c("born") - 0.5, 0.07, 0.36, INK, [(34, M, [(T("前沿模型拆解  ·  第五集", "Frontier LLMs, Dissected  ·  Episode 5"), 1.4)]), (T(112, 92), B, [(T("残差连接", "Residuals,"), c("title", "残差连接"))]), (T(112, 92), B, [(T("革命", "Reinvented"), c("title", "残差连接") + 0.6)])]),
        (c("born") + 1.0, c("three") - 0.05, X, Y, INK, [(72, B, [(T("2015 年的那根线", "One line, from 2015"), c("born", "一根跳过去"))]), (40, M, [(T("十年几乎没变过", "barely changed in ten years"), c("born", "十年过去"))])]),
        big("three", e("three") + 0.4, (72, B, [(T("今年，三家同时动了它", "This year, three labs changed it"), c("three", "三家几乎"))])),
        big("sum", c("norm") - 0.05, (72, B, [(T("每层都加进去，", "Every layer adds in, "), c("sum")), (T("系数都是 1", "all with coefficient 1"), c("sum", "系数全是一"))])),
        big("norm", c("grow") - 0.05, (72, B, [(T("只看方向，不看长度", "Direction only, not length"), c("norm", "它只看得见"))])),
        big("grow", c("loud") - 0.05, (72, B, [(T("60 层之后，", "After 60 layers, "), c("grow", "六十层之后")), (T("第 1 层只剩 13%", "layer 1 is down to 13%"), c("grow", "只剩一成三"))]), cap(sim, c("grow") + 0.4)),
        big("loud", e("loud") + 0.4, (72, B, [(T("深层必须喊得更大声", "Deeper layers must shout louder"), c("loud", "就得喊得"))]), cap(T(attn_src.replace(", ", "，") if lang == "zh" else attn_src, attn_src), c("loud", "Kimi 把这个"))),
        big("wide", c("turn") - 0.05, (72, B, [(T("一条 ", "One stream "), c("wide", "原来层与层")), (T("→ 四条", "→ four"), c("wide", "现在传四个"))])),
        big("turn", c("keep") - 0.05, (72, B, [(T("全读，", "Read all, "), c("turn")), (T("轮流写一条", "write one at a time"), c("turn", "写的时候"))])),
        big("keep", c("cheap") - 0.05, (72, B, [(T("第 1 层还剩 47%", "Layer 1: 47% left"), c("keep", "还剩四成七"))]), cap(T("模拟，四条分支轮流写（Notebook 第 2 节）", "Simulation with four branches written in turn (notebook section 2)"), c("keep") + 0.4)),
        big("cheap", e("cheap") + 0.4, (72, B, [(T("不多一次乘法，只多搬数据", "No extra multiply, just more bytes"), c("cheap", "只是多搬了"))]), cap(T(qwen_src, qwen_src), c("cheap") + 0.4)),
        big("learn", c("mix") - 0.05, (72, B, [(T("读和写也学出来？", "Learn the read and write too?"), c("learn", "Hyper-Connections"))])),
        big("mix", c("one") - 0.05, (72, B, [(T("每层重新搅拌一次", "Re-mixed at every layer"), c("mix", "它在每一层"))])),
        big("one", c("boom") - 0.05, (72, B, [(T("单层 ×1.2，", "One layer: ×1.2, "), c("one")), (T("可 60 层是连乘", "but 60 layers multiply"), c("one", "可六十层"))])),
        big("boom", e("boom") + 0.4, (72, B, [(T("几百倍，几万倍", "Hundreds, then thousands"), c("boom", "到最后就是")), (T(" · 训练崩了", " · training broke"), c("boom", "训练到一万"))]), cap(T("模拟：每层偏离幅度是假设值（Notebook 第 3 节）", "Simulation; the per-layer drift is an assumption (notebook section 3)"), c("boom") + 0.4)),
        big("pin", c("doubly") - 0.05, (72, B, [(T("把那个矩阵按住", "Pin that matrix down"), c("pin", "是把那个矩阵"))])),
        big("doubly", c("norm1") - 0.05, (72, B, [(T("每行 = 1，", "Each row = 1, "), c("doubly", "每一行加起来")), (T("每列 = 1", "each column = 1"), c("doubly", "每一列加起来"))]), cap(T("双随机矩阵（Birkhoff 多面体）", "Doubly stochastic matrices (the Birkhoff polytope)"), c("doubly") + 0.4)),
        big("norm1", c("sink") - 0.05, (72, B, [(T("谱范数 ≤ 1，", "Spectral norm ≤ 1, "), c("norm1")), (T("相乘还在里面", "and closed under products"), c("norm1", "而且相乘之后"))])),
        big("sink", c("back") - 0.05, (72, B, [("Sinkhorn-Knopp", c("sink", "轮流按行"))]), (40, M, [(T("20 次迭代，行列和误差 0.0034", "20 rounds, row/column error 0.0034"), c("sink", "二十次之后"))])),
        big("back", c("mhc") - 0.05, (72, B, [(T("3,000 ", "3,000 "), c("back")), (T("→ 1.6", "→ 1.6"), c("back", "回到一点六"))]), cap(T(mhc_src.replace(", ", "，") if lang == "zh" else mhc_src, mhc_src) + T("，27B", ", 27B"), c("back") + 0.4)),
        big("mhc", e("mhc") + 0.4, (72, B, [("mHC: 54.3 → 57.6", c("mhc", "平均分从"))]), cap(T("27B 零样本平均分；工程开销占流水线段 6.7%", "27B zero-shot average; 6.7% of the pipeline stage"), c("mhc") + 0.4)),
        big("dual", c("time") - 0.05, (72, B, [(T("Kimi 看到一个对偶", "Kimi saw a duality"), c("dual", "他们看到"))])),
        big("time", c("depth") - 0.05, (72, B, [(T("时间方向：挑着看", "Along time: it picks"), c("time", "而是用注意力"))])),
        big("depth", c("query") - 0.05, (72, B, [(T("深度方向：全加起来", "Along depth: all summed"), c("depth", "还在等权累加")), (T(" —— 这是 RNN", " — that is an RNN"), c("depth", "那不就是"))])),
        big("query", c("map") - 0.05, (72, B, [(T("每层一个伪查询，", "A pseudo-query per layer, "), c("query")), (T("自己挑", "picking for itself"), c("query", "自己决定读谁"))])),
        big("map", e("map") + 0.4, (72, B, [(T("学出来的跳连", "Skip connections it grew"), c("map", "还有几处亮点"))]), cap(T("16 层小模型，4 步置换任务（Notebook 第 5 节）；论文图 8 的结构更丰富", "16-layer toy model, a 4-step permutation task (notebook section 5); figure 8 in the paper shows more"), c("map") + 0.3)),
        big("block", c("io") - 0.05, (72, B, [(T("分块：块内求和，块间注意", "Blocks: sum inside, attend across"), c("block", "办法是分块"))])),
        big("io", c("gain") - 0.05, (72, B, [(T("每 token 每层的访存", "Memory traffic per token per layer"), c("io"))]), cap(T("AttnRes 表 1、mHC 表 2；L=128、N=8、n=4", "AttnRes table 1, mHC table 2; L=128, N=8, n=4"), c("io") + 0.4)),
        big("gain", e("gain") + 0.4, (72, B, [(T("同样算力，多训 1/4", "Same compute, 1.25× longer"), c("gain", "损失相当于"))]), cap(T(attn_src.replace(", ", "，") if lang == "zh" else attn_src, attn_src), c("gain") + 0.3)),
        big("qwen", c("read") - 0.05, (72, B, [(T("加宽照做，", "Widen, yes, "), c("qwen", "加宽照做")), (T("力气全花在读上", "but spend it all on the read"), c("qwen", "但把力气"))])),
        big("read", c("warn") - 0.05, (72, B, [(T("读：逐通道的门", "Read: a gate per channel"), c("read"))]), (40, M, [(T("写：每条一个数 · 混合矩阵去掉", "Write: one number each · mixing dropped"), c("read", "干脆去掉"))])),
        big("warn", e("warn") + 0.3, (72, B, [(T("预训练看不出来，", "Pre-training showed nothing, "), c("warn", "把读稀疏化")), (T("后训练才掉", "post-training did"), c("warn", "后训练才露出"))]), cap(T(qwen_src, qwen_src), c("warn") + 0.3)),
        big("recap", c("exercise") - 0.05, (60, B, [(T("残差流会稀释 ", "Streams dilute "), c("recap", "残差流是会")), (T("· 加宽便宜，搅拌危险 ", "· widen cheap, mix risky "), c("recap", "加宽很便宜")), (T("· 读比写重要", "· read beats write"), c("recap", "读比写重要"))])),
        big("exercise", e("exercise") - 0.1, (60, B, [(T("练习：Sinkhorn 只迭代 5 次", "Exercise: only 5 Sinkhorn rounds"), c("exercise", "把 Sinkhorn"))]), (40, M, [(T("60 层之后，增益漂多远？", "How far does the gain drift after 60 layers?"), c("exercise", "看看六十层"))])),
        (e("exercise") + 1.4, s.ref_total + 2, 0.07, 0.38, INK, [(34, M, [(T("下一集", "Next"), e("exercise") + 1.5)]), (T(100, 84), B, [(T("MoE", "New Shapes"), e("exercise") + 1.7)]), (T(100, 84), B, [(T("新形态", "of MoE"), e("exercise") + 1.9)])]),
    ]
    return s, worlds, texts
