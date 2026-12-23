"""第 0 集《瓶颈搬家了》"""
import json
import math

import numpy as np

import stage as S
from stage import ease, ramp
from story import ROOT, Story
from world import INK, LIGHT, Ring, Tube, World, clamp, pop, show

EP = "ep00-overview"
R = json.loads((ROOT / EP / "results.json").read_text())
KV = R["kv_bytes"]
LINES = [
    ("title", "欢迎收看", 0.7, [("第零集", "This is episode"), ("瓶颈", "The Bottleneck")], "Welcome to Frontier L L Ms, Dissected. This is"),
    ("agent", "假设一个编程 Agent", 0.6, [("连续", "has been"), ("它的上下文", "Its context")]),
    ("store", "要让模型记住它们", 0.7, [("用二零", "With an early"), ("需要三百", "that takes")]),
    ("small", "而今年九月发布", 0.7, [("只要", "needs less"), ("缩小了", "That is four")]),
    ("where", "这四百三十七倍", 1.0, [("就是这个", "That is what")]),
    ("why", "为什么大家突然", 0.5, [("因为", "Because")]),
    ("step", "Agent 每走一步", 0.6, [("都要把", "reads its"), ("再加上", "plus the")]),
    ("sixty", "按一组假设的参数", 0.6, [("走六十步", "over sixty"), ("累计输入", "it reads six"), ("输出只有", "and writes")]),
    ("ratio", "比例大约是", 0.7, [("而且百分之", "And ninety"), ("只要缓存", "If the cache")]),
    ("moved", "所以瓶颈搬家了", 1.1, [("从算得", "from how"), ("变成了", "to whether"), ("搬不搬", "and move")]),
    ("four", "把 DeepSeek 四代", 0.5, [("纵轴", "The vertical"), ("是对数", "it is a log")]),
    ("ladder", "初代将近", 1.0, [("V 三点二", "V three"), ("V 四 Flash", "V four Flash"), ("到 V 四点一", "And V four"), ("只剩", "just eight")]),
    ("open", "我们把这八百九十", 0.5, []),
    ("entry", "每条缓存有两部分", 0.6, [("注意力用的", "The KV used"), ("每维", "at only"), ("还有给", "Then there"), ("加起来", "Together")]),
    ("layers", "模型一共四十层", 0.6, [("但真正", "but the global"), ("只有四层", "only four"), ("其余的层", "All the others")]),
    ("enc", "编码器这三层", 0.6, [("每两个", "merge every"), ("五百三十四", "five hundred thirty"), ("解码器", "The one"), ("三百五十六", "three hundred")]),
    ("sum", "相加，正好", 1.1, [("和论文", "That matches"), ("一个字节", "to the byte")]),
    ("levers", "归纳一下", 0.6, [("这背后", "and there"), ("而且效果", "and their")]),
    ("four2", "让每一条更小", 1.1, [("把几个", "Merge several"), ("让很多层", "Let many"), ("最后", "And finally")]),
    ("labs", "那么，五家的", 0.5, [("分别选了", "from five")]),
    ("std", "有三样，已经", 0.6, [("稀疏注意力", "sparse attention"), ("Muon", "the Muon"), ("还有投机", "and speculative")]),
    ("diff", "不同的地方", 0.6, [("要不要混入", "Should we"), ("残差", "How should"), ("要不要加", "Is it worth")]),
    ("blank", "注意， 空格", 1.1, [("不等于", "It may")]),
    ("parts", "整个系列分", 0.5, []),
    ("road", "先解决长上下文", 0.7, [("再看主干", "Then, how"), ("然后是", "Next, faster"), ("最后是", "And last")]),
    ("nb", "每一集都配有", 0.6, [("核心机制", "so you can")]),
    ("care", "另外提醒一句", 1.0, [("报告里的", "most results"), ("我们会", "We will")]),
    ("thread", "记住这条主线", 4.0, [("输入变长", "inputs got"), ("缓存变贵", "the cache got"), ("于是整个", "and so the")]),
]


# ── 开场：上下文越来越长 → 389 GB 对 0.89 GB ─────────────────────────
def path_xy(i):
    """笔记薄片铺成的长路：蜿蜒向远处"""
    y = 0.55 * i
    return 3.2 * math.sin(y * 0.11) * min(1, y / 12), y


class Hook(World):
    dark_at_start, reach = False, 90.0
    M = 300

    def __init__(self, s):
        c = s.c
        super().__init__(s, "hook", 0.0, c("store") - 0.35)
        A, L, G, b = c("agent"), c("agent", "连续"), c("agent", "它的上下文"), self.b
        self.cams = [
            (0.0, (-4.6, 3.0, 21.0), (-4.6, 3.6, 0), 40), (4.2, (-4.4, 2.4, 20.0), (-4.4, 3.4, 0), 40), (A - 0.2, (-3.0, -4.5, 13.0), (-2.6, 1.8, 0), 38), (A + 1.5, (-2.8, -5.8, 2.6), (-0.6, 2.0, 1.1), 34),
            (L + 1.4, (3.2, 1.5, 2.8), (0.4, 9.0, 1.0), 30), (G + 0.6, (4.5, 6.0, 6.5), (0.6, 24.0, 0.6), 30), (b, (6.5, -2.0, 21.0), (0.6, 46.0, 1.0), 30)]
        self.fstops = [(0, 30), (A, 12), (A + 1.5, 3.2), (L + 1.4, 4), (b, 20)]
        self.sfx = [(A - 0.4, "whoosh", 0.16), (L, "whoosh", 0.18), (G + 0.3, "whoosh", 0.18), *[(0.7 + 0.2 * k, "tick", 0.03) for k in range(14)], *[(A + 0.6 + 0.07 * k, "tick", 0.025) for k in range(80)]]

    def build(self):
        self.agent = self.pool(1, (0.42, 0.42, 0.42), name="agent", line=0.02, notes=False)[0]
        self.slabs = self.pool(self.M, (0.62, 0.03, 0.5), name="page")

    def count(self, t):
        """已经写下的页数：开场 14 页，之后越来越快"""
        A = self.s.c("agent")
        n = 14 * ramp(t, 0.5, 3.8)
        return n + 14 * ramp(t, A, A + 2.0) + (self.M - 28) * ramp(t, A + 1.4, self.b + 0.2) ** 1.6

    def update(self, t):
        n = self.count(t)
        for i, o in enumerate(self.slabs):
            x, y = path_xy(i)
            g = clamp((n - i) / 2.0)
            k = ease(g)
            x2, y2 = path_xy(i + 1)
            show(o, (x, y, 0.55 + 1.6 * (1 - k)), (0.85 * max(0, 1 - (n - i) / 7) * (g > 0), 0, 0, 1 - min(1, 3 * k)), (0.10, 0, -math.atan2(x2 - x, y2 - y)))
        x, y = path_xy(n + 1.6)
        x2, y2 = path_xy(n + 2.6)
        a = pop(t, 0.2, 0.7) if t > 0.2 else 0
        show(self.agent, (x, y, 0.62 + 0.10 * abs(math.sin(4.2 * t))), (0.95, 0, 0, 0 if a > 0 else 1), (0, 0, -math.atan2(x2 - x, y2 - y)), (max(a, 0.001),) * 3)


CUBE = [(i, j, k) for k in range(7) for j in range(8) for i in range(8)][:437]


class Cache(World):
    """437 个小方块堆成 389 GB；飞走之后只剩一个 0.89 GB"""
    dark_at_start = False
    P = 0.92

    def __init__(self, s):
        c = s.c
        super().__init__(s, "cache", c("store") - 0.35, s.end("where") + 0.55)
        A, Q, V, D, W, b = c("store"), c("store", "需要三百"), c("small"), c("small", "缩小了"), c("where"), self.b
        self.real = [(A - 0.1, A + 2.2, True)]
        self.cams = [
            (self.a, (-10.0, -13.0, 4.0), (-2.4, 0, 2.2), 32), (A + 2.0, (-7.0, -17.5, 6.6), (-3.4, 0, 3.0), 32), (Q + 0.8, (3.0, -20.0, 7.8), (-3.6, 0, 3.2), 32), (V, (5.0, -21.0, 6.4), (-4.4, 0, 2.7), 32),
            (D - 0.1, (6.6, -20.0, 5.4), (-4.4, 0, 2.5), 32), (D + 1.8, (5.6, -17.0, 4.6), (-2.2, -1, 2.2), 32), (W + 0.6, (3.4, -11.0, 2.6), (-0.8, -4.1, 0.95), 34), (b, (1.8, -9.2, 1.9), (-0.6, -4.1, 0.85), 36)]
        self.fstops = [(0, 9), (V, 7), (D + 1.6, 8), (W + 1.2, 2.8)]
        self.sfx = [(A, "whoosh", 0.2), (Q, "boom", 0.4), (D - 0.3, "whoosh", 0.28), (D + 0.9, "boom", 0.3), *[(self.a + 0.3 + 0.045 * k, "tick", 0.02) for k in range(80)]]
        self.r = np.random.default_rng(4).random((437, 5))

    def build(self):
        h = 0.42
        self.cubes = self.pool(437, (h, h, h), name="cube", line=0.016, notes=False)

    def update(self, t):
        c = self.s.c
        D, V = c("small", "缩小了") - 0.1, c("small", "只要") - 0.3
        for n, (o, (i, j, k)) in enumerate(zip(self.cubes, CUBE)):
            x, y, z = (i - 3.5) * self.P, (j - 3.5) * self.P, 0.44 + k * self.P
            keep = n == 7                                     # 右前角那一块：V4.1 的全部缓存
            a = self.a + 0.1 + 3.3 * (n / 437) + 0.2 * self.r[n, 0]
            g = ease((t - a) / 0.7)
            u = 0 if keep else ease((t - D - 0.8 * self.r[n, 1]) / 1.5)
            ang = 6.283 * self.r[n, 2]
            sel = ramp(t, V, V + 0.7) if keep else 0
            out = np.array([0.75 + 0.6 * math.cos(ang), 0.7 * math.sin(ang) + 0.6, 0.5 + 1.4 * self.r[n, 3]]) * 13 * u
            land = max(0, 1 - max(0, t - a - 0.6) / 0.6) * (g > 0)
            sx = (1.0 * ramp(t, V, V + 0.9) - 3.9 * ramp(t, D + 0.6, D + 2.4)) if keep else 0
            b = 0.10 + 0.20 * (k / 6) ** 1.5 + 0.4 * land + (0.5 * sel if keep else 0)
            show(o, (x + sx + out[0], y - 0.9 * sel + out[1], z + 3.0 * (1 - g) + out[2]), (b, self.realness(x, y, 2.0), sel, max(1 - g, clamp(1.4 * u - 0.3))), (5 * u * (self.r[n, 4] - 0.5), 4 * u * (self.r[n, 3] - 0.5), 0.6 * (t - D) * sel * ramp(t, D + 1, D + 3)))

    def tags(self, t):
        c = self.s.c
        V, D = c("small", "只要"), c("small", "缩小了")
        v = ramp(t, V, V + 0.4) * (1 - ramp(t, D - 0.2, D + 0.1))
        return [(4.3, -4.1, 1.55, "0.89 GB", -40, v, LIGHT)]


# ── Agent 的工作负载：60 步，每步都重读历史 ──────────────────────────
class Load(World):
    M, PX = 60, 0.33

    def __init__(self, s):
        c = s.c
        super().__init__(s, "load", s.end("where") + 0.55, s.end("moved") + 0.7)
        A, ST, SX, RA, MV, b = c("why"), c("step"), c("sixty"), c("ratio"), c("moved"), self.b
        self.cams = [
            (self.a, (-13.5, -6.0, 1.6), (-9.0, 0, 0.7), 34), (ST, (-12.4, -5.6, 2.0), (-8.4, 0, 0.8), 34), (s.end("step"), (-10.4, -6.4, 2.4), (-6.8, 0, 1.0), 34), (c("sixty", "累计输入"), (-2.0, -22.5, 4.8), (-1.0, 0, 3.4), 32),
            (c("sixty", "输出只有") + 0.7, (7.0, -19.0, 4.4), (1.8, -0.8, 2.8), 32), (RA + 1.0, (3.0, -23.0, 4.8), (0.0, 0, 3.6), 32), (c("ratio", "只要缓存"), (-4.0, -22.0, 4.8), (-0.6, 0, 3.6), 32), (MV + 0.8, (-9.0, -12.0, 6.4), (0.0, 0, 3.0), 32), (b, (-11.0, -9.6, 7.0), (0.5, 0, 2.8), 32)]
        self.fstops = [(0, 3), (s.end("step"), 4), (c("sixty", "累计输入"), 12), (MV + 0.8, 7)]
        self.sfx = [(self.a, "whoosh", 0.16), *[(self.born(i) + 0.1, "tick", 0.05 if i < 8 else 0.025) for i in range(60)], (c("sixty", "累计输入"), "boom", 0.3), (RA, "boom", 0.3), (MV, "whoosh", 0.18), (c("moved", "变成了"), "boom", 0.3)]

    def born(self, i):
        c = self.s.c
        if i < 6:
            return c("why") - 0.6 + i * (c("step", "再加上") + 0.4 - c("why") + 0.6) / 6
        return c("sixty") + 0.2 + (c("sixty", "累计输入") + 0.6 - c("sixty")) * ((i - 6) / 53) ** 0.75

    def build(self):
        h = (0.135, 0.5, 2.6)
        self.hist = self.pool(self.M, h, name="hist", line=0.014, notes=False)
        self.new = self.pool(self.M, (0.135, 0.5, 0.06), name="new", line=0.014, notes=False)
        self.out = self.pool(self.M, (0.135, 0.30, 0.5), name="out", line=0.014, notes=False)

    def update(self, t):
        c = self.s.c
        H = 5.2 / 212.0
        cached = ramp(t, c("ratio", "而且百分之"), c("ratio", "而且百分之") + 1.0)
        haul = ramp(t, c("moved", "搬不搬") - 0.1, c("moved", "搬不搬") + 1.2)
        for i in range(self.M):
            x, a = (i - (self.M - 1) / 2) * self.PX, self.born(i)
            hist, new = (8 + 3.4 * i) * H, 3.4 * H
            g = ease((t - a) / (0.7 if i < 6 else 0.5))
            read = math.exp(-((t - a - 0.35) / 0.25) ** 2)
            wave = 0.35 * haul * (0.5 + 0.5 * math.sin(3.0 * t - 0.35 * i))
            show(self.hist[i], (x, 0, hist * g - 2.6), (0.10 + 0.55 * read + 0.22 * cached + wave, 1, 1, 0 if g > 0 else 1))
            show(self.new[i], (x, 0, hist * g + new + 0.9 * (1 - ease((t - a - 0.35) / 0.4))), (0.9, 1, 0, 1 - ease((t - a - 0.3) / 0.3)), scale=(1, 1, max(0.3, new / 0.12)))
            q = c("sixty", "输出只有") - 0.3
            go = ease((t - q - 0.012 * i) / 0.6)
            show(self.out[i], (x, -2.3, 0.4 * H * 1.0 * go + 0.035 * go - 0.5), (0.95, 1, 0, 0 if go > 0 else 1))

    def tags(self, t):
        c = self.s.c
        v = 1 - ramp(t, c("moved") - 0.3, c("moved") + 0.1)
        q, p = c("sixty", "输出只有"), c("sixty", "累计输入")
        return [(5.4, -2.3, -0.2, T("输出：2.4 万", "output: 24K"), -30, ramp(t, q, q + 0.4) * v, LIGHT), (3.0, 0, 4.9, T("输入：650 万", "input: 6.5M"), -36, ramp(t, p, p + 0.4) * v, LIGHT)]


# ── 四代模型：每个 token 多少字节（对数坐标） ─────────────────────────
class Ladder(World):
    XS = (-6.6, -2.2, 2.2, 6.6)
    U = 1.35                                            # 每个数量级的高度

    def __init__(self, s):
        c = s.c
        super().__init__(s, "ladder", s.end("moved") + 0.7, c("open") - 0.4)
        A, L, b = c("four"), c("ladder"), self.b
        self.at = [c("ladder"), c("ladder", "V 三点二"), c("ladder", "V 四 Flash"), c("ladder", "到 V 四点一")]
        self.cams = [
            (self.a, (-13.0, -10.0, 2.6), (-4.6, 0, 2.6), 32), (A + 1.6, (-8.0, -16.0, 3.8), (-1.6, 0, 3.5), 32), (L + 0.4, (-9.2, -14.5, 4.2), (-3.9, 0, 3.0), 33), (self.at[1] + 0.5, (-4.6, -13.8, 3.9), (-2.2, 0, 2.8), 33), (self.at[2] + 0.5, (1.0, -12.5, 3.2), (1.4, 0, 2.3), 33),
            (c("ladder", "只剩") + 0.5, (6.2, -10.0, 2.6), (4.6, 0, 1.9), 33), (b, (4.6, -4.6, 5.6), (6.0, 0, 0.9), 36)]
        self.fstops = [(0, 5), (A + 1, 12), (L, 6), (self.at[3], 4), (b, 4)]
        self.sfx = [(self.a, "whoosh", 0.14), *[(a, "boom", 0.3) for a in self.at], (b - 0.8, "whoosh", 0.18)]
        self.v = [KV[k] for k in ("v1", "v32", "v4flash", "v41")]

    def h(self, v):
        return self.U * (math.log10(v) - 2)

    def build(self):
        self.cols = self.pool(4, (0.95, 0.95, 2.7), name="col", line=0.02, notes=False)
        faint = S.glow_material("grid", "#5A6484", 0.4)
        self.grid = [Tube(self, [(-9.2, 1.8, self.U * k + 0.02), (9.2, 1.8, self.U * k + 0.02)], 0.012, faint) for k in range(4)]

    def update(self, t):
        c = self.s.c
        for k, g in enumerate(self.grid):
            g.set(ramp(t, c("four", "纵轴") - 0.2 + 0.15 * k, c("four", "纵轴") + 1.0 + 0.15 * k))
        for i, (o, x, v) in enumerate(zip(self.cols, self.XS, self.v)):
            g = pop(t, self.a + 0.3 + 0.25 * i, 1.0) if t > self.a + 0.3 + 0.25 * i else 0
            on = ramp(t, self.at[i] - 0.1, self.at[i] + 0.4) * (1 if i == 3 else 1 - 0.75 * ramp(t, self.at[i + 1] if i < 3 else 0, (self.at[i + 1] if i < 3 else 0) + 0.5))
            show(o, (x, 0, self.h(v) * g - 2.7), (0.08 + 0.5 * on, 1, 0 if i < 2 else 1, 0 if g > 0 else 1))

    def tags(self, t):
        c, out = self.s.c, []
        off = 1 - ramp(t, self.b - 0.5, self.b - 0.1)
        for i, (x, v, n, s) in enumerate(zip(self.XS, self.v, ("V1", "V3.2", "V4-Flash", "V4.1-Flash"), ("389,120", "≈ 46,800", "≈ 3,470", "890"))):
            out += [(x, -0.95, -0.08, n, -30, ramp(t, self.a + 0.8 + 0.25 * i, self.a + 1.3 + 0.25 * i) * 0.85 * off, LIGHT), (x, -0.95, self.h(v) + 0.62, s, -46, ramp(t, self.at[i], self.at[i] + 0.35) * off, LIGHT)]
        for k, s in enumerate(("100", "1K", "10K", "100K")):
            q = c("four", "纵轴") + 0.4 + 0.15 * k
            out.append((-9.5, 1.8, self.U * k + 0.02, s, "R24", ramp(t, q, q + 0.4) * 0.7 * off, LIGHT))
        return out


# ── 890 个字节：每个小方块就是一个字节 ───────────────────────────────
class Bytes(World):
    S0 = 0.26

    def __init__(self, s):
        c = s.c
        super().__init__(s, "bytes", c("open") - 0.4, s.end("sum") + 0.6)
        O, E, L, EN, SU, b = c("open"), c("entry"), c("layers"), c("enc"), c("sum"), self.b
        self.cams = [
            (self.a, (2.2, -5.6, 5.0), (0.2, 0, 1.4), 36), (O + 0.9, (-3.4, -13.5, 4.4), (-1.0, 0, 3.0), 34), (c("entry", "注意力用的") + 0.6, (-3.0, -14.0, 3.2), (-0.9, 0, 3.5), 33), (c("entry", "还有给") + 0.8, (1.4, -14.2, 3.2), (0.0, 0, 3.5), 33), (s.end("entry"), (1.0, -14.6, 3.2), (0.0, 0, 3.5), 33),
            (L - 0.1, (0.9, -14.6, 3.2), (0.0, 0, 3.5), 33), (L + 1.5, (-13.5, -8.5, 3.0), (-5.6, 0, 1.6), 32), (c("layers", "其余的层") - 0.6, (-9.5, -13.0, 3.8), (-1.4, 0, 2.2), 32), (EN - 0.4, (-2.5, -18.0, 4.2), (-0.6, 0, 3.2), 32), (EN + 1.0, (-3.0, -18.0, 4.0), (-1.0, 0, 3.7), 32), (c("enc", "解码器") + 0.8, (1.5, -18.0, 4.0), (0.0, 0, 3.7), 32),
            (SU - 0.7, (2.2, -18.2, 4.0), (0.1, 0, 3.6), 32), (SU + 1.0, (1.0, -11.0, 3.8), (-1.6, 0, 1.9), 33), (b, (-1.4, -9.4, 3.4), (-1.7, 0, 1.7), 33)]
        self.fstops = [(0, 5), (E, 9), (L, 9), (SU, 5)]
        self.sfx = [(O - 0.2, "whoosh", 0.16), (c("entry", "注意力用的"), "sink", 0.14), (c("entry", "加起来"), "boom", 0.3), (L, "whoosh", 0.16), (c("layers", "只有四层"), "boom", 0.3), (EN, "whoosh", 0.16), (c("enc", "解码器"), "whoosh", 0.12), (SU, "whoosh", 0.18), (c("sum") + 0.55, "boom", 0.42)]
        self.r = np.random.default_rng(8).random((890, 3))
        # 各阶段的落点
        q = self.S0 * 1.12
        n = np.arange(890)
        # A：一条缓存 = 288（24×12）+ 68（17×4）
        self.pa = np.zeros((890, 3))
        for i in range(356):
            self.pa[i] = ((i % 24 - 11.5) * q - 2.6, 0, 1.2 + (i // 24) * q) if i < 288 else (((i - 288) % 6 - 2.5) * q + 3.4, 0, 1.2 + ((i - 288) // 6) * q)
        # B：四个缓存层上方：解码器 356，编码器 3×178
        self.src = np.where(n < 356, 3, (n - 356) // 178)
        self.lx = [-8.3, -5.5, -2.7, 1.3]
        self.pb = np.zeros((890, 3))
        for i in range(890):
            k = self.src[i]
            m = i if k == 3 else (i - 356) % 178
            w, dp = 7, 4 if k == 3 else 2                      # 一条 7 宽、2 深；解码器那条没合并，4 深
            self.pb[i] = ((m % w - (w - 1) / 2) * q + self.lx[k], ((m // w) % dp - (dp - 1) / 2) * q, 2.75 + (m // (w * dp)) * q)
        # C：拼成一整块 10×9×10 少 10 个
        self.pc = np.array([((i % 10 - 4.5) * q, ((i // 10) % 9 - 4) * q, 0.18 + (i // 90) * q) for i in range(890)])

    def build(self):
        h = self.S0 / 2
        self.bytes = self.pool(890, (h, h, h), name="byte", line=0.008, notes=False)
        self.plates = self.pool(40, (0.055, 0.85, 1.05), name="layer", line=0.012, notes=False)

    def plate_x(self, i):
        return (i - 19.5) * 0.44 + (0.5 if i >= 20 else -0.5) - 0.0

    def update(self, t):
        c = self.s.c
        E1, E2, E3 = c("entry", "注意力用的") - 0.1, c("entry", "还有给") - 0.1, c("entry", "加起来")
        L, F = c("layers"), c("layers", "只有四层")
        EN, DE, SU = c("enc", "每两个"), c("enc", "解码器"), c("sum")
        hot = {2, 8, 14, 20}
        order = [2, 8, 14, 20]
        gather = ramp(t, E3 - 0.2, E3 + 0.8)
        for i, o in enumerate(self.bytes):
            r = self.r[i]
            # 开场：整块 890 被拆开
            burst = ease((t - c("open") - 0.5 * r[0]) / 1.4)
            p, b, hue, fade = self.pc[i] * [1, 1, 1], 0.42, 0.0 if i < 700 else 1.0, 0.0
            hue = 1.0 if (i >= 288 if i < 356 else (i - 356) % 178 >= 144) else 0.0
            cloud = np.array([0.2, 0.5, 0.5]) + (r - [0.5, 0.5, 0.0]) * [11, 5, 3.6]
            if hue and i < 356:                                 # 索引键的 68 个字节停在右边
                cloud = np.array([4.6, 1.0, 0.8]) + (r - [0.5, 0.5, 0.0]) * [4, 3, 3.6]
            p = p * (1 - burst) + cloud * burst
            fade = 0.0
            if i < 356:
                a = E1 if i < 288 else E2
                g = ease((t - a - 0.9 * r[1]) / 0.9)
                tgt = self.pa[i] + [(0.45 if i < 288 else -0.75) * gather, 0, 0]
                p = p * (1 - g) + tgt * g
                b = 0.25 + 0.25 * g + 0.3 * math.exp(-((t - E3 - 0.5) / 0.35) ** 2)
                away = ease((t - L + 0.3 - 0.3 * r[1]) / 0.6)
                fade = away
            else:
                fade = ease((t - E1 - 0.8 * r[1]) / 0.8)
                b = 0.25
            if t > EN - 0.3:
                k = self.src[i]
                a = (EN + 0.25 * k) if k < 3 else DE
                g = ease((t - a - 0.8 * r[1]) / 0.9)
                start = np.array([self.plate_x(order[k]), 0, 1.2])
                q = ease((t - SU + 0.75 - 0.4 * r[2]) / 0.95)
                p = (start * (1 - g) + self.pb[i] * g) * (1 - q) + self.pc[i] * q + [0, 0, 0.8 * math.sin(math.pi * q)]
                b, fade = 0.45 + 0.4 * math.exp(-((t - SU - 0.65) / 0.4) ** 2), 1 - min(1, 3 * g)
            show(o, p, (b, 1, hue, fade))
        out = ramp(t, SU - 0.2, SU + 0.8)
        for i, o in enumerate(self.plates):
            g = ease((t - L - 0.02 * i) / 0.8)
            on = ramp(t, F - 0.2, F + 0.3) * (i in hot)
            reuse = ramp(t, c("layers", "其余的层"), c("layers", "其余的层") + 0.5) * 0.10 * (0.6 + 0.4 * math.sin(4 * t - 0.4 * i))
            show(o, (self.plate_x(i), 0, 1.09 + 2.5 * (1 - g) + 0.12 * on), (0.06 + 0.6 * on + (0 if i in hot else 0.06 + 1.4 * reuse), 1, 0 if i in hot else 1, max(1 - g, out)))

    def tags(self, t):
        c = self.s.c
        E1, E2, E3, L = c("entry", "注意力用的"), c("entry", "还有给"), c("entry", "加起来"), c("layers")
        off = 1 - ramp(t, L - 0.3, L + 0.1)
        out = [(-2.6, 0, 1.0, T("主 KV：288 字节", "main KV: 288 bytes"), -32, ramp(t, E1 + 0.9, E1 + 1.3) * off, LIGHT), (3.1, 0, 1.0, T("索引键：68 字节", "index key: 68 bytes"), -32, ramp(t, E2 + 0.9, E2 + 1.3) * off, LIGHT)]
        sf = 1 - ramp(t, c("sum") - 0.3, c("sum") + 0.1)
        a = c("layers", "但真正")
        out += [(-5.2, 0, -0.12, T("编码器 20 层", "encoder: 20 layers"), -28, ramp(t, a, a + 0.4) * 0.8 * sf, LIGHT), (5.2, 0, -0.12, T("解码器 20 层", "decoder: 20 layers"), -28, ramp(t, a, a + 0.4) * 0.8 * sf, LIGHT)]
        return out


# ── 四个方向：同一块缓存，依次缩小 ───────────────────────────────────
class Levers(World):
    def __init__(self, s):
        c = s.c
        super().__init__(s, "levers", s.end("sum") + 0.6, s.end("four2") + 0.7)
        A, B1, B2, B3, B4, b = c("levers"), c("four2"), c("four2", "把几个"), c("four2", "让很多层"), c("four2", "最后"), self.b
        self.cams = [
            (self.a, (-9.0, -10.0, 4.0), (-0.6, 0, 2.6), 32), (A + 1.6, (-4.0, -14.5, 5.4), (-0.6, 0, 3.0), 32), (B1, (3.0, -14.5, 5.0), (0.2, 0, 3.0), 32), (B2, (6.8, -12.0, 4.6), (0.6, 0, 2.8), 32), (B3, (7.0, -11.4, 5.6), (0.8, 0, 2.4), 32), (B4, (3.4, -13.0, 6.0), (1.4, 0, 2.2), 32), (b, (1.6, -17.0, 6.0), (3.0, 0, 2.6), 32)]
        self.fstops = [(0, 6), (B1, 9), (B4, 10)]
        self.sfx = [(self.a + 0.2, "whoosh", 0.16), (B1, "sink", 0.18), (B2, "boom", 0.25), (B3, "sink", 0.2), (B4 + 0.3, "whoosh", 0.22), (B4 + 1.4, "boom", 0.3)]

    def build(self):
        self.cubes = self.pool(512, (0.23, 0.23, 0.23), name="cube", line=0.012, notes=False)
        self.gpu = self.pool(1, (2.7, 2.7, 0.10), name="gpu", line=0.03, notes=False)[0]
        self.disk = self.pool(1, (2.0, 2.0, 0.10), name="disk", line=0.03, notes=False)[0]

    def update(self, t):
        c = self.s.c
        B1, B2, B3, B4 = c("four2"), c("four2", "把几个"), c("four2", "让很多层"), c("four2", "最后")
        P = 0.52
        small, merge, share, go = ramp(t, B1, B1 + 1.0), ramp(t, B2, B2 + 1.0), ramp(t, B3, B3 + 1.2), ramp(t, B4 + 0.2, B4 + 1.7)
        for n, o in enumerate(self.cubes):
            i, j, k = n % 8, (n // 8) % 8, n // 64               # i: token，j: 批，k: 层
            g = ease((t - self.a - 0.10 * k - 0.004 * n % 1 * 0.2) / 0.9)
            x, y, z = (i - 3.5) * P, (j - 3.5) * P, 0.46 + k * P
            mi = (i // 4) * 4 + 1.5                              # 4 个 token 合成一条
            x = x * (1 - merge) + (mi - 3.5) * P * merge
            z = z * (1 - share) + 0.46 * share
            x += 7.4 * go
            z += 1.6 * math.sin(math.pi * go)
            s = 1 - 0.42 * small + 0.25 * merge
            lead = (i % 4 == 0) and k == 0
            fade = max(1 - g, merge * (i % 4 != 0) * (merge > 0.97), share * (k > 0) * (share > 0.97))
            puls = max(math.exp(-((t - q - 0.6) / 0.35) ** 2) for q in (B1, B2, B3, B4 + 0.9))
            show(o, (x, y, z + 2.2 * (1 - g)), (0.16 + 0.10 * (k / 7) + 0.3 * puls + 0.35 * share * lead, 1, 0.0 if go < 0.5 else 1.0, fade), scale=(s, s, s))
        show(self.gpu, (0, 0, 0.10), (0.06 + 0.10 * (1 - go), 1, 0, 0))
        show(self.disk, (7.4, 0, 0.10 - 0.5 * (1 - ramp(t, B4 - 0.2, B4 + 0.5))), (0.10 + 0.25 * go, 1, 1, 1 - ramp(t, B4 - 0.2, B4 + 0.5)))

    def tags(self, t):
        c = self.s.c
        A, B4 = c("levers"), c("four2", "最后")
        off = 1 - ramp(t, self.b - 0.4, self.b - 0.05)
        return [(0, -2.8, -0.1, T("显存", "GPU memory"), -30, ramp(t, A + 0.4, A + 0.9) * 0.85 * off, LIGHT), (7.4, -2.1, -0.1, T("内存与 SSD", "DRAM and SSD"), -30, ramp(t, B4 + 0.3, B4 + 0.8) * 0.85 * off, LIGHT)]


# ── 五家的选择：五座塔，每种技术一层 ─────────────────────────────────
class Labs(World):
    XS = (-8.8, -4.4, 0.0, 4.4, 8.8)
    NAMES = ("DeepSeek", "Kimi", "Qwen", "GLM", "MiniMax")
    MODELS = ("V4.1-Flash", "K3.1 Pro", "3.8-Next", "5.2 / 5.3", "M4")
    ROWS = [(("CSA2", "Gated DSA", "QSA", "DSA", "MSA2"), "std", "稀疏注意力"), (("Muon",) * 5, "std", "Muon"), (("DSpark", "EAGLE-3", "MTP", "MTP", "DSpark"), "std", "还有投机"),
            (("", "KDA", "GDN", "KDA", ""), "diff", "要不要混入"), (("mHC", "AttnRes", "Gated Res.", "mHC", ""), "diff", "残差"), (("Engram", "", "N-gram", "", ""), "diff", "要不要加")]
    lights = (("key", (-9, -18, 17), (0, 0, 2), (14, 3), 3600, "#DDE6FF", 0.25), ("rim", (4, 20, 9), (0, 2, 2), (30, 1.6), 3400, "#9DB8FF", 0.25))

    def __init__(self, s):
        c = s.c
        super().__init__(s, "labs", s.end("four2") + 0.7, s.end("blank") + 0.7)
        A, B, D, K, b = c("labs"), c("std"), c("diff"), c("blank"), self.b
        self.cams = [
            (self.a, (-15.5, -9.0, 1.8), (-7.0, 0, 1.4), 32), (A + 1.8, (-7.0, -18.0, 3.2), (-0.9, 0, 1.5), 32), (B + 1.0, (0.5, -21.0, 3.0), (0, 0, 1.9), 32), (s.end("std"), (5.0, -21.5, 3.4), (0.3, 0, 2.3), 32), (D + 1.4, (3.0, -22.0, 4.4), (0.1, 0, 2.9), 32), (s.end("diff"), (-3.4, -22.5, 5.0), (-0.1, 0, 3.3), 32), (b, (-1.0, -23.0, 5.0), (0, 0, 3.3), 32)]
        self.fstops = [(0, 4), (B, 14)]
        self.sfx = [(self.a, "whoosh", 0.14), *[(c(k, p) + 0.3, "boom", 0.22) for _, k, p in self.ROWS]]

    def build(self):
        self.base = self.pool(5, (1.75, 1.0, 0.09), name="base", line=0.02, notes=False)
        self.pl = self.pool(30, (1.5, 0.75, 0.33), name="plate", line=0.02, notes=False)

    Z = staticmethod(lambda r: 0.62 + 0.80 * r)

    def update(self, t):
        c = self.s.c
        K = c("blank")
        for k, o in enumerate(self.base):
            g = ease((t - self.a - 0.12 * k) / 0.9)
            show(o, (self.XS[k], 0, 0.09 - 0.3 * (1 - g)), (0.03, 1, 0, 1 - g))
        for r, (cells, key, ph) in enumerate(self.ROWS):
            a = c(key, ph) - 0.25
            for k, name in enumerate(cells):
                o = self.pl[r * 5 + k]
                g = ease((t - a - 0.09 * k) / 0.7)
                land = max(0, 1 - max(0, t - a - 0.09 * k - 0.55) / 0.7) * (g > 0)
                if name:
                    show(o, (self.XS[k], 0, self.Z(r) + 2.6 * (1 - g)), (0.16 + 0.35 * land, 1, 1 if r < 3 else 0, 1 - g))
                else:                                     # 空格：只剩一个虚影
                    q = ramp(t, K - 0.2, K + 0.4) * (0.6 + 0.4 * math.sin(4 * (t - K)))
                    show(o, (self.XS[k], 0, self.Z(r)), (0.02 + 0.10 * q, 1, 0, 1 - 0.32 * g))

    def tags(self, t):
        c, out = self.s.c, []
        off = 1 - ramp(t, self.b - 0.4, self.b - 0.05)
        for k, x in enumerate(self.XS):
            q = self.a + 0.6 + 0.12 * k
            out += [(x, -1.0, -0.12, self.NAMES[k], -32, ramp(t, q, q + 0.4) * off, LIGHT), (x, -1.0, -0.78, self.MODELS[k], -24, ramp(t, q, q + 0.4) * 0.7 * off, LIGHT)]
        for r, (cells, key, ph) in enumerate(self.ROWS):
            for k, name in enumerate(cells):
                q = c(key, ph) + 0.35 + 0.09 * k
                if name:
                    out.append((self.XS[k], -0.76, self.Z(r) + 0.17, name, -26, ramp(t, q, q + 0.35) * off, LIGHT))
        return out


# ── 路线图：十三块碑 ─────────────────────────────────────────────────
class Road(World):
    PARTS = ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11), (12, 13))
    reach = 60.0

    def __init__(self, s):
        c = s.c
        super().__init__(s, "road", s.end("blank") + 0.7, s.end("care") + 0.5)
        P, N, K, b = c("parts"), c("nb"), c("care"), self.b
        self.at = [c("road"), c("road", "再看主干"), c("road", "然后是"), c("road", "最后是")]
        self.pos = {}
        n = 0
        for g, eps in enumerate(self.PARTS):
            for e in eps:
                self.pos[e] = (n * 1.9 + g * 2.2 - 15.0, 0.9 * math.sin(0.55 * n), g)
                n += 1
        mid = [np.mean([self.pos[e][0] for e in eps]) for eps in self.PARTS]
        self.cams = [(self.a, (mid[0] - 7.5, -7.0, 2.0), (mid[0] - 2.0, 0, 1.6), 32), (P + 1.0, (mid[0] - 6.0, -10.0, 2.8), (mid[0] - 1.8, 0, 2.0), 32),
                     *[(a + 0.8, (m - 4.6, -13.2, 2.6), (m - 2.9, 0, 3.0), 32) for a, m in zip(self.at, mid)],
                     (N + 1.2, (20.0, -9.5, 3.8), (6.0, 0, 2.5), 32), (K + 1.0, (19.8, -13.0, 4.4), (5.8, 0, 2.6), 32), (b, (18.0, -16.0, 4.8), (4.8, 0, 2.6), 32)]
        self.fstops = [(0, 4), (self.at[0], 4), (self.at[3] + 1, 4), (N + 1.2, 9)]
        self.sfx = [(self.a, "whoosh", 0.14), *[(a, "whoosh", 0.14) for a in self.at], *[(a + 0.4, "boom", 0.2) for a in self.at], (N, "whoosh", 0.18)]

    def build(self):
        self.tab = self.pool(13, (0.62, 0.09, 1.15), name="tablet", line=0.02)

    def update(self, t):
        c = self.s.c
        for (e, (x, y, g)), o in zip(self.pos.items(), self.tab):
            j = self.PARTS[g].index(e)
            r = ease((t - self.a - 0.07 * e) / 0.9)
            end = self.at[g + 1] if g < 3 else c("nb")
            on = ramp(t, self.at[g] - 0.1 + 0.14 * j, self.at[g] + 0.4 + 0.14 * j) * (1 - 0.6 * ramp(t, end - 0.2, end + 0.5))
            nb = 0.35 * math.exp(-((t - c("nb", "核心机制") + 0.4 - 0.10 * e) / 0.25) ** 2)
            show(o, (x, y, 1.25 - 2.6 * (1 - r) + 0.25 * on), (0.04 + 0.5 * on + nb, 1, (1, 0, 1, 0)[g], 0), (0, 0, 0.12 * math.sin(e)))

    def tags(self, t):
        c, out = self.s.c, []
        for e, (x, y, g) in self.pos.items():
            q = self.at[g] + 0.14 * self.PARTS[g].index(e)
            v = max(ramp(t, q, q + 0.4) * (1 - ramp(t, c("nb") - 0.4, c("nb"))), 0)
            end = self.at[g + 1] if g < 3 else 1e9
            out.append((x, y - 0.1, 2.9 + 0.25, str(e), -34, v * (1 - ramp(t, end - 0.2, end + 0.3)), LIGHT))
        return out


# ── 主线：输入变长 → 缓存变贵 → 全栈重写 ─────────────────────────────
class Thread(World):
    reach = 60.0
    W, D = 25, 15

    def __init__(self, s):
        c = s.c
        super().__init__(s, "thread", s.end("care") + 0.5, s.ref_total)
        A, C, X, b = c("thread", "输入变长"), c("thread", "缓存变贵"), c("thread", "于是整个"), self.b
        self.cams = [(self.a, (-9.0, -9.0, 2.6), (-3.0, 0, 1.0), 32), (A + 0.8, (-3.6, -13.0, 3.6), (0.4, 0, 1.8), 32), (C + 0.9, (3.0, -14.5, 5.0), (0.4, 0, 2.3), 32), (X + 1.0, (2.0, -13.0, 9.0), (-0.6, 0, 1.0), 32), (s.end("thread") + 0.9, (-5.6, -1.0, 27.0), (-5.6, 0, 0), 38), (b, (-6.2, -0.6, 30.0), (-6.2, 0, 0), 38)]
        self.fstops = [(0, 4), (A, 8), (X, 10), (s.end("thread") + 0.5, 30)]
        self.real = [(s.end("thread") - 0.5, s.end("thread") + 1.0, False)]
        self.sfx = [(A - 0.1, "whoosh", 0.18), (C, "boom", 0.35), (X, "sink", 0.22), (s.end("thread") - 0.6, "whoosh", 0.2)]

    def build(self):
        self.cells = self.pool(self.W * self.D, (0.21, 0.21, 1.6), name="cell", line=0.014, notes=False)

    def update(self, t):
        c = self.s.c
        A, C, X = c("thread", "输入变长") - 0.1, c("thread", "缓存变贵") - 0.1, c("thread", "于是整个")
        end = self.s.end("thread")
        for n, o in enumerate(self.cells):
            i, j = n % self.W, n // self.W
            x, y = (i - (self.W - 1) / 2) * 0.5, (j - (self.D - 1) / 2) * 0.5
            first = i < 4
            g = ease((t - self.a - 0.02 * (i + j)) / 0.7) if first else ease((t - A - 0.055 * (i - 4) - 0.01 * j) / 0.5)
            up = ease((t - C - 0.03 * i) / 1.0)
            h = 0.22 + up * (0.35 + 2.2 * (i / (self.W - 1)) ** 1.6 * (0.75 + 0.25 * math.sin(1.7 * i + 2.3 * j)))
            flip = ease((t - X - 0.045 * (i + j)) / 0.8)                      # 整个技术栈被重写：一波翻新
            h = h * (1 - flip) + (0.22 + 0.10 * ((i * 7 + j * 3) % 5)) * flip
            f = max(0.0, math.exp(-((t - X - 0.045 * (i + j) - 0.4) / 0.25) ** 2))
            hue = 1.0 if flip > 0.5 else 0.0
            b = (0.10 + 0.5 * up * (h / 2.8)) * (1 - flip) + 0.14 * flip + 0.5 * f + 0.4 * max(0, 1 - abs(t - A - 0.055 * (i - 4) - 0.4) / 0.4) * (not first)
            calm = ramp(t, end - 0.4, end + 0.8)
            show(o, (x, y, h - 1.6 - 0.4 * (1 - g)), (b * (1 - calm) + calm * (0.75 if (i, j) == (12, 7) else 0.0), self.realness(x, y), hue * (1 - calm) if (i, j) == (12, 7) else hue, 0 if g > 0 else 1))


T = None


def film(lang):
    global T
    T = (lambda zh, en: zh) if lang == "zh" else (lambda zh, en: en)
    s = Story(EP, lang, LINES)
    c, e = s.c, s.end
    worlds = [Hook(s), Cache(s), Load(s), Ladder(s), Bytes(s), Levers(s), Labs(s), Road(s), Thread(s)]
    B, M, G = "Semibold", "Medium", "Regular"
    cap = lambda text, at: (28, G, [(text, at)])
    X, Y = 0.06, 0.08
    road = Road(s).at
    part = lambda k, name, eps, end: (road[k], end, X, Y, LIGHT, [(34, M, [(T(f"第 {k + 1} 部分", f"Part {k + 1}"), road[k])]), (68, B, [(name, road[k])]), *[(36, M, [(f"{n}  {t}", road[k] + 0.25 + 0.14 * i)]) for i, (n, t) in enumerate(eps)]])
    texts = [
        (1.2, 6.4, 0.07, 0.40, INK, [(34, M, [(T("前沿模型拆解  ·  第零集", "Frontier LLMs, Dissected  ·  Episode 0"), 1.4)]), (T(124, 100), B, [(T("瓶颈搬家了", "The Bottleneck"), c("title", "瓶颈"))]), *([] if lang == "zh" else [(100, B, [("Moved", c("title", "瓶颈") + 0.3)])])]),
        (c("agent") + 0.2, c("agent", "它的上下文") - 0.2, X, Y, INK, [(72, B, [(T("一个编程 Agent，", "A coding agent, "), c("agent")), (T("几小时后", "hours later"), c("agent", "连续"))])]),
        (c("agent", "它的上下文") - 0.15, e("agent") + 0.35, X, Y, INK, [(72, B, [(T("上下文：100 万 token", "Context: 1 million tokens"), c("agent", "它的上下文"))])]),
        (c("store", "用二零") - 0.1, c("small") + 0.1, X, Y, LIGHT, [(130, B, [("389 GB", c("store", "需要三百"))]), (40, M, [(T("记住 100 万 token 要存的 KV Cache", "KV cache for 1 million tokens"), c("store", "用二零"))]), cap(T("DeepSeek-V1（2024 年 1 月），按架构配置折算", "DeepSeek-V1 (Jan 2024), from its config"), c("store", "用二零") + 0.5)]),
        (c("small") + 0.2, e("small") + 0.35, X, Y, LIGHT, [(130, B, [("÷ 437", c("small", "缩小了"))]), (40, M, [(T("V4.1-Flash（2026 年 9 月）：0.89 GB", "V4.1-Flash (September 2026): 0.89 GB"), c("small"))]), cap(T("体积按真实比例：437 块 → 1 块", "Volumes to scale: 437 blocks → 1 block"), c("small", "缩小了") + 0.5)]),
        (c("where") + 0.1, e("where") + 0.4, X, Y, LIGHT, [(84, B, [(T("437 倍，从哪里来？", "Where does 437× come from?"), c("where"))])]),
        (c("why"), e("why") + 0.2, X, Y, LIGHT, [(84, B, [(T("因为工作负载变了。", "The workload changed."), c("why", "因为"))])]),
        (c("step"), e("step") + 0.2, X, Y, LIGHT, [(72, B, [(T("每走一步，", "Every step: "), c("step")), (T("重读全部历史", "reread everything"), c("step", "都要把"))]), (40, M, [(T("再加上新的工具输出", "plus the new tool output"), c("step", "再加上"))])]),
        (c("sixty", "走六十步") - 0.2, e("sixty") + 0.2, X, Y, LIGHT, [(72, B, [(T("60 步之后", "After 60 steps"), c("sixty", "走六十步"))]), cap(T("示意：每步新增 3K 工具输出 + 400 token 回复（假设参数）", "Illustration: +3K tool output and a 400-token reply per step (assumed)"), c("sixty", "走六十步") + 0.4)]),
        (c("ratio"), e("ratio") + 0.2, X, Y, LIGHT, [(110, B, [("270 : 1", c("ratio"))]), (40, M, [(T("输入里 97% 是重复读过的历史", "97% of the input has been read before"), c("ratio", "而且百分之"))])]),
        (c("moved"), e("moved") + 0.4, X, Y, LIGHT, [(64, B, [(T("算得快不快？", "How fast can we compute?"), c("moved", "从算得"))]), (64, B, [(T("存不存得下？", "Can we store it? "), c("moved", "变成了")), (T("搬不搬得动？", "Move it?"), c("moved", "搬不搬"))])]),
        (c("four"), c("ladder") - 0.05, X, Y, LIGHT, [(72, B, [(T("每个 token 占多少字节？", "Bytes per token"), c("four"))]), cap(T("全局 KV 缓存，对数坐标；V3.2 与 V4-Flash 为按论文配置的推算值", "Global KV cache, log scale; V3.2 and V4-Flash estimated from paper configurations"), c("four", "纵轴"))]),
        (c("open"), c("entry") + 0.1, X, Y, LIGHT, [(84, B, [("890 = ？" if lang == "zh" else "890 = ?", c("open"))]), cap(T("每个小方块是一个字节", "Each small cube is one byte"), c("open") + 0.6)]),
        (c("entry"), e("entry") + 0.2, X, Y, LIGHT, [(72, B, [("288 + 68 ", c("entry", "注意力用的")), ("= 356", c("entry", "加起来"))]), (40, M, [(T("512 维 × 4 比特，", "512 dims × 4 bits, "), c("entry", "每维")), (T("外加一把 128 维的索引键", "plus a 128-dim index key"), c("entry", "还有给"))]), cap(T("288 字节含缩放系数", "288 bytes include the scale factors"), c("entry", "每维") + 0.4)]),
        (c("layers"), e("layers") + 0.2, X, Y, LIGHT, [(72, B, [(T("40 层，", "40 layers, "), c("layers")), (T("只有 4 层写缓存", "only 4 write the cache"), c("layers", "只有四层"))])]),
        (c("enc"), c("enc", "解码器") - 0.05, X, Y, LIGHT, [(72, B, [(T("编码器：3 × 356 ÷ 2 ", "Encoder: 3 × 356 ÷ 2 "), c("enc", "每两个")), ("= 534", c("enc", "五百三十四"))]), (40, M, [(T("每两个 token 合并成一条", "Every two tokens share one entry"), c("enc", "每两个"))])]),
        (c("enc", "解码器"), e("enc") + 0.2, X, Y, LIGHT, [(72, B, [(T("解码器：1 × 356 ", "Decoder: 1 × 356 "), c("enc", "解码器")), ("= 356", c("enc", "三百五十六"))]), (40, M, [(T("只有一层，不合并", "One layer, no merging"), c("enc", "解码器") + 0.3)])]),
        (c("sum"), e("sum") + 0.5, X, Y, LIGHT, [(96, B, [("534 + 356 = 890", c("sum"))]), (40, M, [(T("和论文公布的数字一致", "Matches the published number"), c("sum", "和论文"))])]),
        (c("levers"), c("four2") - 0.05, X, Y, LIGHT, [(84, B, [(T("四个方向，效果相乘", "Four levers that multiply"), c("levers", "这背后"))])]),
        (c("four2"), e("four2") + 0.4, X, Y, LIGHT, [(60, B, [(T("更小 ", "Smaller "), c("four2")), (T("× 合并 ", "× merged "), c("four2", "把几个")), (T("× 共用 ", "× shared "), c("four2", "让很多层")), (T("× 搬走", "× moved off"), c("four2", "最后"))])]),
        (c("labs"), c("std") - 0.05, X, 0.06, LIGHT, [(72, B, [(T("五家，各选了什么？", "What did five labs choose?"), c("labs"))])]),
        (c("std"), e("std") + 0.2, X, 0.06, LIGHT, [(56, B, [(T("标配：", "Standard: "), c("std")), (T("稀疏注意力 ", "sparse attention, "), c("std", "稀疏注意力")), (T("· Muon ", "Muon, "), c("std", "Muon")), (T("· 投机解码", "speculative decoding"), c("std", "还有投机"))])]),
        (c("diff"), e("diff") + 0.2, X, 0.06, LIGHT, [(56, B, [(T("分歧：", "Open: "), c("diff")), (T("线性注意力 ", "linear attention, "), c("diff", "要不要混入")), (T("· 残差 ", "residuals, "), c("diff", "残差")), (T("· 查找表", "lookup tables"), c("diff", "要不要加"))])]),
        (c("blank"), e("blank") + 0.4, X, 0.06, LIGHT, [(56, B, [(T("空格 = 报告没提，", "Blank = not reported, "), c("blank")), (T("不等于没用", "not “not used”"), c("blank", "不等于"))]), cap(T("依据各家公开报告整理；Kimi 的稀疏注意力来自二手分析", "From public reports; Kimi's sparse attention is from secondary analysis"), c("blank") + 0.3)]),
        (c("parts"), c("road") - 0.05, X, Y, LIGHT, [(84, B, [(T("四个部分，十三集", "Four parts, thirteen episodes"), c("parts"))])]),
        part(0, T("长上下文", "Long Context"), [(1, T("稀疏注意力", "Sparse Attention")), (2, T("线性注意力的回归", "The Return of Linear Attention")), (3, T("KV Cache 极限压缩", "Extreme KV Cache Compression")), (4, T("缓存住进硬盘", "The Cache Moves to Disk"))], road[1] - 0.02),
        part(1, T("重造主干", "Rebuilding the Backbone"), [(5, T("残差连接革命", "Residuals, Reinvented")), (6, T("MoE 新形态", "New Shapes of MoE")), (7, T("查表式记忆", "Lookup-Table Memory")), (8, T("循环 Transformer", "Looped Transformers"))], road[2] - 0.02),
        part(2, T("更快的训练与推理", "Faster Training & Inference"), [(9, T("Muon 优化器", "The Muon Optimizer")), (10, T("新一代投机解码", "Next-Gen Speculative Decoding")), (11, T("低精度与软硬协同", "Low Precision & Co-Design"))], road[3] - 0.02),
        part(3, T("后训练", "Post-Training"), [(12, T("多教师在线蒸馏", "Multi-Teacher On-Policy Distillation")), (13, T("长程 Agent 的异步 RL", "Async RL for Long-Horizon Agents"))], c("nb") - 0.05),
        (c("nb"), e("nb") + 0.2, X, Y, LIGHT, [(72, B, [(T("每集一个 Notebook", "A notebook for every episode"), c("nb"))]), (40, M, [(T("核心机制，自己跑一遍", "Run the core mechanism yourself"), c("nb", "核心机制"))])]),
        (c("care"), e("care") + 0.3, X, Y, LIGHT, [(72, B, [(T("数字多为厂商自测", "Most numbers are self-reported"), c("care", "报告里的"))]), (40, M, [(T("我们会标明出处和条件", "We give sources and conditions"), c("care", "我们会"))])]),
        (c("thread", "输入变长") - 0.3, e("thread") - 0.1, X, Y, LIGHT, [(64, B, [(T("输入变长 ", "Longer inputs "), c("thread", "输入变长")), (T("→ 缓存变贵 ", "→ costlier cache "), c("thread", "缓存变贵")), (T("→ 全栈重写", "→ a new stack"), c("thread", "于是整个"))])]),
        (e("thread") + 1.0, s.ref_total + 2, 0.07, 0.40, INK, [(34, M, [(T("下一集", "Next"), e("thread") + 1.1)]), (T(110, 96), B, [(T("稀疏注意力", "Sparse Attention"), e("thread") + 1.3)])]),
    ]
    return s, worlds, texts
