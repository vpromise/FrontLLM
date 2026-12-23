"""第 3 集《KV Cache 极限压缩》。贯穿全集的例子：64 个名字的电话本 = 64 个 token。"""
import json
import math

import numpy as np

import stage as S
from stage import ease, ramp
from story import ROOT, Story
from world import INK, LIGHT, Tube, World, clamp, pop, show

EP = "ep03-kv-cache-compression"
R = json.loads((ROOT / EP / "results.json").read_text())
LINES = [
    ("title", "欢迎收看", 0.7, [("第三集", "This is episode"), ("KV Cache", "Extreme")]),
    ("book", "想象一本", 0.5, [("六十四个", "sixty-four"), ("每人一个", "one number"), ("模型读过", "The model"), ("就把它们", "and keeps")]),
    ("budget", "现在，要把", 0.5, [("压到四分", "to a quarter"), ("你会从", "Where")]),
    ("wrong", "压错了地方", 1.0, [("同样的大小", "and at the"), ("答对的比例", "accuracy"), ("掉到三成", "to thirty")]),
    ("axes", "缓存的大小", 0.6, [("每条有多大", "how big"), ("几个 token", "how many tokens"), ("还有几层", "and how many layers")]),
    ("v41", "DeepSeek V 四点一", 1.1, [("三个方向", "works on"), ("每个 token 只剩", "Each token"), ("大约是", "about a quarter")]),
    ("merge", "先看第一刀", 0.5, [("把相邻的", "Take four"), ("压成一条", "and squeeze")]),
    ("blur", "如果内容本来", 1.1, [("没什么损失", "little is"), ("可电话号码", "But phone"), ("四个挤进", "and four of"), ("就容易混", "easily blur")]),
    ("share", "第二刀， 让", 0.5, [("让几层", "sharing across"), ("下面的层", "A lower"), ("上面的层", "and the layers")]),
    ("sense", "直觉是", 0.7, [("每一层看的", "every layer"), ("变的只是", "Only the")]),
    ("modes", "论文给每层", 0.6, [("完整层", "A full"), ("重选层", "A reindex"), ("但重新", "but makes"), ("复用层", "And a reuse")]),
    ("four", "整个模型四十层", 1.1, [("真正在存", "and only"), ("只有四层", "store a")]),
    ("fp", "第三刀， 每个", 0.5, [("每个数只用", "four bits"), ("去掉正负号", "Leaving out"), ("只剩八个", "just eight")]),
    ("outlier", "麻烦的是", 0.5, [("只要有一个", "A single"), ("刻度就被", "stretches"), ("其他数全都", "and every")]),
    ("group", "办法是每十六", 0.5, [("各用各的", "separately"), ("误差从", "the error"), ("降到了", "to nine")]),
    ("qat", "再加上量化", 1.1, [("让模型提前", "lets the")]),
    ("bill", "现在来对账", 0.5, [("先看精度", "Precision"), ("省了一点八", "a factor"), ("再看层数", "Layers"), ("省了五倍", "more than five")]),
    ("back", "但有一项", 0.5, [("上一代是", "The previous"), ("这一代退回", "This one"), ("解码器干脆", "and the decoder")]),
    ("trade", "也就是说", 1.1, [("它宁可少", "it chose"), ("换成多共用", "and share"), ("为什么", "Why"), ("我们做个", "Let's run")]),
    ("exp", "我们训练了一组", 0.5, [("任务就是", "on one task"), ("不压缩的", "Without"), ("基本全对", "they get")]),
    ("same", "同样压到", 0.6, [("跨层共用", "Sharing across"), ("还是基本", "still gets"), ("四合一", "Merging four"), ("只剩三成", "gets only")]),
    ("recipe", "再照着 V", 0.6, [("前半两个", "merge pairs"), ("后半不合并", "no merging"), ("加上四比特", "plus four"), ("只要五十四", "Just fifty"), ("照样几乎", "and still")]),
    ("fair", "要说明的是", 1.1, [("这里的 token", "these tokens"), ("而且训练得", "And with"), ("四合一还会", "the merged")]),
    ("ced", "共用还带来", 0.5, [("解码器这二十", "The global"), ("都来自编码器", "comes from")]),
    ("stop", "所以读输入", 0.6, [("走完一半", "the model can"), ("在小模型上", "In our small"), ("输出一个比特", "the output is")]),
    ("half", "预填充的计算量", 0.6, [("差不多砍掉", "nearly in half"), ("对动不动", "For agents"), ("这很值钱", "this is worth")]),
    ("tail", "只有一个尾巴", 1.1, [("滑动窗口的", "Each layer"), ("还得每层", "computes its"), ("所以最后一小段", "so the last"), ("仍然要走", "has to go")]),
    ("cost", "代价是什么", 0.7, [("只重放一小段", "Replaying"), ("得到的是近似", "gives an"), ("论文说影响", "The paper"), ("但也承认", "but admits"), ("可能会退化", "may degrade")]),
    ("credit", "另外， 它的", 1.1, [("和更大的", "the larger"), ("可模型和", "but the"), ("不能都算", "Compression alone")]),
    ("recap", "记住三件事", 0.6, [("缓存是三个", "The cache is"), ("多共用", "Share more"), ("存得巧", "And clever"), ("还能少算", "halve the")]),
    ("exercise", "给你留一道", 3.8, [("让相邻两个", "Make every"), ("内容完全相同", "identical"), ("看看二合一", "and see")]),
]

GLYPH = ["01110 10001 10001 10001 10001 10001 01110", "00100 01100 00100 00100 00100 00100 01110", "01110 10001 00001 00110 01000 10000 11111", "11110 00001 00001 01110 00001 00001 11110", "10010 10010 10010 11111 00010 00010 00010",
         "11111 10000 11110 00001 00001 10001 01110", "01110 10000 10000 11110 10001 10001 01110", "11111 00001 00010 00100 01000 01000 01000", "01110 10001 10001 01110 10001 10001 01110", "01110 10001 10001 01111 00001 00001 01110"]
V = [np.array([int(c) for c in g.replace(" ", "")], float) for g in GLYPH]
gauss = lambda x: math.exp(-x * x)
GONE = ((0, 0, -9), (0, 0, 0, 1))
_r = np.random.default_rng(5)
ORDER = _r.permutation(64)                                   # 答错时，哪些号码先丢
RANK = np.argsort(ORDER)
NAMES = ("Ada", "Bob", "Cai", "Dan", "Eva", "Fay", "Gus", "Han")
NUMS = _r.integers(100, 999, 8)


# ── 电话本：64 张卡片 → 64 块缓存 → 压到 1/4 → 只答对三成 ─────────────
class Book(World):
    dark_at_start = False
    P = 1.36

    def __init__(self, s):
        c = s.c
        super().__init__(s, "book", 0.0, s.end("wrong") + 0.6)
        A, M, B, Q, W, D, b = c("book"), c("book", "模型读过"), c("budget"), c("budget", "压到四分"), c("wrong"), c("wrong", "掉到三成"), self.b
        self.real = [(M - 0.2, M + 1.9, True)]
        self.cams = [
            (0.0, (-4.9, -0.3, 27.0), (-4.9, 0, 0), 40), (A - 0.3, (-4.7, -0.5, 25.8), (-4.7, 0, 0), 40), (A + 1.4, (-2.0, -15.4, 6.0), (-0.3, -2.0, 1.9), 34), (M - 0.1, (0.6, -15.0, 5.4), (0.0, -2.0, 1.9), 34),
            (B, (4.8, -15.6, 8.4), (0.2, -0.6, 1.8), 32), (Q + 1.2, (6.2, -14.8, 7.2), (0.2, -0.6, 1.7), 32), (W + 1.0, (3.0, -15.4, 9.6), (0.0, -0.4, 1.6), 32), (D + 0.6, (-0.4, -15.4, 10.0), (0, -0.4, 1.6), 32), (b, (-2.6, -15.0, 10.0), (0, -0.4, 1.6), 32)]
        if s.lang == "en":                                      # 英文片名更长：开场退远一点，卡片往右让
            self.cams[:2] = [(0.0, (-6.2, -0.3, 30.0), (-6.2, 0, 0), 40), (A - 0.3, (-6.0, -0.5, 28.8), (-6.0, 0, 0), 40)]
        self.fstops = [(0, 30), (A + 1, 7), (B, 9), (W, 12)]
        self.sfx = [*[(0.5 + 0.03 * k, "tick", 0.02) for k in range(0, 64, 2)], (A - 0.3, "whoosh", 0.18), (M, "scan", 0.08), (M + 0.3, "whoosh", 0.16), (Q, "sink", 0.22), (Q + 0.8, "boom", 0.35), (c("wrong", "同样的大小"), "boom", 0.2), (D - 0.1, "sink", 0.2), (D + 0.4, "boom", 0.4)]

    def build(self):
        self.cards = self.pool(64, (0.56, 0.05, 0.40), name="card", line=0.016)
        self.front8 = self.pool(8, (0.56, 0.05, 0.40), name="front", line=0.016, notes=False)
        self.cubes = self.pool(64, (0.42, 0.42, 0.50), name="cube", line=0.018, notes=False)

    def spot(self, n):
        return (n % 8 - 3.5) * self.P, (n // 8 - 3.5) * self.P

    def update(self, t):
        c = self.s.c
        A, M, Q, W, D = c("book"), c("book", "模型读过"), c("budget", "压到四分"), c("wrong", "答对的比例"), c("wrong", "掉到三成")
        for n in range(64):
            x, y = self.spot(n)
            g = ease((t - 0.4 - 0.028 * n) / 0.7)
            up = ease((t - A + 0.2 - 0.05 * (n // 8)) / 1.1)
            scan = M + 0.1 + 0.16 * (n // 8)
            k = ease((t - scan) / 0.7)
            card = self.front8[n] if n < 8 else self.cards[n]
            if n < 8:
                show(self.cards[n], *GONE)
            show(card, (x, y, (0.06 + 0.36 * up) + 1.4 * (1 - g) - 1.3 * k), (0.8 * gauss((t - scan - 0.05) / 0.25), self.realness(x, y), 0, 1 - min(1, 2.5 * g) if k < 0.98 else 1), (-math.pi / 2 * (1 - up), 0, 0))
            h = 1 - 0.75 * ease((t - Q + 0.1 - 0.012 * (n % 8 + n // 8)) / 0.8)
            ok = ramp(t, W - 0.4 + 0.004 * n, W + 0.1 + 0.004 * n)
            lost = ramp(t, D - 0.3 + 0.014 * RANK[n], D + 0.05 + 0.014 * RANK[n]) if RANK[n] < 45 else 0
            b = 0.16 + 0.55 * gauss((t - scan - 0.5) / 0.4) + 0.35 * gauss((t - Q - 0.5) / 0.35) + 0.42 * ok
            show(self.cubes[n], (x, y, 0.5 * h * k - 0.6 * (1 - k)), (b * (1 - 0.9 * lost), self.realness(x, y), 0, 0 if k > 0 else 1), scale=(1, 1, h))

    def tags(self, t):
        c = self.s.c
        A, N, M = c("book", "六十四个"), c("book", "每人一个"), c("book", "模型读过")
        off = 1 - ramp(t, M - 0.2, M + 0.1)
        out = []
        for n in range(8):
            x, y = self.spot(n)
            out += [(x, y - 0.06, 0.80, NAMES[n], 250, ramp(t, A + 0.05 * n, A + 0.35 + 0.05 * n) * off, INK), (x, y - 0.06, 0.46, str(NUMS[n]), 250, ramp(t, N + 0.05 * n, N + 0.35 + 0.05 * n) * off, INK)]
        return out


# ── 三个数相乘：token × 每条大小 × 层 ─────────────────────────────────
class Axes(World):
    P = 0.54

    def __init__(self, s):
        c = s.c
        super().__init__(s, "axes", s.end("wrong") + 0.6, s.end("v41") + 0.7)
        E, K, L, A, Z, b = c("axes", "每条有多大"), c("axes", "几个 token"), c("axes", "还有几层"), c("v41"), c("v41", "每个 token 只剩"), self.b
        self.cams = [
            (self.a, (2.0, -16.4, 4.4), (0.2, 0, 3.6), 32), (E + 0.4, (9.6, -12.6, 5.6), (1.0, 0, 3.4), 32), (K + 0.6, (7.4, -14.2, 5.2), (0.9, 0, 3.4), 32), (L + 0.8, (5.6, -15.2, 5.0), (0.6, 0, 3.5), 32), (s.end("axes"), (6.4, -15.0, 5.6), (0.6, 0, 3.5), 32),
            (A + 1.6, (4.0, -15.6, 6.0), (0.4, 0, 3.3), 32), (Z + 0.6, (1.0, -14.6, 4.8), (0.2, 0, 2.5), 32), (b, (-1.6, -13.0, 4.0), (0.0, 0, 2.1), 32)]
        self.fstops = [(0, 7), (E, 9)]
        self.at, self.e = (E, K, L), 4 * self.P + 0.25
        self.sfx = [(self.a + 0.1, "whoosh", 0.16), *[(q, "whoosh", 0.14) for q in self.at], *[(q + 0.7, "boom", 0.22) for q in self.at], (Z - 0.2, "whoosh", 0.24), (Z + 0.9, "boom", 0.42)]

    def build(self):
        self.cubes = self.pool(512, (0.235, 0.235, 0.235), name="cube", line=0.012, notes=False)
        e, m = 4 * self.P + 0.25, S.glow_material("axis", "#FFD2A6", 1.6)
        self.ax = [Tube(self, [(e, -e, 0.05), (e, e + 0.6, 0.05)], 0.030, m), Tube(self, [(-e, -e, 0.05), (e + 0.6, -e, 0.05)], 0.030, m), Tube(self, [(-e, -e, 0.05), (-e, -e, 8 * self.P + 0.7)], 0.030, m)]
        self.e = e

    def update(self, t):
        c = self.s.c
        Z = c("v41", "每个 token 只剩") - 0.2
        P3 = c("v41", "三个方向")
        for n, o in enumerate(self.cubes):
            i, j, k = n % 8, (n // 8) % 8, n // 64
            g = ease((t - self.a - 0.08 * k - 0.02 * (i + j)) / 0.9)
            wave = 0
            for q, u in zip(self.at, (j, i, k)):
                wave += 0.55 * gauss((t - q - 0.09 * u) / 0.22) + 0.30 * gauss((t - P3 - 0.15 * self.at.index(q) - 0.05 * u) / 0.2)
            out = ease((t - Z - 0.05 * (7 - k) - 0.02 * ((i * 5 + j * 3) % 7)) / 0.9) if k >= 2 else 0
            keep = 0.5 * ramp(t, Z + 0.5, Z + 1.1) * (k < 2)
            show(o, ((i - 3.5) * self.P, (j - 3.5) * self.P, 0.25 + k * self.P + 0.9 * (1 - g) + 1.6 * out), (0.14 + 0.16 * (k / 7) + wave + keep, 1, 1.0 if keep > 0.2 else 0.0, max(1 - g, out)))
        off = ramp(t, Z - 0.2, Z + 0.4)
        for q, a in zip(self.at, self.ax):
            a.set(ramp(t, q - 0.1, q + 0.8), 1.0, off)

    def tags(self, t):
        c = self.s.c
        Z, e = c("v41", "每个 token 只剩"), self.e
        off = 1 - ramp(t, Z - 0.5, Z - 0.1)
        E, K, L = self.at
        out = [(e + 0.15, e + 0.9, 0.35, T("每条大小", "entry size"), "L36", ramp(t, E + 0.3, E + 0.7) * off, LIGHT), (e + 0.8, -e, 0.10, "token", "L36", ramp(t, K + 0.3, K + 0.7) * off, LIGHT), (-e + 0.25, -e, 8 * self.P + 0.75, T("层", "layers"), "L36", ramp(t, L + 0.3, L + 0.7) * off, LIGHT)]
        return out


# ── 合并：四个数字叠进一块屏 ─────────────────────────────────────────
class Merge(World):
    DIG = (7, 7, 7, 7, 2, 1, 4, 7)
    lights = (("key", (-9, -18, 15), (0, 0, 2), (12, 3), 2600, "#DDE6FF", 0.3), ("rim", (6, 20, 9), (0, 2, 2), (20, 1.6), 2600, "#9DB8FF", 0.3))

    def __init__(self, s):
        c = s.c
        super().__init__(s, "merge", s.end("v41") + 0.7, s.end("blur") + 0.7)
        A, N, X, B, F, b = c("merge"), c("merge", "把相邻的"), c("merge", "压成一条"), c("blur"), c("blur", "可电话号码"), self.b
        G = c("blur", "四个挤进")
        self.cams = [
            (self.a, (-15.0, -11.5, 2.4), (-6.0, 0, 2.2), 32), (N, (-7.0, -20.0, 3.8), (-0.4, 0, 3.0), 32), (X + 0.8, (0.0, -21.5, 4.2), (0.0, 0, 3.1), 32), (B + 0.8, (-6.6, -10.6, 2.7), (-5.5, 0, 2.55), 32), (F - 0.3, (-5.6, -10.4, 2.6), (-5.4, 0, 2.55), 32),
            (F + 1.2, (6.8, -11.6, 2.8), (5.5, 0, 2.6), 32), (G + 0.7, (6.0, -10.6, 2.6), (5.45, 0, 2.55), 32), (b, (1.4, -18.6, 3.6), (0.4, 0, 3.0), 32)]
        self.fstops = [(0, 5), (N, 12)]
        self.fuse = (B + 0.15, G - 0.1)
        self.sfx = [(self.a, "whoosh", 0.16), (X, "whoosh", 0.16), *[(f + 0.2, "whoosh", 0.2) for f in self.fuse], (self.fuse[0] + 1.0, "boom", 0.32), (self.fuse[1] + 1.0, "boom", 0.42)]

    def build(self):
        self.pix = [self.pool(35, (0.185, 0.11, 0.185), name=f"pix{k}", line=0.016, notes=False) for k in range(8)]

    def update(self, t):
        c = self.s.c
        X = c("merge", "压成一条")
        close = ramp(t, X - 0.1, X + 0.8)
        mean = [sum(V[d] for d in self.DIG[q * 4:q * 4 + 4]) / 4 for q in (0, 1)]
        for k in range(8):
            q, w = divmod(k, 4)
            m = ramp(t, self.fuse[q], self.fuse[q] + 1.15)
            pitch = (2.62 - 0.42 * close) * (1 - m)
            x0 = (q - 0.5) * 10.9 + (w - 1.5) * pitch
            y0 = -0.42 * w * math.sin(math.pi * m)
            v = V[self.DIG[k]] * (1 - m) + mean[q] * m
            for j, o in enumerate(self.pix[k]):
                r, cc = divmod(j, 5)
                g = ease((t - self.a - 0.10 * k - 0.012 * j) / 0.6)
                show(o, (x0 + (cc - 2) * 0.42, y0, 0.55 + (6 - r) * 0.42 + 1.2 * (1 - g)), (0.04 + 0.60 * v[j] + 0.3 * v[j] * gauss((t - self.fuse[q] - 1.1) / 0.3), 1, 0, 1 - g if m < 0.985 or w == 0 else 1))

    def tags(self, t):
        c = self.s.c
        B, F = c("blur"), c("blur", "可电话号码")
        return [(-5.45, 0, 0.12, T("内容重复", "repeated content"), -34, ramp(t, B, B + 0.4), LIGHT), (5.45, 0, 0.12, T("彼此无关", "unrelated"), -34, ramp(t, F, F + 0.4), LIGHT)]


# ── 共用：下面存，上面读；三种角色 ───────────────────────────────────
class Share(World):
    DZ = 1.12
    SEL = ({1, 4, 6}, {0, 3, 5}, {0, 3, 5})
    lights = (("key", (-9, -16, 17), (0, 0, 0), (9, 3), 2600, "#DDE6FF", 0.25), ("rim", (10, 22, 9), (0, 2, 0), (16, 1.6), 1500, "#9DB8FF", 0.0), ("kick", (-22, 8, 6), (0, 0, 1), (8, 1.2), 1100, "#FFC9A0", 0.0))

    def __init__(self, s):
        c = s.c
        super().__init__(s, "share", s.end("blur") + 0.7, c("four") - 0.35)
        A, B, U, I, M, b = c("share"), c("share", "下面的层"), c("share", "上面的层"), c("sense"), c("modes"), self.b
        F, X, Y = c("modes", "完整层"), c("modes", "重选层"), c("modes", "复用层")
        self.F, self.z = (F, X, Y), [0.4 + self.DZ * i for i in range(6)]
        self.cams = [
            (self.a, (-9.0, -13.6, 7.4), (0, 0, 4.3), 32), (A + 1.2, (-6.0, -15.6, 6.6), (-0.2, 0, 4.4), 32), (B + 0.4, (-2.0, -16.4, 5.8), (0.2, 0, 4.4), 32), (U + 1.0, (4.4, -16.2, 6.0), (0.8, 0, 4.3), 32), (I + 1.0, (2.4, -15.8, 7.8), (0.4, 0, 4.2), 32), (s.end("sense"), (-0.4, -15.8, 8.2), (0.4, 0, 4.2), 32),
            (M + 1.2, (-2.4, -14.8, 7.4), (1.7, 0, 3.9), 32), (X, (-1.4, -14.6, 7.4), (1.8, 0, 3.9), 32), (b, (0.6, -14.2, 7.2), (1.9, 0, 3.9), 32)]
        self.fstops = [(0, 9)]
        self.sfx = [(self.a, "whoosh", 0.16), (c("share", "让几层") + 0.1, "sink", 0.22), (B, "boom", 0.35), (U, "whoosh", 0.16), (I, "scan", 0.07), (c("sense", "变的只是"), "whoosh", 0.12), *[(q, "boom", 0.26) for q in self.F]]

    def build(self):
        self.plates = self.pool(6, (4.3, 1.0, 0.055), name="plate", line=0.02, notes=False)
        self.cubes = self.pool(48, (0.31, 0.31, 0.31), name="cube", line=0.018, notes=False)
        self.sel = self.pool(48, (0.33, 0.33, 0.06), name="sel", line=0.018, notes=False)
        self.ask = self.pool(6, (0.15, 0.15, 0.15), name="ask", line=0.018, notes=False)
        teal = S.glow_material("read", "#1FD6C4", 1.5)
        z = [0.4 + self.DZ * i for i in range(6)]
        self.read = [Tube(self, [(4.35, 0, z[0] + 0.25), (5.2 + 0.28 * i, 0, z[0] + 0.25), (5.2 + 0.28 * i, 0, z[i] + 0.12), (4.35, 0, z[i] + 0.12)], 0.028, teal, bez=True) for i in range(1, 6)]
        self.z = z

    def update(self, t):
        c = self.s.c
        D, B, U, I, Q, M = c("share", "让几层") + 0.1, c("share", "下面的层"), c("share", "上面的层"), c("sense", "每一层看的"), c("sense", "变的只是"), c("modes")
        F = self.F
        md = ramp(t, M - 0.1, M + 0.9)
        for i, o in enumerate(self.plates):
            g = ease((t - self.a - 0.10 * i) / 0.8)
            keep = i % 2 == 0
            on = 0.16 * ramp(t, F[i // 2] - 0.1, F[i // 2] + 0.4) if keep else 0
            show(o, (0, 0, self.z[i] - 0.055 + 0.7 * (1 - g)), (0.06 + on + 0.05 * (i == 0) * ramp(t, B, B + 0.4), 1, 0 if i == 0 else 1, max(1 - g, 0 if keep else md)))
        for n, o in enumerate(self.cubes):
            i, j = divmod(n, 8)
            x = (j - 3.5) * 1.02
            g = ease((t - self.a - 0.10 * i - 0.03 * j - 0.15) / 0.7)
            f = ease((t - D - 0.10 * i - 0.02 * j) / 0.9) if i else 0
            z = self.z[i] * (1 - f) + self.z[0] * f + 0.31
            b = 0.30 + 0.35 * gauss((t - D - 0.9 - 0.05 * j) / 0.35) * (i == 0) + 0.45 * gauss((t - I - 0.09 * j) / 0.25) * (i == 0)
            b += 0.35 * ramp(t, F[0] + 0.4, F[0] + 0.9) * (j in self.SEL[0]) * (i == 0) - 0.18 * md * (i == 0)
            show(o, (x, 0, z + 0.7 * (1 - g)), (b, 1, 0, 1 - g if i == 0 else max(1 - g, f)))
        for n, o in enumerate(self.sel):                       # 每层挑中的位置
            i, j = divmod(n, 8)
            if i % 2 or i == 0:
                show(o, *GONE)
                continue
            q = i // 2
            hit = j in self.SEL[q]
            at = F[1] if q == 1 else F[2]
            g = ease((t - at - 0.03 * j) / 0.6)
            pick = c("modes", "但重新") if q == 1 else F[2] + 0.9
            on = ramp(t, pick, pick + 0.5) * hit
            show(o, ((j - 3.5) * 1.02, 0, self.z[i] + 0.07 + 0.6 * (1 - g)), (0.07 + 0.62 * on, 1, 1 if q == 1 else 1, 1 - g))
        for i, o in enumerate(self.ask):                       # 每层提问的方式不同
            a = ramp(t, Q - 0.2 + 0.08 * i, Q + 0.2 + 0.08 * i) * (1 - md)
            x = 3.3 * math.sin(0.9 * (t - Q) * (0.7 + 0.12 * i) + 1.9 * i)
            show(o, (x, 0, self.z[i] + (0.95 if i == 0 else 0.30)), (0.9, 1, 1, 1 - a), (0, 0, 0.6 * t + i))
        for i, tu in enumerate(self.read, 1):
            gone = md if i % 2 else 0
            tu.set(ramp(t, U - 0.1 + 0.07 * i, U + 0.7 + 0.07 * i), 1.0 + 0.6 * math.sin(5 * t - i) * (Q < t < M), gone)

    def tags(self, t):
        F = self.F
        out = []
        for q, (a, b) in enumerate(((T("完整层 Full", "Full"), T("自己存 · 自己选", "stores · selects")), (T("重选层 Reindex", "Reindex"), T("借缓存 · 自己选", "borrows · selects")), (T("复用层 Reuse", "Reuse"), T("借缓存 · 借选择", "borrows both")))):
            v = ramp(t, F[q], F[q] + 0.4)
            out += [(6.7, 0, self.z[2 * q] + 0.42, a, "L34", v, LIGHT), (6.7, 0, self.z[2 * q] + 0.02, b, "L26", v * 0.75, LIGHT)]
        return out


# ── 40 层里只有 4 层在存 ─────────────────────────────────────────────
class Forty(World):
    FULL, RE = {2, 8, 14, 20}, {24, 28, 32, 36}

    def __init__(self, s):
        c = s.c
        super().__init__(s, "forty", c("four") - 0.35, s.end("four") + 0.7)
        A, B, D, b = c("four"), c("four", "真正在存"), c("four", "只有四层"), self.b
        self.cams = [(self.a, (-15.0, -7.5, 3.4), (-6.0, 0, 1.6), 32), (B, (-8.0, -15.0, 5.0), (-1.2, 0, 2.6), 32), (D + 0.6, (-2.0, -17.6, 5.6), (-0.2, 0, 2.9), 32), (b, (2.0, -17.8, 5.8), (0.1, 0, 2.9), 32)]
        self.fstops = [(0, 6), (B, 12)]
        self.sfx = [(self.a, "whoosh", 0.16), *[(self.a + 0.03 * i, "tick", 0.025) for i in range(40)], (B, "sink", 0.14), *[(D + 0.12 * k, "boom", 0.24) for k in range(4)]]

    x = staticmethod(lambda i: (i - 19.5) * 0.44 + (0.5 if i >= 20 else -0.5))

    def build(self):
        self.plates = self.pool(40, (0.055, 0.85, 1.05), name="layer", line=0.012, notes=False)
        self.cubes = self.pool(4 * 6, (0.17, 0.17, 0.17), name="kv", line=0.014, notes=False)

    def update(self, t):
        c = self.s.c
        B, D = c("four", "真正在存"), c("four", "只有四层")
        dim = ramp(t, B, B + 0.6)
        for i, o in enumerate(self.plates):
            g = ease((t - self.a - 0.022 * i) / 0.8)
            k = sorted(self.FULL).index(i) if i in self.FULL else 0
            on = ramp(t, D - 0.2 + 0.12 * k, D + 0.2 + 0.12 * k) * (i in self.FULL)
            show(o, (self.x(i), 0, 1.09 + 2.5 * (1 - g) + 0.15 * on), ((0.20 if i not in self.FULL else 0.20) * (1 - 0.65 * dim * (i not in self.FULL)) + 0.5 * on, 1, 0 if i in self.FULL else 1, 1 - g))
        for n, o in enumerate(self.cubes):
            k, j = divmod(n, 6)
            a = D + 0.05 + 0.12 * k + 0.05 * j
            g = ease((t - a) / 0.6)
            show(o, (self.x(sorted(self.FULL)[k]) + (j % 2 - 0.5) * 0.38, (j // 2 - 1) * 0.42, 2.62 + 1.4 * (1 - g)), (0.7, 1, 0, 1 - g))

    def tags(self, t):
        a = self.s.c("four") + 0.6
        return [(-5.2, 0, -0.12, T("编码器 20 层", "encoder: 20 layers"), -30, ramp(t, a, a + 0.4) * 0.85, LIGHT), (5.2, 0, -0.12, T("解码器 20 层", "decoder: 20 layers"), -30, ramp(t, a, a + 0.4) * 0.85, LIGHT)]


# ── 四比特：64 个数贴到八个刻度上；离群值；分组 ───────────────────────
LEVELS = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6])


class Fp4(World):
    OUT, TALL = 37, 4.3

    def __init__(self, s):
        c = s.c
        super().__init__(s, "fp4", s.end("four") + 0.7, s.end("qat") + 0.7)
        A, N, L, O, X, G, E, Q, b = c("fp"), c("fp", "去掉正负号"), c("fp", "只剩八个"), c("outlier"), c("outlier", "只要有一个"), c("group"), c("group", "误差从"), c("qat"), self.b
        BAD = c("outlier", "其他数全都")
        self.cams = [
            (self.a, (-11.5, -7.0, 2.2), (-5.4, 0, 0.9), 34), (N, (-4.6, -11.4, 2.8), (-1.8, 0, 1.6), 33), (L + 1.0, (-1.8, -10.0, 2.4), (-0.8, 0, 1.5), 33), (O, (0.2, -11.6, 2.8), (0.4, 0, 1.8), 33), (X + 1.0, (5.0, -20.5, 4.8), (0.6, 0, 4.2), 32), (BAD + 0.5, (-1.0, -13.4, 2.6), (-1.6, 0, 1.9), 32),
            (G + 1.4, (-2.0, -21.0, 5.2), (0.0, 0, 4.2), 32), (E, (2.2, -21.0, 5.2), (0.2, 0, 4.2), 32), (s.end("group"), (-3.6, -13.0, 2.6), (-3.0, 0, 1.9), 32), (b, (-5.4, -10.4, 2.2), (-3.8, 0, 1.5), 33)]
        self.fstops = [(0, 4), (N, 8), (X + 1, 14), (Q, 8)]
        r = np.random.default_rng(12)
        v = np.clip(np.abs(r.normal(0, 0.55, 64)), 0.10, 1.2)
        v[self.OUT] = 0.7
        self.v0, self.v1 = v, v.copy()
        self.v1[self.OUT] = self.TALL
        snap = lambda x, top: LEVELS[np.abs(x[:, None] * 6 / top[:, None] - LEVELS).argmin(1)] * top / 6
        whole = lambda x: np.full(64, x.max())
        group = np.repeat(self.v1.reshape(4, 16).max(1), 16)
        self.tops = (whole(self.v0), whole(self.v1), group)
        self.q = (snap(self.v0, self.tops[0]), snap(self.v1, self.tops[1]), snap(self.v1, group))
        self.K = 1.45
        self.sfx = [(self.a, "whoosh", 0.14), (L, "scan", 0.07), (L + 0.5, "boom", 0.25), (X, "whoosh", 0.22), (X + 0.6, "boom", 0.4), (BAD, "sink", 0.2), (c("group", "各用各的") - 0.6, "whoosh", 0.2), (c("group", "各用各的") + 0.4, "boom", 0.35), (c("group", "降到了"), "boom", 0.2), (c("qat", "让模型提前"), "whoosh", 0.14)]

    def build(self):
        self.cols = self.pool(64, (0.115, 0.115, 2.75 * self.K / 1.0), name="col", line=0.012, notes=False)
        self.caps = self.pool(64, (0.135, 0.135, 0.022), name="cap", line=0.010, notes=False)
        self.lines = self.pool(32, (2.42, 0.010, 0.012), S.glow_material("level", "#8FA0D8", 0.75))

    def update(self, t):
        c = self.s.c
        L, X, BAD, G, Q = c("fp", "只剩八个"), c("outlier", "只要有一个"), c("outlier", "其他数全都"), c("group", "各用各的") - 0.6, c("qat", "让模型提前")
        K = self.K
        s0, s1, s2 = ramp(t, L + 0.3, L + 1.0), ramp(t, X, X + 0.8), ramp(t, G + 0.4, G + 1.4)
        gap = 0.62 * ramp(t, G - 0.1, G + 1.0)
        qat = ramp(t, Q, Q + 1.4)
        H = 2.75 * K
        for n in range(64):
            g4 = n // 16
            x = (n - 31.5) * 0.30 + (g4 - 1.5) * gap
            g = ease((t - self.a - 0.012 * n) / 0.8)
            true = self.v0[n] + (self.v1[n] - self.v0[n]) * s1
            bad = ramp(t, BAD - 0.3 + 0.004 * n, BAD + 0.3 + 0.004 * n)
            val = true * (1 - s0) + self.q[0][n] * s0
            if n == self.OUT:
                val = true
            else:
                val = val * (1 - bad) + self.q[1][n] * bad
            val = val * (1 - s2) + self.q[2][n] * s2
            true = true * (1 - 0.9 * qat) + self.q[2][n] * 0.9 * qat
            miss = min(1, 2.6 * abs(val - true)) * s0
            hot = 0.5 * s1 * (n == self.OUT) * (1 - s2 * 0.6)
            show(self.cols[n], (x, 0, val * K * g - H + 0.02), (0.20 + 0.30 * miss * (n != self.OUT) + hot, 1, 0, 0 if g > 0 else 1))
            cap = ramp(t, L - 0.3, L + 0.2)
            show(self.caps[n], (x, 0, true * K * g + 0.03), (0.75, 1, 1, 1 - cap))
        for m, o in enumerate(self.lines):
            g4, k = divmod(m, 8)
            top = self.tops[0][0] * (1 - s1) + self.tops[1][0] * s1
            top = top * (1 - s2) + self.tops[2][16 * g4] * s2
            a = ramp(t, L - 0.1 + 0.09 * k, L + 0.3 + 0.09 * k)
            show(o, ((g4 - 1.5) * (4.8 + gap), 0.24, LEVELS[k] / 6 * top * K + 0.03), (1, 1, 0, 1 - a))

    def tags(self, t):
        return []


# ── 对账：3,471 → 1,919 → 366 → 914 → 890 ────────────────────────────
class Bill(World):
    XS = (-7.6, -3.8, 0.0, 3.8, 7.6)

    def __init__(self, s):
        c = s.c
        super().__init__(s, "bill", s.end("qat") + 0.7, s.end("trade") + 0.7)
        a = R["account"]
        v = a["v4"]
        self.v = [v, v / a["entry_size"], v / a["entry_size"] / a["layers"], v / a["entry_size"] / a["layers"] / a["sequence"], a["v41"]]
        A, P, L, B, Bk, TR, M, b = c("bill"), c("bill", "先看精度"), c("bill", "再看层数"), c("back"), c("back", "这一代退回"), c("trade"), c("trade", "换成多共用"), self.b
        self.at = [self.a + 0.1, P, L, Bk, TR]
        self.cams = [
            (self.a, (-13.0, -14.6, 3.4), (-5.4, 0, 3.6), 32), (P + 0.6, (-8.6, -17.4, 4.0), (-3.8, 0, 4.0), 32), (L + 0.8, (-4.6, -18.4, 4.2), (-2.2, 0, 4.0), 32), (B, (-0.8, -17.6, 4.2), (-0.4, 0, 3.8), 32), (Bk + 0.8, (4.6, -13.6, 3.4), (2.4, 0, 2.6), 32), (s.end("back"), (5.2, -13.6, 3.4), (2.8, 0, 2.6), 32),
            (TR + 1.4, (3.0, -20.6, 4.8), (0.4, 0, 4.0), 32), (b, (-2.0, -21.0, 5.0), (0.0, 0, 4.0), 32)]
        self.fstops = [(0, 6), (P, 10), (TR, 14)]
        self.sfx = [(self.a, "boom", 0.3), (P, "whoosh", 0.14), (P + 0.8, "boom", 0.25), (L, "whoosh", 0.14), (L + 0.9, "boom", 0.35), (B, "sink", 0.12), (Bk, "whoosh", 0.16), (Bk + 0.8, "boom", 0.35), (TR + 0.6, "boom", 0.25)]
        self.U = 5.3 / v

    def build(self):
        self.cols = self.pool(5, (0.95, 0.95, 2.75), name="col", line=0.02, notes=False)

    def update(self, t):
        c = self.s.c
        for i, o in enumerate(self.cols):
            a = self.at[i]
            if i == 0:
                x, h, vis = self.XS[0], self.v[0] * pop(t, a, 1.0) if t > a else 0, t > a
            else:
                go, dn = ramp(t, a - 0.1, a + 0.7), ramp(t, a + 0.4, a + 1.3)
                x = self.XS[i - 1] + (self.XS[i] - self.XS[i - 1]) * go
                h, vis = self.v[i - 1] + (self.v[i] - self.v[i - 1]) * dn, t > a - 0.1
            nxt = self.at[i + 1] if i < 4 else 1e9
            on = ramp(t, a, a + 0.5) * (1 - 0.6 * ramp(t, nxt, nxt + 0.6))
            hot = 0.25 * ramp(t, c("back"), c("back") + 0.4) * (1 - ramp(t, c("trade"), c("trade") + 0.4)) * (i == 3)
            show(o, (x, 0, h * self.U - 2.75 + 0.01), (0.10 + 0.40 * on + hot, 1, (0, 1, 1, 0, 1)[i], 0 if vis else 1))

    def tags(self, t):
        out = []
        names = (T("上一代 V4-Flash", "V4-Flash"), T("每条更小", "smaller entries"), T("更少的层在存", "fewer layers"), T("合并得更少", "less merging"), "V4.1-Flash")
        vals = ("≈ 3,470", "÷ 1.8", "÷ 5.25", "× 2.5", "890")
        for i, (x, n, s) in enumerate(zip(self.XS, names, vals)):
            a = self.at[i] + (0.7 if i else 0.4)
            out += [(x, -1.0, -0.08, n, -28, ramp(t, a, a + 0.4) * 0.85, LIGHT), (x, 0.95, self.v[i] * self.U + 0.92, s, -44, ramp(t, a + 0.2, a + 0.6), LIGHT)]
        return out


# ── 实验：每块板 64 个号码，亮的是答对的 ─────────────────────────────
class Exam3(World):
    XS = (-7.2, -2.4, 2.4, 7.2)
    KEYS = ("baseline", "share across layers", "merge 4", "V4.1 style")
    lights = (("key", (-9, -18, 15), (0, 0, 2), (14, 3), 2800, "#DDE6FF", 0.3), ("rim", (6, 20, 9), (0, 2, 2), (24, 1.6), 2800, "#9DB8FF", 0.3))

    def __init__(self, s):
        c = s.c
        super().__init__(s, "exam", s.end("trade") + 0.7, s.end("fair") + 0.7)
        A, N, SM, SH, M4, V4, F54, FA, UP, b = c("exp"), c("exp", "不压缩的"), c("same"), c("same", "跨层共用"), c("same", "四合一"), c("recipe"), c("recipe", "只要五十四"), c("fair"), c("fair", "四合一还会"), self.b
        self.born = (self.a, SM - 0.2, SM, V4 - 0.1)
        self.lit = (c("exp", "基本全对") - 0.5, c("same", "还是基本") - 0.4, c("same", "只剩三成") - 0.4, c("recipe", "照样几乎") - 0.5)
        self.cams = [
            (self.a, (-13.0, -11.0, 2.6), (-6.8, 0, 2.9), 33), (N, (-8.4, -12.6, 3.0), (-6.6, 0, 3.0), 33), (SM + 1.0, (-1.6, -17.0, 3.8), (-1.2, 0, 3.2), 33), (SH + 0.5, (-2.4, -14.4, 3.4), (-1.4, 0, 3.1), 33), (M4 + 0.5, (2.8, -14.0, 3.4), (1.2, 0, 3.1), 33), (V4 + 0.8, (7.0, -14.0, 3.4), (5.6, 0, 3.1), 33), (F54 + 0.6, (4.4, -19.6, 4.4), (0.7, 0, 3.3), 32),
            (s.end("recipe"), (1.2, -20.4, 4.6), (0.2, 0, 3.4), 32), (FA + 1.6, (-0.6, -20.0, 4.6), (0.2, 0, 3.4), 32), (UP + 0.6, (2.6, -14.2, 3.6), (1.6, 0, 3.1), 33), (b, (3.2, -13.8, 3.6), (1.7, 0, 3.1), 33)]
        self.fstops = [(0, 5), (N, 9), (F54, 14)]
        self.sfx = [(self.a, "whoosh", 0.14), *[(q, "whoosh", 0.12) for q in self.born[1:]], *[(q + 0.4, "boom", 0.3) for q in self.lit], (UP, "sink", 0.14)]
        self.res = [R["stress"][k] for k in self.KEYS]

    def build(self):
        self.tiles = [self.pool(64, (0.158, 0.07, 0.158), name=f"tile{k}", line=0.014, notes=False) for k in range(4)]
        self.bars = self.pool(4, (1.45, 0.34, 0.17), name="bar", line=0.018, notes=False)

    def update(self, t):
        c = self.s.c
        UP = c("fair", "四合一还会")
        rel = ramp(t, c("fair", "这里的 token"), c("fair", "这里的 token") + 0.5) * (1 - ramp(t, c("fair", "而且训练得"), c("fair", "而且训练得") + 0.4))
        for k in range(4):
            right = round(64 * self.res[k]["acc"])
            for n, o in enumerate(self.tiles[k]):
                r, i = divmod(n, 8)
                g = ease((t - self.born[k] - 0.05 * r - 0.02 * i) / 0.6)
                q = self.lit[k] + 0.05 * i + 0.03 * r
                ok = ramp(t, q, q + 0.3) * (RANK[n] >= 64 - right)
                if k == 2 and 64 - 46 <= RANK[n] < 64 - right:           # 训练 3 倍时长：72%
                    ok = ramp(t, UP + 0.04 * (RANK[n] - 18), UP + 0.4 + 0.04 * (RANK[n] - 18))
                show(o, (self.XS[k] + (i - 3.5) * 0.37, 0, 1.45 + (7 - r) * 0.37 + 1.0 * (1 - g)), (0.05 + 0.50 * ok + 0.25 * ok * gauss((t - q - 0.3) / 0.25) + 0.05 * rel * (0.5 + 0.5 * math.sin(5 * t + 2.1 * n)), 1, 1, 1 - g))
            g = ease((t - self.born[k] - 0.3) / 0.9)
            w = max(0.001, self.res[k]["bytes"] / 256 * g)
            show(self.bars[k], (self.XS[k] - 1.45 * (1 - w), -0.9, 0.18), (0.5, 1, 0, 0 if g > 0 else 1), scale=(w, 1, 1))

    def tags(self, t):
        c = self.s.c
        UP = c("fair", "四合一还会")
        out = []
        for k, n in enumerate((T("不压缩", "no compression"), T("跨层共用", "shared across layers"), T("四合一", "four into one"), T("V4.1 的搭法", "V4.1 recipe"))):
            a, q = self.born[k] + 0.6, self.lit[k] + 0.3
            up = ramp(t, UP + 0.7, UP + 1.1) if k == 2 else 0
            out += [(self.XS[k], -1.3, -0.06, f"{n} · {self.res[k]['bytes']:.0f} B", -26, ramp(t, a, a + 0.4) * 0.9, LIGHT), (self.XS[k], 0, 5.0, f"{self.res[k]['acc']:.0%}", -44, ramp(t, q, q + 0.4) * (1 - up), LIGHT)]
            if k == 2:
                out.append((self.XS[k], 0, 5.0, "72%", -44, up, LIGHT))
        return out


# ── 编码器-解码器：计算量就是一张 层 × token 的面积 ────────────────────
class Ced(World):
    NX, NY, P = 40, 22, 0.46
    reach = 60.0
    lights = (("key", (-9, -16, 17), (0, 0, 0), (9, 3), 2600, "#DDE6FF", 0.25), ("rim", (10, 22, 9), (0, 2, 0), (16, 1.6), 1500, "#9DB8FF", 0.0), ("kick", (-22, 8, 6), (0, 0, 1), (8, 1.2), 1100, "#FFC9A0", 0.0))

    def __init__(self, s):
        c = s.c
        super().__init__(s, "ced", s.end("fair") + 0.7, s.end("tail") + 0.7)
        A, D, E, ST, BI, H, AG, TL, LS, b = c("ced"), c("ced", "解码器这二十"), c("ced", "都来自编码器"), c("stop", "走完一半"), c("stop", "输出一个比特"), c("half"), c("half", "对动不动"), c("tail"), c("tail", "所以最后一小段"), self.b
        self.cams = [
            (self.a, (-15.0, -15.0, 5.4), (-3.4, 0, 1.6), 32), (A + 1.8, (-7.0, -18.6, 8.6), (-0.4, -0.5, 2.4), 32), (E + 0.4, (2.0, -18.6, 8.2), (0.9, -0.5, 2.4), 32), (c("stop"), (3.0, -18.8, 9.2), (0.6, -0.5, 2.3), 32), (ST + 1.0, (0.4, -19.2, 10.6), (0.2, -0.3, 2.0), 32), (H, (-2.0, -19.2, 11.0), (0.0, -0.3, 2.0), 32), (AG + 1.0, (-5.0, -18.8, 10.2), (-0.3, -0.3, 2.0), 32),
            (TL + 0.8, (3.0, -16.4, 7.0), (2.4, -1.6, 2.0), 32), (LS + 1.0, (7.8, -15.4, 5.8), (3.4, -2.4, 1.8), 32), (b, (9.4, -15.0, 5.8), (3.2, -2.2, 1.8), 32)]
        self.fstops = [(0, 6), (A + 1, 14), (LS, 10)]
        self.sfx = [(self.a, "whoosh", 0.16), (A + 0.4, "scan", 0.08), (E, "whoosh", 0.18), (ST, "sink", 0.24), (ST + 0.7, "boom", 0.4), (BI, "boom", 0.2), (c("half", "差不多砍掉"), "boom", 0.3), (LS, "whoosh", 0.18), (c("tail", "仍然要走") + 0.3, "boom", 0.3)]

    def x(self, i):
        return (i - 19.5) * self.P + (0.35 if i >= 20 else -0.35)

    def build(self):
        self.tiles = self.pool(self.NX * self.NY, (0.195, 0.195, 0.10), name="tile", line=0.012, notes=False)
        teal = S.glow_material("arc", "#1FD6C4", 1.5)
        x0 = self.x(19)
        self.arcs = [Tube(self, [(x0, -4.9, 0.25), (x0, -4.9, 0.9 + 0.11 * k), (self.x(20 + k), -4.9, 0.9 + 0.11 * k), (self.x(20 + k), -4.9, 0.25)], 0.022, teal, bez=True) for k in range(0, 20)]

    def update(self, t):
        c = self.s.c
        A, E, ST, HF, TL, LS, AL = c("ced"), c("ced", "都来自编码器"), c("stop", "走完一半"), c("half", "差不多砍掉"), c("tail"), c("tail", "所以最后一小段"), c("tail", "仍然要走")
        own = ramp(t, c("tail", "滑动窗口的"), c("tail", "滑动窗口的") + 0.5) * (1 - ramp(t, LS - 0.2, LS + 0.3))
        for n, o in enumerate(self.tiles):
            i, j = n % self.NX, n // self.NX                     # 层；token（j=0 在最前面，是最后一个 token）
            g = ease((t - self.a - 0.012 * i - 0.01 * j) / 0.6)
            on = ramp(t, A + 0.2 + 0.035 * i, A + 0.7 + 0.035 * i)
            head = 0.35 * gauss((t - A - 0.45 - 0.035 * i) / 0.18)
            b, hue, z = 0.05 + 0.30 * on + head, 0.0, 0.11
            if i == 19:
                b += 0.35 * ramp(t, E - 0.2, E + 0.3) * (1 - ramp(t, ST, ST + 0.5))
            if i >= 20:
                off = ramp(t, ST + 0.02 * (39 - i), ST + 0.6 + 0.02 * (39 - i))
                b = b * (1 - off) + 0.035 * off + 0.05 * own * (0.5 + 0.5 * math.sin(5 * t - 0.5 * i))
                z -= 0.09 * off
                if j < 2:
                    back = ramp(t, LS + 0.045 * (i - 20), LS + 0.4 + 0.045 * (i - 20))
                    b, z = b + 0.55 * back, z + 0.09 * back
            else:
                b += 0.18 * gauss((t - HF - 0.3) / 0.4)
                if j < 2:
                    b += 0.30 * ramp(t, LS - 0.3, LS + 0.1)
            show(o, (self.x(i), (j - 10.5) * self.P + 0.35, z + 0.9 * (1 - g)), (b, 1, hue, 1 - g))
        fade = ramp(t, TL - 0.2, TL + 0.4)
        for k, a in enumerate(self.arcs):
            a.set(ramp(t, E - 0.1 + 0.03 * k, E + 0.6 + 0.03 * k), 1.0, fade)

    def tags(self, t):
        a = self.s.c("ced") + 0.3
        D = self.s.c("ced", "解码器这二十")
        LS = self.s.c("tail", "所以最后一小段")
        return [(-4.9, -5.5, -0.05, T("编码器 20 层", "encoder: 20 layers"), -30, ramp(t, a, a + 0.4) * 0.9, LIGHT), (4.9, -5.5, -0.05, T("解码器 20 层", "decoder: 20 layers"), -30, ramp(t, D, D + 0.4) * 0.9, LIGHT), (-9.9, 0.2, 0.2, T("输入", "input"), "R28", ramp(t, a, a + 0.4) * 0.8 * (1 - ramp(t, LS - 0.8, LS)), LIGHT)]


# ── 代价：精确重放是一个阶梯，有界重放只有最后一列 ────────────────────
class Replay(World):
    NL, NP = 8, 32

    def __init__(self, s):
        c = s.c
        super().__init__(s, "replay", s.end("tail") + 0.7, s.end("cost") + 0.65)
        A, X, Y, P, D, b = c("cost"), c("cost", "只重放一小段"), c("cost", "得到的是近似"), c("cost", "论文说影响"), c("cost", "可能会退化"), self.b
        self.cams = [(self.a, (-12.0, -11.5, 3.0), (-2.6, 0, 2.4), 32), (X, (-3.0, -17.6, 4.0), (0.2, 0, 3.1), 32), (Y + 0.6, (3.8, -16.6, 3.8), (1.6, 0, 3.0), 32), (P + 1.0, (6.4, -15.0, 3.6), (2.4, 0, 2.9), 32), (D, (10.0, -10.8, 3.0), (5.2, 0, 2.5), 32), (b, (10.6, -10.0, 2.9), (5.6, 0, 2.4), 32)]
        self.fstops = [(0, 7), (X, 12), (D, 6)]
        self.sfx = [(self.a, "whoosh", 0.16), (X - 0.1, "sink", 0.22), (X + 0.6, "boom", 0.35), (Y, "whoosh", 0.12), (D, "boom", 0.25)]
        self.r = np.random.default_rng(3).random((8, 32))

    def build(self):
        self.tiles = self.pool(self.NL * self.NP, (0.235, 0.12, 0.235), name="tile", line=0.014, notes=False)

    def update(self, t):
        c = self.s.c
        A, X, Y, D = c("cost"), c("cost", "只重放一小段"), c("cost", "得到的是近似"), c("cost", "可能会退化")
        cut = ramp(t, X - 0.1, X + 0.8)
        for n, o in enumerate(self.tiles):
            l, p = divmod(n, self.NP)
            g = ease((t - self.a - 0.02 * p - 0.04 * l) / 0.7)
            w = (self.NP - 1 - p) // 4                          # 离末尾第几个窗口
            need, keep = w <= self.NL - 1 - l, w == 0
            on = ramp(t, A + 0.1 + 0.05 * w, A + 0.6 + 0.05 * w) * need
            b, hue = 0.04 + 0.34 * on * (keep or 1 - cut), 0.0
            if keep:
                hue = 1.0 if cut > 0.5 else 0.0
                b += 0.18 * cut + 0.35 * gauss((t - X - 0.7) / 0.3)
                flick = ramp(t, D - 0.2, D + 0.3) * (self.r[l, p] > 0.72)
                if flick > 0.4:
                    hue, b = 0.0, 0.35 + 0.35 * math.sin(7 * t + 9 * self.r[l, p]) ** 2
            elif need:
                b += 0.10 * cut * gauss((t - Y - 0.6) / 0.7)
            show(o, ((p - 15.5) * 0.53, 0, 0.32 + l * 0.53 + 1.6 * (1 - g)), (b, 1, hue, 1 - g))

    def tags(self, t):
        c = self.s.c
        X, Y = c("cost", "只重放一小段"), c("cost", "得到的是近似")
        x1 = (31 - 1.5 - 15.5) * 0.53
        return [(x1, 0, -0.02, T("只重放这一段", "replay only this"), -28, ramp(t, X + 0.5, X + 0.9), LIGHT), (-1.6, 0, -0.02, T("精确恢复还需要这些", "exact recovery also needs these"), -28, ramp(t, Y, Y + 0.4) * 0.75, LIGHT)]


# ── 功劳不能都算给压缩 ───────────────────────────────────────────────
class Credit(World):
    def __init__(self, s):
        c = s.c
        super().__init__(s, "credit", s.end("cost") + 0.65, s.end("credit") + 0.7)
        P, M, N, b = c("credit", "和更大的"), c("credit", "可模型和"), c("credit", "不能都算"), self.b
        self.cams = [(self.a, (-8.6, -9.4, 2.2), (-1.2, 0, 2.2), 32), (P + 0.8, (-2.4, -14.0, 3.4), (0.0, 0, 2.8), 32), (M + 1.0, (3.4, -13.4, 3.6), (1.4, 0, 2.9), 32), (b, (5.0, -13.0, 3.6), (1.8, 0, 2.9), 32)]
        self.fstops = [(0, 6), (P, 10)]
        self.sfx = [(self.a, "whoosh", 0.14), (P, "boom", 0.3), (M, "whoosh", 0.16), (M + 0.7, "boom", 0.25), (N, "boom", 0.2)]

    def build(self):
        self.big = self.pool(3, (1.0, 1.0, 0.56), name="pro", line=0.02, notes=False)
        self.part = self.pool(3, (1.0, 1.0, 0.56), name="part", line=0.02, notes=False)

    def update(self, t):
        c = self.s.c
        M, N = c("credit", "可模型和"), c("credit", "不能都算")
        op = ramp(t, M - 0.1, M + 0.9)
        for k in range(3):
            g, h = ease((t - self.a - 0.12 * k) / 0.8), ease((t - self.a - 0.35 - 0.12 * k) / 0.8)
            show(self.big[k], (-2.6, 0, 0.57 + 1.14 * k + 2 * (1 - g)), (0.16, 1, 0, 1 - g))
            on = 0.40 * (ramp(t, M, M + 0.5) * (k > 0) + ramp(t, N - 0.1, N + 0.4) * (k == 0))
            show(self.part[k], (1.6, 0, 0.57 + 1.14 * k + 0.42 * k * op + 2 * (1 - h)), (0.16 + on * (1 if k else 0.8), 1, 1 if k == 0 else 0, 1 - h))

    def tags(self, t):
        c = self.s.c
        M, N = c("credit", "可模型和"), c("credit", "不能都算")
        z = lambda k: 0.57 + 1.56 * k
        out = [(-2.6, -1.05, -0.08, "V4-Pro", -32, ramp(t, self.a + 0.8, self.a + 1.2), LIGHT), (1.6, -1.05, -0.08, "V4.1-Flash", -32, ramp(t, self.a + 1.1, self.a + 1.5), LIGHT)]
        for k, (s, at) in enumerate(((T("缓存压缩", "cache compression"), N), (T("模型结构", "architecture"), M + 0.3), (T("训练数据", "training data"), M + 0.5))):
            out.append((2.95, 0, z(k), s, "L34", ramp(t, at, at + 0.4), LIGHT))
        return out


# ── 小结与练习 ───────────────────────────────────────────────────────
class Recap(World):
    P = 0.56
    reach = 60.0
    lights = (("key", (-9, -16, 17), (0, 0, 0), (9, 3), 2600, "#DDE6FF", 0.25), ("rim", (10, 22, 9), (0, 2, 0), (16, 1.6), 1500, "#9DB8FF", 0.0), ("kick", (-22, 8, 6), (0, 0, 1), (8, 1.2), 1100, "#FFC9A0", 0.0))

    def __init__(self, s):
        c = s.c
        super().__init__(s, "recap", s.end("credit") + 0.7, s.ref_total)
        A, B1, B2, B3, E, PA, TW, b = c("recap"), c("recap", "缓存是三个"), c("recap", "多共用"), c("recap", "存得巧"), c("exercise"), c("exercise", "让相邻两个"), c("exercise", "看看二合一"), self.b
        end = s.end("exercise")
        self.real = [(end - 0.2, end + 1.4, False)]
        self.cams = [
            (self.a, (-8.6, -12.6, 5.0), (0, 0, 3.4), 32), (B1 + 0.8, (-4.0, -15.4, 6.0), (0, 0, 3.4), 32), (B2 + 1.0, (1.4, -13.6, 5.4), (0.6, 0, 2.3), 32), (B3 + 0.8, (3.0, -15.6, 5.4), (2.0, 0, 2.7), 32), (s.end("recap"), (3.4, -15.6, 5.6), (2.0, 0, 2.7), 32), (E + 1.0, (1.0, -11.6, 6.2), (0.1, 0, 1.3), 32), (TW + 1.0, (-2.4, -11.4, 6.0), (0, 0, 1.3), 32), (end, (-3.0, -12.0, 7.0), (-0.4, 0, 1.2), 32), (end + 1.5, (-4.4, -0.8, 19.0), (-4.4, 0, 0), 38), (b, (-4.7, -0.4, 20.4), (-4.7, 0, 0), 38)]
        self.fstops = [(0, 9), (end, 20), (end + 1, 30)]
        self.sfx = [(self.a, "whoosh", 0.14), (B1, "boom", 0.25), (B2, "sink", 0.2), (B2 + 0.7, "boom", 0.35), (B3, "whoosh", 0.14), (c("recap", "还能少算") + 0.2, "boom", 0.3), (PA + 0.3, "whoosh", 0.14), (TW + 0.2, "whoosh", 0.16), (TW + 0.9, "boom", 0.25), (end - 0.2, "whoosh", 0.2)]

    def build(self):
        self.cubes = self.pool(512, (0.245, 0.245, 0.245), name="cube", line=0.012, notes=False)
        self.plates = self.pool(8, (1.3, 1.3, 0.06), name="plate", line=0.02, notes=False)

    def update(self, t):
        c = self.s.c
        B1, B2, B3, H, E, PA, SA, TW = c("recap", "缓存是三个"), c("recap", "多共用"), c("recap", "存得巧"), c("recap", "还能少算"), c("exercise"), c("exercise", "让相邻两个"), c("exercise", "内容完全相同"), c("exercise", "看看二合一")
        for n, o in enumerate(self.cubes):
            i, j, k = n % 8, (n // 8) % 8, n // 64
            g = ease((t - self.a - 0.06 * k - 0.015 * (i + j)) / 0.8)
            f = ease((t - B2 - 0.05 * k) / 0.9) if k else 0
            x, y, z = (i - 3.5) * self.P, (j - 3.5) * self.P, 0.255 + self.P * k * (1 - f)
            same = ramp(t, SA - 0.1 + 0.05 * i, SA + 0.3 + 0.05 * i)
            two = ramp(t, TW, TW + 0.9)
            x += (0.5 - i % 2) * self.P * two * 0.98
            wave = sum(0.4 * gauss((t - B1 - 0.1 - 0.35 * q - 0.05 * u) / 0.2) for q, u in enumerate((j, i, k)))
            b = 0.16 + 0.12 * (k / 7) + wave + (0.32 * ramp(t, B2 + 0.6, B2 + 1.1) + 0.18 * gauss((t - B2 - 1.0) / 0.3) if k == 0 else 0)
            hue = 1.0 if same > 0.5 and (i // 2 + j) % 2 else 0.0
            hide = 1.0 if two > 0.97 and i % 2 else 0.0
            show(o, (x, y, z + 1.5 * (1 - g)), (b, self.realness(x, y), hue, max(1 - g, 1.0 if f > 0.98 else 0, hide)))
        for k, o in enumerate(self.plates):
            g = ease((t - B3 + 0.2 - 0.05 * k) / 0.7)
            off = ramp(t, H - 0.1 + 0.05 * k, H + 0.5 + 0.05 * k) if k >= 4 else 0
            show(o, (5.6, 0, 0.3 + 0.52 * k + 1.2 * (1 - g)), (0.40 * (1 - 0.92 * off), 1, 0, max(1 - g, ramp(t, E - 0.2, E + 0.4), 0.55 * off)))

    def tags(self, t):
        c = self.s.c
        B3, E = c("recap", "存得巧"), c("exercise")
        return [(5.6, -1.4, -0.08, T("预填充要算的层", "layers run in prefill"), -26, ramp(t, B3, B3 + 0.4) * (1 - ramp(t, E - 0.3, E)) * 0.85, LIGHT)]


T = None


def film(lang):
    global T
    T = (lambda zh, en: zh) if lang == "zh" else (lambda zh, en: en)
    s = Story(EP, lang, LINES)
    c, e = s.c, s.end
    worlds = [Book(s), Axes(s), Merge(s), Share(s), Forty(s), Fp4(s), Bill(s), Exam3(s), Ced(s), Replay(s), Credit(s), Recap(s)]
    B, M, G = "Semibold", "Medium", "Regular"
    cap = lambda text, at: (28, G, [(text, at)])
    X, Y = 0.06, 0.08
    big = lambda key, end, *rows: (c(key), end, X, Y, LIGHT, list(rows))
    exam = T("亮的是答对的号码；64 对“名字 → 号码”，4 层小模型，单个随机种子（Notebook 第 3 节）", "Lit = answered correctly; 64 name–number pairs, 4-layer models, single seed (notebook section 3)")
    paper = T("DeepSeek-V4.1-Flash，arXiv 2609.19969", "DeepSeek-V4.1-Flash, arXiv 2609.19969")
    texts = [
        (1.2, c("book") - 0.5, 0.07, 0.36, INK, [(34, M, [(T("前沿模型拆解  ·  第三集", "Frontier LLMs, Dissected  ·  Episode 3"), 1.4)]), (T(112, 92), B, [(T("KV Cache", "Extreme KV Cache"), c("title", "KV Cache"))]), (T(112, 92), B, [(T("极限压缩", "Compression"), c("title", "KV Cache") + 0.6)])]),
        (c("book") + 1.1, c("book", "模型读过") - 0.05, X, Y, INK, [(72, B, [(T("一本 64 人的电话本", "A phone book of 64"), c("book", "六十四个"))])]),
        (c("book", "模型读过") + 0.6, c("budget") - 0.05, X, Y, LIGHT, [(72, B, [(T("每个 token，一份缓存", "One cache entry per token"), c("book", "就把它们"))])]),
        big("budget", c("wrong") - 0.05, (72, B, [(T("压到四分之一，", "Down to a quarter: "), c("budget", "压到四分")), (T("从哪里下手？", "where to cut?"), c("budget", "你会从"))])),
        big("wrong", e("wrong") + 0.4, (72, B, [(T("同样大小：", "Same size: "), c("wrong", "同样的大小")), ("100% ", c("wrong", "答对的比例")), ("→ 30%", c("wrong", "掉到三成"))]), cap(exam, c("wrong") + 0.3)),
        big("axes", e("axes") + 0.4, (72, B, [(T("缓存 = ", "Cache = "), c("axes")), (T("每条大小 ", "entry size "), c("axes", "每条有多大")), (T("× 条数 ", "× entries "), c("axes", "几个 token")), (T("× 层数", "× layers"), c("axes", "还有几层"))])),
        big("v41", e("v41") + 0.4, (72, B, [(T("每个 token 890 字节，", "890 bytes per token, "), c("v41", "每个 token 只剩")), (T("约为上一代的 1/4", "about 1/4"), c("v41", "大约是"))]), cap(T("全局 KV 缓存；" + paper + "。方块为示意", "Global KV cache; " + paper + ". Cubes are illustrative"), c("v41") + 0.4)),
        big("merge", c("blur") - 0.05, (72, B, [(T("第一刀：", "Cut 1: "), c("merge")), (T("四个 token 合一条", "four tokens, one entry"), c("merge", "把相邻的"))])),
        big("blur", e("blur") + 0.4, (72, B, [(T("重复的，合得好；", "Repeats merge well; "), c("blur")), (T("无关的，会糊", "the rest blurs"), c("blur", "可电话号码"))]), cap(T("数字屏是四个数字的逐像素平均", "The screen shows the pixel-wise average of four digits"), c("blur") + 0.6)),
        big("share", c("sense") - 0.05, (72, B, [(T("第二刀：", "Cut 2: "), c("share")), (T("几层共用一份", "layers share one copy"), c("share", "让几层"))])),
        big("sense", c("modes") - 0.05, (72, B, [(T("同一批 token，", "The same tokens, "), c("sense", "每一层看的")), (T("不同的提问", "different questions"), c("sense", "变的只是"))])),
        big("modes", c("four") - 0.4, (72, B, [(T("每层一种角色", "One role per layer"), c("modes"))]), cap(paper, c("modes") + 0.4)),
        big("four", e("four") + 0.4, (72, B, [(T("40 层里，", "Of 40 layers, "), c("four")), (T("只有 4 层在存", "only 4 store"), c("four", "只有四层"))]), cap(T("全局 KV；" + paper, "Global KV; " + paper), c("four") + 0.4)),
        big("fp", c("outlier") - 0.05, (72, B, [(T("第三刀：", "Cut 3: "), c("fp")), (T("4 比特，", "4 bits, "), c("fp", "每个数只用")), (T("8 个刻度", "8 levels"), c("fp", "只剩八个"))]), (34, M, [(T("青色：真实值　橙色：4 比特能表示的值", "teal: true value    orange: what 4 bits can hold"), c("fp", "只剩八个") + 0.4)])),
        big("outlier", c("group") - 0.05, (72, B, [(T("一个离群值，", "One outlier "), c("outlier", "只要有一个")), (T("拖累所有数", "hurts them all"), c("outlier", "其他数全都"))])),
        big("group", c("qat") - 0.05, (72, B, [(T("每 16 个一组，误差 ", "Groups of 16: error "), c("group")), ("21% ", c("group", "误差从")), ("→ 9%", c("group", "降到了"))]), cap(T("512 维、带离群通道的模拟数据（Notebook 第 2 节）；画面为 64 个数的示意", "Simulated 512-dim data with outliers (notebook section 2); the picture shows 64 numbers"), c("group") + 0.4)),
        big("qat", e("qat") + 0.4, (72, B, [(T("量化感知训练：", "Quantization-aware training: "), c("qat")), (T("提前适应", "adapt early"), c("qat", "让模型提前"))])),
        big("bill", c("back") - 0.05, (72, B, [(T("精度省 1.8 倍，", "Precision 1.8×, "), c("bill", "先看精度")), (T("层数省 5.25 倍", "layers 5.25×"), c("bill", "再看层数"))]), cap(T("每个 token 的字节数，按论文配置推算（Notebook 第 1 节）", "Bytes per token, derived from the papers' configurations (notebook section 1)"), c("bill") + 0.4)),
        big("back", c("trade") - 0.05, (72, B, [(T("合并，反而退了一步", "Merging took a step back"), c("back"))]), (40, M, [(T("4 合 1 ", "4 into 1 "), c("back", "上一代是")), (T("→ 2 合 1，", "→ 2 into 1, "), c("back", "这一代退回")), (T("解码器不合并", "none in the decoder"), c("back", "解码器干脆"))])),
        big("trade", e("trade") + 0.4, (72, B, [(T("少合并，", "Merge less, "), c("trade", "它宁可少")), (T("多共用。", "share more. "), c("trade", "换成多共用")), (T("为什么？", "Why?"), c("trade", "为什么"))]), cap(T("最后一步的小差额：去掉了 128 合 1 的那些层", "The small last step: the 128-into-1 layers were removed"), c("trade") + 0.6)),
        big("exp", c("same") - 0.05, (72, B, [(T("小模型查电话本", "Small models, one phone book"), c("exp"))]), cap(exam, c("exp") + 0.4)),
        big("same", c("recipe") - 0.05, (72, B, [(T("同样 64 字节：", "Same 64 bytes: "), c("same")), (T("100% ", "100% "), c("same", "还是基本")), (T("对 30%", "vs 30%"), c("same", "只剩三成"))]), cap(exam, c("same"))),
        big("recipe", c("fair") - 0.05, (72, B, [(T("54 字节，", "54 bytes, "), c("recipe", "只要五十四")), (T("几乎全对", "almost perfect"), c("recipe", "照样几乎"))]), (40, M, [(T("前半 2 合 1 ", "first half 2 into 1 "), c("recipe", "前半两个")), (T("+ 后半不合并 ", "+ second half unmerged "), c("recipe", "后半不合并")), (T("+ 4 比特", "+ 4 bits"), c("recipe", "加上四比特"))])),
        big("fair", e("fair") + 0.4, (72, B, [(T("这是合并最吃亏的情况", "The worst case for merging"), c("fair", "这里的 token"))]), cap(T("四合一的训练步数从 1000 加到 3000，答对 72%", "Training the four-into-one model for 3000 steps instead of 1000: 72%"), c("fair", "而且训练得"))),
        big("ced", c("stop") - 0.05, (72, B, [(T("解码器的全局缓存，", "The decoder's global cache "), c("ced", "解码器这二十")), (T("来自编码器", "comes from the encoder"), c("ced", "都来自编码器"))]), cap(T("每一格 = 一层处理一段输入；" + paper, "Each tile = one layer processing a stretch of input; " + paper), c("ced") + 0.4)),
        big("stop", c("half") - 0.05, (72, B, [(T("走到一半就停，", "Stop halfway, "), c("stop", "走完一半")), (T("输出逐位相同", "bit-identical output"), c("stop", "输出一个比特"))]), cap(T("在没有滑动窗口的小模型上验证（Notebook 第 4 节）", "Checked on a small model without a sliding window (notebook section 4)"), c("stop", "在小模型上"))),
        big("half", c("tail") - 0.05, (72, B, [(T("预填充的计算量，", "Prefill compute, "), c("half")), (T("差不多砍半", "nearly halved"), c("half", "差不多砍掉"))])),
        big("tail", e("tail") + 0.4, (72, B, [(T("最后一小段，", "The last stretch "), c("tail", "所以最后一小段")), (T("要走完全程", "goes all the way"), c("tail", "仍然要走"))]), (40, M, [(T("滑动窗口的缓存，每层得自己算", "Each layer computes its own sliding window cache"), c("tail", "滑动窗口的"))])),
        big("cost", e("cost") + 0.4, (72, B, [(T("只重放一小段 ", "Replay a short stretch "), c("cost", "只重放一小段")), (T("= 近似", "= approximation"), c("cost", "得到的是近似"))]), (40, M, [(T("影响很小，", "Little impact, "), c("cost", "论文说影响")), (T("但边界情况没测全", "but edge cases remain untested"), c("cost", "但也承认"))])),
        big("credit", e("credit") + 0.4, (72, B, [(T("不能都算在压缩头上", "Compression isn't the whole story"), c("credit", "不能都算"))]), cap(T("基座模型自测成绩相当；三块的占比未知，画成一样大只是示意", "Base models score alike (self-reported); the split is unknown, equal sizes are illustrative"), c("credit") + 0.4)),
        big("recap", c("exercise") - 0.05, (60, B, [(T("三个数相乘 ", "Three factors "), c("recap", "缓存是三个")), (T("· 多共用，少合并 ", "· share more, merge less "), c("recap", "多共用")), (T("· 少算一半", "· half the compute"), c("recap", "还能少算"))])),
        big("exercise", e("exercise") - 0.1, (60, B, [(T("练习：让相邻两个 token 完全相同", "Exercise: make neighboring tokens identical"), c("exercise", "让相邻两个"))]), (40, M, [(T("二合一还会掉分吗？", "Does merging pairs still cost accuracy?"), c("exercise", "看看二合一"))])),
        (e("exercise") + 1.4, s.ref_total + 2, 0.07, 0.38, INK, [(34, M, [(T("下一集", "Next"), e("exercise") + 1.5)]), (T(100, 84), B, [(T("缓存住进", "The Cache"), e("exercise") + 1.7)]), (T(100, 84), B, [(T("硬盘", "Moves to Disk"), e("exercise") + 1.9)])]),
    ]
    return s, worlds, texts
