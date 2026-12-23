"""第 9 集《Muon 优化器》。一条线索：一步更新里，各个方向的步长要不要拉平。"""
import json
import math

import stage as S
from stage import ease, ramp
from story import ROOT, Story
from world import INK, LIGHT, World, show, end_card

EP = "ep09-muon-optimizer"
R = json.loads((ROOT / EP / "results.json").read_text())
LINES = [
    ("title", "欢迎收看", 0.7, [("第九集", "This is episode"), ("Muon 优化器", "the Muon optimizer")]),
    ("optim", "前八集改的都是模型", 0.5, [("每一步往哪儿走", "which way each training step goes")]),
    ("bag", "Adam W 把一个权重矩阵", 0.5, [("逐个元素算缩放", "scales each element on its own")]),
    ("matrix", "可权重是矩阵", 0.6, [("隐空间上的算子", "operator acting on the hidden space")]),
    ("spec", "把动量矩阵做个奇异值分解", 0.6, [("最前面几个方向", "the first few directions"), ("一半以上", "more than half")]),
    ("narrow", "按它原样更新", 0.6, [("几百个方向被盖过去了", "hundred get buried")]),
    ("idea", "Muon 的想法很直接", 0.5, [("先把动量矩阵正交化", "Orthogonalize the momentum matrix first")]),
    ("uv", "奇异值分解之后", 0.6, [("设成一", "set every singular value to one"), ("步长全部拉平", "every step length is levelled")]),
    ("cost", "可是奇异值分解", 0.5, [("太贵了", "far too expensive")]),
    ("ns", "Muon 用一个五次多项式", 0.5, [("只有矩阵乘法", "nothing but matrix multiplies")]),
    ("scalar", "这个迭代对矩阵做的事", 0.6, [("同一个标量多项式", "one scalar polynomial")]),
    ("coef", "系数是三点四四四五", 0.6, [("二点零三一五", "two point zero three one five")]),
    ("why", "为什么是这三个数", 0.8, [("不会跑飞", "do not fly off"), ("三点四倍", "three point four")]),
    ("five", "五步就够", 0.5, [("并没有更好", "not any better")]),
    ("moonlight", "Moonshot 用它训了", 0.6, [("百分之五十二", "fifty two percent")]),
    ("scale", "但要把它推到", 0.5, [("还得补两件事", "two things have to be added")]),
    ("wd", "第一件是权重衰减", 0.6, [("一直涨", "keep growing")]),
    ("wd2", "我们跑六百步", 0.6, [("二点九倍", "two point nine"), ("一点七倍", "one point seven")]),
    ("rms", "第二件是更新的尺度", 0.5, [("只取决于形状", "depends only on its shape")]),
    ("lemma", "论文的引理一", 0.6, [("较大的那个", "larger of A and B")]),
    ("trouble", "这很麻烦", 0.5, [("实际步长就不一样", "different real step sizes")]),
    ("fix", "所以把更新乘上零点二", 0.6, [("零点二到零点四", "zero point two and zero point four")]),
    ("reuse", "这一步最实在的好处是", 0.6, [("直接拿来用", "reused as they are")]),
    ("boom", "还有一个坑", 0.5, [("注意力分数爆炸", "exploding attention logits")]),
    ("thousand", "一个九 B 激活", 0.6, [("很快冲过一千", "past a thousand")]),
    ("ours", "我们在一个检索任务上", 0.5, [("一百八十七", "a hundred and eighty seven")]),
    ("clip", "Q K Clip 的做法是", 0.6, [("每个头", "each head")]),
    ("gamma", "超过阈值的头", 0.6, [("根号 gamma", "square root of gamma")]),
    ("perhead", "它不改这一步的前向和反向", 0.6, [("按头做的", "head by head")]),
    ("k2", "K2 用的阈值是一百", 0.6, [("一次 loss 尖峰都没有", "without a single loss spike")]),
    ("off", "更有意思的是", 0.6, [("百分之三十", "thirty percent"), ("不再触发", "stops firing")]),
    ("ours2", "我们的玩具模型上", 0.5, [("回落到一半", "to about half")]),
    ("adopt", "二零二六年", 0.7, [("一万亿", "one trillion"), ("一点六万亿", "one point six trillion")]),
    ("split", "GLM 还加了一个", 0.6, [("各自正交化", "orthogonalizes each head")]),
    ("dist", "分布式这一侧", 0.6, [("需要完整的矩阵", "needs the whole matrix")]),
    ("recap", "记住三件事", 0.6, [("各个方向的步长拉平", "levels the step length"), ("能放大", "let it scale up"), ("按头把注意力分数摁住", "holds the attention logits down")]),
    ("exercise", "给你留一道题", 3.8, [("从五改成一", "from five to one"), ("也成立吗", "hold on your task")]),
]
SOFT = (("key", (-9, -16, 17), (0, 0, 0), (9, 3), 2600, "#DDE6FF", 0.25), ("rim", (10, 22, 9), (0, 2, 0), (16, 1.6), 1500, "#9DB8FF", 0.0), ("kick", (-22, 8, 6), (0, 0, 1), (8, 1.2), 1100, "#FFC9A0", 0.0))


# ── 开场：权重不是一袋数，是矩阵 ───────────────────────────────────
class Bag(World):
    dark_at_start = False
    lights = SOFT                                                # 方块顶面朝上，硬光会直接反进镜头
    N = 8                                                        # N×N 的权重网格

    def __init__(self, s):
        c = s.c
        super().__init__(s, "bag", 0.0, s.end("matrix") + 0.7)
        A, STEP, BG, EACH, MX, OP, b = c("optim"), c("optim", "每一步往哪儿走"), c("bag"), c("bag", "逐个元素算缩放"), c("matrix"), c("matrix", "隐空间上的算子"), self.b
        self.real = [(A - 0.2, A + (3.4 if s.lang == "zh" else 2.6), True)]
        self.cams = [
            (0.0, (-2.6, -12.4, 5.6), (-0.3, 0, 1.2), 34), (A - 0.3, (-4.4, -11.8, 5.4), (-0.5, 0, 1.2), 34), (A + 1.6, (-6.4, -11.2, 4.8), (-0.8, 0, 1.1), 33),
            (STEP + 1.0, (-1.2, -11.8, 5.6), (0, 0, 1.2), 33), (BG + 0.8, (2.6, -11.0, 5.2), (0.6, 0, 1.1), 32), (EACH + 1.0, (-2.0, -10.0, 4.0), (-0.2, 0, 1.0), 31),
            (MX + 0.8, (-5.6, -12.0, 4.4), (-0.6, 0, 1.1), 32), (OP + 1.0, (3.4, -12.2, 4.2), (0.8, 0, 1.1), 31), (b, (0.4, -12.6, 4.6), (0, 0, 1.2), 31)]
        self.fstops = [(0, 30), (A + 1.2, 11), (EACH, 16)]
        self.sfx = [*[(0.5 + 0.05 * k, "tick", 0.02) for k in range(8)], (A - 0.3, "whoosh", 0.18), (BG, "scan", 0.1),
                    *[(EACH + 0.04 * k, "tick", 0.02) for k in range(12)], (MX, "whoosh", 0.2), (OP, "boom", 0.3)]

    def build(self):
        self.cell = self.pool(self.N * self.N, (0.42, 0.42, 0.14), name="bc", line=0.007, notes=False)
        self.ray = self.pool(14, (0.16, 0.16, 0.16), name="br", line=0.005, notes=False)

    def xy(self, n):
        row, col = divmod(n, self.N)
        return (col - (self.N - 1) / 2) * 0.62, (row - (self.N - 1) / 2) * 0.62

    def update(self, t):
        c = self.s.c
        A, STEP, BG, EACH, MX, OP = c("optim"), c("optim", "每一步往哪儿走"), c("bag"), c("bag", "逐个元素算缩放"), c("matrix"), c("matrix", "隐空间上的算子")
        solo = ramp(t, EACH - 0.3, EACH + 0.5) * (1 - ramp(t, MX - 0.2, MX + 0.5))   # 每个元素各缩各的
        for n, o in enumerate(self.cell):
            g = ease((t - self.a + 0.5 - 0.035 * n) / 0.7)
            r = (math.sin(12.9898 * (n + 1)) * 43758.5453) % 1.0                 # 每个元素一个数
            base = 0.26 + 1.30 * r
            wob = 0.5 + 0.5 * math.sin(3.1 * t + 2.7 * n)
            op = ramp(t, MX - 0.2, MX + 0.9)                                      # 从一袋数变回一个算子
            h = base * (1 + 0.85 * wob * solo) * (1 - op) + 0.5 * op
            show(o, (*self.xy(n), h * 0.5), (0.10 + 0.24 * wob * solo + 0.16 * op, 1, 1.0 if op > 0.3 else 0.0, 1 - g), scale=(1, 1, max(h, 0.001)))
        for k, o in enumerate(self.ray):                         # 一束向量穿过这个矩阵，被它变换
            g = ease((t - MX + 0.3 - 0.04 * k) / 0.6)
            u = ((t * 0.42 + k / len(self.ray)) % 1.0)
            y = -4.6 + 9.2 * u
            bend = 1.4 * max(0.0, min(1.0, (y + 0.6) / 1.2)) * math.sin(1.3 * k)
            show(o, (bend, y, 2.4), (0.10 + 0.22 * (0.5 + 0.5 * math.sin(5 * u)), 1, 1.0, max(1 - g, 1 - 4 * u * (1 - u))))

    def tags(self, t):
        c = self.s.c
        EACH, MX, OP = c("bag", "逐个元素算缩放"), c("matrix"), c("matrix", "隐空间上的算子")
        return [
            (0, 0, 3.0, T("AdamW：每个元素各缩各的", "AdamW: every element scaled on its own"), -28, ramp(t, EACH + 0.4, EACH + 0.9) * (1 - ramp(t, MX - 0.3, MX + 0.2)), LIGHT),
            (0, 0, 3.6, T("可它是一个算子", "but it is an operator"), -30, ramp(t, MX + 0.4, MX + 0.9) * (1 - ramp(t, OP, OP + 0.4)), LIGHT),
            (0, 0, 3.6, T("作用在隐空间上", "acting on the hidden space"), -30, ramp(t, OP + 0.3, OP + 0.8), LIGHT)]


# ── 谱：一步更新里，方向极不均匀 ───────────────────────────────────
class Spec(World):
    lights = SOFT
    N = 40                                                       # 画 40 根代表 128 个奇异值

    def __init__(self, s):
        c = s.c
        super().__init__(s, "spec", s.end("matrix") + 0.6, s.end("narrow") + 0.7)
        A, FEW, HALF, NA, BURY, b = c("spec"), c("spec", "最前面几个方向"), c("spec", "一半以上"), c("narrow"), c("narrow", "几百个方向被盖过去了"), self.b
        self.cams = [
            (self.a, (-8.4, -13.4, 5.0), (-1.6, 0, 1.4), 33), (FEW + 0.8, (-3.6, -13.8, 5.2), (-1.8, 0, 1.4), 32), (HALF + 1.0, (-1.0, -15.0, 6.0), (-0.6, 0, 1.6), 32),
            (NA + 0.8, (3.2, -14.2, 5.4), (1.4, 0, 1.4), 31), (BURY + 1.0, (-0.6, -15.4, 6.2), (0, 0, 1.6), 31), (b, (-1.6, -15.6, 6.2), (-0.2, 0, 1.6), 31)]
        self.fstops = [(0, 9), (HALF, 15)]
        self.sfx = [(self.a, "whoosh", 0.16), *[(FEW + 0.06 * k, "tick", 0.03) for k in range(6)], (HALF, "boom", 0.3), (NA, "scan", 0.12), (BURY, "sink", 0.3)]
        self.top8 = R["momentum_spectrum"]["top8_share"]

    def build(self):
        self.bars = self.pool(self.N, (0.22, 0.42, 0.5), name="sb", line=0.006, notes=False)

    def h(self, i):
        return 0.14 + 3.1 * (1.0 / (1 + i)) ** 0.62              # 压缩过的谱形，不然右半边全贴地

    def x(self, i):
        return (i - (self.N - 1) / 2) * 0.33

    def update(self, t):
        c = self.s.c
        A, FEW, HALF, NA, BURY = c("spec"), c("spec", "最前面几个方向"), c("spec", "一半以上"), c("narrow"), c("narrow", "几百个方向被盖过去了")
        for i, o in enumerate(self.bars):
            g = ease((t - self.a + 0.5 - 0.018 * i) / 0.7)
            head = (i < 8) * ramp(t, FEW, FEW + 0.6)             # 前八根：占了一半能量
            dim = (i >= 8) * ramp(t, BURY, BURY + 0.7)           # 其余的被盖过去
            hv = self.h(i)
            show(o, (self.x(i), 0, hv * 0.5), (0.08 + 0.32 * head - 0.04 * dim, 1, 0.0 if head > 0.3 else 1.0, 1 - g), scale=(1, 1, max(hv, 0.001)))

    def tags(self, t):
        c = self.s.c
        A, FEW, HALF, NA, BURY = c("spec"), c("spec", "最前面几个方向"), c("spec", "一半以上"), c("narrow"), c("narrow", "几百个方向被盖过去了")
        return [
            (0, 0, 4.4, T("动量矩阵的奇异值", "singular values of the momentum matrix"), -28, ramp(t, A + 0.5, A + 1.0) * (1 - ramp(t, HALF - 0.3, HALF + 0.2)), LIGHT),
            (self.x(4), 0, self.h(0) + 0.6, T(f"前 8 个方向占 {self.top8:.0%}", f"top 8 directions hold {self.top8:.0%}"), -28, ramp(t, HALF + 0.3, HALF + 0.8) * (1 - ramp(t, BURY - 0.3, BURY + 0.2)), LIGHT),
            (self.x(26), 0, 1.5, T("其余几百个方向，这一步几乎没动", "the other few hundred barely move"), "L26", ramp(t, BURY + 0.4, BURY + 0.9), LIGHT),
            (0, 0, -0.75, T("模拟，Notebook 第 1 节", "Simulation, notebook section 1"), -21, ramp(t, HALF + 0.6, HALF + 1.1), LIGHT)]


# ── 正交化：把奇异值全设成 1 ───────────────────────────────────────
class Orth(World):
    lights = SOFT
    N = 40

    def __init__(self, s):
        c = s.c
        super().__init__(s, "orth", s.end("narrow") + 0.6, s.end("scalar") + 0.7)
        A, FIRST, UV, ONE, FLAT, CO, DEAR, NS, ONLYM, SC, POLY, b = (
            c("idea"), c("idea", "先把动量矩阵正交化"), c("uv"), c("uv", "设成一"), c("uv", "步长全部拉平"),
            c("cost"), c("cost", "太贵了"), c("ns"), c("ns", "只有矩阵乘法"), c("scalar"), c("scalar", "同一个标量多项式"), self.b)
        self.cams = [
            (self.a, (-8.6, -13.6, 5.2), (-1.6, 0, 1.4), 33), (FIRST + 0.8, (-3.0, -14.2, 5.4), (-0.8, 0, 1.5), 32), (UV + 0.8, (1.6, -14.8, 5.8), (0.6, 0, 1.6), 32),
            (FLAT + 1.0, (-1.4, -15.2, 6.0), (0, 0, 1.6), 31), (CO + 0.8, (3.4, -14.4, 5.4), (1.2, 0, 1.4), 31), (NS + 0.8, (-2.6, -14.6, 5.6), (-0.4, 0, 1.5), 31),
            (ONLYM + 1.0, (2.0, -14.0, 5.4), (0.8, 0, 1.5), 31), (SC + 0.8, (-1.0, -15.2, 6.2), (0, 0, 1.6), 31), (POLY + 1.0, (1.6, -15.4, 6.2), (0.6, 0, 1.6), 31), (b, (-0.4, -15.6, 6.2), (0, 0, 1.6), 31)]
        self.fstops = [(0, 9), (FLAT, 15)]
        self.sfx = [(self.a, "whoosh", 0.16), (FIRST, "scan", 0.12), (ONE, "boom", 0.3), *[(FLAT + 0.03 * k, "tick", 0.02) for k in range(10)],
                    (CO, "sink", 0.28), (NS, "whoosh", 0.18), *[(ONLYM + 0.18 * k, "tick", 0.05) for k in range(5)], (SC, "scan", 0.1)]

    def build(self):
        self.bars = self.pool(self.N, (0.22, 0.42, 0.5), name="ob", line=0.006, notes=False)
        self.line = self.pool(1, (self.N * 0.33 + 0.5, 0.08, 0.05), name="ol", line=0.006, notes=False)[0]
        self.step = self.pool(5, (0.42, 0.42, 0.16), name="os", line=0.008, notes=False)

    def h0(self, i):
        return 0.14 + 3.1 * (1.0 / (1 + i)) ** 0.62

    def x(self, i):
        return (i - (self.N - 1) / 2) * 0.33

    def update(self, t):
        c = self.s.c
        A, FIRST, UV, ONE, FLAT, CO, DEAR, NS, ONLYM, SC, POLY = (
            c("idea"), c("idea", "先把动量矩阵正交化"), c("uv"), c("uv", "设成一"), c("uv", "步长全部拉平"),
            c("cost"), c("cost", "太贵了"), c("ns"), c("ns", "只有矩阵乘法"), c("scalar"), c("scalar", "同一个标量多项式"))
        exact = ramp(t, ONE - 0.2, FLAT + 0.5)                   # 一次到位的 SVD 版本
        redo = ramp(t, CO + 0.3, CO + 1.0)                       # 太贵，退回去
        TARGET = 1.9
        for i, o in enumerate(self.bars):
            g = ease((t - self.a + 0.4 - 0.012 * i) / 0.6)
            lvl = exact * (1 - redo)
            if t > NS - 0.3:                                     # Newton-Schulz：分五步推上去
                k = min(5.0, max(0.0, (t - NS + 0.3) / 0.42))
                lvl = max(lvl, 1 - (1 - min(1.0, (self.h0(i) / TARGET) ** (0.72 ** k))) * (1 - min(1.0, k / 5)) ** 0 if False else min(1.0, 1 - (1 - self.h0(i) / TARGET) * (0.58 ** k)) if self.h0(i) < TARGET else 1.0)
            hv = self.h0(i) * (1 - lvl) + TARGET * lvl
            show(o, (self.x(i), 0, hv * 0.5), (0.08 + 0.26 * lvl, 1, 1.0, 1 - g), scale=(1, 1, max(hv, 0.001)))
        lg = ease((t - ONE + 0.2) / 0.6)
        show(self.line, (0, 1.1, TARGET), (0.09 + 0.10 * math.sin(1.8 * t), 1, 1.0, 1 - lg))
        for k, o in enumerate(self.step):                        # 五步的计数块
            g = ease((t - NS + 0.2 - 0.42 * k) / 0.4)
            lit = ramp(t, NS + 0.42 * k, NS + 0.3 + 0.42 * k)
            show(o, ((k - 2) * 0.72, -2.4, 0.26), (0.10 + 0.28 * lit, 1, 1.0, 1 - g))

    def tags(self, t):
        c = self.s.c
        FIRST, ONE, FLAT, DEAR, NS, ONLYM, SC, POLY = (
            c("idea", "先把动量矩阵正交化"), c("uv", "设成一"), c("uv", "步长全部拉平"), c("cost", "太贵了"),
            c("ns"), c("ns", "只有矩阵乘法"), c("scalar"), c("scalar", "同一个标量多项式"))
        return [
            (0, 1.1, 2.9, T("奇异值全部设成 1：UVᵀ", "every singular value set to 1:  UVᵀ"), -28, ramp(t, ONE + 0.3, ONE + 0.8) * (1 - ramp(t, DEAR - 0.3, DEAR + 0.2)), LIGHT),
            (0, 0, 4.1, T("可是 SVD 在训练循环里太贵", "but an SVD is far too expensive in a training loop"), -28, ramp(t, DEAR + 0.3, DEAR + 0.8) * (1 - ramp(t, NS - 0.3, NS + 0.2)), LIGHT),
            (0, -2.4, -0.1, T("Newton-Schulz，五步，只有矩阵乘法", "Newton-Schulz: five steps, matrix multiplies only"), -27, ramp(t, ONLYM + 0.3, ONLYM + 0.8), LIGHT),
            (0, 0, 4.1, T("对每个奇异值作用同一个多项式", "one polynomial applied to every singular value"), -27, ramp(t, POLY + 0.3, POLY + 0.8), LIGHT)]


# ── 系数：一条曲线决定一切 ─────────────────────────────────────────
class Coef(World):
    lights = SOFT
    M = 34

    def __init__(self, s):
        c = s.c
        super().__init__(s, "coef", s.end("scalar") + 0.6, s.end("moonlight") + 0.7)
        A, LAST, WHY, FLY, X34, FIVE, NOBET, ML, PCT, b = (
            c("coef"), c("coef", "二点零三一五"), c("why"), c("why", "不会跑飞"), c("why", "三点四倍"),
            c("five"), c("five", "并没有更好"), c("moonlight"), c("moonlight", "百分之五十二"), self.b)
        self.cams = [
            (self.a, (-9.4, -10.0, 4.4), (-1.4, 0, 1.6), 33), (LAST + 0.8, (-2.6, -10.6, 4.6), (-0.4, 0, 1.7), 32), (WHY + 0.8, (2.4, -10.2, 4.2), (0.8, 0, 1.6), 32),
            (FLY + 1.0, (0.2, -11.0, 4.8), (0.2, 0, 1.8), 31), (X34 + 1.0, (-3.2, -9.6, 3.8), (-1.2, 0, 1.4), 31), (FIVE + 0.8, (1.2, -11.4, 5.0), (0.2, 0, 1.8), 31),
            (ML + 0.8, (-1.8, -11.8, 5.4), (-0.2, 0, 1.8), 31), (PCT + 1.0, (1.4, -12.0, 5.4), (0.4, 0, 1.8), 31), (b, (-0.4, -12.2, 5.4), (0, 0, 1.8), 31)]
        self.fstops = [(0, 9), (X34, 14)]
        self.sfx = [(self.a, "whoosh", 0.16), *[(A + 0.1 + 0.2 * k, "tick", 0.04) for k in range(3)], (WHY, "scan", 0.12), (FLY, "tick", 0.06), (X34, "boom", 0.28),
                    (FIVE, "tick", 0.06), (ML, "whoosh", 0.16), (PCT, "boom", 0.32)]
        self.pct = 0.52

    def build(self):
        self.muon = self.pool(self.M, (0.16, 0.16, 0.16), name="cm", line=0.005, notes=False)
        self.old = self.pool(self.M, (0.14, 0.14, 0.14), name="co", line=0.004, notes=False)
        self.diag = self.pool(self.M, (0.09, 0.09, 0.06), name="cd", line=0.003, notes=False)
        self.fist = self.pool(3, (0.5, 0.5, 0.18), name="cf", line=0.008, notes=False)

    def px(self, u):
        return -3.6 + 7.2 * u                                    # σ ∈ [0, 1.3] → x

    def pz(self, v):
        return 0.15 + 2.5 * v                                    # f(σ) ∈ [0, 1.8] → z

    def update(self, t):
        c = self.s.c
        A, LAST, WHY, FLY, X34, FIVE, ML, PCT = (
            c("coef"), c("coef", "二点零三一五"), c("why"), c("why", "不会跑飞"), c("why", "三点四倍"), c("five"), c("moonlight"), c("moonlight", "百分之五十二"))
        a, bq, cq = 3.4445, -4.7750, 2.0315
        for i in range(self.M):
            u = i / (self.M - 1)
            sig = 1.3 * u
            g = ease((t - self.a + 0.4 - 0.022 * i) / 0.6)
            hot = ramp(t, FLY - 0.2, FLY + 0.6) * max(0.0, 1 - abs(sig - 1.0) * 5)          # 1 附近的不动点
            low = ramp(t, X34 - 0.2, X34 + 0.6) * max(0.0, 1 - sig * 6)                     # 很小的 σ
            show(self.muon[i], (self.px(u), 0, self.pz(min(1.75, a * sig + bq * sig**3 + cq * sig**5))), (0.11 + 0.30 * (hot + low), 1, 1.0, 1 - g))
            og = ease((t - WHY + 0.3 - 0.022 * i) / 0.6)
            show(self.old[i], (self.px(u), 1.5, self.pz(1.5 * sig - 0.5 * sig**3)), (0.07 + 0.05 * math.sin(2 * t + i), 1, 0.0, 1 - og))
            dg = ease((t - A + 0.4 - 0.02 * i) / 0.6)
            show(self.diag[i], (self.px(u), -1.5, self.pz(sig)), (0.05, 1, 0.5, 1 - dg))
        for k, o in enumerate(self.fist):                        # 三个系数
            g = ease((t - A + 0.3 - 0.2 * k) / 0.5)
            lit = ramp(t, A + 0.2 * k, A + 0.6 + 0.2 * k) * (1 - ramp(t, WHY - 0.3, WHY + 0.3))
            show(o, ((k - 1) * 1.5, -3.2, 0.24), (0.10 + 0.26 * lit, 1, 1.0, 1 - g))

    def tags(self, t):
        c = self.s.c
        A, LAST, WHY, FLY, X34, FIVE, NOBET, ML, PCT = (
            c("coef"), c("coef", "二点零三一五"), c("why"), c("why", "不会跑飞"), c("why", "三点四倍"), c("five"), c("five", "并没有更好"), c("moonlight"), c("moonlight", "百分之五十二"))
        out = [((k - 1) * 1.5, -3.2, -0.15, v, -22, ramp(t, A + 0.3 + 0.2 * k, A + 0.8 + 0.2 * k) * (1 - ramp(t, WHY - 0.3, WHY + 0.3)), LIGHT)
               for k, v in enumerate(("3.4445", "−4.7750", "2.0315"))]
        return out + [
            (self.px(1.0), 0, self.pz(1.0) + 0.7, T("f(1) ≈ 1：不动点", "f(1) ≈ 1: a fixed point"), -26, ramp(t, FLY + 0.3, FLY + 0.8) * (1 - ramp(t, X34 - 0.3, X34 + 0.2)), LIGHT),
            (self.px(0.05), 0, 1.9, T("σ 很小时，一步放大 3.44 倍", "for tiny σ, one step amplifies ×3.44"), "R26", ramp(t, X34 + 0.3, X34 + 0.8) * (1 - ramp(t, FIVE - 0.3, FIVE + 0.2)), LIGHT),
            (self.px(0.78), 1.5, self.pz(1.0) + 0.3, T("经典 Newton-Schulz（1.5, −0.5）", "classic Newton-Schulz (1.5, −0.5)"), "L22", ramp(t, WHY + 0.5, WHY + 1.0) * (1 - ramp(t, FIVE - 0.3, FIVE + 0.2)), LIGHT),
            (0, 0, 4.6, T("五步就够：十步更准，但训练没有更好", "five steps: ten is more accurate, not better"), -27, ramp(t, NOBET + 0.3, NOBET + 0.8) * (1 - ramp(t, ML, ML + 0.4)), LIGHT),
            (0, 0, 4.6, T(f"Moonlight：约 {self.pct:.0%} 的训练算力，追平 AdamW", f"Moonlight: AdamW quality at about {self.pct:.0%} of the FLOPs"), -27, ramp(t, PCT + 0.3, PCT + 0.8), LIGHT),
            (0, 0, 4.0, T("arXiv 2502.16982 §3", "arXiv 2502.16982 §3"), -21, ramp(t, PCT + 0.6, PCT + 1.1), LIGHT)]


# ── 放大要补的两件事 ───────────────────────────────────────────────
class Scale(World):
    lights = SOFT
    SHAPES = 5

    def __init__(self, s):
        c = s.c
        super().__init__(s, "scale", s.end("moonlight") + 0.6, s.end("reuse") + 0.7)
        A, TWO, WD, GROW, SIX, R29, R17, RM, SHAPE, LE, BIG, TR, DIFF, FX, RANGE, RE, ASIS, b = (
            c("scale"), c("scale", "还得补两件事"), c("wd"), c("wd", "一直涨"), c("wd2"), c("wd2", "二点九倍"), c("wd2", "一点七倍"),
            c("rms"), c("rms", "只取决于形状"), c("lemma"), c("lemma", "较大的那个"), c("trouble"), c("trouble", "实际步长就不一样"),
            c("fix"), c("fix", "零点二到零点四"), c("reuse"), c("reuse", "直接拿来用"), self.b)
        self.cams = [
            (self.a, (-10.0, -10.8, 5.0), (-1.6, 0, 1.4), 33), (TWO + 0.8, (-3.0, -11.4, 5.2), (-0.6, 0, 1.5), 32), (WD + 0.8, (-4.4, -11.2, 4.8), (-3.4, 0, 1.4), 32),
            (GROW + 1.0, (-4.8, -10.4, 4.2), (-4.0, 0, 1.3), 31), (R29 + 0.8, (-3.4, -11.0, 4.6), (-3.4, 0, 1.4), 31), (R17 + 1.0, (-2.0, -11.4, 4.8), (-2.6, 0, 1.4), 31),
            (RM + 0.8, (4.0, -11.0, 4.8), (2.6, 0, 1.4), 32), (LE + 0.8, (3.0, -10.4, 4.2), (2.6, 0, 1.2), 31), (TR + 0.8, (4.4, -10.8, 4.6), (2.8, 0, 1.3), 31),
            (FX + 0.8, (2.6, -11.4, 5.0), (2.4, 0, 1.4), 31), (RANGE + 1.0, (3.4, -11.8, 5.2), (2.6, 0, 1.4), 31), (RE + 0.8, (0.0, -13.0, 6.0), (0, 0, 1.6), 31),
            (ASIS + 1.0, (-1.2, -13.2, 6.0), (-0.2, 0, 1.6), 31), (b, (0.4, -13.4, 6.0), (0, 0, 1.6), 31)]
        self.fstops = [(0, 9), (GROW, 14)]
        self.sfx = [(self.a, "whoosh", 0.16), (WD, "scan", 0.12), *[(GROW + 0.08 * k, "tick", 0.03) for k in range(8)], (R29, "boom", 0.28), (R17, "sink", 0.3),
                    (RM, "whoosh", 0.18), *[(LE + 0.1 * k, "tick", 0.03) for k in range(5)], (TR, "scan", 0.1), (FX, "tick", 0.06), (RANGE, "boom", 0.3), (RE, "whoosh", 0.16), (ASIS, "boom", 0.28)]
        self.ratio = (R["weight_decay"]["wd = 0"]["ratio"], R["weight_decay"]["wd = 0.1"]["ratio"])
        self.lem = R["lemma1"]

    def build(self):
        self.curve0 = self.pool(18, (0.24, 0.24, 0.22), name="w0", line=0.006, notes=False)
        self.curve1 = self.pool(18, (0.24, 0.24, 0.22), name="w1", line=0.006, notes=False)
        self.raw = self.pool(self.SHAPES, (0.5, 0.5, 0.5), name="sr", line=0.008, notes=False)
        self.fit = self.pool(self.SHAPES, (0.5, 0.5, 0.5), name="sf", line=0.008, notes=False)

    def update(self, t):
        c = self.s.c
        A, WD, GROW, R29, R17, RM, SHAPE, LE, TR, FX, RANGE, RE = (
            c("scale"), c("wd"), c("wd", "一直涨"), c("wd2", "二点九倍"), c("wd2", "一点七倍"), c("rms"), c("rms", "只取决于形状"),
            c("lemma"), c("trouble"), c("fix"), c("fix", "零点二到零点四"), c("reuse"))
        for k in range(18):                                      # 左：权重尺度随步数
            u = k / 17
            g0 = ease((t - self.a + 0.4 - 0.04 * k) / 0.6)
            g1 = max(ease((t - R17 + 0.3 - 0.05 * k) / 0.5), 0.5 * ease((t - self.a + 0.4 - 0.04 * k) / 0.6))
            show(self.curve0[k], (-5.9 + 2.2 * u, 0, 0.3 + 1.9 * u * self.ratio[0] / 3.0), (0.07 + 0.21 * ramp(t, GROW - 0.3, R29 + 0.5), 1, 0.0, 1 - g0))
            show(self.curve1[k], (-3.1 + 2.2 * u, 0, 0.3 + 1.9 * u * self.ratio[1] / 3.0), (0.07 + 0.21 * ramp(t, R17, R17 + 0.5), 1, 1.0, 1 - g1))
        for i, row in enumerate(self.lem):                       # 右：五种形状的更新尺度
            g = ease((t - LE + 0.3 - 0.1 * i) / 0.5)
            x = 2.4 + (i - (self.SHAPES - 1) / 2) * 0.80
            hv = 0.3 + 12.0 * row["rms"]
            show(self.raw[i], (x, -1.0, hv * 0.5), (0.09 + 0.24 * ramp(t, TR - 0.2, TR + 0.6), 1, 0.0, 1 - g), scale=(0.9, 1.2, max(hv, 0.001)))
            fg = ease((t - FX + 0.3 - 0.1 * i) / 0.5)
            hf = 0.3 + 12.0 * row["matched"]
            show(self.fit[i], (x, 1.6, hf * 0.5), (0.09 + 0.26 * ramp(t, RANGE - 0.2, RANGE + 0.6), 1, 1.0, 1 - fg), scale=(0.9, 1.2, max(hf, 0.001)))

    def tags(self, t):
        c = self.s.c
        WD, GROW, R29, R17, RM, SHAPE, LE, BIG, TR, DIFF, FX, RANGE, RE, ASIS = (
            c("wd"), c("wd", "一直涨"), c("wd2", "二点九倍"), c("wd2", "一点七倍"), c("rms"), c("rms", "只取决于形状"),
            c("lemma"), c("lemma", "较大的那个"), c("trouble"), c("trouble", "实际步长就不一样"), c("fix"), c("fix", "零点二到零点四"), c("reuse"), c("reuse", "直接拿来用"))
        off = 1 - ramp(t, RM - 0.4, RM)
        return [
            (-4.8, 0, 0.3 + 1.9 * self.ratio[0] / 3.0 + 0.8, T(f"不加权重衰减：×{self.ratio[0]:.1f}", f"no weight decay: ×{self.ratio[0]:.1f}"), -26, ramp(t, R29 + 0.3, R29 + 0.8) * off, LIGHT),
            (-2.0, 0, 0.3 + 1.9 * self.ratio[1] / 3.0 + 0.8, T(f"加上之后：×{self.ratio[1]:.1f}", f"with it: ×{self.ratio[1]:.1f}"), -26, ramp(t, R17 + 0.3, R17 + 0.8) * off, LIGHT),
            (-3.4, 0, 3.6, T("权重尺度（600 步）", "weight scale over 600 steps"), -24, ramp(t, GROW + 0.4, GROW + 0.9) * off, LIGHT),
            (2.4, -1.0, 2.6, T("更新尺度 ≈ 1 / √max(A,B)", "update scale ≈ 1 / √max(A,B)"), -27, ramp(t, BIG + 0.3, BIG + 0.8) * (1 - ramp(t, RANGE - 0.3, RANGE + 0.2)), LIGHT),
            (2.4, -1.0, 2.1, T("形状一变，实际步长就变", "change the shape, change the real step"), -24, ramp(t, DIFF + 0.3, DIFF + 0.8) * (1 - ramp(t, RANGE - 0.3, RANGE + 0.2)), LIGHT),
            (2.4, 1.6, 3.6, T("× 0.2 √max(A,B) 之后：全部落在 0.2", "after × 0.2 √max(A,B): all at 0.2"), -27, ramp(t, RANGE + 0.3, RANGE + 0.8), LIGHT),
            (0, 0, 5.0, T("为 AdamW 调好的学习率，直接拿来用", "the learning rate tuned for AdamW is reused as is"), -28, ramp(t, ASIS + 0.3, ASIS + 0.8), LIGHT),
            (0, 0, 4.4, T("arXiv 2502.16982 §2.3 · Notebook 第 5 节", "arXiv 2502.16982 §2.3 · notebook section 5"), -21, ramp(t, ASIS + 0.6, ASIS + 1.1), LIGHT)]


# ── 注意力分数爆炸与 QK-Clip ───────────────────────────────────────
class Boom(World):
    lights = SOFT
    K = 26
    HEADS = 8

    def __init__(self, s):
        c = s.c
        super().__init__(s, "boom", s.end("reuse") + 0.6, s.end("perhead") + 0.7)
        A, EXPL, TH, K1000, OURS, P187, CL, EACH, GA, SQRT, PH, BYH, b = (
            c("boom"), c("boom", "注意力分数爆炸"), c("thousand"), c("thousand", "很快冲过一千"), c("ours"), c("ours", "一百八十七"),
            c("clip"), c("clip", "每个头"), c("gamma"), c("gamma", "根号 gamma"), c("perhead"), c("perhead", "按头做的"), self.b)
        self.cams = [
            (self.a, (-9.6, -10.4, 4.6), (-1.4, 0, 1.6), 33), (EXPL + 0.8, (-2.4, -11.0, 5.0), (-0.4, 0, 1.8), 32), (K1000 + 0.8, (1.8, -12.2, 6.4), (0.4, 0, 2.2), 31),
            (OURS + 0.8, (-1.4, -11.6, 5.6), (0, 0, 1.9), 31), (P187 + 1.0, (2.4, -11.8, 5.8), (0.6, 0, 2.0), 31), (CL + 0.8, (-3.4, -11.0, 4.8), (-1.0, 0, 1.6), 31),
            (EACH + 1.0, (1.0, -10.6, 4.2), (0.6, 0, 1.4), 31), (GA + 0.8, (-2.0, -11.4, 5.0), (-0.2, 0, 1.7), 31), (SQRT + 1.0, (2.2, -11.6, 5.2), (0.6, 0, 1.7), 31),
            (PH + 0.8, (-1.0, -11.0, 4.4), (0, 0, 1.5), 31), (BYH + 1.0, (1.6, -11.2, 4.6), (0.4, 0, 1.5), 31), (b, (0.0, -11.6, 4.8), (0, 0, 1.6), 31)]
        self.fstops = [(0, 9), (K1000, 15)]
        self.sfx = [(self.a, "whoosh", 0.16), (EXPL, "scan", 0.12), *[(TH + 0.05 * k, "tick", 0.025) for k in range(10)], (K1000, "boom", 0.36),
                    (OURS, "tick", 0.06), (P187, "boom", 0.3), (CL, "whoosh", 0.18), (GA, "tick", 0.06), (SQRT, "sink", 0.3), (PH, "tick", 0.06), (BYH, "boom", 0.26)]
        self.tau = R["qk_clip"]["tau"]
        self.peak = R["qk_clip"]["plain_peak"]

    def build(self):
        self.curve = self.pool(self.K, (0.15, 0.15, 0.15), name="qc", line=0.005, notes=False)
        self.bar = self.pool(1, (6.2, 0.10, 0.06), name="qt", line=0.006, notes=False)[0]
        self.heads = self.pool(self.HEADS, (0.52, 0.52, 0.22), name="qh", line=0.008, notes=False)

    def cx(self, u):
        return -3.0 + 6.0 * u

    def update(self, t):
        c = self.s.c
        A, EXPL, TH, K1000, OURS, P187, CL, EACH, GA, SQRT, PH, BYH = (
            c("boom"), c("boom", "注意力分数爆炸"), c("thousand"), c("thousand", "很快冲过一千"), c("ours"), c("ours", "一百八十七"),
            c("clip"), c("clip", "每个头"), c("gamma"), c("gamma", "根号 gamma"), c("perhead"), c("perhead", "按头做的"))
        held = ramp(t, SQRT - 0.2, SQRT + 0.8)                   # clip 之后被压回阈值
        TAU_Z = 1.5
        for k, o in enumerate(self.curve):
            u = k / (self.K - 1)
            g = ease((t - self.a + 0.4 - 0.035 * k) / 0.6)
            free = 0.25 + 4.6 * u ** 2.2                         # 不加约束，一路冲上去
            z = free * (1 - held) + min(free, TAU_Z + 0.12 * math.sin(6 * u)) * held
            show(o, (self.cx(u), 0, z), (0.07 + 0.29 * ramp(t, TH + 0.05 * k, TH + 0.4 + 0.05 * k), 1, 0.0 if held < 0.4 else 1.0, 1 - g))
        bg = ease((t - CL + 0.3) / 0.6)
        show(self.bar, (0, 0.9, TAU_Z), (0.09 + 0.12 * math.sin(2.2 * t), 1, 1.0, 1 - bg))
        for h, o in enumerate(self.heads):                       # 八个头，只动超标的那几个
            g = ease((t - EACH + 0.3 - 0.07 * h) / 0.5)
            over = (h in (1, 2, 5)) * ramp(t, EACH + 0.2, EACH + 0.8)
            shrink = over * ramp(t, BYH - 0.2, BYH + 0.6)
            hv = (0.45 + 1.5 * over) * (1 - 0.55 * shrink)
            show(o, ((h - (self.HEADS - 1) / 2) * 0.72, -2.6, hv * 0.5), (0.09 + 0.26 * over, 1, 0.0 if over > 0.3 and shrink < 0.4 else 1.0, 1 - g), scale=(1, 1, max(hv, 0.001)))

    def tags(self, t):
        c = self.s.c
        TH, K1000, OURS, P187, CL, EACH, GA, SQRT, PH, BYH = (
            c("thousand"), c("thousand", "很快冲过一千"), c("ours"), c("ours", "一百八十七"), c("clip"), c("clip", "每个头"),
            c("gamma"), c("gamma", "根号 gamma"), c("perhead"), c("perhead", "按头做的"))
        return [
            (self.cx(0.95), 0, 5.4, T("裸 Muon：最大注意力分数冲过 1000", "plain Muon: max attention logit past 1000"), "L26", ramp(t, K1000 + 0.3, K1000 + 0.8) * (1 - ramp(t, P187 - 0.3, P187 + 0.2)), LIGHT),
            (self.cx(0.95), 0, 5.4, T(f"我们的玩具模型：峰值 {self.peak:.0f}", f"our toy model: peak {self.peak:.0f}"), "L26", ramp(t, P187 + 0.3, P187 + 0.8) * (1 - ramp(t, CL - 0.3, CL + 0.2)), LIGHT),
            (0, 0.9, 1.15, T(f"阈值 τ", "threshold τ"), "R24", ramp(t, CL + 0.4, CL + 0.9), LIGHT),
            (0, -2.6, -0.2, T("八个头，只动真正超标的那几个", "eight heads; only the ones that blew up are touched"), -26, ramp(t, BYH + 0.3, BYH + 0.8), LIGHT),
            (0, 0, 6.2, T("γ = min(1, τ / 最大分数)，Wq、Wk 各乘 √γ", "γ = min(1, τ / max logit); Wq and Wk each × √γ"), -27, ramp(t, SQRT + 0.3, SQRT + 0.8) * (1 - ramp(t, BYH, BYH + 0.4)), LIGHT)]


# ── 它会自己停，以及它跑在哪儿 ─────────────────────────────────────
class Off(World):
    lights = SOFT

    def __init__(self, s):
        c = s.c
        super().__init__(s, "off", s.end("perhead") + 0.6, s.end("dist") + 0.7)
        A, NOSP, OFF, P30, STOP, O2, HALF, AD, ONE, SIXT, SP, EACHH, DI, WHOLE, b = (
            c("k2"), c("k2", "一次 loss 尖峰都没有"), c("off"), c("off", "百分之三十"), c("off", "不再触发"), c("ours2"), c("ours2", "回落到一半"),
            c("adopt"), c("adopt", "一万亿"), c("adopt", "一点六万亿"), c("split"), c("split", "各自正交化"), c("dist"), c("dist", "需要完整的矩阵"), self.b)
        self.cams = [
            (self.a, (-9.8, -10.6, 4.8), (-1.4, 0, 1.5), 33), (NOSP + 0.8, (-2.6, -11.2, 5.2), (-0.4, 0, 1.6), 32), (OFF + 0.8, (2.2, -11.0, 4.8), (0.6, 0, 1.5), 31),
            (P30 + 1.0, (-0.6, -11.6, 5.4), (0, 0, 1.6), 31), (O2 + 0.8, (2.6, -11.4, 5.0), (0.8, 0, 1.5), 31), (HALF + 1.0, (-1.4, -12.0, 5.6), (-0.2, 0, 1.6), 31),
            (AD + 0.8, (0.6, -13.0, 6.2), (0.2, 0, 1.8), 31), (ONE + 1.0, (-2.4, -12.6, 5.8), (-0.6, 0, 1.7), 31), (SIXT + 1.0, (2.8, -12.8, 6.0), (0.8, 0, 1.7), 31),
            (SP + 0.8, (-1.0, -12.2, 5.4), (0, 0, 1.6), 31), (DI + 0.8, (1.8, -12.6, 5.8), (0.4, 0, 1.7), 31), (WHOLE + 1.0, (-0.8, -13.0, 6.0), (0, 0, 1.7), 31), (b, (0.6, -13.2, 6.0), (0, 0, 1.7), 31)]
        self.fstops = [(0, 9), (AD, 16)]
        self.sfx = [(self.a, "whoosh", 0.16), (NOSP, "boom", 0.3), (OFF, "scan", 0.12), (P30, "tick", 0.06), (STOP, "sink", 0.32), (O2, "tick", 0.06),
                    (AD, "whoosh", 0.18), *[(ONE + 0.22 * k, "tick", 0.05) for k in range(3)], (SIXT, "boom", 0.3), (SP, "tick", 0.06), (DI, "scan", 0.1)]
        self.seg = R["qk_clip"]["clipped_by_200"]
        self.models = [("Kimi K2", "1T", 1.0), ("GLM-5", "744B", 0.744), ("DeepSeek-V4", "1.6T", 1.6)]

    def build(self):
        self.bars = self.pool(len(self.seg), (0.46, 0.46, 0.5), name="fb", line=0.007, notes=False)
        self.blocks = self.pool(3, (0.9, 0.9, 0.3), name="fm", line=0.009, notes=False)
        self.shard = self.pool(12, (0.26, 0.26, 0.10), name="fs", line=0.006, notes=False)

    def x(self, i):
        return (i - (len(self.seg) - 1) / 2) * 0.80

    def update(self, t):
        c = self.s.c
        A, OFF, P30, STOP, O2, HALF, AD, ONE, SIXT, SP, DI, WHOLE = (
            c("k2"), c("off"), c("off", "百分之三十"), c("off", "不再触发"), c("ours2"), c("ours2", "回落到一半"),
            c("adopt"), c("adopt", "一万亿"), c("adopt", "一点六万亿"), c("split"), c("dist"), c("dist", "需要完整的矩阵"))
        gone = ramp(t, AD - 0.4, AD + 0.3)
        peak = max(self.seg)
        for i, v in enumerate(self.seg):                         # 触发次数：先升后降
            g = ease((t - self.a + 0.5 - 0.05 * i) / 0.7)
            grow = ramp(t, OFF - 0.4 + 0.08 * i, OFF + 0.3 + 0.08 * i)
            hv = 0.25 + (0.25 + 2.5 * v / peak - 0.25) * grow
            late = (i >= 6) * ramp(t, HALF - 0.2, HALF + 0.6)
            show(self.bars[i], (self.x(i), 0, hv * 0.5), (0.09 + 0.26 * late, 1, 1.0 if i >= 6 else 0.0, max(1 - g, gone)), scale=(1.1, 1.3, max(hv, 0.001)))
        for k, (name, size, rel) in enumerate(self.models):      # 三个真实规模
            g = ease((t - AD + 0.3 - 0.22 * k) / 0.6)
            w = 0.7 + 1.3 * rel
            lit = ramp(t, ONE + 0.22 * k, ONE + 0.6 + 0.22 * k)
            show(self.blocks[k], ((k - 1) * 3.4, 0, 0.15 + 0.8 * rel), (0.10 + 0.24 * lit, 1, 1.0, 1 - g), scale=(w, w, max(0.3 + 1.6 * rel, 0.001)))
        for n, o in enumerate(self.shard):                       # 参数切片存在各张卡上
            g = ease((t - DI + 0.3 - 0.03 * n) / 0.5)
            row, col = divmod(n, 4)
            gather = ramp(t, WHOLE - 0.2, WHOLE + 0.7)
            sp = 1.0 - 0.62 * gather
            show(o, ((col - 1.5) * 0.62 * (1 + sp), -3.0, 0.22 + row * 0.62 * (1 + 0.3 * sp)), (0.09 + 0.22 * gather, 1, 0.0 if gather < 0.4 else 1.0, 1 - g))

    def tags(self, t):
        c = self.s.c
        A, NOSP, OFF, P30, STOP, O2, HALF, AD, ONE, SIXT, SP, EACHH, DI, WHOLE = (
            c("k2"), c("k2", "一次 loss 尖峰都没有"), c("off"), c("off", "百分之三十"), c("off", "不再触发"), c("ours2"), c("ours2", "回落到一半"),
            c("adopt"), c("adopt", "一万亿"), c("adopt", "一点六万亿"), c("split"), c("split", "各自正交化"), c("dist"), c("dist", "需要完整的矩阵"))
        off = 1 - ramp(t, AD - 0.4, AD)
        out = [((k - 1) * 3.4, 0, 0.15 + 1.6 * rel + 0.8, f"{name}  {size}", -24, ramp(t, ONE + 0.3 + 0.22 * k, ONE + 0.8 + 0.22 * k) * (1 - ramp(t, SP, SP + 0.4)), LIGHT)
               for k, (name, size, rel) in enumerate(self.models)]
        return out + [
            (0, 0, 4.2, T("K2：τ=100，15.5T token，零 loss 尖峰", "K2: τ=100, 15.5T tokens, zero loss spikes"), -27, ramp(t, NOSP + 0.3, NOSP + 0.8) * (1 - ramp(t, OFF - 0.3, OFF + 0.2)), LIGHT),
            (0, 0, 4.2, T("走完约 30% 的步数，它自己不再触发", "after about 30% of the steps it stops firing"), -27, ramp(t, STOP + 0.3, STOP + 0.8) * (1 - ramp(t, O2 - 0.3, O2 + 0.2)), LIGHT),
            (self.x(7), 0, 3.3, T("我们的玩具模型：回落到一半", "our toy model: back to about half"), "L26", ramp(t, HALF + 0.3, HALF + 0.8) * off, LIGHT),
            (0, 0, 3.4, T("每步被 clip 的头数", "heads clipped per step"), -24, ramp(t, OFF + 0.4, OFF + 0.9) * off * (1 - ramp(t, STOP - 0.3, STOP + 0.2)), LIGHT),
            (0, 0, 4.6, T("Muon Split：按头拆开 MLA 上投影，各自正交化", "Muon Split: the MLA up-projection is split by head"), -27, ramp(t, EACHH + 0.3, EACHH + 0.8) * (1 - ramp(t, DI, DI + 0.4)), LIGHT),
            (0, -3.0, -0.25, T("正交化要完整矩阵，参数却是切片存的", "orthogonalization needs the whole matrix; parameters live in shards"), -26, ramp(t, WHOLE + 0.3, WHOLE + 0.8), LIGHT)]


# ── 小结 ───────────────────────────────────────────────────────────
class Recap(World):
    lights = SOFT

    def __init__(self, s):
        c = s.c
        super().__init__(s, "recap", s.end("dist") + 0.6, s.ref_total)
        A, R1, R2, R3, E, FIVE1, HOLD, b = (
            c("recap"), c("recap", "各个方向的步长拉平"), c("recap", "能放大"), c("recap", "按头把注意力分数摁住"),
            c("exercise"), c("exercise", "从五改成一"), c("exercise", "也成立吗"), self.b)
        end = s.end("exercise")
        self.cams = [
            (self.a, (-11.2, -11.0, 5.0), (-2.0, 0, 1.4), 32), (R1 + 0.6, (-4.6, -11.8, 5.2), (-0.8, 0, 1.4), 32), (R2 + 0.8, (0.6, -12.4, 5.2), (0.2, 0, 1.4), 32),
            (R3 + 0.8, (4.0, -12.0, 5.2), (1.0, 0, 1.4), 32), (E + 0.4, (-1.0, -13.4, 5.8), (0, 0, 1.5), 32), (FIVE1 + 1.0, (-3.0, -12.8, 5.6), (-0.6, 0, 1.4), 32),
            (HOLD + 1.0, (1.8, -13.0, 5.6), (0.4, 0, 1.4), 32), (end + 0.6, (0.0, -13.8, 5.8), (0, 0, 1.5), 32), (b, (-1.0, -14.4, 6.0), (0, 0, 1.5), 32)]
        self.fstops = [(0, 8), (E, 14)]
        self.sfx = [(self.a, "whoosh", 0.14), (R1, "sink", 0.2), (R2, "boom", 0.25), (R3, "boom", 0.3), (E, "whoosh", 0.16), (FIVE1, "tick", 0.05), (HOLD, "sink", 0.3), (end - 0.2, "whoosh", 0.2)]
        self.end = end

    def build(self):
        self.level = self.pool(9, (0.30, 0.42, 0.5), name="rl", line=0.007, notes=False)
        self.pair = self.pool(5, (0.46, 0.46, 0.22), name="rp", line=0.008, notes=False)
        self.hold = self.pool(6, (0.40, 0.40, 0.18), name="rh", line=0.008, notes=False)
        self.ns = self.pool(5, (0.34, 0.34, 0.14), name="rn", line=0.007, notes=False)

    def update(self, t):
        c = self.s.c
        A, R1, R2, R3, E, FIVE1, HOLD = (
            c("recap"), c("recap", "各个方向的步长拉平"), c("recap", "能放大"), c("recap", "按头把注意力分数摁住"),
            c("exercise"), c("exercise", "从五改成一"), c("exercise", "也成立吗"))
        for i, o in enumerate(self.level):                       # 左：各方向步长拉平
            g = ease((t - self.a + 0.5 - 0.04 * i) / 0.7)
            flat = ramp(t, R1, R1 + 0.8)
            hv = (0.25 + 2.2 * (1.0 / (1 + i)) ** 0.62) * (1 - flat) + 1.4 * flat
            show(o, (-4.6 + (i - 4) * 0.33, 0, hv * 0.5), (0.13 + 0.20 * flat, 1, 0.0 if flat < 0.4 else 1.0, 1 - g), scale=(1, 1, max(hv, 0.001)))
        for k, o in enumerate(self.pair):                        # 中：权重衰减 + 尺度对齐
            g = ease((t - self.a + 0.5 - 0.05 * k) / 0.7)
            fit = ramp(t, R2 + 0.08 * k, R2 + 0.6 + 0.08 * k)
            hv = (0.5 + 0.42 * k) * (1 - fit) + 1.25 * fit
            show(o, (0.6 + (k - 2) * 0.62, 0, hv * 0.5), (0.13 + 0.20 * fit, 1, 0.0 if fit < 0.4 else 1.0, 1 - g), scale=(1, 1, max(hv, 0.001)))
        for h, o in enumerate(self.hold):                        # 右：按头摁住
            g = ease((t - self.a + 0.5 - 0.04 * h) / 0.7)
            down = ramp(t, R3 + 0.07 * h, R3 + 0.6 + 0.07 * h)
            hv = (0.4 + 1.5 * (h in (1, 4))) * (1 - 0.55 * down * (h in (1, 4)))
            show(o, (5.2 + (h - 2.5) * 0.55, 0, hv * 0.5), (0.13 + 0.18 * down, 1, 0.0 if down < 0.4 else 1.0, 1 - g), scale=(1, 1, max(hv, 0.001)))
        for k, o in enumerate(self.ns):                          # 练习：步数 1…5
            g = ease((t - FIVE1 + 0.2 - 0.09 * k) / 0.5)
            lit = ramp(t, FIVE1 + 0.12 * k, FIVE1 + 0.5 + 0.12 * k)
            show(o, (-4.6 + (k - 2) * 0.72, -2.2, 0.24), (0.10 + 0.26 * lit, 1, 1.0, 1 - g))

    def tags(self, t):
        c = self.s.c
        R1, R2, R3, FIVE1 = c("recap", "各个方向的步长拉平"), c("recap", "能放大"), c("recap", "按头把注意力分数摁住"), c("exercise", "从五改成一")
        off = 1 - ramp(t, FIVE1 - 0.4, FIVE1)
        return [
            (-4.6, 0, 2.6, T("正交化：各方向步长拉平", "orthogonalization levels the step"), -24, ramp(t, R1 + 0.4, R1 + 0.9) * off, LIGHT),
            (0.6, 0, 2.6, T("权重衰减 + 尺度对齐", "weight decay + scale matching"), -24, ramp(t, R2 + 0.4, R2 + 0.9) * off, LIGHT),
            (5.2, 0, 2.6, T("QK-Clip 按头摁住", "QK-Clip holds it down, head by head"), -24, ramp(t, R3 + 0.4, R3 + 0.9) * off, LIGHT),
            (-4.6, -2.2, -0.15, T("练习：把 Newton-Schulz 的步数改一改", "exercise: change the Newton-Schulz step count"), -24, ramp(t, FIVE1 + 0.3, FIVE1 + 0.8), LIGHT)]


T = None


def film(lang):
    global T
    T = (lambda zh, en: zh) if lang == "zh" else (lambda zh, en: en)
    s = Story(EP, lang, LINES)
    c, e = s.c, s.end
    worlds = [Bag(s), Spec(s), Orth(s), Coef(s), Scale(s), Boom(s), Off(s), Recap(s)]
    end_card(worlds[-1], s.end("exercise"))
    B, M, G = "Semibold", "Medium", "Regular"
    cap = lambda text, at: (28, G, [(text, at)])
    X, Y = 0.06, 0.08
    big = lambda key, end, *rows: (c(key), end, X, Y, LIGHT, list(rows))
    mu = T("Muon，arXiv 2502.16982", "Muon, arXiv 2502.16982")
    k2 = T("Kimi K2，arXiv 2507.20534", "Kimi K2, arXiv 2507.20534")
    nb = lambda n: T(f"模拟，Notebook 第 {n} 节", f"Simulation, notebook section {n}")
    texts = [
        (1.2, c("optim") - 0.5, 0.07, 0.36, INK, [(34, M, [(T("前沿模型拆解  ·  第九集", "Frontier LLMs, Dissected  ·  Episode 9"), 1.4)]), (T(112, 104), B, [("Muon", c("title", "Muon 优化器"))]), (T(112, 88), B, [(T("优化器", "Optimizer"), c("title", "Muon 优化器") + 0.6)])]),
        (c("optim") + 1.0, c("bag") - 0.05, X, Y, INK, [(72, B, [(T("这一集改的是优化器", "This one changes the optimizer"), c("optim", "每一步往哪儿走"))])]),
        big("bag", c("matrix") - 0.05, (72, B, [(T("AdamW 把矩阵当成一袋数", "AdamW treats a matrix as a bag of numbers"), c("bag", "逐个元素算缩放"))])),
        big("matrix", e("matrix") + 0.4, (72, B, [(T("可它是作用在隐空间上的算子", "But it is an operator on the hidden space"), c("matrix", "隐空间上的算子"))])),
        big("spec", c("narrow") - 0.05, (72, B, [(T("一步更新，方向极不均匀", "one step, wildly uneven across directions"), c("spec", "最前面几个方向"))]), cap(nb(1), c("spec", "一半以上") + 0.4)),
        big("narrow", e("narrow") + 0.4, (72, B, [(T("几百个方向被盖过去了", "a few hundred directions get buried"), c("narrow", "几百个方向被盖过去了"))])),
        big("idea", c("uv") - 0.05, (72, B, [(T("先正交化，再更新", "Orthogonalize first, then update"), c("idea", "先把动量矩阵正交化"))])),
        big("uv", c("cost") - 0.05, (72, B, [(T("奇异值全设成 1：方向全留，步长拉平", "set every singular value to 1"), c("uv", "设成一"))])),
        big("cost", c("ns") - 0.05, (72, B, [(T("可是 SVD 太贵", "But an SVD is too expensive"), c("cost", "太贵了"))])),
        big("ns", c("scalar") - 0.05, (72, B, [(T("五次多项式，只有矩阵乘法", "A quintic polynomial, matrix multiplies only"), c("ns", "只有矩阵乘法"))])),
        big("scalar", e("scalar") + 0.4, (72, B, [(T("等价于对每个奇异值作用同一个多项式", "the same polynomial on every singular value"), c("scalar", "同一个标量多项式"))])),
        big("coef", c("why") - 0.05, (72, B, [(T("3.4445　−4.7750　2.0315", "3.4445   −4.7750   2.0315"), c("coef"))])),
        big("why", c("five") - 0.05, (72, B, [(T("1 附近有不动点，小奇异值放大 3.44 倍", "a fixed point near 1; tiny values amplified ×3.44"), c("why", "不会跑飞"))])),
        big("five", c("moonlight") - 0.05, (72, B, [(T("五步就够", "Five steps is enough"), c("five"))]), cap(T(mu + " §2.2", mu + " §2.2"), c("five", "并没有更好") + 0.3)),
        big("moonlight", e("moonlight") + 0.4, (72, B, [(T("Moonlight：约 52% 的训练算力", "Moonlight: about 52% of the training FLOPs"), c("moonlight", "百分之五十二"))]), cap(T(mu + " §3", mu + " §3"), c("moonlight", "百分之五十二") + 0.5)),
        big("scale", c("wd") - 0.05, (72, B, [(T("要放大，还得补两件事", "Scaling it up needs two more things"), c("scale", "还得补两件事"))])),
        big("wd", c("wd2") - 0.05, (72, B, [(T("一：权重衰减", "One: weight decay"), c("wd"))]), cap(T("没有它，权重尺度一直涨", "without it the weight scale keeps growing"), c("wd", "一直涨"))),
        big("wd2", c("rms") - 0.05, (72, B, [(T("600 步：×2.9 对 ×1.7", "600 steps: ×2.9 versus ×1.7"), c("wd2", "二点九倍"))]), cap(nb(5), c("wd2", "一点七倍") + 0.4)),
        big("rms", c("lemma") - 0.05, (72, B, [(T("二：更新的尺度跟着形状走", "Two: the update scale follows the shape"), c("rms", "只取决于形状"))])),
        big("lemma", c("trouble") - 0.05, (72, B, [(T("引理一：RMS = 1 / √max(A,B)", "Lemma 1:  RMS = 1 / √max(A,B)"), c("lemma", "较大的那个"))]), cap(T(mu + " 引理 1", mu + ", lemma 1"), c("lemma", "较大的那个") + 0.4)),
        big("trouble", c("fix") - 0.05, (72, B, [(T("同一个学习率，实际步长却不同", "one learning rate, different real step sizes"), c("trouble", "实际步长就不一样"))])),
        big("fix", c("reuse") - 0.05, (72, B, [(T("乘 0.2 √max(A,B)，对齐 AdamW", "multiply by 0.2 √max(A,B) to match AdamW"), c("fix", "零点二到零点四"))])),
        big("reuse", e("reuse") + 0.4, (72, B, [(T("AdamW 的学习率可以直接用", "AdamW's learning rate carries straight over"), c("reuse", "直接拿来用"))])),
        big("boom", c("thousand") - 0.05, (72, B, [(T("还有一个坑：注意力分数爆炸", "One more pitfall: exploding attention logits"), c("boom", "注意力分数爆炸"))])),
        big("thousand", c("ours") - 0.05, (72, B, [(T("裸 Muon：最大分数冲过 1000", "Plain Muon: max logit past 1000"), c("thousand", "很快冲过一千"))]), cap(T(k2 + " §2.1", k2 + " §2.1"), c("thousand", "很快冲过一千") + 0.5)),
        big("ours", c("clip") - 0.05, (72, B, [(T("我们的玩具模型也一样，峰值 187", "our toy model does it too: peak 187"), c("ours", "一百八十七"))]), cap(nb(6), c("ours", "一百八十七") + 0.4)),
        big("clip", c("gamma") - 0.05, (72, B, [(T("QK-Clip：更新之后，看每个头的最大分数", "QK-Clip: after each update, look at every head"), c("clip", "每个头"))])),
        big("gamma", c("perhead") - 0.05, (72, B, [(T("超标的头：Wq、Wk 各乘 √γ", "heads above τ: Wq and Wk each × √γ"), c("gamma", "根号 gamma"))])),
        big("perhead", e("perhead") + 0.4, (72, B, [(T("不改前反向，只按头缩权重", "no change to the pass; just scale the weights, head by head"), c("perhead", "按头做的"))])),
        big("k2", c("off") - 0.05, (72, B, [(T("K2：15.5T token，零 loss 尖峰", "K2: 15.5T tokens, zero loss spikes"), c("k2", "一次 loss 尖峰都没有"))]), cap(T(k2 + " §2.1", k2 + " §2.1"), c("k2", "一次 loss 尖峰都没有") + 0.5)),
        big("off", c("ours2") - 0.05, (72, B, [(T("它会自己停", "It switches itself off"), c("off"))]), (40, M, [(T("约 30% 的步数之后，不再触发", "after about 30% of the steps it stops firing"), c("off", "不再触发"))])),
        big("ours2", c("adopt") - 0.05, (72, B, [(T("玩具模型上也是同一个方向", "the toy model points the same way"), c("ours2", "回落到一半"))])),
        big("adopt", c("split") - 0.05, (72, B, [(T("Kimi K2 · GLM-5 · DeepSeek-V4", "Kimi K2 · GLM-5 · DeepSeek-V4"), c("adopt", "一万亿"))]), cap(T("1T · 744B · 1.6T 参数预训练", "1T · 744B · 1.6T parameters, in pre-training"), c("adopt", "一点六万亿") + 0.3)),
        big("split", c("dist") - 0.05, (72, B, [(T("Muon Split：按头拆开再正交化", "Muon Split: split by head, then orthogonalize"), c("split", "各自正交化"))])),
        big("dist", e("dist") + 0.4, (72, B, [(T("难的是：正交化要完整的矩阵", "The hard part: it needs the whole matrix"), c("dist", "需要完整的矩阵"))])),
        big("recap", c("exercise") - 0.05, (60, B, [(T("步长拉平 ", "level the step "), c("recap", "各个方向的步长拉平")), (T("· 衰减与尺度对齐 ", "· decay and scale matching "), c("recap", "能放大")), (T("· 按头摁住分数", "· hold the logits down per head"), c("recap", "按头把注意力分数摁住"))])),
        big("exercise", e("exercise") - 0.1, (60, B, [(T("练习：把五步改成一、二、三、十", "Exercise: try one, two, three and ten steps"), c("exercise", "从五改成一"))]), (40, M, [(T("论文说十步更准但没更好，你的任务上呢？", "ten is more accurate but no better — on your task too?"), c("exercise", "也成立吗"))])),
        (e("exercise") + 1.4, s.ref_total + 2, 0.07, 0.38, INK, [(34, M, [(T("下一集", "Next"), e("exercise") + 1.5)]), (T(100, 80), B, [(T("新一代", "The New"), e("exercise") + 1.7)]), (T(100, 80), B, [(T("投机解码", "Speculative Decoding"), e("exercise") + 1.9)])]),
    ]
    return s, worlds, texts
