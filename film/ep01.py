"""第 1 集《稀疏注意力》"""
import json
import math

import numpy as np

import stage as S
from stage import ease, ramp, track
from story import ROOT, Story
from world import INK, LIGHT, Ring, Tube, World, clamp, pop, show, smooth_path

EP = "ep01-sparse-attention"
R = json.loads((ROOT / EP / "results.json").read_text())
LINES = [
    ("title", "欢迎收看", 0.7, [("第一集", "This is episode"), ("稀疏注意力", "Sparse")], "Welcome to Frontier L L Ms, Dissected. This is"),
    ("notes", "想象你有五百一十二条笔记", 0.5, [("现在有人", "and someone")]),
    ("read", "标准的注意力，", 0.7, [("会把每一条", "reads every"), ("然后给", "then assigns")]),
    ("focus", "但权重其实非常集中", 0.7, [("在我们", "In the small"), ("只占", "just six"), ("就拿走", "take almost")]),
    ("skip", "那剩下的，", 1.0, [("这就是", "That is")]),
    ("bill", "先看账单", 0.4, []),
    ("square", "每来一个新 token", 0.7, [("都要回看", "looks back"), ("所以总计算量", "So the total"), ("随长度", "grows with")]),
    ("tower", "按 MiniMax 论文里的配置", 1.3, [("上下文到", "at one million"), ("光是注意力", "attention alone"), ("就要", "costs about")]),
    ("window", "最省事的办法", 0.6, [("是只看", "is to read"), ("也就是", "a sliding"), ("可答案", "But if"), ("就直接", "you miss")]),
    ("loop", "要挑重点", 0.6, [("想知道", "to know where"), ("得先算", "you must compute"), ("想省掉", "To skip"), ("又得先", "you must already")]),
    ("helper", "破局的办法", 0.5, [("找一个", "hire a"), ("先粗略", "to give every")]),
    ("name", "DeepSeek 把这个助手", 0.5, [("叫做", "the lightning"), ("一共", "It works")]),
    ("score", "第一步，粗略打分", 0.5, [("索引器的头", "The indexer has"), ("但每一条", "but it glances"), ("公式", "The formula")]),
    ("topk", "第二步，只留下", 0.6, [("DeepSeek 选了", "DeepSeek keeps"), ("不管", "however long")]),
    ("close", "第三步，才是精读", 3.2, [("完整的", "Full attention"), ("只在选中", "only on the")]),
    ("learn", "可是，索引器怎么知道", 0.6, [("答案是", "It learns"), ("向主", "from the main")]),
    ("warm", "第一阶段叫预热", 0.6, [("主干全部", "The backbone"), ("只训练", "and only"), ("让它的", "pushing its"), ("去逼近", "toward the")]),
    ("stage2", "第二阶段，打开", 0.6, [("所有参数", "and all")]),
    ("detail", "这里有个关键细节", 0.6, [("主干只看", "the backbone sees"), ("而索引器", "and the indexer")]),
    ("wall", "两边的梯度", 1.4, [("这样助手", "So even"), ("也不会", "cannot")]),
    ("exp", "这样真的管用吗", 0.6, [("我们在", "We ran")]),
    ("dense", "全部都看", 0.6, [("正确率", "gets ninety"), ("滑动窗口", "A sliding"), ("只有一成", "gets about")]),
    ("idx", "换成索引器", 0.6, [("同样只看", "still reading"), ("正确率", "and accuracy")]),
    ("oracle", "灰线是理想情况", 1.2, [("两条线", "The gap"), ("就是索引器", "is the indexer"), ("所以 k", "That is why")]),
    ("bill2", "回到一百万", 0.5, []),
    ("sparse", "换成稀疏注意力， 计算量缩小", 0.6, [("计算量", "the compute"), ("这和", "That matches")]),
    ("zoom", "但把剩下这一小块", 0.6, [("会发现", "and almost"), ("都花在", "goes to")]),
    ("still", "因为它仍然", 1.3, [("平方项", "The square"), ("只是", "It just")]),
    ("routes", "接下来，怎么继续省", 0.5, [("各家", "The labs")]),
    ("share", "第一条，几层共用", 0.7, [("GLM", "GLM"), ("因为相邻", "because neighboring")]),
    ("block", "第二条，按块挑选", 0.7, [("MiniMax", "MiniMax"), ("内存", "so memory")]),
    ("qwen", "而 Qwen 的一块", 0.7, [("只有四个", "hold only"), ("它先合并", "It merges"), ("只剩原来", "only a quarter")]),
    ("compress", "第三条，先压缩", 1.4, [("DeepSeek V", "DeepSeek V"), ("要扫的", "There is"), ("缓存", "and the cache")]),
    ("bigger", "那块是不是越大", 0.5, [("我们固定", "We fix")]),
    ("each", "逐个选，", 0.6, [("正确率", "accuracy is"), ("三十二个", "With thirty"), ("就掉到", "it falls"), ("因为一块", "because most")]),
    ("worst", "不过要注意", 0.6, [("这是最坏", "which is the"), ("真实文本", "In real"), ("损失会", "so the loss")]),
    ("trade", "所以这是一笔交易", 1.2, [("用一点", "a little"), ("换硬件", "for hardware")]),
    ("side", "把几家放在", 0.5, []),
    ("same", "思路是一样的", 0.6, [("先打分", "score first"), ("再挑选", "then select"), ("差别在于", "They differ"), ("以及怎么", "and how they make")]),
    ("careful", "最后一列要小心", 1.2, [("每家", "Every lab"), ("不能直接", "so the numbers")]),
    ("three", "最后，三个提醒", 0.4, []),
    ("short", "第一，短上下文", 0.7, [("我们实测", "In our test"), ("到了二十六万", "Only at")]),
    ("open", "第二，结论还没有", 0.7, [("GLM", "GLM"), ("而 Qwen", "but in Qwen"), ("它低于", "that fell")]),
    ("lossless", "第三，看到", 1.2, [("先问", "ask"), ("上下文多长", "how long"), ("什么任务", "which task"), ("和谁比", "and compared")]),
    ("recap", "记住三个词", 1.0, [("粗略打分", "score roughly"), ("挑出重点", "select what"), ("再去精读", "then read")]),
    ("exercise", "Notebook 里留了", 3.4, [("把模型", "give the model"), ("看看", "and see"), ("GLM 和", "Does your")]),
]
G = S.lin  # noqa

# ── 螺旋：512 条笔记 ──────────────────────────────────────────────────
N, R0, R1, TURNS, Z = 512, 9.5, 2.7, 3.6, 0.98
HALF = (0.42, 0.028, 0.58)
_u = np.linspace(0, 1, 8000)
_xy = np.c_[(R0 + (R1 - R0) * _u) * np.cos(2 * math.pi * TURNS * _u), (R0 + (R1 - R0) * _u) * np.sin(2 * math.pi * TURNS * _u)]
_arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(_xy, axis=0), axis=1))]
GAP = (R0 - R1) / TURNS / 2


def on_spiral(s, off=0.0):
    """s: 0 外端 → 1 内端（按弧长）"""
    a = float(np.interp(s * _arc[-1], _arc, _u))
    r, th = R0 + (R1 - R0) * a + off, 2 * math.pi * TURNS * a
    return r * math.cos(th), r * math.sin(th), th


def s_of(a):
    return float(np.interp(a, _u, _arc)) / _arc[-1]


def fly(s, off, z):
    return (*on_spiral(s, off)[:2], z)


weights = np.array(R["example_attention"])
order = np.argsort(-weights)
top = np.zeros(N, bool)
top[order[:32]] = True
lum = np.clip((weights / weights.max()) ** 0.5 * 1.25 - 0.06, 0, 1)
_rng = np.random.default_rng(3)
score = np.clip(lum + 0.10 * _rng.random(N), 0.03, 1)
jitter = _rng.random((N, 3))
home = np.array([on_spiral(i / (N - 1)) for i in range(N)])
radius = np.hypot(home[:, 0], home[:, 1])
IDX = np.arange(N) / (N - 1)


class Spiral(World):
    """共用：薄片、查询方块、光束、扫描环"""
    ring = False

    def build(self):
        self.notes = self.pool(N, HALF, name="slab")
        self.query = self.pool(1, (0.3,) * 3, name="query", line=0.02, notes=False)[0]
        mat = S.glow_material("beam", S.WARM, 1.9)
        self.beams = []
        for i in order[:32]:
            a, b = np.array([0, 0, 1.25]), np.array([home[i, 0], home[i, 1], Z + HALF[2] + 0.42])
            h = 1.0 + 0.32 * np.linalg.norm(b - a)
            self.beams.append(Tube(self, [a, a + (b - a) * 0.25 + [0, 0, h], b + (a - b) * 0.2 + [0, 0, h * 0.9], b], 0.007 + 0.03 * math.sqrt(weights[i] / weights.max()), mat, bez=True))
        if self.ring:
            self.scan = Ring(self)
        self.extra()

    def extra(self):
        pass

    def draw(self, pos, yaw, z, tilt, b, re, hue, fade):
        for i, o in enumerate(self.notes):
            show(o, (pos[i, 0], pos[i, 1], z[i]), (b[i], re[i], hue[i], fade[i]), (tilt[i], 0, yaw[i]))

    def fire(self, t, a0, leave):
        for k, o in enumerate(self.beams):
            o.set(ramp(t, a0 + 0.035 * k, a0 + 0.035 * k + 0.9), 0.55 + 0.45 * lum[order[k]], leave)

    def ask(self, t, size=1.0, land=0.0, real=None):
        show(self.query, (0, 0, 0.95 + 0.05 * math.sin(1.7 * t) * (1 - land) + 5 * (1 - min(1, size)) - 0.35 * land), (0.95 - 0.4 * real, real, 0, 0 if size > 0 else 1),
             (0, 0, 0.55 * t * (1 - land) + land * round(0.55 * t / (math.pi / 2)) * math.pi / 2), (max(size, 0.001),) * 3)


class Opening(Spiral):
    dark_at_start = False

    def __init__(self, s):
        c = s.c
        super().__init__(s, "opening", 0.0, c("bill") + 0.35)
        self.ASK, self.READ, self.WEIGH = c("notes", "现在有人"), c("read", "会把每一条"), c("read", "然后给")
        self.SIX, self.NINETY, self.DROP = c("focus", "只占"), c("focus", "就拿走"), c("skip") + 1.3
        self.A0, self.A1 = s_of((300 + 720) / (360 * TURNS)), s_of((175 + 720) / (360 * TURNS))
        self.IN, self.OUT = 12.7, 15.0
        A0, A1, IN, OUT = self.A0, self.A1, self.IN, self.OUT
        self.cams = [
            (0.0, (-8.6, -0.35, 44), (-8.6, 0, 0), 40), (3.4, (-8.2, -0.4, 40), (-8.2, 0, 0), 40), (5.9, (-6.0, -8.0, 33), (-6.0, 0, 0), 38),
            (8.0, (1.2, -20.5, 11.5), (0.6, 0, 1.6), 36), (self.ASK + 0.6, (3.0, -15.0, 5.6), (0.2, 0, 1.9), 38), (11.4, (3.9, -10.6, 3.6), (0.0, 0, 1.6), 36),
            *[(IN + (OUT - IN) * k / 6, fly(A0 + (A1 - A0) * k / 6, GAP * 0.95, 2.05), fly(A0 + (A1 - A0) * k / 6 - 0.028, GAP * 0.25, 0.95), 25) for k in range(7)],
            (16.7, (-10.8, -6.4, 5.2), (-1.0, 0, 0.8), 30), (18.8, (-8.0, -16.0, 9.0), (-1.2, 0, 1.6), 34), (self.SIX + 0.4, (-4.0, -18.6, 8.6), (-2.0, 0, 2.2), 34),
            (self.NINETY + 1.2, (1.0, -18.4, 7.0), (-2.0, 0, 2.4), 34), (self.DROP + 0.6, (5.4, -15.4, 5.6), (-1.2, 0, 2.2), 33), (28.6, (4.6, -12.4, 7.2), (-1.8, 0, 2.5), 33),
            (self.b - 0.1, (0.0, -0.05, 9.0), (0, 0, 0.6), 40)]
        self.fstops = [(0, 30), (9, 12), (11.8, 2.6), (15.5, 2.6), (18, 9), (26, 4), (30, 20)]
        self.sfx = [(6.3, "whoosh", 0.16), (11.6, "whoosh", 0.22), (14.8, "whoosh", 0.24), (self.WEIGH, "boom", 0.32), (self.NINETY, "boom", 0.22), (26.6, "sink", 0.18), (28.9, "whoosh", 0.2), *[(1.0 + 3.3 * i / 512, "tick", 0.02) for i in range(0, 512, 6)]]

    def pulse(self, t):
        A0, IN, OUT = self.A0, self.IN, self.OUT
        if t < IN:
            return 1.02 + (A0 - 1.04) * ramp(t, self.READ - 0.5, IN + 0.25)
        m = A0 - 0.02 + (self.A1 - A0) * (t - IN) / (OUT - IN)
        return m - (m + 0.02) * ramp(t, OUT - 0.5, self.WEIGH + 1.9)

    def front(self, t):
        if t < 29.2:
            sp = self.pulse(t)
            r = -2 + 2.4 * ramp(t, self.ASK + 1.5, self.READ) if sp > 1 else math.hypot(*on_spiral(max(sp, 0))[:2]) + 0.3
            r = max(r, 0.4) if t > self.READ - 0.5 else r
            r += 230 * ramp(t, self.WEIGH + 0.9, self.WEIGH + 3.4) ** 2
        else:
            r = -2 + 40 * 0.04 ** ramp(t, 29.1, self.b - 0.05)
        return r, ease((r - 65) / 110) if t < 29 else 1 - ramp(t, 29.0, self.b - 0.1)

    def update(self, t):
        re = np.clip((self.f - radius) / 1.2 + 0.5, 0, 1)
        lag = IDX - self.pulse(t)
        if self.READ - 0.6 < t < self.WEIGH + 2.2:
            re = np.clip(lag / 0.012 + 0.5, 0, 1)
        arrive = np.array([ease((t - 0.1 - 3.3 * i / N) / 1.3) for i in range(N)])
        out = 1 - arrive
        pos = home[:, :2] * (1 + 0.55 * out)[:, None]
        yaw, z, tilt = home[:, 2] + 1.6 * out, Z + 7 * out * (0.4 + jitter[:, 0]), 2.4 * out * (jitter[:, 1] - 0.5)
        flash = np.where(lag > 0, np.exp(-np.maximum(lag, 0) / 0.035), np.exp(-((lag / 0.004) ** 2))) * (self.READ - 0.6 < t) * (1 - ramp(t, self.WEIGH + 1.2, self.WEIGH + 2.4))
        w = ramp(t, self.WEIGH, self.WEIGH + 2.0)
        keep = np.where(top, 1.0, 1 - ramp(t, self.SIX - 0.2, self.SIX + 1.1))
        b = np.maximum(0.6 * flash, np.where(top, 0.16, 0) * w + w * lum * keep)
        z = z + np.where(top, 0.42 * ramp(t, self.SIX, self.SIX + 1.4), 0)
        gone = np.array([ease((t - self.DROP - 0.9 * jitter[i, 0]) / 1.5) for i in range(N)]) * ~top
        z -= 1.9 * gone
        leave = ramp(t, 29.0, self.b - 0.35)
        fade = np.maximum.reduce([1 - np.clip(arrive * 4, 0, 1), np.clip(gone * 1.6 - 0.6, 0, 1), np.full(N, leave)])
        self.draw(pos, yaw, z, tilt, b * (1 - leave), re, np.zeros(N), fade)
        self.ask(t, pop(t, self.ASK - 0.15, 0.9) if t > self.ASK - 0.15 else 0, ramp(t, 28.9, self.b - 0.1), clamp((self.f - 0.2) / 1.5))
        self.fire(t, self.SIX + 0.2, ramp(t, 28.6, 29.5))


class Bill(World):
    """三角阵 → 三座塔"""
    dark_at_start, reach = False, 90.0
    lights = (("tkey", (-16, -20, 26), (1, 0, 12), (5, 22), 7000, "#DDE6FF", 0.35), ("trim", (16, 14, 16), (1, 0, 13), (2.5, 30), 7000, "#9DB8FF", 0.08))
    ROWS, P, TY, SP = 40, 0.62, -14.0, 0.215
    TOWERS = ((-9.0, 1), (-4.2, 16), (1.6, 128))

    def __init__(self, s):
        c = s.c
        super().__init__(s, "bill", c("bill") + 0.35, c("window") - 0.45)
        TX, TY, b = -self.P * (self.ROWS - 1) / 2, self.TY, self.b
        self.TX = TX
        self.cams = [
            (self.a, (TX, TY - 0.05, 8.1), (TX, TY, 0), 40), (32.2, (TX + 0.9, TY - 1.1, 9.5), (TX + 0.9, TY - 1.0, 0), 40), (33.8, (TX + 8, TY - 7.4, 27), (TX + 8, TY - 7, 0), 40),
            (35.7, (2.5, TY - 17, 47), (2.5, TY - 12, 0), 38), (37.3, (-0.5, TY - 40, 19), (-0.5, TY - 7, 0), 34), (38.8, (-8.6, -22, 4.2), (-6.8, 0, 1.6), 34), (39.9, (-10.0, -10.5, 2.4), (-6.0, 0, 1.4), 33),
            (41.0, (-5.0, -10.5, 4.0), (-1.4, 0, 3.6), 32), (42.4, (5.0, -10.5, 12.0), (0.4, 0, 12.0), 30), (43.5, (6.0, -16.0, 20.0), (-1.4, 0, 19.0), 30),
            (45.3, (-13.0, -62.0, 7.0), (-11.0, 0, 13.0), 33), (b, (-12.0, -60.0, 8.0), (-10.4, 0, 13.0), 33)]
        self.fstops = [(0, 40), (35, 40), (39, 4), (42, 6), (45, 30)]
        self.start = [lambda k: 37.3, lambda k: 38.6 + 0.045 * k, lambda k: c("tower", "上下文到") + 3.9 * (k / 127) ** 0.85]
        self.sfx = [(37.0, "whoosh", 0.24), (39.2, "boom", 0.25), (43.5, "whoosh", 0.24), (45.2, "boom", 0.45), (46.0, "whoosh", 0.18), *[(self.start[2](k) + 0.45, "tick", 0.03) for k in range(0, 128, 2)], *[(self.born(r), "tick", 0.035) for r in range(1, 40)]]

    def born(self, r):
        a = self.s.c("square") + 0.2
        return a + 5.0 * ((r - 1) / (self.ROWS - 1)) ** 0.62 if r else self.a - 9

    def front(self, t):
        f = -2 + 210 * ramp(t, 37.6, 40.8) if t < 45.9 else -2 + 210 * (1 - ramp(t, 45.9, self.b - 0.25))
        return f, ease((f - 30) / 130)

    def build(self):
        self.cells = self.pool(self.ROWS * (self.ROWS + 1) // 2, (0.26, 0.26, 0.12), name="cell", line=0.012, notes=False)
        self.rc = [(r, c) for r in range(self.ROWS) for c in range(r + 1)]
        self.sheets = [self.pool(n, (1.5, 1.1, 0.085), name="sheet", line=0.016, notes=False) for _, n in self.TOWERS]

    def update(self, t):
        away = ramp(t, 38.4, 40.0)
        for (r, c), o in zip(self.rc, self.cells):
            born, new = self.born(r), r == c
            s = pop(t, born, 0.45) if new else pop(t, born + 0.12 + 0.25 * (r - c) / (r + 1), 0.3)
            x, y = self.TX + c * self.P, self.TY - r * self.P
            b = 0.95 if new else 0.62 * max(0.0, 1 - (t - born) / 0.9) + 0.096 * (c + 1) / (r + 1)
            show(o, (x, y, 0.14), (b, clamp((self.f - math.hypot(x, y)) / 3 + 0.5), 0, away if s > 0 else 1), scale=(s, s, s * (2.5 if r == 0 and t < self.a + 0.6 else 1.0)))
        leave = ramp(t, 46.2, self.b - 0.1)
        for (x, n), start, objs in zip(self.TOWERS, self.start, self.sheets):
            for k, o in enumerate(objs):
                s = ease((t - start(k)) / 0.55)
                land = max(0.0, 1 - max(0.0, t - start(k) - 0.45) / 0.7) * s
                show(o, (x, 0, 0.1 + k * self.SP + 2.0 * (1 - s)), (0.05 + 0.30 * (k / 127) ** 2 + 0.45 * land + (0.35 if k == n - 1 else 0), clamp((self.f - abs(x)) / 3 + 0.5), 0, max(1 - s, leave)), (0, 0, 0.35 * (1 - s)))

    def tags(self, t):
        if not 38 < t < self.b:
            return []
        out = []
        for (x, _), born, name, val in zip(self.TOWERS, (38.9, 39.6, 41.0), ("8K", "128K", T("100 万", "1M")), (T("1.3 亿", "0.13 B"), T("21 亿", "2.1 B"), T("172 亿", "17.2 B"))):
            v = ramp(t, born, born + 0.4) * (1 - ramp(t, 46.0, 46.4))
            out += [(x, -1.1, -0.05, name, 420, v, LIGHT), (x, -1.1, -1.35, val, -22, v * ramp(t, 44.6, 45.1), LIGHT)]
        return out


class Helper(Spiral):
    """滑动窗口 → 循环 → 闪电索引器三步。helper 之后沿用样片的时间（差一个常数 d）"""
    dark_at_start, ring = False, True

    def __init__(self, s):
        c = s.c
        super().__init__(s, "helper", c("window") - 0.45, s.end("close") + 2.9)
        self.d = c("helper") - 47.76
        d, o = self.d, lambda x: x + self.d
        W, L = c("window"), c("loop")
        self.T1, self.ALL, self.DOT = c("score") + 0.7, c("score", "但每一条"), c("score", "公式")
        T1, b = self.T1, self.b
        self.cams = [
            (self.a, (0, -0.4, 40), (0, 0, 0), 38), (W + 1.6, (0.5, -17.0, 15.0), (0.3, 0, 3.4), 35), (c("window", "也就是") + 0.6, (-1.6, -11.6, 6.4), (-0.3, 0, 2.6), 34),
            (c("window", "可答案"), (2.0, -12.0, 6.4), (1.0, 0, 2.6), 34), (c("window", "就直接"), (9.4, -7.6, 4.8), (4.2, 1.8, 1.6), 36), (L + 0.6, (3.4, -7.0, 5.4), (0.4, 0, 1.4), 36), (c("loop", "想知道"), (1.0, -6.6, 5.4), (0.0, 0, 1.3), 37),
            (c("loop", "想省掉"), (-1.4, -6.4, 5.8), (0.0, 0, 1.3), 37), (s.end("loop") - 0.2, (-0.6, -4.6, 14.0), (0, 0, 0.7), 37), (o(47.31) + 0.5, (-0.6, -3.4, 18.0), (0, 0, 0.7), 38),
            (o(49.2), (-1.5, -10.0, 15.0), (-0.6, 0, 0.9), 38), (o(51.2), (-2.8, -7.0, 4.6), (-1.0, 0, 1.6), 38), (o(53.3), (-2.0, -5.7, 3.0), (-0.95, 0, 1.6), 40),
            (o(55.8), (0.5, -5.8, 2.8), (-0.9, 0, 1.6), 40), (T1 + 0.7, (3.0, -7.0, 4.0), (-0.4, -0.6, 1.3), 34), (o(59.6), (5.6, -11.5, 6.4), (0.4, -0.5, 1.6), 33),
            (self.ALL + 0.2, (2.0, -20.5, 11.0), (0.2, 0, 2.2), 34), (o(64.6), (-3.0, -20.8, 10.4), (-0.4, 0, 2.2), 34), (o(67.6), (-6.6, -15.0, 5.8), (-1.0, 0, 2.0), 33), (o(70.0), (-4.2, -15.8, 5.0), (-1.4, 0, 2.2), 33),
            (c("close"), (3.2, -15.2, 5.0), (0.0, 0, 2.2), 33), (o(76.2), (7.4, -12.4, 5.0), (0.2, 0, 2.2), 32), (o(78.7), (1.0, -13.5, 18.5), (0, 0, 0.6), 34), (b - 0.6, (0.0, -0.6, 36), (0, 0, 0), 40), (b, (0, -0.5, 37), (0, 0, 0), 40)]
        self.fstops = [(0, 30), (W + 1.5, 12), (c("window", "就直接"), 3.5), (L + 1, 12), (o(47.3), 30), (o(50), 6), (o(53), 1.6), (o(56), 1.6), (o(60), 5), (o(64), 12), (o(68), 4), (o(76), 4), (o(79), 20)]
        self.sfx = [(W - 0.3, "whoosh", 0.12), (c("window", "可答案"), "whoosh", 0.18), (c("window", "就直接"), "boom", 0.25), (c("loop", "想知道"), "whoosh", 0.12), (c("loop", "想省掉"), "whoosh", 0.12), (o(49.0), "whoosh", 0.10), (o(51.4), "whoosh", 0.20), (o(53.4), "boom", 0.25), (o(57.4), "scan", 0.10), (o(67.0), "sink", 0.18), (c("topk") + 1.6, "boom", 0.25), (o(75.0), "whoosh", 0.18), (c("close", "只在选中"), "boom", 0.3), (b - 2.6, "whoosh", 0.2)]

    def extra(self):
        mat = [S.glow_material("arcw", "#FF8A3C", 1.0), S.glow_material("arcc", "#17BFAF", 1.0)]
        self.arcs = [Tube(self, [(1.45 * math.cos(a0 + x), 1.45 * math.sin(a0 + x), 0.95) for x in np.linspace(0.12, math.pi - 0.12, 60)], 0.045, m) for a0, m in zip((0, math.pi), mat)]
        import bpy
        self.heads = []
        for m in mat:
            bpy.ops.mesh.primitive_cone_add(radius1=0.17, depth=0.4, vertices=48)
            me = bpy.context.object.data
            bpy.data.objects.remove(bpy.context.object)
            me.materials.append(m)
            self.heads.append(self.add("head", me))

    def front(self, t):
        o = t - self.d
        if o < 70:
            r = -2 + 20 * ramp(o, 51.1, 53.0) + 220 * ramp(o, 51.8, 54.0) ** 2
            return r, ease((r - 65) / 110)
        a, b = self.s.end("close") + 0.6, self.b - 0.9
        return (230.0, 1.0) if t < a + 0.3 else (-2 + 40 * (1 - ramp(t, a, b)), 1 - ramp(t, a, b))

    def scan_s(self, t):
        return 1 - ramp(t, self.T1 + 0.5, self.DOT + 1.0) ** 0.9

    def update(self, t):
        c, o, s = self.s.c, t - self.d, self.scan_s(t)
        re = np.clip((self.f - radius) / 1.2 + 0.5, 0, 1)
        drawn = np.array([ease((t - self.a - 0.9 * i / N) / 0.5) for i in range(N)])
        passed = np.clip((IDX - s) * 60, 0, 1) * (t > self.T1)
        wave = np.exp(-((IDX - s) / 0.012) ** 2) * (self.T1 + 0.4 < t < self.DOT + 1.1)
        pick = ramp(t, c("topk") + 0.4, c("topk", "DeepSeek 选了") - 0.4)
        a0 = c("close", "完整的") - 0.2
        hit = np.zeros(N)
        hit[order[:32]] = [ramp(t, a0 + 0.035 * k + 0.62, a0 + 0.035 * k + 0.9) for k in range(32)]
        b = np.maximum(0.8 * wave, passed * score * 0.8 * np.where(top, 1, 1 - pick))
        b = np.where(top, b * (1 + 0.5 * pick) * (1 - hit) + hit * (0.18 + lum), b)
        hue = 1 - hit
        z = Z + np.where(top, 0.42 * pick, 0)
        drop = np.array([ease((t - c("topk") - 1.6 - 1.1 * jitter[i, 0]) / 1.6) for i in range(N)]) * ~top
        z = z - 1.9 * drop
        fade = np.maximum(np.clip(drop * 1.6 - 0.6, 0, 1), 1 - drawn)
        fade = np.maximum(fade, ramp(t, c('loop') - 0.2, c('loop') + 0.9) * np.array([1 - ease((t - c('helper') + 0.1 - 0.9 * i / N) / 0.6) for i in range(N)]))
        if t < c("helper"):          # 滑动窗口：只看最里面（最近）的 32 条，真正的答案在远处
            w0, miss = c("window", "是只看") - 0.1, c("window", "可答案")
            on = np.array([ramp(t, w0 + 0.02 * (N - 1 - i), w0 + 0.02 * (N - 1 - i) + 0.5) if i >= N - 32 else 0 for i in range(N)]) * (1 - ramp(t, c("loop"), c("loop") + 0.8))
            ans = np.zeros(N)
            ans[order[0]] = pop(t, miss, 0.7) if t > miss else 0
            lost = ramp(t, c("window", "就直接") + 0.3, c("window", "就直接") + 1.6)
            hue = np.where(np.arange(N) == order[0], 0.0, 1.0)
            b = np.maximum(on * 0.8, ans * (1 - lost))
            z = z + 0.22 * on + 1.15 * ans * (1 - lost)
        self.draw(home[:, :2], home[:, 2], z, np.zeros(N), b, re, hue, fade)
        self.ask(t, 1.0, 0.0, clamp((self.f - 0.2) / 1.5))
        self.fire(t, a0, ramp(t, self.s.end("close") + 0.4, self.s.end("close") + 1.4))
        # 循环：两段首尾相接的弧
        L = c("loop")
        for k, (arc, head, at) in enumerate(zip(self.arcs, self.heads, (c("loop", "想知道"), c("loop", "想省掉")))):
            g, out = ramp(t, at - 0.2, at + 1.3), ramp(t, c("helper") - 0.4, c("helper") + 0.2)
            spin = -0.0 + 0.45 * max(0, t - L)
            arc.o.rotation_euler = (0, 0, spin)
            arc.set(g, 1.0, out)
            a = spin + k * math.pi + 0.12 + (math.pi - 0.24) * g
            head.location, head.rotation_euler = (1.45 * math.cos(a), 1.45 * math.sin(a), 0.95), (-math.pi / 2, 0, a)
            head.hide_render, head.color = bool(g <= 0.01 or out >= 0.99), (1, 0, 0, out)
        # 扫描环
        h = c("helper", "找一个")
        app, gone = ramp(t, h - 0.3, h + 1.3), ramp(t, c("close") - 1.0, c("close") + 0.4)
        if t < h - 0.3:
            return self.scan.set((0, 0, 9), (0, 0, 0), fade=1)
        rest = np.array([0, 0, 1.95 + 0.04 * math.sin(1.9 * o) + 6 * (1 - app)])
        x, y, th = on_spiral(s)
        back = ramp(t, self.DOT + 1.1, self.DOT + 3.0)
        m = ramp(t, self.T1 - 0.75, self.T1 + 0.5) * (1 - back)
        p = rest * (1 - m) + np.array([x, y, Z]) * m + [0, 0, 0.5 * math.sin(math.pi * m) + 1.2 * back]
        self.scan.set(p, (math.pi / 2 * m + 0.42 * (1 - m), 0, th * m + 0.5 * (o - 50) * (1 - m)), 0.65 + 0.35 * m, clamp((self.f - 0.3) / 1.5), gone)


# ── 训练：前排的索引器学着模仿后排的主注意力 ─────────────────────────────
class Train(World):
    dark_at_start = False
    M, PX = 64, 0.36

    def __init__(self, s):
        c = s.c
        super().__init__(s, "train", c("learn") - 0.35, s.end("wall") + 1.0)
        W, S2, D, B, b = c("warm"), c("stage2"), c("detail"), c("wall"), self.b
        self.real = [(W - 0.5, W + 2.2, True)]
        self.cams = [
            (self.a, (-1.5, -17.0, 9.0), (0, 0, 1.6), 34), (c("learn", "答案是"), (-7.5, -12.0, 5.0), (-1.0, 0.4, 1.7), 34), (W, (-10.5, -8.6, 3.6), (-2.0, 0.3, 1.5), 32),
            (c("warm", "只训练"), (-6.5, -9.8, 3.2), (0.0, 0, 1.6), 32), (c("warm", "去逼近") + 1.0, (5.5, -9.6, 3.8), (1.0, 0, 1.6), 32), (S2 + 1.0, (6.5, -14.0, 6.0), (0.6, 0, 2.2), 34),
            (D + 0.6, (0.6, -18.5, 6.4), (0, 0, 3.1), 34), (s.end("detail"), (7.0, -17.0, 6.0), (0.4, 0, 3.0), 34), (B + 1.4, (16.5, -5.6, 4.6), (4.0, 0, 1.9), 34), (b, (18.0, -1.2, 5.0), (4.0, 0, 1.8), 34)]
        self.fstops = [(0, 12), (W, 5), (S2, 8), (D, 14), (B, 7)]
        self.sfx = [(W - 0.3, "whoosh", 0.2), (c("warm", "主干全部"), "boom", 0.28), (S2 + 0.2, "sink", 0.18), (c("detail", "主干只看"), "whoosh", 0.12), (c("detail", "而索引器"), "whoosh", 0.12), (B - 0.1, "boom", 0.4), *[(c("warm", "让它的") + 0.45 * k, "tick", 0.05) for k in range(11)]]
        v = np.array([weights[i * 8:i * 8 + 8].max() for i in range(self.M)]) ** 0.42
        self.goal = 0.12 + 2.9 * v / v.max()
        g = np.random.default_rng(5)
        self.init = 0.25 + 1.3 * np.convolve(g.random(self.M + 4), np.ones(5) / 5, "valid") * g.uniform(0.4, 1.4, self.M)
        self.err = g.normal(size=self.M) * 0.16
        self.keep = np.zeros(self.M, bool)
        self.keep[np.argsort(-self.goal)[:10]] = True

    def build(self):
        h = (0.13, 0.42, 2.0)
        self.back, self.frontrow = self.pool(self.M, h, name="bar", line=0.014, notes=False), self.pool(self.M, h, name="bar2", line=0.014, notes=False)
        self.lamps = self.pool(2, (11.6, 0.12, 0.05), name="lamp", line=0.02, notes=False)
        self.wallm = self.pool(1, (11.9, 0.035, 1.75), name="wall", line=0.03, notes=False)[0]
        self.rain = [self.pool(30, (0.022, 0.022, 0.26), name=f"rain{k}", line=0.05, notes=False) for k in (0, 1)]
        self.balls = [self.pool(12, (0.09, 0.09, 0.09), name=f"ball{k}", line=0.03, notes=False) for k in (0, 1)]

    def update(self, t):
        c = self.s.c
        X = lambda i: (i - (self.M - 1) / 2) * self.PX
        rise = lambda i, a: ease((t - a - 0.012 * i) / 0.9)
        W = c("warm", "主干全部")
        frozen = ramp(t, W, W + 0.8) * (1 - ramp(t, c("stage2"), c("stage2") + 0.8))
        x = clamp((t - c("warm", "让它的")) / 5.0)
        learn = 0.12 * ramp(t, c("learn", "向主"), c("learn", "向主") + 1.0) + 0.88 * sum(ease((x * 11 - k) / 0.8) for k in range(11)) / 11 if x > 0 else 0.12 * ramp(t, c("learn", "向主"), c("learn", "向主") + 1.0)
        step = max(0.0, 1 - ((x * 11) % 1) / 0.7) if 0 < x < 1 else 0
        sp = ramp(t, c("stage2") + 0.3, c("stage2") + 1.6)
        both = c("stage2", "所有参数")
        puls = 0.35 * sum(math.exp(-((t - both - 0.5 * k) / 0.14) ** 2) for k in range(4))
        for i in range(self.M):
            keep = 1.0 if self.keep[i] else 1 - sp
            zb = self.goal[i] * (0.12 + 0.88 * keep)
            zf = (self.init[i] * (1 - learn) + (self.goal[i] + self.err[i] * min(1, self.goal[i])) * learn + 0.05 * math.sin(2.1 * t + i) * (1 - learn)) * (0.14 + 0.86 * keep)
            r = self.realness(X(i), 1.0)
            gb, gf = rise(i, self.a + 0.1), rise(i, self.a + 0.5)
            hb = self.goal[i] / 3
            show(self.back[i], (X(i), 1.55, max(0.02, zb) * gb - 2.0), ((0.12 + 0.62 * hb) * (0.25 + 0.75 * keep) * (1 - 0.93 * frozen) + puls * hb * keep, r, 0, 0))
            show(self.frontrow[i], (X(i), -1.55, max(0.02, zf) * gf - 2.0), ((0.14 + 0.5 * min(1, zf / 3)) * (0.3 + 0.7 * keep) + 0.25 * step + puls * hb * keep, r, 1, 0))
        # 两盏灯：两种损失各照各的
        for k, (lamp, phrase, y) in enumerate(zip(self.lamps, ("主干只看", "而索引器"), (1.55, -1.55))):
            a = c("detail", phrase)
            on, off = ramp(t, a - 0.3, a + 0.4), ramp(t, c("wall") - 0.2, c("wall") + 0.8)
            show(lamp, (0, y, 5.6 + 2 * (1 - on)), (0.8 * on, 1, k, max(1 - on, off)))
            for j, o in enumerate(self.rain[k]):
                ph = (0.55 * (t - a) + j * 0.618) % 1
                px = ((j * 0.38197 * 23.2) % 22.4) - 11.2
                show(o, (px, y, 5.4 - 3.0 * ph), (0.75, 1, k, 1 - on * (1 - off) * math.sin(math.pi * ph)))
        # 墙：两边的梯度撞上来就弹回去
        w = pop(t, c("wall") - 0.1, 1.0) if t > c("wall") - 0.1 else 0
        show(self.wallm, (0, 0, -1.8 + 3.5 * w), (0.10, 1, 1, 0.45 if w > 0 else 1))
        for k, y0 in enumerate((1.25, -1.25)):
            for j, o in enumerate(self.balls[k]):
                ph = (0.62 * (t - c("wall")) + j * 0.618) % 1
                y = y0 * abs(1 - 2 * ph) + (0.13 if k == 0 else -0.13)
                on = ramp(t, c("wall") + 0.7, c("wall") + 1.3)
                show(o, (((j * 0.38197 * 23) % 21) - 10.5 + 0.35 * (ph - 0.5), y, 0.75 + 0.45 * math.sin(math.pi * ph)), (0.7 + 0.3 * math.exp(-((ph - 0.5) / 0.06) ** 2), 1, k, 1 - on * min(1, 4 * ph, 4 * (1 - ph))))

    def tags(self, t):
        c = self.s.c
        a, w, d = c("learn"), c("warm"), c("detail")
        v = ramp(t, a + 1.0, a + 1.5) * (1 - ramp(t, w - 0.4, w))
        x = [(-11.6, 1.55, 3.55, T("主注意力", "Main attention"), 700, v, INK), (-11.6, -1.55, -0.05, T("索引器", "Indexer"), 700, v, INK)]
        for ph, y, name in (("主干只看", 1.55, T("主干 ← 语言模型损失", "Backbone ← LM loss")), ("而索引器", -1.55, T("索引器 ← KL 损失", "Indexer ← KL loss"))):
            q = c("detail", ph)
            x.append((-6.0 if y > 0 else 6.0, y, 7.0, name, -44, ramp(t, q, q + 0.4) * (1 - ramp(t, c("wall") - 0.4, c("wall"))), LIGHT))
        return x


# ── 实验：立体折线图 ─────────────────────────────────────────────────
class Chart(World):
    lights = (("key", (-9, -16, 17), (0, 0, 2), (9, 3), 1800, "#DDE6FF", 0.2), ("rim", (6, 16, 9), (0, 2, 2), (16, 1.6), 1600, "#9DB8FF", 0.2))
    H = 5.4

    def __init__(self, s):
        c = s.c
        super().__init__(s, "chart", s.end("wall") + 1.0, s.end("oracle") + 0.75)
        D, I, O, b = c("dense"), c("idx"), c("oracle"), self.b
        self.cams = [
            (self.a, (-14.5, -12.5, 2.2), (-3.6, 0, 3.7), 32), (D, (-11.0, -15.5, 3.2), (-1.5, 0, 3.1), 33), (c("dense", "滑动窗口"), (-3.0, -19.0, 4.2), (0.2, 0, 3.3), 33), (I, (2.0, -17.5, 3.6), (0.6, 0, 3.3), 33),
            (c("idx", "正确率") + 0.6, (6.2, -13.5, 4.8), (2.0, 0, 3.8), 33), (O + 0.8, (-1.0, -17.0, 4.6), (-0.8, 0, 3.5), 33), (c("oracle", "两条线") + 0.8, (-7.5, -12.0, 4.4), (-3.0, 0.4, 3.8), 34), (c("oracle", "所以 k") + 0.6, (2.5, -15.5, 4.2), (1.6, 0, 3.5), 33), (b, (4.5, -16.5, 4.4), (1.6, 0, 3.4), 33)]
        self.fstops = [(0, 8), (D, 12)]
        self.sfx = [(D, "whoosh", 0.14), (c("dense", "滑动窗口"), "whoosh", 0.12), (I, "whoosh", 0.2), (c("idx", "正确率") + 0.5, "boom", 0.35), (O, "whoosh", 0.14)]
        cv = R["curves"]
        self.names = list(cv)
        X = lambda i: -7 + 2 * i
        get = lambda key: [(X(i), y) for i, y in enumerate(cv[key])]
        win = next(k for k in cv if "window" in k.lower())
        self.data = {"dense": [(X(i), R["dense"]) for i in range(8)], "window": get(win), "idx": get("DSA indexer"), "oracle": get("oracle")}
        self.y = {"dense": 1.4, "oracle": 0.5, "idx": -0.4, "window": -1.3}
        self.grow = {"dense": (D - 0.1, 1.6), "window": (c("dense", "滑动窗口"), 1.8), "idx": (I + 0.1, 3.2), "oracle": (O + 0.1, 1.8)}

    def build(self):
        mats = {"dense": S.glow_material("g1", "#FFFFFF", 0.9), "window": S.glow_material("g2", "#7C8AA8", 0.75), "idx": S.glow_material("g3", S.COOL, 1.25), "oracle": S.glow_material("g4", S.WARM, 1.25)}
        self.lines = {k: Tube(self, smooth_path([(x, self.y[k], v * self.H + 0.12) for x, v in d]), 0.055 if k != "dense" else 0.04, mats[k]) for k, d in self.data.items()}
        faint = S.glow_material("grid", "#5A6484", 0.35)
        self.grid = [Tube(self, [(-7.4, 2.2, v * self.H + 0.12), (7.4, 2.2, v * self.H + 0.12)], 0.012, faint) for v in (0, 0.5, 1.0)]
        self.cols = {k: self.pool(8, (0.09, 0.30, 3.0), name=f"col{k}", line=0.012, notes=False) for k in ("idx", "window")}
        self.gap = self.pool(8, (0.05, 0.05, 1.5), name="gap", line=0.02, notes=False)
        self.ghost = self.pool(8, (0.55, 0.05, 2.7), name="ghost", line=0.02, notes=False)

    def update(self, t):
        c = self.s.c
        for i, g in enumerate(self.grid):
            g.set(ramp(t, self.a + 0.2 * i, self.a + 1.4 + 0.2 * i))
        for k, l in self.lines.items():
            a, d = self.grow[k]
            focus = 1.0
            l.set(ramp(t, a, a + d), focus)
        for k, objs in self.cols.items():
            a, d = self.grow[k]
            for i, o in enumerate(objs):
                x, v = self.data[k][i]
                # 折线走到这一点，柱子才升起来
                g = pop(t, a + d * (0.18 + 0.64 * i / 7), 0.6) if t > a + d * (0.18 + 0.64 * i / 7) else 0
                hot = (i == 5) * 0.5 * ramp(t, a + d * 0.7, a + d)
                show(o, (x, self.y[k], v * self.H * g - 3.0), ((0.26 if k == "idx" else 0.0) + 0.6 * hot * (k == "idx"), 1, 1, 0 if g > 0 else 1))
        lit = ramp(t, c("dense", "滑动窗口") - 0.2, c("dense", "滑动窗口") + 0.8)
        for i, o in enumerate(self.ghost):          # 背景：满分的玻璃柱；k=32 那根一直亮着
            g = ease((t - self.a - 0.13 * i) / 1.2)
            show(o, (-7 + 2 * i, 2.3, 2.7 * (2 * g - 1) + 0.12 * g), (0.035 + 0.16 * lit * (i == 5), 1, 1, 0 if g > 0 else 1))
        q = c("oracle", "两条线")
        for i, o in enumerate(self.gap):          # 差距：两条线之间的竖条
            lo, hi = self.data["idx"][i][1] * self.H, self.data["oracle"][i][1] * self.H
            g = ramp(t, q + 0.08 * i, q + 0.08 * i + 0.6)
            show(o, (self.data["idx"][i][0], 0.05, 0.12 + (lo + hi) / 2), (0.75, 1, 0, 1 - g * 0.9 if hi - lo > 0.12 else 1), scale=(1, 1, max(0.001, (hi - lo) / 3.0 * g)))

    def tags(self, t):
        c = self.s.c
        out = [(-7 + 2 * i, -2.1, -0.05, f"{k}", -24, ramp(t, self.a + 0.6 + 0.08 * i, self.a + 1.0 + 0.08 * i) * 0.75, LIGHT) for i, k in enumerate(R["ks"])]
        out += [(8.7, -2.1, -0.05, T("条笔记", "notes read"), -24, ramp(t, self.a + 1.2, self.a + 1.6) * 0.75, LIGHT)]
        ends = {"dense": T("全部都看 99%", "Read all 99%"), "window": T("滑动窗口 9.5%", "Sliding window 9.5%"), "idx": T("索引器 95%", "Indexer 95%"), "oracle": T("理想选择", "Ideal")}
        at = {"dense": (-6.4, 0.85, 0), "window": (3.0, 0.75, 5), "idx": (3.0, -0.75, 5), "oracle": (-1.0, 0.85, 3)}
        for k, s in ends.items():
            a, d = self.grow[k]
            x, dz, i = at[k]
            v = ramp(t, a + d * 0.6, a + d)
            if k == "dense":
                v *= 1 - ramp(t, c("oracle") - 0.3, c("oracle"))
            out.append((x, self.y[k], self.data[k][i][1] * self.H + dz, s, -34, v, LIGHT))
        return out


# ── 算账：128 片塌成 4.5 片，其中 4 片是索引器 ─────────────────────────
class Saving(World):
    lights = Bill.lights
    reach = 90.0
    SP = 0.215

    def __init__(self, s):
        c = s.c
        super().__init__(s, "saving", s.end("oracle") + 0.75, s.end("still") + 0.9)
        A, Q, M, L, b = c("bill2"), c("sparse"), c("zoom"), c("still"), self.b
        self.cams = [
            (self.a, (5.0, -13.0, 26.0), (-0.6, 0, 22.0), 30), (A + 1.0, (-6.0, -34.0, 10.0), (-4.5, 0, 14.0), 30), (Q, (-9.0, -46.0, 7.0), (-8.4, 0, 13.4), 31), (c("sparse", "计算量") + 1.4, (-8.0, -44.0, 6.0), (-8.0, 0, 11.0), 31),
            (M, (-3.0, -16.0, 5.0), (-3.0, 0, 2.6), 32), (c("zoom", "会发现") + 0.4, (-0.6, -8.4, 2.8), (0.9, 0, 1.2), 34), (s.end("zoom"), (1.6, -8.4, 2.6), (0.9, 0, 1.2), 34), (L + 1.5, (2.6, -9.6, 3.4), (0.9, 0, 1.9), 34), (b, (3.4, -10.2, 4.4), (0.9, 0, 1.9), 34)]
        self.fstops = [(0, 8), (Q, 30), (M, 8), (c("zoom", "会发现"), 2.8), (L, 4)]
        self.sfx = [(self.a + 0.2, "whoosh", 0.18), (Q, "whoosh", 0.28), (c("sparse", "计算量"), "boom", 0.42), (M, "whoosh", 0.18), (c("zoom", "都花在"), "boom", 0.25), (L, "scan", 0.08)]

    def build(self):
        self.sheets = self.pool(128, (1.5, 1.1, 0.085), name="sheet", line=0.016, notes=False)
        self.thin = self.pool(1, (1.5, 1.1, 0.0425), name="thin", line=0.016, notes=False)[0]
        self.scan = Ring(self, 2.15)
        self.r = np.random.default_rng(9).random((128, 4))

    def update(self, t):
        c = self.s.c
        Q = c("sparse", "计算量") - 0.7
        split = ramp(t, c("zoom", "会发现") - 0.2, c("zoom", "会发现") + 1.2)
        teal = ramp(t, c("zoom", "都花在") - 1.0, c("zoom", "都花在") + 0.2)
        for k, o in enumerate(self.sheets):
            if k < 4:
                show(o, (0, 0, 0.1 + k * self.SP), (0.12 + 0.35 * split + 0.1 * math.sin(2 * t + k) * teal, 1, teal, 0), (0, 0, 0))
                continue
            u = ease((t - Q - 0.9 * (127 - k) / 127) / 1.3)
            ang, r = 6.283 * self.r[k, 0], 14 * u * (0.5 + self.r[k, 1])
            show(o, (r * math.cos(ang), r * math.sin(ang), 0.1 + k * self.SP + 3.5 * u * (self.r[k, 2] - 0.3)), (0.05 + 0.30 * (k / 127) ** 2 + 0.35 * (k == 127), 1, 0, clamp(u * 1.5 - 0.35)), (2.4 * u * (self.r[k, 3] - 0.5), 2.0 * u * (self.r[k, 1] - 0.5), 1.5 * u))
        show(self.thin, (0, 0, 0.057 + 4 * self.SP + 0.42 * split), (0.25 + 0.45 * split, 1, 0, 1 - ramp(t, Q + 0.6, Q + 1.4)))
        a = c("still")
        g = ramp(t, a - 0.4, a + 0.8)
        zz = 0.55 + 0.75 * math.cos(1.5 * (t - a)) * g + 4 * (1 - g)
        self.scan.set((0, 0, zz), (0.05, 0.03, 0.3 * t), 0.9, 1, 1 - g)

    def tags(self, t):
        c = self.s.c
        q, off = c("zoom", "会发现"), 1 - ramp(t, self.b - 0.5, self.b - 0.1)
        v = ramp(t, q + 0.9, q + 1.4) * off
        return [(2.55, 0, 0.42, T("89%  索引器打分", "89%  indexer scoring"), "L40", v, LIGHT), (2.55, 0, 1.42, T("11%  精读", "11%  close reading"), "L40", v, LIGHT)]


# ── 三条路线：同一排薄片，一路变形 ────────────────────────────────────
class Routes(World):
    M, PX = 64, 0.30

    def __init__(self, s):
        c = s.c
        super().__init__(s, "routes", s.end("still") + 0.9, s.end("compress") + 0.9)
        A, SH, BL, QW, CO, b = c("routes"), c("share"), c("block"), c("qwen"), c("compress"), self.b
        self.cams = [
            (self.a, (-14.5, -8.0, 2.4), (-5.5, 0, 1.8), 32), (SH, (-9.5, -15.0, 5.4), (-2.6, 0, 4.4), 32), (c("share", "GLM") + 0.6, (-3.0, -19.0, 5.8), (-0.6, 0, 5.3), 33), (c("share", "因为相邻") + 1.0, (6.4, -18.0, 6.0), (0.8, 0, 5.3), 33), (s.end("share"), (7.0, -17.6, 5.8), (0.9, 0, 5.1), 33),
            (BL, (6.0, -13.5, 4.2), (0.8, 0, 2.2), 33), (c("block", "内存"), (-2.0, -13.2, 3.6), (-0.4, 0, 2.2), 33), (QW + 0.4, (-5.5, -11.0, 3.4), (-1.4, 0, 1.9), 33), (c("qwen", "只剩原来"), (1.5, -12.6, 4.0), (0.4, 0, 2.0), 33),
            (CO, (5.0, -11.5, 3.6), (0.8, 0, 1.9), 33), (c("compress", "要扫的"), (2.0, -11.0, 3.4), (0, 0, 1.8), 33), (b, (-1.5, -9.0, 3.2), (0, 0, 1.6), 33)]
        self.fstops = [(0, 3), (SH, 9), (BL, 7), (QW, 6), (CO, 6)]
        self.sfx = [(SH, "whoosh", 0.16), (c("share", "GLM"), "scan", 0.08), (c("share", "GLM") + 2.6, "boom", 0.28), (BL, "whoosh", 0.18), (c("block", "MiniMax") + 0.9, "boom", 0.3), (QW, "whoosh", 0.16), (c("qwen", "它先合并"), "boom", 0.2), (c("qwen", "它先合并") + 0.8, "scan", 0.07), (CO + 0.8, "whoosh", 0.18), (c("compress", "要扫的"), "boom", 0.3)]
        self.pick = {4, 5, 13, 22, 23, 24, 37, 46, 47, 58}

    def build(self):
        self.rows = [self.pool(self.M, HALF, name=f"row{k}") for k in range(4)]
        self.scan = Ring(self)
        mat = S.glow_material("up", S.COOL, 1.2)
        self.ups = [Tube(self, [(self.x0(i), 0, 1.6), (self.x0(i), 0, 7.0)], 0.018, mat) for i in sorted(self.pick)]

    def x0(self, i):
        return (i - (self.M - 1) / 2) * self.PX

    def layout(self, i, t):
        """第 i 片的横坐标：先均匀 → 每 16 个一块 → 每 4 个一块 → 4 合 1 并收拢"""
        c = self.s.c
        x = self.x0(i)
        b16, b4 = ramp(t, c("block") + 0.3, c("block") + 1.5), ramp(t, c("qwen") - 0.1, c("qwen") + 1.0)
        fuse = ramp(t, c("qwen", "它先合并") - 0.1, c("qwen", "它先合并") + 0.8)
        reset = ramp(t, c("compress") - 0.2, c("compress") + 0.7)
        one = ramp(t, c("compress", "DeepSeek V") + 0.5, c("compress", "DeepSeek V") + 1.8)
        short = ramp(t, c("compress", "要扫的") - 0.2, c("compress", "要扫的") + 1.2)
        g16, g4 = i // 16, i // 4
        x += (g16 - 1.5) * 0.9 * b16 * (1 - b4)
        c4 = (4 * g4 + 1.5 - (self.M - 1) / 2) * self.PX
        x = x * (1 - b4) + (c4 + (i % 4 - 1.5) * (0.17 * (1 - fuse) + 0.075 * fuse)) * b4
        x = x * (1 - reset) + self.x0(i) * reset
        x = x * (1 - one) + (c4 + (i % 4 - 1.5) * 0.0565) * one
        return x * (1 - short) + ((g4 - 7.5) * 0.42 + (i % 4 - 1.5) * 0.0565) * short

    def update(self, t):
        c = self.s.c
        SH, G = c("share"), c("share", "GLM")
        layers = ramp(t, SH - 0.1, SH + 1.2)
        away = ramp(t, c("block") - 0.3, c("block") + 0.8)
        T0, T1 = G + 0.2, G + 2.5                                 # 第一次扫描：只扫最下面一层
        sx = -10.4 + 20.8 * ramp(t, T0, T1)
        lift = ramp(t, T1, T1 + 0.7) * (1 - away)
        Q0 = c("qwen", "它先合并") + 0.8
        qx = -10.4 + 20.8 * ramp(t, Q0, Q0 + 2.2)
        qsel = {2, 5, 9, 11}
        qon = ramp(t, Q0 + 2.2, Q0 + 2.9) * (1 - ramp(t, c("compress") - 0.3, c("compress") + 0.4))
        blk = c("block", "MiniMax") + 0.8
        bon = ramp(t, blk, blk + 0.9) * (1 - ramp(t, c("qwen") - 0.3, c("qwen") + 0.4))
        C0 = c("compress", "要扫的") + 1.0
        cx = -4.0 + 8.0 * ramp(t, C0, C0 + 1.6)
        for k, row in enumerate(self.rows):
            for i, o in enumerate(row):
                arr = ease((t - self.a - 0.012 * i) / 0.8)
                x = self.layout(i, t)
                p = i in self.pick
                z, b, hue = Z, 0.0, 1.0
                if t < c("block") + 0.8:
                    if k == 0:
                        seen = clamp((sx - x) * 3) * (t > T0)
                        b = max(0.8 * math.exp(-((sx - x) / 0.35) ** 2) * (T0 < t < T1), seen * ((0.75 if p else 0.14) * (1 - lift) + (0.75 if p else 0.02) * lift)) * (1 - away)
                    else:
                        d = T1 + 0.25 * k
                        g = ramp(t, d, d + 0.5) * (1 - away)
                        b, hue = (0.62 if p else 0) * g, 0.0
                    z += 0.30 * lift * p
                elif t < c("compress"):
                    g16 = i // 16 == 2
                    b, hue = 0.62 * bon * g16, 0.0
                    z += 0.75 * bon * g16
                    if t > Q0 - 0.1:
                        b = max(b, 0.8 * math.exp(-((qx - x) / 0.35) ** 2) * (t < Q0 + 2.2), clamp((qx - x) * 3) * 0.12 * (1 - qon))
                        hue = 1.0
                        if i // 4 in qsel:
                            b, z = max(b, 0.7 * qon), z + 0.45 * qon
                else:
                    one = ramp(t, c("compress", "DeepSeek V") + 0.5, c("compress", "DeepSeek V") + 1.8)
                    b, hue = 0.30 * one + 0.6 * math.exp(-((cx - x) / 0.35) ** 2) * (C0 < t < C0 + 1.6), 1.0
                if b < 0.055:
                    b, hue = 0.055, 1.0
                show(o, (x, 0, z + 1.75 * k * layers + 6 * (1 - arr) * (k == 0)), (b, 1, hue, max(1 - arr, 0 if k == 0 else max(1 - layers, away))), (0, 0, math.pi / 2))
        for j, u in enumerate(self.ups):
            u.set(ramp(t, T1 + 0.05 * j, T1 + 0.05 * j + 0.9), 0.8, away)
        # 扫描环：三次出场
        for a, b_, x in ((T0, T1, sx), (Q0, Q0 + 2.2, qx), (C0, C0 + 1.6, cx)):
            if a - 0.6 < t < b_ + 0.6:
                return self.scan.set((x, 0, Z), (0, math.pi / 2, 0), 0.95, 1, max(1 - ramp(t, a - 0.6, a), ramp(t, b_, b_ + 0.6)))
        self.scan.set((0, 0, 9), (0, 0, 0), fade=1)

    def tags(self, t):
        c = self.s.c
        v = ramp(t, c("share") + 0.6, c("share") + 1.2) * (1 - ramp(t, c("block") - 0.4, c("block")))
        return [(-10.1, 0, Z + 1.75 * k - 0.15, T(f"第 {k + 1} 层", f"Layer {k + 1}"), "R26", v * 0.85, LIGHT) for k in range(4)]


# ── 块越大，陪跑的越多 ───────────────────────────────────────────────
class Blocks(World):
    H = 4.6

    def __init__(self, s):
        c = s.c
        super().__init__(s, "blocks", s.end("compress") + 0.9, s.end("trade") + 0.8)
        A, E, W, X, b = c("bigger"), c("each"), c("worst"), c("trade"), self.b
        self.cams = [
            (self.a, (-13.0, -11.0, 3.0), (-3.0, 3.0, 2.0), 32), (E, (-7.0, -13.0, 4.4), (-2.2, 3.0, 2.7), 33), (c("each", "就掉到"), (4.6, -13.4, 4.2), (0.6, 3.0, 2.7), 33), (c("each", "因为一块") + 0.9, (2.5, -11.4, 3.0), (0.6, -2.4, 1.7), 33),
            (W + 0.4, (-3.4, -11.6, 3.2), (-0.8, -2.4, 1.8), 33), (c("worst", "真实文本") + 0.6, (3.6, -11.2, 3.4), (0.4, -2.4, 1.8), 33), (X, (3.0, -14.0, 5.0), (0.2, 0, 2.4), 33), (b, (-1.0, -17.0, 6.2), (-0.4, 1.0, 2.6), 33)]
        self.fstops = [(0, 6), (E, 12), (c("each", "因为一块"), 5), (X, 10)]
        self.sfx = [(E, "whoosh", 0.12), (c("each", "三十二个"), "sink", 0.16), (c("each", "就掉到"), "boom", 0.3), (c("each", "因为一块"), "whoosh", 0.16), (c("worst", "真实文本") + 0.4, "whoosh", 0.18)]
        self.acc = R["blocks"]["acc"]

    def build(self):
        self.cols = self.pool(6, (0.62, 0.62, 2.6), name="col", line=0.02, notes=False)
        self.slabs = self.pool(96, HALF, name="slab")
        g = np.random.default_rng(12)
        self.hot0 = [7, 45, 84]                                  # 每块里只有一条相关
        self.extra = [3, 21, 40, 57, 70, 90]
        del g

    def update(self, t):
        c = self.s.c
        E, L = c("each"), c("each", "三十二个")
        for i, (o, v) in enumerate(zip(self.cols, self.acc)):
            g = pop(t, self.a + 0.5 + 0.14 * i, 0.8) if t > self.a + 0.5 + 0.14 * i else 0
            g *= 1 - 0.62 * ramp(t, c("each", "因为一块") - 0.6, c("each", "因为一块") + 0.7) * (1 - ramp(t, c("trade") - 0.5, c("trade") + 0.6))
            hot = ramp(t, E - 0.2, E + 0.3) * (1 - ramp(t, L - 0.2, L + 0.2)) if i == 0 else ramp(t, L - 0.1, L + 0.4) if i == 5 else 0
            show(o, (-6.5 + 2.6 * i, 3.0, v * self.H * g - 2.6), (0.10 + 0.55 * hot, 1, 1 if i < 2 else 0, 0 if g > 0 else 1))
        # 前排：3 块 × 32 片。一开始相关的散在各块，之后聚到同一块
        a = c("each", "因为一块") - 0.5
        up = [ease((t - a - 0.006 * i) / 0.8) for i in range(96)]
        near = ramp(t, c("worst", "真实文本") + 0.3, c("worst", "真实文本") + 2.2)
        rel = self.hot0 + self.extra
        slot = {j: 34 + 3 * k for k, j in enumerate(sorted(rel))}             # 目的地：中间那块
        others = [i for i in range(96) if i not in rel]
        dest = {i: d for i, d in zip(others, [d for d in range(96) if d not in slot.values()])}
        X = lambda i: (i - 47.5) * 0.17 + (i // 32 - 1) * 1.0
        for i, o in enumerate(self.slabs):
            d = slot.get(i, dest.get(i))
            x = X(i) * (1 - near) + X(d) * near
            on = i in rel
            z = Z + 0.9 * math.sin(math.pi * near) * on - 2.2 * (1 - up[i])
            sel = 0.10 * (i // 32 == 1) * near * (1 - on)
            show(o, (x, -2.4, z), (0.72 * on * up[i] + sel, 1, 0, 0 if up[i] > 0.01 else 1), (0, 0, math.pi / 2))

    def tags(self, t):
        c = self.s.c
        out = []
        off = 1 - ramp(t, c("each", "因为一块") - 0.4, c("each", "因为一块") + 0.2) * (1 - ramp(t, c("trade") - 0.2, c("trade") + 0.6))
        for i, (n, v) in enumerate(zip(R["blocks"]["size"], self.acc)):
            a = self.a + 0.9 + 0.14 * i
            out += [(-6.5 + 2.6 * i, 3.0, v * self.H + 0.55, f"{v * 100:.0f}%", -36, ramp(t, a, a + 0.4) * off, LIGHT), (-6.5 + 2.6 * i, 2.2, -0.05, T(f"每块 {n}", f"{n} per block"), -24, ramp(t, a, a + 0.4) * 0.75 * off, LIGHT)]
        return out


# ── 全景：四座展台 ───────────────────────────────────────────────────
class Panorama(World):
    XS = (-9.3, -3.1, 3.1, 9.3)
    lights = (("key", (-9, -18, 17), (0, 0, 0), (14, 3), 3800, "#DDE6FF", 0.3), ("rim", (4, 20, 9), (0, 2, 0), (30, 1.6), 3400, "#9DB8FF", 0.3), ("kick", (-24, 4, 6), (0, 0, 1), (8, 1.2), 1500, "#FFC9A0", 0.3))

    def __init__(self, s):
        c = s.c
        super().__init__(s, "panorama", s.end("trade") + 0.8, s.end("careful") + 0.8)
        A, M, D, L, b = c("side"), c("same"), c("same", "差别在于"), c("careful"), self.b
        self.cams = [
            (self.a, (-17.0, -8.5, 2.6), (-9.0, 0, 1.6), 34), (A + 0.9, (-10.5, -11.5, 3.6), (-6.4, 0, 1.6), 34), (M + 0.8, (-2.4, -17.6, 4.4), (-0.8, 0, 1.6), 32), (D, (2.4, -18.4, 4.2), (0.8, 0, 1.6), 32),
            (s.end("same"), (1.6, -22.0, 4.8), (0.0, 0, 1.6), 33), (L + 1.0, (0.0, -23.4, 5.0), (0, 0, 1.6), 33), (b, (-1.0, -24.0, 5.2), (0, 0, 1.6), 33)]
        self.fstops = [(0, 2.8), (M, 7), (L, 14)]
        self.sfx = [(self.a + 0.2, "whoosh", 0.14), (c("same", "先打分"), "scan", 0.08), (c("same", "再挑选"), "boom", 0.25), (L, "sink", 0.14)]

    def build(self):
        self.base = self.pool(4, (2.6, 1.5, 0.12), name="plinth", line=0.02, notes=False)
        self.small = [self.pool(32, (0.36, 0.028, 0.50), name=f"sm{k}", line=0.012, notes=False) for k in range(4)]
        self.scan = [Ring(self, 0.72) for _ in range(4)]

    def spot(self, k, i):
        """第 k 座展台上第 i 小片的位置；返回 (x, z, 组号)"""
        if k == 0:
            return (i % 8 - 3.5) * 0.5, 0.84 + (i // 8) * 1.06, i % 8
        if k == 1:
            return (i - 15.5) * 0.115 + (i // 16 - 0.5) * 0.5, 0.84, i // 16
        if k == 2:
            return (i - 15.5) * 0.10 + (i // 4 - 3.5) * 0.18, 0.84, i // 4
        return (i // 4 - 3.5) * 0.40 + (i % 4 - 1.5) * 0.0565, 0.84, i // 4

    def update(self, t):
        c = self.s.c
        sel = [{1, 4, 5}, {1}, {1, 4, 6}, {2, 3, 6}]
        T0, T1 = c("same", "先打分") - 0.3, c("same", "再挑选")
        for k, x0 in enumerate(self.XS):
            g = ease((t - self.a - 0.25 * k) / 1.0)
            show(self.base[k], (x0, 0, 0.12 - 0.4 * (1 - g)), (0.02, 1, 0, 1 - g))
            sx = -2.5 + 5.0 * ramp(t, T0, T1)
            for i, o in enumerate(self.small[k]):
                x, z, grp = self.spot(k, i)
                gi = ease((t - self.a - 0.25 * k - 0.4 - 0.015 * i) / 0.7)
                first = k != 0 or i < 8
                b = max(0.8 * math.exp(-((sx - x) / 0.25) ** 2) * (T0 < t < T1), 0.12 * clamp((sx - x) * 4) * (t > T0)) * first
                on = ramp(t, T1, T1 + 0.7) * (grp in sel[k])
                show(o, (x0 + x, 0, z + 0.22 * on * (k != 0) + 2.5 * (1 - gi)), (max(b, 0.7 * on), 1, 1 - on, 1 - gi), (0, 0, math.pi / 2))
            f = max(1 - ramp(t, T0 - 0.5, T0), ramp(t, T1, T1 + 0.5))
            self.scan[k].set((x0 + sx, 0, 0.84), (0, math.pi / 2, 0), 0.95, 1, f)

    def tags(self, t):
        c, out = self.s.c, []
        rows = [("GLM-5.2", T("逐个 token", "single tokens"), T("4 层共用一次打分", "one score per 4 layers"), "FLOPs ÷ 2.9"),
                ("MiniMax M3", T("128 个一块", "128-token blocks"), T("每组一个小头", "one small head per group"), "14.2× / 7.6×"),
                ("Qwen3.8-Next", T("4 个一块", "4-token blocks"), T("先合并，再打分", "pool, then score"), "7.6× / 4.9×"),
                ("DeepSeek-V4", T("4 合 1", "4-into-1 entries"), T("先压缩，再打分", "compress, then score"), "KV ≈ 1/10")]
        D, D2, L = c("same", "差别在于"), c("same", "以及怎么"), c("careful")
        for k, (x, (a, p, q, r)) in enumerate(zip(self.XS, rows)):
            t0 = self.a + 0.8 + 0.25 * k
            for text, z, size, at, dim in ((a, -0.25, -34, t0, 1), (p, -0.95, -25, D + 0.12 * k, 0.8), (q, -1.45, -25, D2 + 0.12 * k, 0.8), (r, -2.05, -30, L + 0.12 * k, 0.95)):
                out.append((x, -1.6, z, text, size, ramp(t, at, at + 0.5) * dim * (1 - ramp(t, self.b - 0.4, self.b - 0.05)), LIGHT))
        return out


# ── 三个提醒 ─────────────────────────────────────────────────────────
class Remind(World):
    K = 0.62

    def __init__(self, s):
        c = s.c
        super().__init__(s, "remind", s.end("careful") + 0.8, s.end("lossless") + 0.8)
        A, F, FAR, O, L, b = c("three"), c("short"), c("short", "到了二十六万"), c("open"), c("lossless"), self.b
        self.cams = [
            (self.a, (-11.4, -5.6, 2.0), (-7.4, 0, 0.7), 34), (F + 1.0, (-9.2, -3.6, 1.2), (-7.9, 0, 0.45), 40), (c("short", "我们实测") + 1.6, (-7.9, -3.0, 0.85), (-7.7, 0, 0.42), 42),
            (FAR + 0.8, (0.5, -15.0, 4.0), (-0.5, 0, 2.5), 33), (s.end("short"), (2.6, -15.4, 4.2), (-0.2, 0, 2.5), 33), (O + 0.9, (0.0, 12.5, 4.6), (0.0, 26.0, 2.7), 33), (c("open", "而 Qwen"), (2.0, 11.8, 4.4), (0.6, 26.0, 2.7), 33), (s.end("open"), (3.0, 11.6, 4.4), (0.8, 26.0, 2.7), 33),
            (L + 1.0, (0.6, 9.0, 7.6), (0.0, 26.0, 6.4), 33), (b, (-0.6, 7.6, 8.4), (-0.4, 26.0, 7.0), 33)]
        self.fstops = [(0, 4), (F, 3), (FAR, 12), (O, 9)]
        self.sfx = [(FAR - 0.2, "whoosh", 0.24), (FAR + 0.8, "boom", 0.4), (O - 0.1, "whoosh", 0.24), (c("open", "它低于"), "boom", 0.25), (L, "whoosh", 0.12)]

    lights = World.lights + (("k2", (-9, 8, 17), (0, 26, 0), (9, 3), 2600, "#DDE6FF", 0.3), ("r2", (10, 46, 9), (0, 28, 0), (16, 1.6), 2600, "#9DB8FF", 0.3))

    def build(self):
        self.cols = self.pool(8, (0.42, 0.42, 2.7), name="col", line=0.012, notes=False)
        self.lay = [[self.pool(12, (0.42, 0.028, 0.42), name=f"l{g}{k}", line=0.014) for k in range(4)] for g in (0, 1)]
        self.scan = [Ring(self, 0.66) for _ in (0, 1)]
        good, bad = S.glow_material("up1", S.COOL, 1.2), S.glow_material("up2", "#FF4A3C", 1.2)
        self.sel = {2, 6, 7}
        self.wrong = [{2, 6, 7}, {1, 6, 9}, {0, 4, 9}, {3, 8, 10}]
        self.ups = [[Tube(self, [(self.gx(g) + self.lx(i), 26, 1.2), (self.gx(g) + self.lx(i), 26, 5.4)], 0.02, m) for i in sorted(self.sel)] for g, m in ((0, good), (1, bad))]

    gx = staticmethod(lambda g: (-4.4, 4.4)[g])
    lx = staticmethod(lambda i: (i - 5.5) * 0.42)

    def update(self, t):
        c = self.s.c
        ms = list(R["decode_ms"].values())
        for i in range(4):
            for j in (0, 1):
                a = self.a + 0.4 + 0.1 * j if i == 0 else c("short", "到了二十六万") - 0.9 + 0.35 * i + 0.1 * j
                g = ease((t - a) / 1.0)
                show(self.cols[2 * i + j], (-8.2 + 4.6 * i + 0.95 * j, 0, ms[i][j] * self.K * g - 2.7), (0.30 + 0.1 * i / 3, 1, j, 0 if g > 0 else 1))
        O = c("open")
        for g in (0, 1):
            q = c("open", "GLM") if g == 0 else c("open", "而 Qwen")
            sx = -3.0 + 6.0 * ramp(t, q, q + 1.1)
            up = ramp(t, q + 1.0, q + 1.7)
            for k in range(4):
                for i, o in enumerate(self.lay[g][k]):
                    x = self.lx(i)
                    need = i in (self.sel if g == 0 else self.wrong[k])
                    if k == 0:
                        b, hue = max(0.8 * math.exp(-((sx - x) / 0.3) ** 2) * (q < t < q + 1.1), up * 0.75 * (i in self.sel), 0.1 * clamp((sx - x) * 3) * (t > q)), 1
                    else:
                        b, hue = 0.65 * need * ramp(t, q + 1.0 + 0.2 * k, q + 1.5 + 0.2 * k), 0
                    show(o, (self.gx(g) + x, 26, 0.75 + 1.25 * k), (b, 1, hue, 0 if t > O - 1.0 else 1), (0, 0, math.pi / 2))
            for u in self.ups[g]:
                u.set(up, 0.8, 0)
            self.scan[g].set((self.gx(g) + sx, 26, 0.75), (0, math.pi / 2, 0), 0.95, 1, max(1 - ramp(t, q - 0.4, q), ramp(t, q + 1.1, q + 1.6)))

    def tags(self, t):
        c, out = self.s.c, []
        ms = R["decode_ms"]
        for i, (n, (d, s)) in enumerate(ms.items()):
            a = self.a + 1.4 if i == 0 else c("short", "到了二十六万") + 0.35 * i
            v = ramp(t, a, a + 0.4) * (1 - ramp(t, c("open") - 0.5, c("open") - 0.1))
            x = -8.2 + 4.6 * i
            out.append((x + 0.47, -0.6, -0.04, f"{int(n) // 1024}K", 170, v, LIGHT))
            for j, y in enumerate((d, s)):
                out.append((x + 0.95 * j, 0, y * self.K + 0.12, f"{y:.2f} ms" if y < 1 else f"{y:.1f} ms", 110 if i == 0 else -24, v * 0.9, LIGHT))
        for g, name in ((0, T("GLM：共用", "GLM: share")), (1, T("Qwen 实测：低于基线", "Qwen: below baseline"))):
            q = c("open", "GLM") if g == 0 else c("open", "它低于")
            out.append((self.gx(g), 25, -0.1, name, -32, ramp(t, q, q + 0.5) * (1 - ramp(t, c("lossless") - 0.1, c("lossless") + 0.5)), LIGHT))
        return out


class Recap(Spiral):
    ring = True

    def __init__(self, s):
        c = s.c
        super().__init__(s, "recap", s.end("lossless") + 0.8, s.ref_total)
        A, P, F, X, b = c("recap", "粗略打分"), c("recap", "挑出重点"), c("recap", "再去精读"), c("exercise"), self.b
        self.cams = [(self.a, (4.0, -19.0, 12.0), (0.4, 0, 2.2), 34), (A, (1.6, -18.0, 9.2), (0.2, 0, 2.2), 34), (P + 0.3, (-3.4, -16.0, 6.6), (-0.4, 0, 2.2), 33), (F + 1.0, (-1.0, -13.8, 8.6), (0.0, 0, 1.8), 33), (X - 0.1, (-2.6, -6.0, 26.0), (-2.4, 0, 0.2), 38), (X + 2.0, (-8.0, -0.6, 39), (-8.0, 0, 0), 40), (b, (-8.6, -0.5, 43), (-8.6, 0, 0), 40)]
        self.fstops = [(0, 9), (P, 4), (X, 20)]
        self.real = [(X - 0.4, X + 0.9, False)]
        self.sfx = [(A - 0.4, "scan", 0.12), (P, "sink", 0.18), (F, "boom", 0.35), (X - 0.4, "whoosh", 0.2)]

    def update(self, t):
        c = self.s.c
        A, P, F, X = c("recap", "粗略打分") - 0.35, c("recap", "挑出重点") - 0.1, c("recap", "再去精读"), c("exercise")
        s = 1 - ramp(t, A, P)
        re = np.clip((self.f - radius) / 1.2 + 0.5, 0, 1)
        pick = ramp(t, P, P + 0.8)
        drop = np.array([ease((t - P - 0.5 * jitter[i, 0]) / 1.0) for i in range(N)]) * ~top
        hit = np.zeros(N)
        hit[order[:32]] = [ramp(t, F + 0.02 * k + 0.4, F + 0.02 * k + 0.7) for k in range(32)]
        passed = np.clip((IDX - s) * 60, 0, 1) * (t > A)
        b = np.maximum(0.8 * np.exp(-((IDX - s) / 0.02) ** 2) * (A < t < P), passed * score * 0.8 * np.where(top, 1, 1 - pick))
        b = np.where(top, b * (1 + 0.5 * pick) * (1 - hit) + hit * (0.18 + lum), b)
        z = Z + np.where(top, 0.42 * pick, 0) - 1.9 * drop
        self.draw(home[:, :2], home[:, 2], z, np.zeros(N), b, re, 1 - hit, np.clip(drop * 1.6 - 0.6, 0, 1))
        self.ask(t, 1.0, 0.0, clamp((self.f - 0.2) / 1.5))
        for k, o in enumerate(self.beams):
            o.set(ramp(t, F + 0.02 * k - 0.2, F + 0.02 * k + 0.6), 0.55 + 0.45 * lum[order[k]], ramp(t, X - 0.6, X + 0.2))
        x, y, th = on_spiral(s)
        self.scan.set((x, y, Z), (math.pi / 2, 0, th), 1, 1, max(1 - ramp(t, A - 0.5, A), ramp(t, P, P + 0.4)))


T = None


def film(lang):
    global T
    T = (lambda zh, en: zh) if lang == "zh" else (lambda zh, en: en)
    s = Story(EP, lang, LINES)
    c, e = s.c, s.end
    worlds = [Opening(s), Bill(s), Helper(s), Train(s), Chart(s), Saving(s), Routes(s), Blocks(s), Panorama(s), Remind(s), Recap(s)]
    B, M, G = "Semibold", "Medium", "Regular"
    cap = lambda text, at: (28, G, [(text, at)])
    X, Y = 0.06, 0.08
    texts = [
        (1.2, 6.5, 0.07, 0.40, INK, [(34, M, [(T("前沿模型拆解  ·  第一集", "Frontier LLMs, Dissected  ·  Episode 1"), 1.4)]), (T(124, 104), B, [(T("稀疏注意力", "Sparse"), c("title", "稀疏注意力"))]), *([] if lang == "zh" else [(104, B, [("Attention", c("title", "稀疏注意力") + 0.3)])])]),
        (7.6, 10.7, 0.07, 0.10, INK, [(72, B, [(T("512 条笔记，", "512 notes, "), 7.6), (T("一个问题。", "one question."), c("notes", "现在有人"))])]),
        (10.9, 12.5, 0.07, 0.10, INK, [(72, B, [(T("标准注意力：", "Standard attention: "), 10.94), (T("每一条都读。", "read everything."), 11.7)])]),
        (20.2, 24.9, X, Y, LIGHT, [(84, B, [(T("6% 的笔记，", "6% of the notes,"), c("focus", "只占"))]), (84, B, [(T("88% 的注意力。", "88% of the attention."), c("focus", "就拿走"))]), cap(T("小模型实测：512 条里权重最高的 32 条", "Measured on our small model: the top 32 of 512 notes"), c("focus", "在我们"))]),
        (25.1, 29.0, X, Y, LIGHT, [(84, B, [(T("剩下的，", "The rest: "), c("skip")), (T("不读？", "skip it?"), c("skip") + 1.3)]), (84, B, [(T("稀疏注意力。", "Sparse attention."), c("skip", "这就是"))])]),
        (31.2, 34.6, 0.55, 0.12, INK, [(72, B, [(T("每来一个新 token，", "Every new token"), c("square"))]), (72, B, [(T("回看全部历史。", "rereads everything."), c("square", "都要回看"))])]),
        (34.75, 38.0, 0.55, 0.12, INK, [(72, B, [(T("长度 ×2，", "Length ×2,"), c("square", "所以总计算量"))]), (72, B, [(T("计算量 ×4。", "compute ×4."), c("square", "随长度"))])]),
        (44.2, 46.7, 0.07, 0.30, LIGHT, [(150, B, [(T("172 亿", "17 billion"), c("tower", "就要"))]), (44, M, [(T("次浮点运算，只为一个 token 的注意力", "FLOPs of attention, for a single token"), c("tower", "就要") + 0.5)]), cap(T("上下文 100 万，按 MiniMax 论文配置计算", "1M context, MiniMax paper configuration"), 44.2)]),
        (c("window") + 0.9, c("window", "可答案") - 0.1, X, Y, INK, [(72, B, [(T("滑动窗口：", "Sliding window: "), c("window", "是只看")), (T("只看最近的。", "only the latest."), c("window", "也就是"))])]),
        (c("window", "可答案"), e("window") + 0.4, X, Y, INK, [(72, B, [(T("答案在前面？", "Answer came earlier? "), c("window", "可答案")), (T("漏掉。", "Missed."), c("window", "就直接"))])]),
        (c("loop") + 0.2, e("loop") + 0.4, X, Y, INK, [(56, B, [(T("想知道看谁 → ", "Where to look → "), c("loop", "想知道")), (T("先算注意力", "compute attention"), c("loop", "得先算"))]), (56, B, [(T("想省掉注意力 → ", "Skip attention → "), c("loop", "想省掉")), (T("先知道看谁", "know where to look"), c("loop", "又得先"))])]),
        (c("name", "叫做") - 0.35, c("score") - 0.25, X, 0.36, LIGHT, [(34, M, [("DeepSeek", c("name"))]), (92, B, [(T("闪电索引器", "Lightning Indexer"), c("name", "叫做"))]), *([cap("Lightning Indexer", c("name", "叫做"))] if lang == "zh" else [])]),
        (c("score") + 1.5, e("score") + 0.1, X, 0.07, LIGHT, [(64, B, [(T("1  粗略打分", "1  Score roughly"), c("score") + 1.55)])]),
        (c("score", "公式") - 0.3, e("score") + 0.1, 0.60, 0.075, LIGHT, [(48, M, [(T("分数 = Σ w · ReLU(q · k)", "score = Σ w · ReLU(q · k)"), c("score", "公式"))])]),
        (c("topk"), e("topk") + 0.2, X, 0.07, LIGHT, [(64, B, [(T("2  只留前 k 个", "2  Keep the top k"), c("topk"))]), cap(T("画面示意：512 条里选 32 条", "Illustration: 32 of 512 notes"), c("topk") + 2.8)]),
        (c("topk", "DeepSeek 选了") + 0.6, e("topk") + 0.2, 0.66, 0.07, LIGHT, [(64, B, [("k = 2,048", c("topk", "DeepSeek 选了") + 0.9)]), cap("DeepSeek-V3.2", c("topk", "DeepSeek 选了"))]),
        (c("close") - 0.05, e("close") - 0.1, X, 0.07, LIGHT, [(64, B, [(T("3  精读", "3  Read closely"), c("close"))]), (40, M, [(T("完整的注意力，", "Full attention,"), c("close", "完整的"))]), (40, M, [(T("只算选中的 token", "selected tokens only"), c("close", "只在选中"))])]),
        (c("learn") + 0.1, e("learn") + 0.2, X, Y, INK, [(72, B, [(T("谁教索引器打分？", "Who teaches the indexer?"), c("learn"))]), (72, B, [(T("主注意力。", "The main attention."), c("learn", "向主"))])]),
        (c("warm", "主干全部") - 0.1, e("warm") + 0.2, X, Y, LIGHT, [(72, B, [(T("阶段一 · 预热", "Stage 1 · Warm-up"), c("warm", "主干全部"))]), (40, M, [(T("主干冻结，", "Backbone frozen; "), c("warm", "主干全部")), (T("索引器学着模仿", "the indexer imitates"), c("warm", "只训练"))]), cap(T("我们的小模型：KL 从 3.97 降到 1.38", "Our small model: KL falls from 3.97 to 1.38"), c("warm", "去逼近") + 1.0)]),
        (c("stage2"), e("stage2") + 0.2, X, Y, LIGHT, [(72, B, [(T("阶段二 · 稀疏训练", "Stage 2 · Sparse training"), c("stage2"))]), (40, M, [(T("打开 top-k，", "Top-k on; "), c("stage2") + 0.8), (T("一起训练", "train everything"), c("stage2", "所有参数"))]), cap(T("DeepSeek-V3.2：预热 1,000 步，稀疏训练 15,000 步", "DeepSeek-V3.2: 1,000 warm-up steps, 15,000 sparse steps"), c("stage2", "所有参数"))]),
        (c("wall") + 0.5, e("wall") + 0.4, X, Y, LIGHT, [(72, B, [(T("梯度互不相通。", "No gradient crosses."), c("wall"))]), (40, M, [(T("助手学得再差，也不会带坏主干", "A poor helper cannot corrupt the backbone"), c("wall", "这样助手"))])]),
        (c("exp"), c("dense") - 0.1, X, Y, LIGHT, [(84, B, [(T("真的管用吗？", "Does it work?"), c("exp"))]), cap(T("Notebook 实验：512 条笔记里找答案", "Notebook experiment: find the answer in 512 notes"), c("exp", "我们在"))]),
        (c("idx") + 0.1, e("idx") + 0.3, X, Y, LIGHT, [(72, B, [(T("只看 32 条，", "Read 32 notes: "), c("idx", "同样只看")), (T("95% 答对。", "95% correct."), c("idx", "正确率"))])]),
        (c("oracle", "两条线") - 0.1, e("oracle") + 0.4, X, Y, LIGHT, [(72, B, [(T("差距 = 索引器的误差", "The gap = the indexer's error"), c("oracle", "两条线"))]), (40, M, [(T("所以 k 要留余量", "So leave some slack in k"), c("oracle", "所以 k"))])]),
        (c("bill2") + 0.2, c("sparse") + 0.1, 0.07, 0.30, LIGHT, [(96, B, [(T("100 万上下文", "1M context"), c("bill2") + 0.3)]), (44, M, [(T("每个 token 172 亿次浮点运算", "17.2 billion FLOPs per token"), c("bill2") + 0.8)])]),
        (c("sparse") + 0.4, e("sparse") + 0.3, 0.07, 0.30, LIGHT, [(170, B, [("÷ 28.4", c("sparse", "计算量") + 0.3)]), (44, M, [(T("与 MiniMax 论文公布的数字一致", "Matches the number in the MiniMax paper"), c("sparse", "这和"))])]),
        (c("still") + 0.1, e("still") + 0.5, X, Y, LIGHT, [(72, B, [(T("平方项还在，", "The square is still there. "), c("still", "平方项"))]), (72, B, [(T("只是变便宜了。", "Just cheaper."), c("still", "只是"))])]),
        (c("routes") + 0.1, e("routes") + 0.2, X, Y, LIGHT, [(84, B, [(T("还能怎么省？", "How to save more?"), c("routes")), ]), (84, B, [(T("三条路线。", "Three routes."), c("routes", "各家"))])]),
        (c("share"), e("share") + 0.3, X, 0.06, LIGHT, [(60, B, [(T("1  几层共用一次打分", "1  Share scores across layers"), c("share"))]), cap(T("GLM-5.2：每 4 层一个索引器，100 万上下文时 FLOPs 降到 1/2.9", "GLM-5.2: one indexer per 4 layers, 2.9× fewer FLOPs at 1M"), c("share", "GLM"))]),
        (c("block"), e("block") + 0.3, X, Y, LIGHT, [(60, B, [(T("2  按块挑选", "2  Select by block"), c("block"))]), (40, M, [(T("MiniMax：128 个 token 一块", "MiniMax: 128-token blocks"), c("block", "MiniMax"))]), cap(T("画面示意：16 片代表一块", "Illustration: 16 slabs stand for one block"), c("block", "MiniMax") + 0.6)]),
        (c("qwen"), e("qwen") + 0.3, X, Y, LIGHT, [(60, B, [(T("2  按块挑选", "2  Select by block"), c("qwen") - 9)]), (40, M, [(T("Qwen：4 个一块，", "Qwen: 4-token blocks; "), c("qwen")), (T("先合并，再打分", "pool, then score"), c("qwen", "它先合并"))]), cap(T("打分次数只剩 1/4", "A quarter as many scores"), c("qwen", "只剩原来"))]),
        (c("compress"), e("compress") + 0.5, X, Y, LIGHT, [(60, B, [(T("3  先压缩，再打分", "3  Compress, then score"), c("compress"))]), (40, M, [(T("DeepSeek-V4：4 合 1，", "DeepSeek-V4: 4 into 1; "), c("compress", "DeepSeek V")), (T("缓存也变小", "a smaller cache too"), c("compress", "缓存"))])]),
        (c("bigger") + 0.1, c("each") - 0.1, X, Y, LIGHT, [(72, B, [(T("块越大越好吗？", "Are bigger blocks better?"), c("bigger"))]), cap(T("总预算固定 64 个 token，只改块的大小", "Total budget fixed at 64 tokens; only the block size changes"), c("bigger", "我们固定"))]),
        (c("each", "因为一块"), c("worst") - 0.1, X, Y, LIGHT, [(72, B, [(T("一块里，大多是陪跑。", "Most of a block is along for the ride."), c("each", "因为一块"))])]),
        (c("worst"), e("worst") + 0.3, X, Y, LIGHT, [(56, B, [(T("我们的数据：最坏情况", "Our data: the worst case"), c("worst", "这是最坏"))]), (56, B, [(T("真实文本：相关的常挨在一起", "Real text: related content sits together"), c("worst", "真实文本"))])]),
        (c("trade"), e("trade") + 0.4, X, Y, LIGHT, [(72, B, [(T("一点精度，", "A little accuracy, "), c("trade", "用一点")), (T("换硬件效率。", "for efficiency."), c("trade", "换硬件"))])]),
        (c("same"), e("same") + 0.3, X, 0.07, LIGHT, [(64, B, [(T("先打分，", "Score, "), c("same", "先打分")), (T("再挑选。", "then select."), c("same", "再挑选"))])]),
        (c("careful"), e("careful") + 0.4, X, 0.07, LIGHT, [(64, B, [(T("数字不能直接比大小。", "These numbers are not comparable."), c("careful", "不能直接"))]), cap(T("各论文自测，条件不同；加速为 1M 上下文的 prefill / decode", "Self-reported under different conditions; speedups are prefill / decode at 1M context"), c("careful", "每家"))]),
        (c("three"), c("short") - 0.05, X, Y, LIGHT, [(84, B, [(T("三个提醒", "Three cautions"), c("three"))])]),
        (c("short"), e("short") + 0.3, X, 0.06, LIGHT, [(60, B, [(T("1  短上下文可能更慢", "1  Short contexts can be slower"), c("short"))]), cap(T("我们的 CPU 实测，每步解码耗时；橙：密集，青：稀疏", "Our CPU test, time per decoding step; orange: dense, teal: sparse"), c("short", "我们实测"))]),
        (c("open"), e("open") + 0.3, X, 0.06, LIGHT, [(60, B, [(T("2  结论还没有统一", "2  The verdict is not in"), c("open"))])]),
        (c("lossless"), e("lossless") + 0.5, X, Y, LIGHT, [(84, B, [(T("3  “无损”？", "3  “Lossless”?"), c("lossless"))]), (56, M, [(T("上下文多长？", "How long a context? "), c("lossless", "上下文多长")), (T("什么任务？", "Which task? "), c("lossless", "什么任务")), (T("和谁比？", "Versus what?"), c("lossless", "和谁比"))])]),
        (c("recap") + 0.2, c("exercise") - 0.6, X, 0.07, LIGHT, [(64, B, [(T("粗略打分  ", "Score.  "), c("recap", "粗略打分")), (T("挑出重点  ", "Select.  "), c("recap", "挑出重点")), (T("再去精读", "Read closely."), c("recap", "再去精读"))])]),
        (c("exercise") + 1.3, e("exercise") + 0.5, 0.07, 0.36, INK, [(34, M, [(T("Notebook 练习", "Notebook exercise"), c("exercise") + 1.3)]), (56, B, [(T("把模型改成两层，", "Give the model two layers."), c("exercise", "把模型"))]), (56, B, [(T("共享索引会掉多少分？", "What does sharing cost?"), c("exercise", "看看"))])]),
        (e("exercise") + 0.9, s.ref_total + 2, 0.07, 0.40, INK, [(34, M, [(T("稀疏注意力", "Sparse Attention"), e("exercise") + 1.0)]), (T(110, 84), B, [(T("只读值得读的。", "Read what matters."), e("exercise") + 1.1)])]),
    ]
    return s, worlds, texts
