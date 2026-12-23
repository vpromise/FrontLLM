"""第 4 集《缓存住进硬盘》。贯穿全集的例子：40 万 token 的历史 = 100 张薄片，新来的 4 千 = 1 张。"""
import json
import math

import numpy as np

import stage as S
from stage import ease, ramp
from story import ROOT, Story
from world import INK, LIGHT, Ring, Tube, World, clamp, pop, show

EP = "ep04-cache-on-disk"
R = json.loads((ROOT / EP / "results.json").read_text())
LINES = [
    ("title", "欢迎收看", 0.7, [("第四集", "This is episode"), ("缓存住进", "The Cache")]),
    ("req", "一个编程 Agent", 0.5, [("前面四十万", "Four hundred"), ("真正新增", "Only four")]),
    ("miss", "历史的缓存还在", 0.6, [("就只算", "we compute"), ("要是丢了", "If it is gone"), ("全部重来", "we start"), ("多算一百", "and compute a")]),
    ("place", "所以问题变成了", 1.0, [("该放在", "where do")]),
    ("tiers", "显存最快", 0.6, [("内存大一些", "Main memory"), ("硬盘最大", "The disk"), ("也最慢", "and the slowest")]),
    ("fit", "用 V 三点二", 1.1, [("这段历史有", "this history"), ("搬来搬去", "too slow"), ("压到三百多", "At about three"), ("就搬得动", "it moves")]),
    ("curve", "压得小，还有", 0.5, [("同一块硬盘", "the same disk"), ("我们模拟了", "We simulated")]),
    ("same", "存储不变", 0.6, [("命中率从五成", "raises the"), ("升到九成", "to ninety"), ("再到九成五", "to ninety-five")]),
    ("knee", "曲线中间最陡", 0.6, [("右边是平台", "and flat"), ("过了拐点", "Past the knee"), ("却可能", "and may")]),
    ("budget", "MiniMax 就是", 1.1, [("先找到拐点", "Find the knee"), ("再倒推每个", "then work")]),
    ("two", "DeepSeek 还发现", 0.6, [("全局缓存", "The global"), ("滑动窗口的", "The sliding"), ("几分钟就", "expires")]),
    ("half", "可后者没有", 0.6, [("每轮对话还要", "and every turn"), ("占了将近", "It took")]),
    ("split", "于是 V 四点一", 0.6, [("全局的进硬盘", "The global"), ("滑窗的只在", "The sliding"), ("丢了，就重放", "If it is lost")]),
    ("eighth", "两项相乘", 1.1, [("只剩原来", "shrinks to")]),
    ("more", "到这里， 硬盘", 0.6, [("MiniMax M 四", "MiniMax M four"), ("每生成一个", "it reads"), ("都从硬盘里", "for every")]),
    ("page", "硬盘一次至少", 0.6, [("四 KB", "four kilobytes"), ("十六个 token", "The cache of"), ("正好是一页", "exactly")]),
    ("bench", "在我们的电脑上", 1.1, [("按页读", "reading by"), ("零散地读", "Reading them"), ("要将近", "nearly")]),
    ("wait", "可就算只读", 0.6, [("先选，再读", "Select, read"), ("每一层都卡", "every layer")]),
    ("ahead", "办法是， 提前", 0.6, [("提前两层", "to select"), ("前面的层还在", "While the"), ("数据已经", "the data")]),
    ("hidden", "在我们的模拟里", 0.6, [("从零点九五", "from zero"), ("降到零点五二", "to zero"), ("几乎和", "almost as")]),
    ("limit", "但要是读一层", 1.1, [("比算一层", "takes longer"), ("提前再多", "no amount")]),
    ("copy", "提前选，选得准", 0.6, [("最省事的", "The lazy"), ("是直接抄", "to copy")]),
    ("collapse", "论文发现", 0.7, [("两层的选择", "the two"), ("可漏掉的", "But what"), ("多键检索", "Multi-key"), ("几乎归零", "almost zero")]),
    ("own", "正确的做法", 1.1, [("是用前面层", "is to take"), ("但由自己的", "but ask"), ("重合率超过", "The overlap"), ("再训练一段", "and with more"), ("检索就追平", "retrieval")]),
    ("labs", "三家的取舍", 0.6, [("DeepSeek", "DeepSeek"), ("MiniMax", "MiniMax"), ("Kimi 先放", "Kimi"), ("再把请求", "and routes")]),
    ("fair", "这些都是各家", 1.0, [("我们还没有", "We have")]),
    ("recap", "记住三件事", 0.6, [("压缩的目标", "Compress"), ("寿命不同", "Store by"), ("慢的事", "And start")]),
    ("exercise", "给你留一道", 3.8, [("让硬盘偶尔", "Let the disk"), ("慢上五倍", "five times"), ("看看提前", "and compare")]),
]
gauss = lambda x: math.exp(-x * x)
GONE = ((0, 0, -9), (0, 0, 0, 1))
rnd = np.random.default_rng(9)
SOFT = (("key", (-9, -16, 17), (0, 0, 0), (9, 3), 2600, "#DDE6FF", 0.25), ("rim", (10, 22, 9), (0, 2, 0), (16, 1.6), 1500, "#9DB8FF", 0.0), ("kick", (-22, 8, 6), (0, 0, 1), (8, 1.2), 1100, "#FFC9A0", 0.0))


# ── 一次请求：100 张旧的，1 张新的 ───────────────────────────────────
class Request(World):
    dark_at_start = False
    N = 100

    def __init__(self, s):
        c = s.c
        super().__init__(s, "request", 0.0, s.end("place") + 0.6)
        A, NEW, H, L, X, P, b = c("req"), c("req", "真正新增"), c("miss"), c("miss", "要是丢了"), c("miss", "多算一百"), c("place"), self.b
        self.real = [(H - 0.2, H + 1.9, True)]
        self.cams = [
            (0.0, (-4.9, -0.3, 27.0), (-4.9, 0, 0), 40), (A - 0.3, (-4.7, -0.5, 25.8), (-4.7, 0, 0), 40), (A + 1.6, (-3.6, -15.6, 6.4), (-0.6, -0.8, 2.0), 34), (NEW + 0.8, (2.2, -14.6, 4.4), (0.2, -2.0, 1.6), 34),
            (H + 1.4, (4.8, -14.8, 6.4), (0.2, -1.0, 1.8), 33), (L, (4.0, -15.6, 7.4), (0, -0.6, 1.9), 33), (X + 0.6, (-0.6, -17.0, 9.0), (0, -0.4, 2.0), 33), (P + 1.4, (-4.2, -17.6, 6.4), (0, 0, 3.5), 33), (b, (-5.6, -17.2, 6.0), (0, 0, 3.5), 33)]
        self.fstops = [(0, 30), (A + 1, 8), (H, 9), (X, 14)]
        self.sfx = [*[(0.5 + 0.02 * k, "tick", 0.018) for k in range(0, 100, 3)], (A - 0.3, "whoosh", 0.18), (NEW, "boom", 0.3), (H, "whoosh", 0.18), (c("miss", "就只算"), "boom", 0.25), (L, "sink", 0.22), (X, "boom", 0.4), (P, "whoosh", 0.2)]

    def build(self):
        self.slabs = self.pool(self.N, (0.50, 0.05, 0.36), name="slab", line=0.016)
        self.new = self.pool(1, (0.50, 0.05, 0.36), name="new", line=0.016)[0]

    def update(self, t):
        c = self.s.c
        A, NEW, H, C, L, RE, P = c("req"), c("req", "真正新增"), c("miss"), c("miss", "就只算"), c("miss", "要是丢了"), c("miss", "全部重来"), c("place")
        for n, o in enumerate(self.slabs):
            i, j = n % 10, 9 - n // 10
            x, y = (i - 4.5) * 1.16, (j - 4.5) * 1.05 + 0.6
            g = ease((t - 0.4 - 0.016 * n) / 0.7)
            up = ease((t - A + 0.2 - 0.04 * (9 - j)) / 1.1)
            keep = ramp(t, H + 0.2, H + 1.0) * (1 - ramp(t, L, L + 0.5))
            re = ramp(t, RE + 0.012 * n, RE + 0.25 + 0.012 * n)
            k = ease((t - P + 0.1 - 0.006 * n) / 1.2)                  # 摞成一座塔
            tx, ty, tz = ((n % 5) - 2) * 1.1, ((n // 5) % 4 - 1.5) * 0.9, 0.42 + (n // 20) * 0.82
            b = 0.30 * keep + re * (0.42 + 0.35 * gauss((t - RE - 0.25 - 0.012 * n) / 0.2))
            show(o, (x * (1 - k) + tx * k, y * (1 - k) + ty * k, (0.06 + 0.34 * up + 1.4 * (1 - g)) * (1 - k) + tz * k + 1.2 * math.sin(math.pi * k)), (b, self.realness(x, y), 1.0 if re < 0.5 else 0.0, 1 - min(1, 2.5 * g)), (-math.pi / 2 * (1 - up), 0, 0))
        g = pop(t, NEW - 0.1, 0.7) if t > NEW - 0.1 else 0
        b = 0.75 + 0.25 * gauss((t - C - 0.4) / 0.4)
        show(self.new, (0, -5.6, 0.40 + 1.2 * (1 - min(1, g))), (b, self.realness(0, -5.6), 0, 0 if g > 0 else 1), scale=(max(g, 0.001),) * 3)

    def tags(self, t):
        c = self.s.c
        A, N, H = c("req", "前面四十万"), c("req", "真正新增"), c("miss")
        off = 1 - ramp(t, H - 0.3, H)
        L = c("place")
        return [(6.1, -2.4, 0.4, T("历史：40 万", "history: 400K"), "L34", ramp(t, A, A + 0.4) * off, INK), (0.8, -5.6, 0.45, T("新增：4 千", "new: 4K"), "L34", ramp(t, N + 0.2, N + 0.6) * off, INK),
                (0.8, -5.6, 0.45, T("新增：4 千", "new: 4K"), "L34", ramp(t, H + 0.8, H + 1.2) * (1 - ramp(t, L - 0.3, L)), LIGHT)]


# ── 显存、内存、硬盘；19 GB 和 356 MB ─────────────────────────────────
class Tiers(World):
    X, HALF = (-7.0, -1.6, 6.2), ((1.5, 1.5), (2.3, 2.0), (4.0, 2.8))
    lights = SOFT

    def __init__(self, s):
        c = s.c
        super().__init__(s, "tiers", s.end("place") + 0.6, s.end("fit") + 0.7)
        A, M, D, F, SL, SM, OK, b = c("tiers"), c("tiers", "内存大一些"), c("tiers", "硬盘最大"), c("fit"), c("fit", "搬来搬去"), c("fit", "压到三百多"), c("fit", "就搬得动"), self.b
        self.at = (A, M, D)
        self.cams = [
            (self.a, (-11.0, -10.0, 4.0), (-6.4, 0, 1.6), 32), (A + 1.2, (-8.4, -11.6, 4.6), (-5.4, 0, 2.0), 32), (M + 0.8, (-3.0, -14.6, 5.4), (-2.6, 0, 2.3), 32), (D + 1.0, (1.0, -19.4, 7.0), (0.0, 0, 3.0), 32), (F + 0.4, (-3.0, -18.0, 6.2), (-1.0, 0, 3.0), 32), (SL + 0.8, (-3.4, -17.6, 6.0), (-1.0, 0, 3.0), 32),
            (SM + 0.8, (-2.6, -16.8, 5.6), (-0.6, 0, 2.7), 32), (OK + 1.2, (2.6, -17.0, 5.8), (1.4, 0, 2.6), 32), (b, (4.6, -15.6, 5.4), (2.6, 0, 2.3), 32)]
        self.fstops = [(0, 7), (D, 14)]
        self.sfx = [(self.a, "whoosh", 0.14), *[(q, "boom", 0.26) for q in self.at], (F, "boom", 0.3), (SL, "sink", 0.2), (SM + 0.2, "whoosh", 0.18), (OK, "whoosh", 0.22), (OK + 1.1, "boom", 0.3)]

    def build(self):
        self.pl = [self.pool(1, (hx, hy, 0.10), name=f"pl{i}", line=0.03, notes=False)[0] for i, (hx, hy) in enumerate(self.HALF)]
        self.block = self.pool(1, (1.3, 1.3, 1.3), name="block", line=0.03, notes=False)[0]
        self.bits = self.pool(24, (0.10, 0.10, 0.10), name="bit", line=0.012, notes=False)

    def update(self, t):
        c = self.s.c
        F, SL, SM, OK = c("fit"), c("fit", "搬来搬去"), c("fit", "压到三百多"), c("fit", "就搬得动")
        for i, o in enumerate(self.pl):
            g = ease((t - self.at[i] + 0.3) / 0.8)
            on = ramp(t, self.at[i] - 0.1, self.at[i] + 0.4) * (1 - 0.6 * ramp(t, F - 0.2, F + 0.3))
            show(o, (self.X[i], 0, 0.11 - 1.2 * (1 - g)), (0.08 + 0.34 * on, 1, (0, 0.5, 1)[i], 1 - g))
        for n, o in enumerate(self.bits):                       # 三个平台上来回跑的数据：越往右越慢
            i, k = n % 3, n // 3
            sp = (2.2, 0.8, 0.18)[i]
            u = (sp * t + k / 8) % 1
            v = ramp(t, self.at[i] + 0.2, self.at[i] + 0.7) * (1 - ramp(t, F - 0.4, F))
            hx, hy = self.HALF[i]
            show(o, (self.X[i] + (2 * u - 1) * hx * 0.85, (k / 7 - 0.5) * 1.6 * hy, 0.36), (0.9, 1, (0, 0.5, 1)[i], 1 - v * min(1, 8 * u, 8 * (1 - u))))
        g = pop(t, F - 0.1, 0.9) if t > F - 0.1 else 0
        small = ramp(t, SM, SM + 0.9)
        k = 1 - (1 - 1 / 3.75) * small                          # 体积比 19 GB : 356 MB ≈ 52 : 1，边长比 3.75
        go = 0.13 * ramp(t, SL - 0.2, SM) * (1 - small) + 0.13 * small + 0.87 * ramp(t, OK - 0.1, OK + 1.2)
        x = self.X[0] + (self.X[2] - self.X[0]) * go
        shake = 0.05 * math.sin(30 * t) * ramp(t, SL - 0.2, SL) * (1 - ramp(t, SM - 0.3, SM))
        show(self.block, (x + shake, 0, 0.22 + 1.3 * k * max(g, 0.01) + 1.2 * math.sin(math.pi * clamp((go - 0.13) / 0.87))), (0.42 + 0.25 * small, 1, 1.0 if small > 0.5 else 0.0, 0 if g > 0 else 1), scale=(max(0.001, k * g),) * 3)

    def tags(self, t):
        c = self.s.c
        F, SM = c("fit", "这段历史有"), c("fit", "压到三百多")
        out = [(x, -hy - 0.35, -0.02, n, -32, ramp(t, a, a + 0.4) * 0.95, LIGHT) for x, (_, hy), n, a in zip(self.X, self.HALF, (T("显存", "GPU memory"), T("内存", "main memory"), T("硬盘", "disk")), self.at)]
        v = 1 - ramp(t, SM - 0.2, SM + 0.1)
        return out + [(self.X[0] + 0.6, 0, 3.75, "19 GB", -44, ramp(t, F, F + 0.4) * v, LIGHT)]


# ── 命中率：S 形曲线 ─────────────────────────────────────────────────
class Curve(World):
    H = 4.6
    KNEE = 2.0e6

    def __init__(self, s):
        c = s.c
        super().__init__(s, "curve", s.end("fit") + 0.7, s.end("budget") + 0.7)
        A, SI, SA, H5, H9, H95, K, FL, PA, B, BA, b = c("curve"), c("curve", "我们模拟了"), c("same"), c("same", "命中率从五成"), c("same", "升到九成"), c("same", "再到九成五"), c("knee"), c("knee", "右边是平台"), c("knee", "过了拐点"), c("budget"), c("budget", "再倒推每个"), self.b
        d = R["hit"]
        self.k, self.v = np.array(d["tokens"]), np.array(d["rate"])
        self.marks = [(n, *d["marks"][n]) for n in ("V3.2", "V4-Flash", "V4.1-Flash")]
        self.at = (H5, H9, H95)
        x0, x1 = math.log10(self.k[0]), math.log10(self.k[-1])
        self.x = lambda k: (math.log10(k) - (x0 + x1) / 2) * 17.0 / (x1 - x0)
        self.cams = [
            (self.a, (-13.0, -11.5, 2.6), (-5.0, 0, 2.2), 32), (c("curve", "同一块硬盘") + 0.4, (-5.2, -13.0, 3.4), (-1.0, 0, 0.3), 32), (SI + 1.0, (-5.0, -17.6, 4.0), (-1.2, 0, 3.4), 32), (SA + 0.4, (-2.0, -18.6, 4.2), (-0.4, 0, 3.6), 32), (H5 + 0.5, (-3.6, -14.4, 3.6), (-2.2, 0, 3.0), 32), (H9 + 0.5, (2.6, -14.6, 3.8), (1.6, 0, 3.4), 32), (H95 + 0.6, (4.0, -16.0, 4.0), (2.2, 0, 3.5), 32),
            (K + 0.6, (-2.4, -17.0, 4.0), (-1.0, 0, 3.5), 32), (FL + 0.6, (3.8, -17.4, 4.2), (1.6, 0, 3.6), 32), (PA + 1.0, (3.4, -18.4, 4.4), (0.8, 0, 3.7), 32), (B + 0.8, (-1.4, -18.8, 4.4), (0.0, 0, 3.7), 32), (b, (-3.0, -18.2, 4.4), (-0.2, 0, 3.6), 32)]
        self.fstops = [(0, 6), (SI, 12)]
        self.sfx = [(self.a, "whoosh", 0.14), *[(c("curve", "同一块硬盘") - 0.2 + 0.06 * k, "tick", 0.02) for k in range(24)], *[(SI - 0.4 + 0.07 * k, "tick", 0.03) for k in range(28)], *[(q, "boom", 0.3) for q in self.at], (K, "whoosh", 0.16), (FL, "whoosh", 0.12), (c("budget", "先找到拐点"), "boom", 0.35), (BA, "whoosh", 0.16)]

    def build(self):
        self.disk = self.pool(1, (9.6, 1.9, 0.09), name="diskbed", line=0.03, notes=False)[0]   # 承接上一幕的硬盘
        self.seeds = self.pool(26, (0.17, 0.17, 0.17), name="seed", line=0.012, notes=False)
        self.cols = self.pool(28, (0.25, 0.42, 2.4), name="col", line=0.014, notes=False)
        self.posts = self.pool(3, (0.17, 0.17, 2.4), name="post", line=0.016, notes=False)
        white = S.glow_material("kneeline", "#FFFFFF", 1.6)
        x = self.x(self.KNEE)
        self.line = Tube(self, [(x, -0.62, 5.0), (x, -0.62, 0.03)], 0.035, white)
        self.floor = Tube(self, [(x, -0.62, 0.05), (x, -2.4, 0.05), (self.x(self.k[0]) - 0.4, -2.4, 0.05)], 0.03, white)

    def update(self, t):
        c = self.s.c
        SI, SA, K, FL, PA, B, BA = c("curve", "我们模拟了"), c("same"), c("knee"), c("knee", "右边是平台"), c("knee", "过了拐点"), c("budget", "先找到拐点"), c("budget", "再倒推每个")
        SAME = c("curve", "同一块硬盘")
        up = ease((t - self.a + 0.5) / 0.8)                      # 硬盘底板：从上一幕接过来
        show(self.disk, (0, 0, 0.10 - 0.8 * (1 - up)), (0.16 + 0.30 * ramp(t, SAME - 0.2, SAME + 0.4) * (1 - 0.5 * ramp(t, SI, SI + 0.8)), 1, 1, 1 - up))
        for n, o in enumerate(self.seeds):                       # 记住的 token 一颗颗落到盘面上
            q = (n + 0.5) / len(self.seeds)
            a = SAME - 0.3 + 1.5 * q
            g = ease((t - a) / 0.5)
            gone = ramp(t, SI - 0.4 + 0.05 * n, SI + 0.1 + 0.05 * n)
            show(o, ((q - 0.5) * 16.0, 0.9 * math.sin(7.0 * n), 0.30 + 2.4 * (1 - g)), (0.55, 1, 1, max(1 - g, gone)))
        for n, o in enumerate(self.cols):
            g = ease((t - SI + 0.5 - 0.07 * n) / 0.7)
            steep = 0.08 < self.v[n] < 0.84
            flat = self.v[n] >= 0.84
            b = 0.16 + 0.10 * self.v[n] + 0.42 * steep * ramp(t, K, K + 0.4) * (1 - ramp(t, FL - 0.1, FL + 0.3)) + 0.30 * flat * ramp(t, FL, FL + 0.4) * (1 - 0.6 * ramp(t, PA + 1.5, PA + 2.2))
            hue = 1.0 if flat and t > FL else 0.0
            show(o, (self.x(self.k[n]), 0, self.v[n] * self.H * g - 2.38), (b * (1 - 0.5 * ramp(t, SA, SA + 0.5) * (1 - ramp(t, K - 0.3, K))), 1, hue, 0 if g > 0 else 1))
        for (nm, k, h), a, o in zip(self.marks, self.at, self.posts):
            g = pop(t, a - 0.3, 0.8) if t > a - 0.3 else 0
            off = ramp(t, K - 0.3, K + 0.2)
            show(o, (self.x(k), -1.15, h * self.H * g - 2.38), (0.8, 1, 1, max(off, 0 if g > 0 else 1)))
        self.line.set(ramp(t, B, B + 0.6))
        self.floor.set(ramp(t, BA, BA + 1.0))

    def tags(self, t):
        c = self.s.c
        SI, K, B, BA = c("curve", "我们模拟了"), c("knee"), c("budget", "先找到拐点"), c("budget", "再倒推每个")
        off = 1 - ramp(t, K - 0.3, K)
        out = []
        for (nm, k, h), a in zip(self.marks, self.at):
            v = ramp(t, a, a + 0.4) * off
            out += [(self.x(k), -1.15, h * self.H + 0.72, f"{h:.0%}", -46, v, LIGHT), (self.x(k), -1.5, -0.06, nm, -28, v, LIGHT)]
        out.append((0.0, -2.0, -0.35, T("缓存能记住多少 token →", "tokens the cache can hold →"), -26, ramp(t, SI + 0.5, SI + 1.0) * 0.7 * (1 - ramp(t, c("same") - 0.3, c("same"))), LIGHT))
        x = self.x(self.KNEE)
        return out + [(x, -0.62, 5.75, T("拐点", "knee"), -36, ramp(t, B, B + 0.4), LIGHT), (-3.4, -2.6, -0.1, T("每个 token 的预算 = 存储总量 ÷ 拐点", "bytes per token = storage ÷ knee"), -28, ramp(t, BA + 0.5, BA + 0.9), LIGHT)]


# ── 两种寿命 ─────────────────────────────────────────────────────────
class Life(World):
    N, P, U = 10, 1.36, 1.9 / 6.942                             # 每兆字节的高度
    lights = SOFT

    def __init__(self, s):
        c = s.c
        super().__init__(s, "life", s.end("budget") + 0.7, s.end("eighth") + 0.7)
        A, G, W, DIE, H, HF, SP, GO, DR, LO, E, b = c("two"), c("two", "全局缓存"), c("two", "滑动窗口的"), c("two", "几分钟就"), c("half"), c("half", "占了将近"), c("split"), c("split", "全局的进硬盘"), c("split", "滑窗的只在"), c("split", "丢了，就重放"), c("eighth"), self.b
        self.g, self.w = 6.942 * self.U, 3.17 * self.U
        self.cams = [
            (self.a, (-13.0, -10.5, 3.0), (-4.4, 0, 1.6), 32), (G + 0.4, (-5.0, -17.0, 4.6), (-0.6, 0, 3.0), 32), (W + 0.6, (0.6, -17.4, 4.8), (0.0, 0, 3.1), 32), (DIE + 1.0, (3.4, -16.8, 4.6), (0.6, 0, 3.0), 32), (HF + 0.4, (-1.4, -17.4, 4.8), (0.0, 0, 3.1), 32), (SP + 0.6, (-3.0, -18.6, 5.8), (0.0, 0.6, 3.6), 32),
            (DR + 1.0, (-1.0, -20.4, 7.0), (0.0, 1.4, 4.2), 32), (LO + 1.0, (3.6, -18.6, 6.0), (1.2, 0.8, 3.7), 32), (E, (2.4, -17.6, 5.2), (0.2, 0, 3.1), 32), (b, (-2.0, -16.2, 4.6), (0, 0, 2.7), 32)]
        self.fstops = [(0, 6), (G, 12)]
        self.sfx = [(self.a, "whoosh", 0.14), (G, "boom", 0.26), (W, "whoosh", 0.12), (DIE, "sink", 0.2), (H, "whoosh", 0.14), (HF, "boom", 0.32), (GO, "sink", 0.14), (DR, "whoosh", 0.22), (LO, "boom", 0.22), (E, "whoosh", 0.16), (c("eighth", "只剩原来"), "boom", 0.42)]

    def x(self, i):
        return (i - (self.N - 1) / 2) * self.P

    def build(self):
        self.glob = self.pool(self.N, (0.46, 0.46, self.g / 2), name="glob", line=0.018, notes=False)
        self.swa = self.pool(2 * self.N, (0.46, 0.46, self.w / 2 - 0.02), name="swa", line=0.018, notes=False)
        self.disk = self.pool(1, (7.6, 1.5, 0.08), name="disk", line=0.03, notes=False)[0]
        self.dram = self.pool(1, (3.4, 0.9, 0.07), name="dram", line=0.03, notes=False)[0]

    def update(self, t):
        c = self.s.c
        G, W, DIE, H, HF, GO, DR, LO, E = c("two", "全局缓存"), c("two", "滑动窗口的"), c("two", "几分钟就"), c("half"), c("half", "占了将近"), c("split", "全局的进硬盘"), c("split", "滑窗的只在"), c("split", "丢了，就重放"), c("eighth")
        show(self.disk, (0, 0, 0.09), (0.07 + 0.2 * ramp(t, GO - 0.1, GO + 0.4), 1, 1, 0))
        up = ramp(t, DR - 0.7, DR + 0.1)
        show(self.dram, (0, 4.2, 4.6 - 1.0 * (1 - up)), (0.10 + 0.2 * up, 1, 0, max(1 - up, ramp(t, E - 0.2, E + 0.4))))
        sh = ramp(t, E + 0.1, E + 1.2)
        k = 1 - (1 - 1 / 3.9) * sh
        for i, o in enumerate(self.glob):
            g = ease((t - self.a - 0.10 * i) / 0.8)
            on = 0.40 * ramp(t, G - 0.1 + 0.03 * i, G + 0.4 + 0.03 * i) * (1 - 0.6 * ramp(t, W - 0.1, W + 0.4)) + 0.25 * ramp(t, GO, GO + 0.5) + 0.2 * gauss((t - E - 1.2) / 0.4)
            show(o, (self.x(i), 0, 0.18 + self.g / 2 * k * g), (0.14 + on, 1, 1, 1 - g), scale=(1, 1, max(k * g, 0.001)))
        for n, o in enumerate(self.swa):
            i, j = divmod(n, 2)
            g = ease((t - self.a - 0.35 - 0.10 * i - 0.06 * j) / 0.8)
            z = 0.18 + self.g + self.w * (j + 0.5)
            dead = ramp(t, DIE - 0.2 + 0.08 * i, DIE + 0.2 + 0.08 * i) * (i < self.N - 1) * (1 - ramp(t, H - 0.2, H + 0.5))
            on = 0.35 * ramp(t, W - 0.1, W + 0.4) * (1 - ramp(t, DIE + 1.2, DIE + 1.8)) * (1 - dead) + 0.45 * ramp(t, HF - 0.2, HF + 0.3) * (1 - ramp(t, c("split"), c("split") + 0.6))
            fly = ease((t - DR + 0.1 - 0.05 * i) / 1.0)
            q = (i + 0.5) / self.N
            tx, ty, tz = (q - 0.5) * 6.0, 4.2 + (j - 0.5) * 0.7, 4.95
            ttl = ramp(t, DR + 1.3 + 0.16 * i, DR + 1.7 + 0.16 * i) * (1 if i < self.N - 1 else 0)     # 几分钟后清掉
            last = ramp(t, LO, LO + 0.4) if i == self.N - 1 else 0
            s = 1 - 0.55 * fly
            show(o, (self.x(i) * (1 - fly) + tx * fly, ty * fly, z * (1 - fly) + tz * fly + 1.3 * math.sin(math.pi * fly) + 1.2 * (1 - g)), ((0.14 + on) * (1 - 0.8 * dead) + 0.2 * fly, 1, 0, max(1 - g, ttl, last, 0.8 * dead)), scale=(s, s, s))

    def tags(self, t):
        c = self.s.c
        G, W, HF, E, X = c("two", "全局缓存"), c("two", "滑动窗口的"), c("half", "占了将近"), c("eighth"), c("eighth", "只剩原来")
        H, DR = c("half"), c("split", "滑窗的只在")
        v = 1 - ramp(t, c("split") - 0.2, c("split") + 0.2)
        x1 = self.x(self.N - 1) + 0.7
        return [(x1, 0, 0.18 + self.g / 2, T("全局", "global"), "L32", ramp(t, G, G + 0.4) * v, LIGHT), (x1, 0, 0.18 + self.g + self.w, T("滑动窗口", "sliding window"), "L32", ramp(t, W, W + 0.4) * v, LIGHT),
                (0, 4.2, 6.3, T("内存：只留几分钟", "main memory: minutes only"), -28, ramp(t, DR + 0.3, DR + 0.7) * (1 - ramp(t, E - 0.3, E)), LIGHT), (0, -1.7, -0.05, T("硬盘：至少留 72 小时", "disk: 72 hours or more"), -28, ramp(t, c("split", "全局的进硬盘"), c("split", "全局的进硬盘") + 0.4), LIGHT)]


# ── 一页 = 16 个 token ───────────────────────────────────────────────
class Page(World):
    PITCH = 1.02
    lights = SOFT

    def __init__(self, s):
        c = s.c
        super().__init__(s, "page", s.end("eighth") + 0.7, s.end("bench") + 0.7)
        A, M, EV, P, KB, SX, FIT, B, BP, BS, b = c("more"), c("more", "MiniMax M 四"), c("more", "每生成一个"), c("page"), c("page", "四 KB"), c("page", "十六个 token"), c("page", "正好是一页"), c("bench"), c("bench", "按页读"), c("bench", "零散地读"), self.b
        self.cams = [
            (self.a, (-6.0, -15.0, 7.0), (1.2, 0, 2.2), 32), (M, (0.6, -17.0, 8.6), (2.4, 0.4, 2.6), 32), (EV + 1.2, (5.6, -16.4, 8.0), (3.4, 0.4, 2.6), 32), (s.end("more"), (5.0, -16.0, 7.8), (3.0, 0.2, 2.5), 32), (P + 1.0, (-7.8, -9.2, 4.0), (-8.0, -1.4, 1.1), 33), (FIT + 0.6, (-8.6, -7.8, 4.2), (-8.0, -1.4, 0.9), 33),
            (B + 1.0, (-2.0, -19.4, 9.0), (-0.6, 0, 2.6), 32), (BP + 0.6, (-4.6, -18.6, 8.4), (-1.2, 0, 2.6), 32), (BS + 0.8, (1.6, -19.0, 9.0), (0.2, 0, 2.6), 32), (b, (2.6, -19.4, 9.4), (0.2, 0, 2.6), 32)]
        self.fstops = [(0, 10), (P + 1, 4), (B + 0.8, 14)]
        self.sfx = [(A, "scan", 0.08), (M, "whoosh", 0.14), *[(EV + 0.45 * k, "tick", 0.06) for k in range(7)], (P, "whoosh", 0.18), *[(SX + 0.05 * k, "tick", 0.05) for k in range(16)], (FIT, "boom", 0.35), (B, "whoosh", 0.16), (BP, "boom", 0.25), *[(BS + 0.012 * k, "tick", 0.02) for k in range(0, 128, 4)], (c("bench", "要将近"), "boom", 0.35)]
        self.pick = rnd.integers(0, 16, 128)
        self.jump = [rnd.choice(128, 6, replace=False) for _ in range(12)]

    def cell(self, n):
        """右边 16×8 张页；左边 2×4 张页"""
        if n < 128:
            return (n % 16 - 7.5) * self.PITCH * 0.72 + 4.4, (n // 16 - 3.5) * self.PITCH * 0.72 + 0.6
        i, j = (n - 128) % 2, (n - 128) // 2
        return (i - 0.5) * 2.0 - 8.0, (j - 1.5) * 2.0 + 1.6

    def build(self):
        self.small = self.pool(128, (0.33, 0.33, 0.05), name="pg", line=0.012, notes=False)
        self.dot = self.pool(128, (0.075, 0.075, 0.075), name="dot", line=0.010, notes=False)
        self.big = self.pool(8, (0.92, 0.92, 0.06), name="big", line=0.02, notes=False)
        self.tok = self.pool(128, (0.19, 0.19, 0.19), name="tok", line=0.014, notes=False)

    def update(self, t):
        c = self.s.c
        A, M, EV, P, SX, FIT, B, BP, BS = c("more"), c("more", "MiniMax M 四"), c("more", "每生成一个"), c("page"), c("page", "十六个 token"), c("page", "正好是一页"), c("bench"), c("bench", "按页读"), c("bench", "零散地读")
        for n, o in enumerate(self.small):
            x, y = self.cell(n)
            g = ease((t - self.a - 0.004 * n) / 0.7)
            once = 0.6 * gauss((t - A - 0.5 - 0.05 * (n % 16)) / 0.2)      # 请求开始：整段读一次
            hop, lift = 0.0, 0.0
            for q, picks in enumerate(self.jump):                          # 每生成一个 token，读几块
                u = t - EV - 0.45 * q
                if 0 < u < 1.1 and n in picks and t < P + 0.6:
                    hop, lift = max(hop, math.sin(math.pi * min(1, u / 1.0))), max(lift, ease(u / 1.0))
            sc = ramp(t, BS + 0.010 * n, BS + 0.25 + 0.010 * n)
            show(o, (x, y, 0.07 + 2.6 * lift * (hop > 0)), (0.10 + once + 0.7 * hop + 0.20 * sc, 1, 1, max(1 - g, lift * (hop > 0) if lift > 0.7 else 0)))
            i, j = self.pick[n] % 4, self.pick[n] // 4
            show(self.dot[n], (x + (i - 1.5) * 0.155, y + (j - 1.5) * 0.155, 0.20 + 0.25 * gauss((t - BS - 0.2 - 0.010 * n) / 0.15)), (0.9, 1, 0, 1 - sc))
        for n, o in enumerate(self.big):
            x, y = self.cell(128 + n)
            first = n == 0
            a = P - 0.3 if first else B - 0.2 + 0.06 * n
            g = ease((t - a) / 0.7)
            show(o, (x, y, 0.07 + 0.8 * (1 - g)), (0.16 + 0.30 * gauss((t - FIT - 0.3) / 0.3) * first + 0.30 * ramp(t, BP + 0.05 * n, BP + 0.3 + 0.05 * n), 1, 1, 1 - g))
        for n, o in enumerate(self.tok):
            q, k = divmod(n, 16)
            x, y = self.cell(128 + q)
            a = SX - 0.1 + 0.05 * k if q == 0 else B + 0.1 + 0.06 * q + 0.01 * k
            g = ease((t - a) / 0.5)
            on = 0.35 * gauss((t - FIT - 0.3) / 0.3) * (q == 0) + 0.35 * ramp(t, BP + 0.05 * q, BP + 0.3 + 0.05 * q)
            show(o, (x + (k % 4 - 1.5) * 0.43, y + (k // 4 - 1.5) * 0.43, 0.33 + 1.6 * (1 - g)), (0.40 + on, 1, 0, 1 - g))

    def tags(self, t):
        c = self.s.c
        KB, B, BP, BS, X = c("page", "四 KB"), c("bench"), c("bench", "按页读"), c("bench", "零散地读"), c("bench", "要将近")
        x, y = self.cell(128)
        off = 1 - ramp(t, B - 0.3, B)
        d = R["ssd"]
        return [(x, y - 1.0, -0.02, T("一页 4 KB", "one page: 4 KB"), -32, ramp(t, KB, KB + 0.4) * off, LIGHT), (-8.0, -2.9, -0.02, T(f"按页读：{d['blocks_ms']:.1f} 毫秒", f"by page: {d['blocks_ms']:.1f} ms"), -32, ramp(t, BP + 0.2, BP + 0.6), LIGHT), (4.4, -2.9, -0.02, T(f"零散读：{d['single_ms']:.0f} 毫秒", f"scattered: {d['single_ms']:.0f} ms"), -32, ramp(t, X, X + 0.4), LIGHT)]


# ── 时间表：选块、读盘、计算三条通道 ──────────────────────────────────
ATTN, MOE, IDX = 0.15, 0.35, 0.05


def schedule(m, io, layers):
    """和 Notebook 第 5 节同一个算法。返回 [(种类, 层, 开始, 结束)]"""
    now, disk, aux, bars, after = 0.0, 0.0, 0.0, [], {}
    for n in range(layers):
        if n < m or m == 0:
            s = now; e = s + IDX; now = e
        else:
            s = max(after[n - m], aux); e = aux = s + IDX
        bars.append(("idx", n, s, e))
        s = max(e, disk); ready = disk = s + io; bars.append(("io", n, s, ready))
        s = max(now, ready); after[n] = s + ATTN
        bars += [("attn", n, s, s + ATTN), ("moe", n, s + ATTN, s + ATTN + MOE)]
        now = s + ATTN + MOE
    return bars


class Lanes(World):
    N, K = 8, 2.15
    lights = SOFT
    LANE = {"attn": (1.5, 0.62, 0), "moe": (1.5, 0.46, 0), "idx": (0.0, 0.46, 0.5), "io": (-1.5, 0.52, 1)}

    def __init__(self, s):
        c = s.c
        super().__init__(s, "lanes", s.end("bench") + 0.7, s.end("limit") + 0.7)
        A, SQ, ST, AH, TW, FR, HI, DN, LI, NO, b = c("wait"), c("wait", "先选，再读"), c("wait", "每一层都卡"), c("ahead"), c("ahead", "提前两层"), c("ahead", "数据已经"), c("hidden"), c("hidden", "降到零点五二"), c("limit"), c("limit", "提前再多"), self.b
        self.cams = [
            (self.a, (-13.0, -8.0, 3.0), (-5.6, 0, 0.8), 32), (SQ + 0.6, (-9.6, -10.6, 4.6), (-4.4, 0, 1.2), 32), (ST + 1.2, (-3.0, -16.6, 7.6), (-0.4, 0, 2.2), 32), (TW + 1.2, (0.6, -17.0, 8.4), (-0.2, 0, 2.3), 32), (FR + 1.0, (-5.6, -13.4, 6.4), (-2.4, 0, 1.7), 32), (HI + 0.8, (0.0, -17.6, 8.6), (0.0, 0, 2.4), 32), (DN + 1.0, (2.0, -17.4, 8.4), (0.0, 0, 2.4), 32),
            (LI + 1.0, (-1.4, -17.6, 8.2), (0.2, 0, 2.4), 32), (b, (-2.6, -18.6, 8.6), (0.8, 0, 2.5), 32)]
        self.fstops = [(0, 6), (ST, 14), (FR + 1, 9), (HI, 14)]
        self.s0, self.s2, self.s9 = schedule(0, 0.4, self.N), schedule(2, 0.4, self.N), schedule(2, 0.75, self.N)
        self.sfx = [(self.a, "whoosh", 0.14), *[(SQ + 0.5 * k, "tick", 0.07) for k in range(6)], (ST, "sink", 0.18), (TW, "whoosh", 0.24), (TW + 1.1, "boom", 0.3), (DN, "boom", 0.4), (LI, "sink", 0.2), (NO, "boom", 0.25)]

    def build(self):
        self.bars = [self.pool(1, (0.5, 0.52, self.LANE[k][1]), name=f"b{i}", line=0.016, notes=False)[0] for i, (k, *_ ) in enumerate(self.s0)]
        self.head = self.pool(1, (0.02, 2.5, 0.85), name="head", line=0.02, notes=False)[0]

    def update(self, t):
        c = self.s.c
        A, SQ, ST, TW, FR, LI = c("wait"), c("wait", "先选，再读"), c("wait", "每一层都卡"), c("ahead", "提前两层"), c("ahead", "数据已经"), c("limit")
        x0 = -8.2
        play = 0.05 + 0.95 * clamp((t - SQ + 0.3) / 3.6)
        for i, o in enumerate(self.bars):
            k, n, a0, b0 = self.s0[i]
            _, _, a2, b2 = self.s2[i]
            _, _, a9, b9 = self.s9[i]
            y, h, hue = self.LANE[k]
            m = ramp(t, TW - 0.1 + 0.05 * n, TW + 1.1 + 0.05 * n)
            q = ramp(t, LI - 0.1 + 0.03 * n, LI + 0.9 + 0.03 * n)
            a, b = (a0 * (1 - m) + a2 * m) * (1 - q) + a9 * q, (b0 * (1 - m) + b2 * m) * (1 - q) + b9 * q
            g = ease((t - self.a - 0.05 * i * 0.5 - 0.1) / 0.6)
            on = 0.35 * (k == "io") * (ramp(t, ST - 0.1, ST + 0.4) * (1 - ramp(t, TW, TW + 0.6)) + ramp(t, FR, FR + 0.4) * (1 - ramp(t, FR + 1.6, FR + 2.2)) + ramp(t, LI, LI + 0.4))
            pulse = 0.35 * (a0 <= play * 3.2 < b0) * (SQ - 0.3 < t < ST + 0.4) if m == 0 else 0
            w = max(0.02, (b - a) * self.K - 0.05)
            show(o, (x0 + (a + b) / 2 * self.K, y, h * g + 0.02), (0.20 + on + pulse + (0.06 if k == "attn" else 0), 1, hue, 1 - g), scale=(w, 1, max(g, 0.001)))
        v = ramp(t, SQ - 0.4, SQ) * (1 - ramp(t, ST + 0.3, ST + 0.8))
        show(self.head, (x0 + play * 3.2 * self.K, 0, 0.87), (0.6, 1, 0.5, 1 - 0.55 * v))

    def tags(self, t):
        c = self.s.c
        SQ, HI, DN, LI = c("wait", "先选，再读"), c("hidden", "从零点九五"), c("hidden", "降到零点五二"), c("limit")
        v = ramp(t, SQ, SQ + 0.5)
        return [(-8.5, y, 0.35, s, "R28", v * 0.9, LIGHT) for y, s in ((1.5, T("计算", "compute")), (0.0, T("选块", "select")), (-1.5, T("读盘", "disk read")))]


# ── 抄答案，还是自己问 ───────────────────────────────────────────────
class Select(World):
    N, P = 26, 0.66
    TRUE = (1, 4, 7, 9, 12, 15, 17, 20, 22, 24)                  # 本层真正需要的 10 块
    PREV = (1, 3, 7, 10, 12, 15, 18, 20, 23, 24)                 # 前面那层选中的 10 块：重合 6 块
    ASK = (1, 4, 7, 9, 12, 14, 17, 20, 21, 24)                   # 自己的索引器提前问：重合 8 块
    lights = SOFT

    def __init__(self, s):
        c = s.c
        super().__init__(s, "select", s.end("limit") + 0.7, s.end("own") + 0.7)
        A, CP, L, OV, MI, ZE, O, AS, E8, TR, b = c("copy"), c("copy", "是直接抄"), c("collapse"), c("collapse", "两层的选择"), c("collapse", "可漏掉的"), c("collapse", "多键检索"), c("own"), c("own", "但由自己的"), c("own", "重合率超过"), c("own", "再训练一段"), self.b
        self.cams = [
            (self.a, (-12.0, -9.0, 3.4), (-3.6, 0.6, 1.6), 32), (CP, (-4.0, -16.6, 6.2), (-0.4, 0.6, 3.0), 32), (OV + 0.8, (0.6, -17.4, 6.4), (0.2, 0.6, 3.1), 32), (MI + 1.0, (4.4, -15.0, 5.0), (1.0, 0.3, 2.6), 32), (ZE + 1.0, (3.6, -14.8, 4.8), (0.8, 0.3, 2.6), 32),
            (O + 1.0, (-2.6, -17.0, 6.4), (-0.2, 0.6, 3.1), 32), (AS + 1.4, (0.6, -16.4, 5.8), (0.2, 0.5, 2.9), 32), (TR + 1.0, (2.6, -15.8, 5.4), (0.4, 0.4, 2.8), 32), (b, (3.4, -15.4, 5.2), (0.4, 0.4, 2.8), 32)]
        self.fstops = [(0, 6), (CP, 12)]
        self.sfx = [(self.a, "whoosh", 0.14), (CP, "whoosh", 0.2), (CP + 0.9, "boom", 0.25), (MI, "sink", 0.2), (ZE + 0.6, "boom", 0.4), (O, "whoosh", 0.14), (AS, "scan", 0.12), (E8, "boom", 0.28), (c("own", "检索就追平"), "boom", 0.35)]

    def x(self, i):
        return (i - (self.N - 1) / 2) * self.P

    def build(self):
        self.back = self.pool(self.N, (0.27, 0.10, 0.62), name="back", line=0.016)
        self.slab = self.pool(self.N, (0.27, 0.10, 0.62), name="slab", line=0.016)
        self.chip = self.pool(self.N, (0.27, 0.34, 0.06), name="chip", line=0.016, notes=False)
        self.ring = Ring(self, 0.95)

    def update(self, t):
        c = self.s.c
        A, CP, L, OV, MI, ZE, O, ST, AS, E8, TR = c("copy"), c("copy", "是直接抄"), c("collapse"), c("collapse", "两层的选择"), c("collapse", "可漏掉的"), c("collapse", "多键检索"), c("own"), c("own", "是用前面层"), c("own", "但由自己的"), c("own", "重合率超过"), c("own", "再训练一段")
        re = ramp(t, O - 0.1, O + 0.7)                          # 撤掉抄来的答案
        scan = self.x(-2) + (self.x(self.N + 1) - self.x(-2)) * ramp(t, AS - 0.1, E8 + 0.2)
        for i in range(self.N):
            g = ease((t - self.a - 0.02 * i) / 0.7)
            prev, true, ask = i in self.PREV, i in self.TRUE, i in self.ASK
            wave = 0.5 * gauss((t - ST - 0.5 - 0.03 * i) / 0.25)
            show(self.back[i], (self.x(i), 3.2, 2.35 + 1.2 * (1 - g)), (0.06 + 0.44 * prev * ramp(t, A + 0.4, A + 0.9) * (1 - 0.7 * re) + wave, 1, 1, 1 - g))
            f = ease((t - CP - 0.02 * i) / 0.9) if prev else 0
            hit1 = prev and true
            got = 0.0
            if ask:
                got = ramp(t, *(lambda q: (q, q + 0.3))(AS - 0.1 + (E8 + 0.3 - AS) * (i + 2) / (self.N + 3)))
            fix = ramp(t, TR + 0.03 * i, TR + 0.4 + 0.03 * i)
            wrong = ask and not true
            b = 0.06 + 0.10 * gauss((self.x(i) - scan) / 0.5) * (AS - 0.1 < t < E8 + 0.3) * 4
            hue = 1.0
            if true and prev:
                b += 0.55 * ramp(t, OV - 0.2 + 0.02 * i, OV + 0.2 + 0.02 * i) * (1 - re)
            if true and not prev:                               # 漏掉的
                miss = ramp(t, MI - 0.2, MI + 0.3) * (1 - re)
                b += miss * (0.50 + 0.25 * math.sin(6 * t) * (t < ZE + 1))
                hue = 0.0 if miss > 0.02 else 1.0
            if ask:
                b += 0.55 * got * (1 - fix * wrong)
            if true and not ask:
                b += 0.55 * fix
            show(self.slab[i], (self.x(i), -0.6, 0.64 + 1.2 * (1 - g)), (b, 1, hue, 1 - g))
            # 从后排掉下来的“答案”，盖在前排头顶
            y, z = 3.2 * (1 - f) - 0.6 * f, 3.1 * (1 - f) + 1.42 * f + 1.0 * math.sin(math.pi * f)
            show(self.chip[i], (self.x(i), y, z), (0.55 * (1 if hit1 or t < OV else 1 - 0.7 * ramp(t, OV, OV + 0.4)), 1, 1, max(1 - min(1, 4 * f), re) if prev else 1))
        v = ramp(t, AS - 0.6, AS - 0.1) * (1 - ramp(t, E8 + 0.3, E8 + 0.9))
        self.ring.set((scan, -0.6, 0.75), (0, math.pi / 2, 0.8 * t), 1.0, 1.0, 1 - v)

    def tags(self, t):
        c = self.s.c
        a = c("copy") + 0.4
        x = self.x(0) - 0.6
        return [(x, 3.2, 2.5, T("前两层", "2 layers earlier"), "R28", ramp(t, a, a + 0.4) * 0.9, LIGHT), (x, -0.6, 0.75, T("本层", "this layer"), "R28", ramp(t, a, a + 0.4) * 0.9, LIGHT)]


# ── 三家的取舍 ───────────────────────────────────────────────────────
class Labs3(World):
    XS = (-7.4, 0.0, 7.4)
    lights = SOFT

    def __init__(self, s):
        c = s.c
        super().__init__(s, "labs3", s.end("own") + 0.7, s.end("fair") + 0.6)
        A, D, M, K, RT, F, b = c("labs"), c("labs", "DeepSeek"), c("labs", "MiniMax"), c("labs", "Kimi 先放"), c("labs", "再把请求"), c("fair"), self.b
        self.at = (D, M, K)
        self.cams = [
            (self.a, (-13.0, -12.0, 5.4), (-4.4, 0, 2.4), 32), (D + 0.8, (-7.6, -14.0, 5.4), (-6.0, 0, 2.5), 32), (M + 0.8, (0.4, -14.0, 5.4), (0.4, 0, 2.5), 32), (K + 0.8, (7.4, -14.0, 5.4), (6.4, 0, 2.5), 32), (RT + 1.0, (8.2, -14.4, 5.8), (6.6, 0, 2.5), 32), (F + 1.4, (0.6, -21.0, 7.6), (0.0, 0, 3.4), 32), (b, (-1.4, -21.4, 7.8), (0.0, 0, 3.4), 32)]
        self.fstops = [(0, 7), (F, 14)]
        self.sfx = [(self.a, "whoosh", 0.14), (D + 0.6, "whoosh", 0.2), (D + 1.5, "boom", 0.28), *[(M + 0.5 + 0.18 * k, "tick", 0.06) for k in range(14)], (K + 0.4, "whoosh", 0.16), (RT + 0.4, "whoosh", 0.18), (RT + 1.3, "boom", 0.3), (F, "whoosh", 0.12)]

    def build(self):
        self.top = self.pool(3, (1.3, 0.9, 0.08), name="top", line=0.025, notes=False)
        self.low = self.pool(3, (2.4, 1.5, 0.10), name="low", line=0.025, notes=False)
        self.bulk = self.pool(27, (0.17, 0.17, 0.17), name="bulk", line=0.012, notes=False)
        self.flow = self.pool(16, (0.15, 0.15, 0.15), name="flow", line=0.012, notes=False)
        self.store = self.pool(60, (0.15, 0.15, 0.15), name="store", line=0.012, notes=False)
        self.nodes = self.pool(3, (0.62, 0.62, 0.62), name="node", line=0.02, notes=False)
        self.req = self.pool(1, (0.24, 0.24, 0.24), name="req", line=0.018, notes=False)[0]

    def update(self, t):
        c = self.s.c
        D, M, K = self.at
        RT = c("labs", "再把请求")
        for k in range(3):
            g = ease((t - self.a - 0.15 * k) / 0.8)
            on = 0.18 * ramp(t, self.at[k] - 0.1, self.at[k] + 0.4)
            show(self.top[k], (self.XS[k], 0.6, 3.0 + 0.8 * (1 - g)), (0.10 + on, 1, 0, 1 - g))
            show(self.low[k], (self.XS[k], 0, 0.11 - 0.6 * (1 - g)), (0.08 + on, 1, 1 if k < 2 else 0.5, 1 - g))
        cube = lambda n, s: np.array([(n % 3 - 1) * s, (n // 3 % 3 - 1) * s, (n // 9) * s])
        up = ramp(t, D + 0.5, D + 1.5)
        for n, o in enumerate(self.bulk):                       # DeepSeek：整段一次搬回
            p = np.array([self.XS[0], 0, 0.40]) + cube(n, 0.40)
            q = np.array([self.XS[0], 0.6, 3.27]) + cube(n, 0.40)
            u = ease(clamp(up * 1.3 - 0.3 * n / 27))
            show(o, p * (1 - u) + q * u, (0.42 + 0.3 * math.sin(math.pi * u), 1, 1, 1 - ease((t - self.a - 0.4) / 0.6)))
        for n, o in enumerate(self.store):                      # MiniMax：历史一直在硬盘上
            show(o, (self.XS[1] + (n % 12 - 5.5) * 0.37, (n // 12 - 2) * 0.48, 0.37), (0.26, 1, 1, 1 - ease((t - self.a - 0.5 - 0.004 * n) / 0.6)))
        for n, o in enumerate(self.flow):
            u = ((t - M) * 0.75 + n / 16 * 1.0) % 1
            v = ramp(t, M + 0.2, M + 0.8)
            a = np.array([self.XS[1] + (rnd_x[n] - 0.5) * 4.0, (rnd_y[n] - 0.5) * 2.0, 0.4])
            q = np.array([self.XS[1] + (n % 4 - 1.5) * 0.4, 0.6, 3.2])
            e = ease(u)
            show(o, a * (1 - e) + q * e, (0.75, 1, 1, 1 - v * min(1, 6 * u, 6 * (1 - u))))
        hit = ramp(t, RT + 0.2, RT + 1.3)
        for n, o in enumerate(self.nodes):                      # Kimi：请求送回缓存所在的集群
            g = ease((t - self.a - 0.5 - 0.1 * n) / 0.7)
            show(o, (self.XS[2] + (n - 1) * 1.55, 0, 0.84), (0.10 + (n == 2) * (0.35 * ramp(t, K + 0.2, K + 0.7) + 0.25 * gauss((t - RT - 1.3) / 0.3)), 1, 1, 1 - g))
        a, q = np.array([self.XS[2], 0.6, 3.4]), np.array([self.XS[2] + 1.55, 0, 1.75])
        show(self.req, a * (1 - hit) + q * hit + [0, 0, 0.5 * math.sin(math.pi * hit)], (0.95, 1, 0, 1 - ramp(t, K, K + 0.4)), (0, 0, t))

    def tags(self, t):
        c = self.s.c
        out = []
        for k, (x, n, d) in enumerate(zip(self.XS, ("DeepSeek-V4.1", "MiniMax-M4", "Kimi K3"), (T("开头整段读回", "read back at the start"), T("边生成边取", "fetched while generating"), T("内存 + 送回原集群", "main memory + routing")))):
            a = self.at[k]
            out += [(x, -1.7, -0.02, n, -32, ramp(t, a - 0.1, a + 0.3), LIGHT), (x, -1.7, -0.52, d, -26, ramp(t, a + 0.3, a + 0.7) * 0.75, LIGHT)]
        a = self.a + 1.0
        return out + [(self.XS[0], 0.6, 4.95, T("显存", "GPU memory"), -26, ramp(t, a, a + 0.4) * 0.7 * (1 - ramp(t, c("fair") - 0.3, c("fair"))), LIGHT)]


rnd_x, rnd_y = rnd.random(16), rnd.random(16)


# ── 小结与练习 ───────────────────────────────────────────────────────
class Recap(World):
    N = 24
    reach = 60.0

    def __init__(self, s):
        c = s.c
        super().__init__(s, "recap", s.end("fair") + 0.6, s.ref_total)
        A, B1, B2, B3, E, ST, F5, b = c("recap"), c("recap", "压缩的目标"), c("recap", "寿命不同"), c("recap", "慢的事"), c("exercise"), c("exercise", "让硬盘偶尔"), c("exercise", "慢上五倍"), self.b
        end = s.end("exercise")
        self.real = [(end - 0.2, end + 1.4, False)]
        self.cams = [
            (self.a, (-10.0, -11.0, 3.4), (-1.4, 0, 1.8), 32), (B1 + 0.8, (-4.0, -16.4, 5.0), (0, 0, 2.8), 32), (B2 + 0.8, (1.4, -16.8, 5.6), (0, 0, 2.9), 32), (B3 + 1.0, (4.0, -16.0, 5.0), (0.4, 0, 2.7), 32), (E + 0.6, (0.6, -15.6, 4.6), (0, 0, 2.7), 32), (s.end("exercise"), (-3.6, -15.8, 5.2), (-0.2, 0, 2.6), 32), (end + 1.5, (-6.2, -1.0, 25.0), (-6.2, 0, 0), 38), (b, (-6.5, -0.4, 26.6), (-6.5, 0, 0), 38)]
        self.fstops = [(0, 6), (B1, 12), (end, 20), (end + 1, 30)]
        self.sfx = [(self.a, "whoosh", 0.14), (B1, "sink", 0.18), (B1 + 0.7, "boom", 0.25), (B2, "whoosh", 0.18), (B3, "scan", 0.1), (B3 + 0.8, "boom", 0.25), (ST, "sink", 0.14), (F5, "boom", 0.4), (end - 0.2, "whoosh", 0.2)]

    def build(self):
        self.bars = self.pool(self.N, (0.22, 0.55, 1.3), name="bar", line=0.018, notes=False)
        self.lamp = self.pool(1, (0.05, 1.6, 0.05), name="lamp", line=0.02, notes=False)[0]

    def update(self, t):
        c = self.s.c
        B1, B2, B3, E, ST, F5 = c("recap", "压缩的目标"), c("recap", "寿命不同"), c("recap", "慢的事"), c("exercise"), c("exercise", "让硬盘偶尔"), c("exercise", "慢上五倍")
        x = lambda i: (i - (self.N - 1) / 2) * 0.58
        small, apart, back = ramp(t, B1, B1 + 1.0), ramp(t, B2, B2 + 1.0), ramp(t, E - 0.3, E + 0.7)
        scan = -8 + 17 * ramp(t, B3 - 0.1, B3 + 1.5)
        for i, o in enumerate(self.bars):
            g = ease((t - self.a - 0.03 * i) / 0.8)
            swa = i % 3 == 2
            stall = ramp(t, F5 - 0.2, F5 + 0.4) * (i in (7, 16))
            h = (1 - 0.62 * small) * (1 + 1.55 * stall)
            y = apart * (1 - back) * (2.6 if swa else -1.0)
            wave = 0.45 * gauss((x(i) - scan) / 0.7) * (B3 - 0.1 < t < B3 + 1.5)
            idle = 0.18 * back * max(0, math.sin(4.0 * t - 0.6 * i)) * (1 - ramp(t, self.s.end("exercise") - 0.3, self.s.end("exercise") + 0.3))
            show(o, (x(i), y, 1.3 * h * g + 0.02), (0.20 + wave + idle + 0.45 * stall + 0.12 * small, self.realness(x(i), y), 0.0 if (swa and apart > 0.3 and back < 0.5) or stall > 0.3 else 1.0, 1 - g), scale=(1, 1, max(0.001, h * g)))
        v = (B3 - 0.1 < t < B3 + 1.6)
        show(self.lamp, (scan + 1.2, 0, 3.0), (0.9, 1, 0, 0 if v else 1))

    def tags(self, t):
        return []


T = None


def film(lang):
    global T
    T = (lambda zh, en: zh) if lang == "zh" else (lambda zh, en: en)
    s = Story(EP, lang, LINES)
    c, e = s.c, s.end
    worlds = [Request(s), Tiers(s), Curve(s), Life(s), Page(s), Lanes(s), Select(s), Labs3(s), Recap(s)]
    B, M, G = "Semibold", "Medium", "Regular"
    cap = lambda text, at: (28, G, [(text, at)])
    X, Y = 0.06, 0.08
    big = lambda key, end, *rows: (c(key), end, X, Y, LIGHT, list(rows))
    v41, msa = "DeepSeek-V4.1-Flash, arXiv 2609.19969", "MiniMax Sparse Attention 2, arXiv 2612.07395"
    sim = T("模拟：1,500 个会话、同样 20 GB 存储、LRU 淘汰（Notebook 第 2 节）", "Simulation: 1,500 sessions, the same 20 GB, LRU eviction (notebook section 2)")
    texts = [
        (1.2, c("req") - 0.5, 0.07, 0.36, INK, [(34, M, [(T("前沿模型拆解  ·  第四集", "Frontier LLMs, Dissected  ·  Episode 4"), 1.4)]), (T(112, 92), B, [(T("缓存住进", "The Cache"), c("title", "缓存住进"))]), (T(112, 92), B, [(T("硬盘", "Moves to Disk"), c("title", "缓存住进") + 0.6)])]),
        (c("req") + 1.1, c("miss") - 0.05, X, Y, INK, [(72, B, [(T("40 万旧的，", "400K old, "), c("req", "前面四十万")), (T("4 千新的", "4K new"), c("req", "真正新增"))]), cap(T("典型的编程请求；Kimi K3 技术报告，arXiv 2607.24653", "A typical coding request; Kimi K3 technical report, arXiv 2607.24653"), c("req") + 1.4)]),
        (c("miss") + 0.6, c("place") - 0.05, X, Y, LIGHT, [(72, B, [(T("缓存在：只算新的", "Cached: compute the new part"), c("miss", "就只算"))]), (72, B, [(T("缓存丢了：多算 100 倍", "Lost: 100× the work"), c("miss", "要是丢了"))])]),
        big("place", e("place") + 0.4, (72, B, [(T("这么多历史，", "All this history: "), c("place")), (T("放在哪里？", "where to keep it?"), c("place", "该放在"))])),
        big("tiers", c("fit") - 0.05, (72, B, [(T("快而贵 ", "Fast and costly "), c("tiers")), (T("→ 大而慢", "→ large and slow"), c("tiers", "硬盘最大"))])),
        big("fit", e("fit") + 0.4, (72, B, [("19 GB ", c("fit", "这段历史有")), ("→ 356 MB", c("fit", "压到三百多"))]), cap(T("40 万 token 的全局 KV：V3.2 格式（推算）与 V4.1-Flash 格式", "Global KV for 400K tokens: V3.2 format (derived) vs V4.1-Flash format"), c("fit") + 0.4)),
        big("curve", c("same") - 0.05, (72, B, [(T("每个 token 越小，", "Smaller tokens, "), c("curve")), (T("记住的越多", "longer memory"), c("curve", "同一块硬盘"))]), cap(sim, c("curve", "我们模拟了"))),
        big("same", c("knee") - 0.05, (72, B, [(T("命中率 50% ", "Hit rate 50% "), c("same", "命中率从五成")), ("→ 90% ", c("same", "升到九成")), ("→ 95%", c("same", "再到九成五"))]), cap(sim, c("same"))),
        big("knee", c("budget") - 0.05, (72, B, [(T("过了拐点，", "Past the knee, "), c("knee", "过了拐点")), (T("再压不划算", "it stops paying off"), c("knee", "却可能"))]), cap(sim, c("knee"))),
        big("budget", e("budget") + 0.4, (72, B, [(T("先找拐点，", "Find the knee, "), c("budget", "先找到拐点")), (T("再定预算", "then set the budget"), c("budget", "再倒推每个"))]), cap(msa, c("budget") + 0.4)),
        big("two", c("half") - 0.05, (72, B, [(T("两种寿命：", "Two lifetimes: "), c("two")), (T("三天 ", "days "), c("two", "全局缓存")), (T("和 几分钟", "and minutes"), c("two", "几分钟就"))]), cap(T(v41.replace(", ", "，"), v41), c("two") + 0.4)),
        big("half", c("split") - 0.05, (72, B, [(T("短命的，占了将近一半", "The short-lived half"), c("half", "占了将近"))]), cap(T("按每轮新增 2 千 token 推算（Notebook 第 3 节）；与论文的线上观察一致", "Derived for 2K new tokens per turn (notebook section 3); consistent with the paper"), c("half") + 0.4)),
        big("split", c("eighth") - 0.05, (72, B, [(T("按寿命，分开放", "Store by lifetime"), c("split"))]), (40, M, [(T("丢了，就重放最后一小段", "If lost, replay the last stretch"), c("split", "丢了，就重放"))])),
        big("eighth", e("eighth") + 0.4, (72, B, [("1/2 × 1/4 ", c("eighth")), (T("≈ 1/8", "≈ 1/8"), c("eighth", "只剩原来"))]), cap(T(v41.replace(", ", "，"), v41), c("eighth") + 0.3)),
        big("more", c("page") - 0.05, (72, B, [(T("每生成一个 token，", "For every token, "), c("more", "每生成一个")), (T("都读硬盘", "read the disk"), c("more", "都从硬盘里"))]), cap(T("MiniMax-M4 技术报告 §3.3.2", "MiniMax-M4 technical report, section 3.3.2"), c("more", "MiniMax M 四"))),
        big("page", c("bench") - 0.05, (72, B, [(T("16 个 token ", "16 tokens "), c("page", "十六个 token")), (T("= 一页 4 KB", "= one 4 KB page"), c("page", "正好是一页"))])),
        big("bench", e("bench") + 0.4, (72, B, [(T("同样 2,048 个 token，", "The same 2,048 tokens: "), c("bench")), (T("差十几倍", "over 10× apart"), c("bench", "要将近"))]), cap(T("笔记本电脑 SSD 实测，绕过系统缓存，因机器而异（Notebook 第 4 节）", "Measured on a laptop SSD, bypassing the system cache; varies by machine (notebook section 4)"), c("bench") + 0.4)),
        big("wait", c("ahead") - 0.05, (72, B, [(T("先选，再读，再算：", "Select, read, compute: "), c("wait", "先选，再读")), (T("层层在等", "always waiting"), c("wait", "每一层都卡"))])),
        big("ahead", c("hidden") - 0.05, (72, B, [(T("提前两层选好", "Select two layers early"), c("ahead", "提前两层"))]), (40, M, [(T("边算边读，等待就藏起来了", "Read while computing, and the wait disappears"), c("ahead", "数据已经"))])),
        big("hidden", c("limit") - 0.05, (72, B, [(T("每层 0.95 ", "Per layer: 0.95 "), c("hidden", "从零点九五")), (T("→ 0.52 毫秒", "→ 0.52 ms"), c("hidden", "降到零点五二"))]), cap(T("模拟，各步耗时为假设值；不读盘是 0.50 毫秒（Notebook 第 5 节）", "Simulation with assumed step times; 0.50 ms without the disk (notebook section 5)"), c("hidden") + 0.3)),
        big("limit", e("limit") + 0.4, (72, B, [(T("读得比算得慢，", "If reading is slower than computing, "), c("limit")), (T("就藏不住了", "nothing hides it"), c("limit", "提前再多"))])),
        big("copy", c("collapse") - 0.05, (72, B, [(T("抄前面层的答案？", "Copy the earlier answer?"), c("copy", "是直接抄"))])),
        big("collapse", c("own") - 0.05, (72, B, [(T("重合六成，", "60% overlap, "), c("collapse", "两层的选择")), (T("检索却几乎归零", "yet retrieval collapses"), c("collapse", "几乎归零"))]), cap(T("MSA2 论文 §3.3.2，32K 历史；画面为示意", "MSA2 paper, section 3.3.2, 32K history; illustrative picture"), c("collapse") + 0.4)),
        big("own", e("own") + 0.4, (72, B, [(T("旧状态，", "Old state, "), c("own", "是用前面层")), (T("自己来问", "own question"), c("own", "但由自己的"))]), (40, M, [(T("重合超过八成，", "Over 80% overlap; "), c("own", "重合率超过")), (T("再训练就追平", "more training closes the gap"), c("own", "再训练一段"))])),
        big("labs", c("fair") - 0.05, (72, B, [(T("三家，三种取法", "Three labs, three ways"), c("labs"))])),
        big("fair", e("fair") + 0.3, (72, B, [(T("还没有同台对比", "No head-to-head yet"), c("fair", "我们还没有"))]), cap("arXiv 2609.19969 · 2612.07395 · 2607.24653", c("fair"))),
        big("recap", c("exercise") - 0.05, (60, B, [(T("压到够用 ", "Compress enough "), c("recap", "压缩的目标")), (T("· 按寿命分开放 ", "· store by lifetime "), c("recap", "寿命不同")), (T("· 慢事提前做", "· start slow work early"), c("recap", "慢的事"))])),
        big("exercise", e("exercise") - 0.1, (60, B, [(T("练习：让硬盘偶尔慢 5 倍", "Exercise: let the disk stall, 5× slower"), c("exercise", "让硬盘偶尔"))]), (40, M, [(T("提前一层和两层，差多少？", "One layer ahead or two: how much does it matter?"), c("exercise", "看看提前"))])),
        (e("exercise") + 1.4, s.ref_total + 2, 0.07, 0.38, INK, [(34, M, [(T("下一集", "Next"), e("exercise") + 1.5)]), (T(100, 84), B, [(T("残差连接", "Residuals,"), e("exercise") + 1.7)]), (T(100, 84), B, [(T("革命", "Reinvented"), e("exercise") + 1.9)])]),
    ]
    return s, worlds, texts
