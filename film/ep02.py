"""第 2 集《线性注意力的回归》。白板 S 是一块 12×35 的矩阵：键 12 维，值 35 维（就是 5×7 的像素数字），写入与读出都按公式算。"""
import json
import math

import numpy as np

import stage as S
from stage import ease, ramp
from story import ROOT, Story
from world import INK, LIGHT, Tube, World, clamp, pop, show, smooth_path

EP = "ep02-linear-attention"
R = json.loads((ROOT / EP / "results.json").read_text())
LINES = [
    ("title", "欢迎收看", 0.7, [("第二集", "This is episode"), ("线性注意力", "The Return")], "Welcome to Frontier L L Ms, Dissected. This is"),
    ("prog", "读一段程序", 0.5, [("x 等于三", "X equals"), ("y 等于五", "Y equals"), ("后来", "and later"), ("现在问你", "Now,"), ("x 是多少", "what is")]),
    ("keep", "全注意力的做法", 0.6, [("是把每一行", "keeps every"), ("要用的时候", "and looks")]),
    ("board", "线性注意力， 只用", 1.0, [("只用一块", "uses one"), ("写新的", "To write"), ("就擦掉", "it erases")]),
    ("save", "先看能省多少", 0.5, [("KV Cache", "The KV"), ("而白板", "while the"), ("从头到尾", "stays the")]),
    ("k3", "Kimi K 三一共", 1.1, [("其中六十九", "and sixty-nine"), ("缓存会增长", "Only twenty"), ("只剩下", "still have"), ("大约四分", "That is about")]),
    ("matrix", "这块白板， 其实", 0.6, []),
    ("write", "写入的时候", 0.7, [("把键和值", "multiply the"), ("叠加到", "and add")]),
    ("read", "读取的时候", 1.1, [("拿着同一个", "multiply by"), ("值就出来", "and the value"), ("不管历史", "However"), ("读一次", "one read")]),
    ("issue", "问题来了", 0.5, [("后来变成", "and then"), ("如果只会", "If all")]),
    ("smear", "读出来的， 就是", 0.8, [("就是三和七", "is three and")]),
    ("delta", "Delta 规则", 0.6, [("这个键上", "what is already"), ("然后只补", "then adds")]),
    ("erase", "相当于先擦", 1.1, [("读出来的", "What we"), ("正好是", "is exactly")]),
    ("knob", "再加一个旋钮", 0.6, [("让旧内容", "so old"), ("阿尔法", "Alpha"), ("贝塔", "and beta")]),
    ("ver", "Qwen 用的版本", 0.6, [("每个头", "each head"), ("Kimi 的版本", "Kimi's"), ("每个通道", "every channel")]),
    ("chan", "有的通道记得久", 1.1, [("有的忘得快", "others forget"), ("这些系数", "The model")]),
    ("finite", "但白板总归", 0.6, [("六十四维", "Keys with"), ("只有六十四", "have only")]),
    ("n64", "写到六十四条", 0.6, [("还能读对", "over ninety"), ("再往后", "Beyond")]),
    ("n128", "有意思的是， 写到", 0.6, [("写到一百", "at one hundred"), ("只累加", "add only"), ("因为每次", "Because every"), ("都会误伤", "also damages")]),
    ("trade", "能更新， 和", 1.1, [("和记得多", "and remembering"), ("是一对", "are a trade")]),
    ("queue", "还有个工程问题", 0.6, [("白板要一步", "The board"), ("可 GPU", "and waiting")]),
    ("solve", "好在把递推", 0.6, [("就是一个", "gives a"), ("整段可以", "and the whole")]),
    ("check", "我们在 Notebook", 1.1, [("两种算法", "the two"), ("只差在", "differ only")]),
    ("small", "我们训练了四个", 0.6, [("任务就是", "on one task")]),
    ("few", "变量少的时候", 0.6, [("先擦再写", "erasing first"), ("只累加", "and add"), ("但变量多到", "But with"), ("两个都", "both drop")]),
    ("three1", "Kimi 和 Qwen 的办法", 0.6, [("每三层", "for every"), ("配一层", "add one")]),
    ("onelayer", "就这一层", 1.1, [("把成绩", "brings the"), ("全注意力是", "Full attention"), ("所以省", "so the savings")]),
    ("fast", "那么能快多少", 0.7, [("只看单层", "Looking only"), ("历史短", "it is actually"), ("到了二十六万", "but at two"), ("差距有", "the gap")]),
    ("whole", "可是整个模型", 1.1, [("Kimi 论文", "Kimi's paper"), ("是最多", "up to"), ("因为还有", "The global"), ("还有别的", "and so is")]),
    ("labs", "各家的结论", 0.6, [("Kimi 和 Qwen", "Kimi and"), ("混合模型", "their hybrids")]),
    ("glm", "而 GLM 五的论文", 0.6, [("长文检索", "long-context"), ("注意条件", "But note"), ("它是拿", "they converted"), ("考的又", "and tested")]),
    ("flash", "有意思的是， 后来", 1.1, [("也用上", "adopted")]),
    ("recap", "记住三件事", 0.7, [("一块固定", "one whiteboard"), ("先擦再写", "erase before"), ("再留一层", "and keep")]),
    ("exercise", "给你留一道练习", 3.6, [("把全局层", "move the"), ("挪到第一", "to the first"), ("看看", "and see")]),
]

# ── 白板 ─────────────────────────────────────────────────────────────
GLYPH = {3: "11110 00001 00001 01110 00001 00001 11110", 5: "11111 10000 11110 00001 00001 10001 01110", 7: "11111 00001 00010 00100 01000 01000 01000"}
V = {n: np.array([int(c) for c in g.replace(" ", "")], float) for n, g in GLYPH.items()}
ROWS, COLS, PX, PY = 12, 35, 0.36, 0.46
_g = np.random.default_rng(21)
KX, KY = np.zeros(ROWS), np.zeros(ROWS)              # 两个互相垂直的键：各占 6 行
KX[[0, 2, 3, 6, 8, 11]], KY[[1, 4, 5, 7, 9, 10]] = _g.uniform(0.45, 1, 6), _g.uniform(0.45, 1, 6)
KXU, KYU = KX / np.linalg.norm(KX), KY / np.linalg.norm(KY)


def state(a3=0.0, a5=0.0, a7=0.0):
    """S = Σ a·k vᵀ，并给出“新内容”占的比例（用来上色）。返回 (|S| 归一化到 0–1 左右, 色相)"""
    x3, x7, y5 = a3 * np.outer(KXU, V[3]), a7 * np.outer(KXU, V[7]), a5 * np.outer(KYU, V[5])
    s = x3 + x7 + y5
    return s / KXU.max(), np.where(s > 1e-6, x7 / np.maximum(s, 1e-6), 1.0)


def readout(key, a3=0.0, a5=0.0, a7=0.0):
    s, _ = state(a3, a5, a7)
    return key @ s * KXU.max()                       # vᵀ = kᵀ S


class Board(World):
    """公用：白板、键、像素数字屏"""
    Y0 = 0.0
    PANEL = 1

    def make(self):
        self.cells = self.pool(ROWS * COLS, (0.155, 0.20, 0.9), name="cell", line=0.014, notes=False)
        self.keys = self.pool(ROWS, (0.20, 0.20, 0.20), name="key", line=0.02, notes=False)
        self.pix = [self.pool(35, (0.205, 0.12, 0.205), name=f"pix{k}", line=0.016, notes=False) for k in range(self.PANEL)]

    @staticmethod
    def cx(j):
        return (j - 17) * PX

    def cy(self, i):
        return (5.5 - i) * PY + self.Y0

    def board(self, t, s, hue, glow=0.0, fade=0.0, real=None, born=None):
        """glow 可以是数组：额外亮度"""
        glow = np.broadcast_to(glow, (ROWS, COLS))
        for n, o in enumerate(self.cells):
            i, j = divmod(n, COLS)
            x, y = self.cx(j), self.cy(i)
            g = 1.0 if born is None else ease((t - born - 0.018 * j - 0.02 * i) / 0.7)
            h = 0.09 + 0.95 * min(s[i, j], 1.0) + 0.45 * max(0.0, s[i, j] - 1.0)
            r = self.realness(x, y, 2.0) if real is None else real
            show(o, (x, y, h * g - 0.9), (0.05 + 0.55 * s[i, j] + glow[i, j], r, hue[i, j], 0 if g > 0 and fade < 0.99 else 1) if fade == 0 else (0.05 + 0.55 * s[i, j], r, hue[i, j], fade))

    def key(self, t, k, vis, hue=0.0, real=1.0):
        for i, o in enumerate(self.keys):
            show(o, (-7.15, self.cy(i), 0.24 + 1.2 * (1 - vis)), (0.05 + 0.8 * k[i] / k.max(), real, hue, 1 - vis))

    def spot(self, x0, j):
        r, c = divmod(j, 5)
        return np.array([x0 + (c - 2) * 0.46, 4.4 + self.Y0, 1.35 + (6 - r) * 0.46])

    def panel(self, n, x0, val, hue, vis=1.0, up=1.0, base=0.04):
        """像素屏：up=0 时每个像素躺在白板后沿对应的那一列上，up=1 时立起来拼成数字"""
        val, hue = np.broadcast_to(val, 35), np.broadcast_to(hue, 35)
        for j, o in enumerate(self.pix[n]):
            g = ease(clamp(up * 1.5 - 0.5 * j / 34))
            p = np.array([self.cx(j), 3.15 + self.Y0, 0.24]) * (1 - g) + self.spot(x0, j) * g + [0, 0.2 * math.sin(math.pi * g), 0.9 * math.sin(math.pi * g)]
            show(o, p, (base + 0.62 * clamp(val[j], 0, 1.6), 1, hue[j], 1 - vis), (0, 0, 0))


class Intro(Board):
    """图纸：程序一行行写成卡片 → 全注意力全部留着 → 白板"""
    dark_at_start = False
    N = 66

    def __init__(self, s):
        c = s.c
        super().__init__(s, "intro", 0.0, c("save") - 0.45)
        P, Q, K, B, b = c("prog"), c("prog", "现在问你"), c("keep"), c("board"), self.b
        self.real = [(B - 0.2, B + 2.0, True)]
        self.cams = [
            (0.0, (-4.7, -0.3, 27), (-4.7, 0, 0), 40), (5.9, (-4.5, -0.5, 25.8), (-4.5, 0, 0), 40), (P + 0.9, (-1.6, -9.5, 5.6), (-0.9, 5.2, 1.3), 34), (c("prog", "后来"), (-0.4, -8.6, 4.4), (-0.5, 5.2, 1.5), 34), (Q + 0.8, (1.2, -8.8, 4.2), (0.1, 5.2, 1.6), 34),
            (K + 1.4, (4.2, -10.0, 7.4), (0.3, 9.0, 2.0), 32), (s.end("keep"), (5.0, -9.6, 8.4), (0.4, 11.0, 1.6), 32), (B + 1.8, (2.0, -14.2, 7.6), (-0.4, 0, 1.2), 32), (c("board", "写新的"), (-2.4, -13.4, 6.8), (-0.6, 0, 1.0), 32), (b, (-4.0, -12.4, 6.4), (-0.6, 0, 1.0), 32)]
        self.fstops = [(0, 30), (P + 1, 6), (K, 9), (B + 1, 9)]
        self.at = [c("prog", "x 等于三") - 0.2, c("prog", "y 等于五") - 0.2, c("prog", "后来") - 0.1]
        self.sfx = [(P - 0.4, "whoosh", 0.16), *[(a + 0.35, "boom", 0.18) for a in self.at], (Q, "whoosh", 0.12), (K, "whoosh", 0.18), (c("keep", "要用的时候"), "scan", 0.07), (B, "whoosh", 0.22), (B + 1.2, "boom", 0.35), (c("board", "写新的"), "sink", 0.16), (c("board", "就擦掉") + 0.3, "boom", 0.25), *[(0.5 + 0.09 * k, "tick", 0.02) for k in range(30)], *[(K + 0.3 + 0.045 * k, "tick", 0.025) for k in range(55)]]

    def build(self):
        self.make()
        self.cards = self.pool(self.N, (1.35, 0.06, 0.72), name="card", line=0.02)
        self.blank = self.pool(3, (1.35, 0.06, 0.72), name="blank", line=0.02, notes=False)
        self.query = self.pool(1, (0.36,) * 3, name="query", line=0.02, notes=False)[0]

    def spot3(self, n):
        return (n % 3 - 1) * 3.2, 5.2 + (n // 3) * 1.7

    def update(self, t):
        c = self.s.c
        K, U, B = c("keep"), c("keep", "要用的时候"), c("board")
        off = ramp(t, B - 0.3, B + 1.1)
        far = 5.2 + 21 * 1.7
        scan = far + 3 - (far - 2) * ramp(t, U - 0.1, U + 1.4)
        for n, o in enumerate(self.cards):
            x, y = self.spot3(n)
            if n < 3:
                show(o, (0, 0, -9), (0, 0, 0, 1))
                o = self.blank[n]
            a = self.at[n] if n < 3 else K + 0.2 + 0.045 * (n - 3)
            g = ease((t - a) / 0.6)
            hit = 0.75 * math.exp(-((y - scan) / 1.3) ** 2) * (t > U - 0.1) if off == 0 else 0
            old = 0.7 * max(0, 1 - max(0, t - a - 0.5) / 0.9) * (g > 0)
            show(o, (x, y, 0.80 + 3.0 * (1 - g) - 2.4 * off), (max(hit, old), self.realness(x, y), 0, 1 - min(1, 2.5 * g) if off < 0.95 else 1))
        Q = c("prog", "x 是多少") - 0.3
        g = pop(t, Q, 0.7) if t > Q else 0
        show(self.query, (0.0, 1.5, 0.65 + 0.06 * math.sin(2 * t)), (0.95, self.realness(0, 1.5), 0, max(off, 0 if g > 0 else 1)), (0, 0, 0.5 * t), (max(g, 0.001),) * 3)
        w3, wipe = ramp(t, c("board", "只用一块") + 0.4, c("board", "只用一块") + 1.6), ramp(t, c("board", "写新的") + 0.1, c("board", "就擦掉") + 0.8)
        s, hue = state(w3 * (1 - wipe), 0.9 * w3, wipe)
        x = np.arange(COLS)[None] / COLS
        flash = 0.5 * np.exp(-((x - ramp(t, c("board", "写新的"), c("board", "就擦掉") + 0.6) * 1.1) / 0.05) ** 2) * (0 < wipe < 1) * (KX[:, None] > 0)
        self.board(t, s, hue, glow=flash, born=0.3)
        for o in (*self.keys, *self.pix[0]):
            show(o, (0, 0, -9), (0, 0, 0, 1))

    def tags(self, t):
        c = self.s.c
        off = 1 - ramp(t, c("board") - 0.4, c("board"))
        out = [(self.spot3(n)[0], 5.1, 0.98, s, -52, ramp(t, a + 0.3, a + 0.6) * off, INK) for n, (a, s) in enumerate(zip(self.at, ("x = 3", "y = 5", "x = 7")))]
        q = c("prog", "x 是多少")
        return out + [(1.6, 1.5, 0.95, "x = ?", -52, ramp(t, q, q + 0.3) * (1 - ramp(t, c("keep") - 0.1, c("keep") + 0.3)), INK)]


# ── 93 层：69 层固定，24 层越来越长 ───────────────────────────────────
class Layers(World):
    reach = 80.0

    def __init__(self, s):
        c = s.c
        super().__init__(s, "layers", c("save") - 0.45, s.end("k3") + 0.7)
        A, K, G, b = c("save"), c("k3"), c("k3", "缓存会增长"), self.b
        self.cams = [
            (self.a, (-6.0, -8.5, 2.2), (0.4, 0, 0.8), 33), (c("save", "而白板"), (-6.8, -9.5, 5.2), (0.6, 5.0, 0.8), 32), (s.end("save"), (-6.4, -10.5, 5.6), (0.4, 5.0, 0.8), 32), (K + 1.8, (-7.0, -21.0, 9.0), (-0.6, 3.0, 1.6), 32), (G + 0.4, (-14.0, -19.0, 10.0), (-1.0, 6.0, 0.6), 32), (b, (-17.0, -18.0, 12.5), (-1.0, 9.0, 0.2), 32)]
        self.fstops = [(0, 4), (K, 10), (K + 2, 16)]
        self.sfx = [(self.a + 0.2, "whoosh", 0.16), (c("save", "KV Cache"), "sink", 0.14), (c("save", "从头到尾"), "boom", 0.25), (K - 0.1, "whoosh", 0.2), (c("k3", "其中六十九"), "boom", 0.28), (G, "whoosh", 0.22), (c("k3", "只剩下"), "boom", 0.3), *[(K + 0.02 * k, "tick", 0.022) for k in range(0, 93, 2)]]
        self.hot = {i for i in range(93) if i % 4 == 3} | {92}

    def build(self):
        self.lin = self.pool(93, (0.10, 0.62, 0.62), name="lin", line=0.014, notes=False)
        self.kv = self.pool(24 * 34, (0.10, 0.16, 0.62), name="kv", line=0.012, notes=False)

    def update(self, t):
        c = self.s.c
        A, K = c("save"), c("k3")
        G = c("k3", "缓存会增长")
        PXX = 0.31
        fan = ramp(t, K - 0.2, K + 1.3)
        n1 = 4 + 22 * ramp(t, c("save", "KV Cache") - 0.1, self.s.end("save") + 0.3)
        nall = 3 + 31 * ramp(t, G - 0.2, self.b + 0.3)
        lead, mate = 47, 46                                    # 开头先看两层：一层全局、一层线性
        dim = ramp(t, G - 0.1, G + 0.6)
        teal = ramp(t, c("k3", "其中六十九") - 0.1, c("k3", "其中六十九") + 0.5) * (1 - dim)
        still = ramp(t, c("save", "从头到尾") - 0.1, c("save", "从头到尾") + 0.5) * (1 - fan)
        for i, o in enumerate(self.lin):
            x = (i - 46) * PXX
            if i in self.hot:
                show(o, (0, 0, -9), (0, 0, 0, 1))
                continue
            if i == mate:
                x -= 1.6 * (1 - fan)
                g, s = ease((t - self.a) / 0.8), 1 + 3.0 * (1 - fan)
            else:
                g, s = ease((t - K + 0.2 - 0.014 * abs(i - 46)) / 0.7), 1
            show(o, (x, 0, 0.64 - 1.4 * (1 - g)), (0.12 + 0.35 * teal + 0.35 * still + 0.03 * math.sin(2 * t + i), 1, 1, 0 if g > 0 else 1), scale=(s, 1, 1))
        for q, i in enumerate(sorted(self.hot)):
            x = (i - 46) * PXX
            first = i == lead
            if first:
                x += 0.9 * (1 - fan)
                n, s = max(n1 * (1 - ramp(t, K + 0.3, K + 1.4)) + 3 * ramp(t, K + 0.3, K + 1.4), nall if t > G else 0), 1 + 3.0 * (1 - fan)
                g0 = 1
            else:
                n, s = nall * (t > K + 0.1), 1
                g0 = ease((t - K + 0.2 - 0.014 * abs(i - 46)) / 0.7)
            for k in range(34):
                g = ease(clamp(n - k)) * g0
                show(self.kv[q * 34 + k], (x, -0.44 + 0.40 * k, 0.64 + 0.9 * (1 - g) * (k > 2)), (0.14 + 0.30 * (k / 34) + 0.45 * max(0, 1 - (n - k) / 2.5) * (g > 0) * (n > 3.2) + 0.12 * dim, 1, 0, 1 - min(1, 2 * g)), scale=(s, 1, 1))

    def tags(self, t):
        c = self.s.c
        a, b = c("save", "KV Cache"), c("save", "而白板")
        off = 1 - ramp(t, c("k3") - 0.4, c("k3") - 0.05)
        return [(1.3, -0.8, -0.08, "KV Cache", -34, ramp(t, a, a + 0.4) * off, LIGHT), (-1.6, -0.8, -0.08, T("白板", "Whiteboard"), -34, ramp(t, b, b + 0.4) * off, LIGHT)]


# ── 写一笔，读一笔 ────────────────────────────────────────────────────
class Rw(Board):
    def __init__(self, s):
        c = s.c
        super().__init__(s, "rw", s.end("k3") + 0.7, s.end("read") + 0.7)
        M, W, X, AD, RD, OUT, N, b = c("matrix"), c("write"), c("write", "把键和值"), c("write", "叠加到"), c("read"), c("read", "值就出来"), c("read", "不管历史"), self.b
        self.cams = [
            (self.a, (6.0, -14.0, 9.0), (0.4, 0, 1.0), 32), (M + 1.2, (0.5, -16.0, 7.6), (-0.6, 0, 1.9), 32), (W + 0.6, (-2.6, -16.6, 7.0), (-0.9, 0, 2.2), 32), (AD, (-3.6, -16.2, 7.4), (-0.9, 0, 2.1), 32), (RD + 0.6, (-4.4, -16.0, 6.8), (-1.0, 0, 2.1), 32), (OUT + 0.4, (0.2, -16.2, 6.4), (-0.5, 0.4, 2.3), 32), (N + 1.2, (2.6, -16.2, 7.2), (-0.4, 0.4, 2.2), 32), (b, (3.6, -16.0, 7.6), (-0.4, 0.4, 2.2), 32)]
        self.fstops = [(0, 10)]
        self.sfx = [(self.a + 0.1, "whoosh", 0.16), (W + 0.1, "boom", 0.2), (X + 0.5, "whoosh", 0.18), (AD + 0.4, "boom", 0.4), (RD + 0.3, "whoosh", 0.12), (c("read", "拿着同一个"), "scan", 0.08), (OUT, "whoosh", 0.16), (OUT + 0.9, "boom", 0.32), (N, "sink", 0.14), *[(N + 0.5 + 0.28 * k, "tick", 0.05) for k in range(9)]]

    def build(self):
        self.make()
        self.ghost = self.pool(ROWS * COLS, (0.155, 0.20, 0.05), name="ghost", line=0.014, notes=False)

    def update(self, t):
        c = self.s.c
        W, X, AD, RD, KEY, OUT, N = c("write"), c("write", "把键和值"), c("write", "叠加到"), c("read"), c("read", "拿着同一个"), c("read", "值就出来"), c("read", "不管历史")
        a3 = ramp(t, AD + 0.1, AD + 0.7)
        more = ramp(t, N + 0.1, N + 1.6)
        s, hue = state(a3, more, 0)
        # 读：一道光从左到右扫过键对应的那几行
        sweep = -0.1 + 1.25 * ramp(t, KEY + 0.2, OUT + 0.3)
        xs = np.arange(COLS)[None] / COLS
        glow = 0.42 * np.exp(-((xs - sweep) / 0.06) ** 2) * (KX[:, None] / KX.max()) * (KEY < t < OUT + 0.4)
        for k in range(3):                                     # 历史再长，也还是同样扫一遍
            q = c("read", "读一次") - 0.1 + 0.75 * k
            glow = glow + 0.42 * np.exp(-((xs - (-0.1 + 1.25 * clamp((t - q) / 0.7))) / 0.06) ** 2) * (KX[:, None] / KX.max()) * (q < t < q + 0.7)
        self.board(t, s, hue, glow=glow, born=self.a - 0.2)
        kv = ramp(t, W, W + 0.7) * (1 - ramp(t, AD + 0.6, AD + 1.2)) + ramp(t, RD, RD + 0.7)
        self.key(t, KX, kv, 0)
        # 值：像素数字 → 摊成一行；读出时反过来
        flat = ramp(t, X - 0.1, X + 1.0)
        if t < RD:
            self.panel(0, 2.4, V[3], 0, ramp(t, W + 0.1, W + 0.7) * (1 - ramp(t, AD + 0.6, AD + 1.2)), 1 - flat)
        else:
            on = ramp(t, KEY + 0.6, OUT + 0.4)
            self.panel(0, 2.4, readout(KXU, 1, 1, 0) * on, 0, ramp(t, KEY + 0.2, KEY + 0.8), ramp(t, OUT, OUT + 1.2))
        # 外积：先悬在半空，再落下去
        g, fall = ramp(t, X + 0.7, X + 1.7), ramp(t, AD, AD + 0.6)
        for n, o in enumerate(self.ghost):
            i, j = divmod(n, COLS)
            v = KX[i] / KX.max() * V[3][j]
            on = clamp(g * 1.6 - 0.6 * (j / COLS + (11 - i) / ROWS) / 2) if v > 0 else 0
            show(o, (self.cx(j), self.cy(i), 1.55 - 1.2 * fall), (0.25 + 0.65 * v, 1, 0, 1 - on * (fall < 0.98)))

    def tags(self, t):
        c = self.s.c
        W, AD, RD, OUT = c("write"), c("write", "叠加到"), c("read"), c("read", "值就出来")
        v = ramp(t, W + 0.3, W + 0.7) * (1 - ramp(t, AD + 0.4, AD + 0.8)) + ramp(t, RD + 0.2, RD + 0.6)
        w = ramp(t, W + 0.3, W + 0.7) * (1 - ramp(t, c("write", "把键和值") - 0.1, c("write", "把键和值") + 0.2)) + ramp(t, OUT + 0.9, OUT + 1.3)
        return [(-7.15, -3.0, 0.1, T("键 x", "key x"), -32, v, LIGHT), (4.1, 4.4, 2.7, T("值 3", "value 3"), "L36", w, LIGHT)]


# ── 改写：只累加会糊；先读旧值、只补差值 ──────────────────────────────
class Delta(Board):
    PANEL = 2

    def __init__(self, s):
        c = s.c
        super().__init__(s, "delta", s.end("read") + 0.7, s.end("erase") + 0.7)
        I, AD, SM, D, DF, E, b = c("issue"), c("issue", "如果只会"), c("smear"), c("delta"), c("delta", "然后只补"), c("erase"), self.b
        self.cams = [
            (self.a, (3.6, -16.0, 7.4), (0.0, 0.4, 2.2), 32), (I + 1.0, (-1.0, -15.8, 6.8), (-0.2, 0.4, 2.3), 32), (AD + 1.0, (-2.8, -15.6, 7.4), (-0.5, 0.2, 2.2), 32), (SM + 1.0, (-0.4, -13.2, 6.4), (0.0, 1.6, 2.4), 33), (D, (0.4, -13.2, 6.4), (0.0, 1.6, 2.4), 33),
            (D + 1.6, (3.0, -15.2, 6.6), (0.2, 0.6, 2.3), 32), (DF + 1.0, (1.0, -15.0, 6.8), (0.0, 0.6, 2.3), 32), (E + 0.4, (-2.6, -15.0, 7.2), (-0.4, 0.4, 2.2), 32), (c("erase", "正好是"), (-0.6, -13.0, 6.2), (0.0, 1.4, 2.4), 33), (b, (0.4, -12.6, 6.0), (0.1, 1.4, 2.4), 33)]
        self.fstops = [(0, 10)]
        self.sfx = [(I, "whoosh", 0.12), (c("issue", "后来变成"), "boom", 0.22), (AD + 0.6, "boom", 0.35), (SM, "whoosh", 0.14), (c("smear", "就是三和七"), "sink", 0.2), (D, "whoosh", 0.2), (c("delta", "这个键上"), "scan", 0.07), (DF, "boom", 0.25), (E, "whoosh", 0.18), (E + 0.7, "boom", 0.35), (c("erase", "正好是"), "boom", 0.35)]

    def build(self):
        self.make()

    def update(self, t):
        c = self.s.c
        I7, AD, SM, D, DF, E, OUT = c("issue", "后来变成"), c("issue", "如果只会"), c("smear"), c("delta"), c("delta", "然后只补"), c("erase"), c("erase", "读出来的")
        undo = ramp(t, D - 0.5, D + 0.4)                       # 倒回去重来
        a7 = ramp(t, AD + 0.4, AD + 1.2) * (1 - undo)
        fix = ramp(t, E + 0.1, E + 1.1)                        # 应用差值：擦掉 3，写上 7
        s, hue = state(1 - fix, 1, a7 + fix)
        xs = np.arange(COLS)[None] / COLS
        band = lambda q, d: 0.45 * np.exp(-((xs - (-0.1 + 1.25 * clamp((t - q) / d))) / 0.06) ** 2) * (KX[:, None] / KX.max()) * (q < t < q + d)
        self.board(t, s, hue, glow=band(SM - 0.2, 1.1) + band(D + 0.5, 1.2) + band(E, 1.2) + band(OUT - 0.1, 0.9))
        self.key(t, KX, 1, 0)
        A, B = -0.6, 4.2                                       # 左屏：读出来的；右屏：要写的
        v3, v7 = V[3], V[7]
        if t < D - 0.2:                                        # 左：先 3 后糊
            r = readout(KXU, 1, 1, a7)
            mix = np.where(v3 + v7 > 0, a7 * v7 / np.maximum(v3 + a7 * v7, 1e-6), 0)
            show_mix = ramp(t, SM - 0.1, SM + 1.0)
            val = v3 * (1 - show_mix) + r * show_mix
            self.panel(0, A, val * (1 - 0.0), mix * show_mix, 1)
            self.panel(1, B, v7, 1, ramp(t, I7 - 0.2, I7 + 0.4) * (1 - ramp(t, AD + 0.9, AD + 1.4)), 1 - ramp(t, AD, AD + 0.9))
        elif t < OUT - 0.1:
            look = c("delta", "这个键上")
            self.panel(0, A, v3 * ramp(t, look, look + 0.8), 0, 1 - ramp(t, E, E + 0.6))
            d = ramp(t, DF - 0.1, DF + 0.8)                    # 右屏：7 → 7 − 3；要擦掉的像素变成橙色
            both = v3 * v7
            val = v7 * (1 - both * d) + v3 * (1 - v7) * d * 0.8
            self.panel(1, B, val, np.where((v3 > 0) & (v7 == 0), 0.0, 1.0), ramp(t, D + 0.2, D + 0.8) * (1 - ramp(t, E + 0.9, E + 1.5)), 1 - ramp(t, E, E + 0.9))
        else:
            self.panel(0, A, readout(KXU, 0, 1, 1) * ramp(t, OUT, OUT + 0.6), 1, ramp(t, OUT - 0.1, OUT + 0.4))
            self.panel(1, B, 0, 1, 0)

    def tags(self, t):
        c = self.s.c
        I7, AD, SM, D, DF, E, OUT = c("issue", "后来变成"), c("issue", "如果只会"), c("smear"), c("delta"), c("delta", "然后只补"), c("erase"), c("erase", "正好是")
        z, y = 0.35, 4.2
        w = lambda a, b: ramp(t, a, a + 0.35) * (1 - ramp(t, b - 0.3, b))
        A, B = -0.6, 4.2
        x = 5.75
        return [(x, y, 2.9, T("要写：7", "write: 7"), "L34", w(I7, AD + 0.2), LIGHT), (-1.9, y, 2.9, T("读出：3 + 7", "reads: 3 + 7"), "R34", w(c("smear", "就是三和七"), D - 0.2), LIGHT),
                (-1.9, y, 2.9, T("旧值：3", "old: 3"), "R34", w(c("delta", "这个键上") + 0.4, E + 0.2), LIGHT), (x, y, 2.9, "7 − 3", "L38", w(DF + 0.2, E + 0.2), LIGHT), (-1.9, y, 2.9, T("读出：7", "reads: 7"), "R38", w(OUT, 1e9), LIGHT)]


# ── 遗忘：一个头一个系数，还是一个通道一个系数 ─────────────────────────
class Gate(World):
    RW, CL, P = 12, 16, 0.44
    lights = World.lights[:2]

    def __init__(self, s):
        c = s.c
        super().__init__(s, "gate", s.end("erase") + 0.7, s.end("chan") + 0.7)
        K, Q, M, H, b = c("knob"), c("ver"), c("ver", "Kimi 的版本"), c("chan"), self.b
        self.cams = [
            (self.a, (-10.0, -12.0, 5.0), (-1.6, 0, 0.9), 32), (K + 1.4, (-2.0, -16.0, 6.4), (-0.4, 0, 1.4), 32), (c("knob", "贝塔") + 0.8, (3.0, -15.6, 6.6), (0.2, 0, 1.4), 32), (Q + 1.0, (-7.6, -11.6, 5.4), (-3.6, 0, 1.3), 32), (M, (-4.6, -12.4, 5.8), (-2.2, 0, 1.3), 32), (M + 1.4, (9.4, -10.8, 5.2), (3.6, 0, 1.1), 32), (H, (10.6, -9.4, 5.0), (3.8, 0, 1.0), 32), (s.end("chan"), (11.6, -6.4, 4.4), (4.0, 0, 0.9), 32), (b, (11.8, -5.6, 4.4), (4.0, 0, 0.9), 32)]
        self.fstops = [(0, 8), (Q, 7), (M + 1, 6)]
        self.sfx = [(self.a, "whoosh", 0.14), (c("knob", "让旧内容"), "sink", 0.18), (c("knob", "贝塔"), "boom", 0.3), (Q, "whoosh", 0.16), (c("ver", "每个头"), "sink", 0.18), (M, "whoosh", 0.2), (c("ver", "每个通道"), "sink", 0.18), (c("chan", "有的忘得快"), "boom", 0.2)]
        g = np.random.default_rng(6)
        self.pat = 0.35 + 0.65 * g.random((2, self.RW, self.CL))
        self.tau = np.array([14, 1.0, 5, 0.7, 20, 1.6, 0.9, 8, 1.2, 25, 0.6, 3.0])      # 每个通道自己的遗忘速度（示意）

    def build(self):
        self.cells = [self.pool(self.RW * self.CL, (0.185, 0.185, 1.3), name=f"c{k}", line=0.014, notes=False) for k in (0, 1)]

    def update(self, t):
        c = self.s.c
        F0, BT, QF, KF, H = c("knob", "让旧内容"), c("knob", "贝塔"), c("ver", "每个头"), c("ver", "每个通道"), c("chan")
        for side, objs in enumerate(self.cells):
            for n, o in enumerate(objs):
                i, j = divmod(n, self.CL)
                x, y = (-4.4, 4.4)[side] + (j - 7.5) * self.P, (5.5 - i) * self.P
                g = ease((t - self.a - 0.02 * (i + j)) / 0.8)
                v = self.pat[side, i, j]
                # 第一次淡掉（两块一样），β 时重新写满
                a = 1 - 0.75 * ramp(t, F0, F0 + 2.6)
                back = ease((t - BT - 0.03 * j) / 0.6)
                a = a + (1 - a) * back
                q = QF if side == 0 else KF
                dt = max(0.0, t - q)
                tau = 2.6 if side == 0 else self.tau[i]
                a *= 0.1 + 0.9 * math.exp(-dt / tau)
                new = 0.45 * math.exp(-((t - BT - 0.03 * j - 0.4) / 0.35) ** 2)
                long = side == 1 and self.tau[i] >= 5
                hi = 0.30 * ramp(t, H - 0.1, H + 0.4) * long * a
                focus = 1 - 0.6 * (ramp(t, QF - 0.6, QF) * (1 - ramp(t, KF - 1.2, KF - 0.5)) if side == 1 else ramp(t, KF - 1.0, KF))
                h = 0.08 + 1.7 * v * a
                show(o, (x, y, h * g - 1.3), ((0.06 + 0.52 * v * a + hi) * focus + new, 1, 1, 0 if g > 0 else 1))

    def tags(self, t):
        c = self.s.c
        q, k = c("ver"), c("ver", "Kimi 的版本")
        off = 1 - ramp(t, self.b - 0.4, self.b - 0.05)
        return [(-4.4, -3.1, -0.05, T("Qwen：每个头一个 α", "Qwen: one α per head"), -32, ramp(t, q, q + 0.4) * off, LIGHT), (4.4, -3.1, -0.05, T("Kimi：每个通道一个 α", "Kimi: one α per channel"), -32, ramp(t, k, k + 0.4) * off, LIGHT)]


# ── 容量：64 个方向，写满就糊 ─────────────────────────────────────────
class Capacity(World):
    H = 4.6
    lights = (("key", (-9, -20, 17), (0, 0, 2), (12, 3), 3000, "#DDE6FF", 0.2), ("rim", (6, 20, 9), (0, 2, 2), (20, 1.6), 2600, "#9DB8FF", 0.2))

    def __init__(self, s):
        c = s.c
        super().__init__(s, "capacity", s.end("chan") + 0.7, s.end("trade") + 0.7)
        F, D, N, M, X, b = c("finite"), c("finite", "只有六十四"), c("n64"), c("n128"), c("trade"), self.b
        self.cams = [
            (self.a, (-5.0, -20.0, 5.0), (0, -10, 0.7), 33), (D + 0.4, (-2.0, -19.6, 6.6), (-0.6, -10, 1.0), 33), (s.end("finite"), (1.4, -19.0, 6.4), (-0.4, -10, 1.0), 33), (N + 0.8, (-3.0, -15.6, 4.6), (-1.0, 2, 2.9), 32), (c("n64", "再往后") + 0.8, (0.6, -16.0, 4.4), (0.4, 2, 2.9), 32),
            (c("n128", "只累加"), (3.6, -12.6, 4.4), (1.6, 2, 3.0), 32), (c("n128", "因为每次"), (3.0, -13.0, 4.6), (1.4, 2, 2.9), 32), (X, (-2.0, -16.6, 4.8), (-0.2, 2, 2.9), 32), (b, (-3.4, -17.2, 4.8), (-0.4, 2, 2.9), 32)]
        self.fstops = [(0, 5), (N, 12)]
        d = R["capacity"]
        self.n, self.v = d["n"], {"add": d["add"], "delta": d["delta"]}
        self.sfx = [(self.a, "whoosh", 0.14), *[(D - 0.4 + 0.03 * k, "tick", 0.03) for k in range(0, 64, 2)], (N - 0.3, "whoosh", 0.18), (c("n64", "还能读对"), "boom", 0.25), (c("n64", "再往后"), "sink", 0.18), (c("n128", "只累加"), "boom", 0.35), (c("n128", "都会误伤"), "whoosh", 0.14), (X, "whoosh", 0.14)]

    X = staticmethod(lambda i: -6.6 + 2.2 * i)

    def build(self):
        self.pins = self.pool(64, (0.24, 0.24, 0.62), name="pin", line=0.018, notes=False)
        self.cols = {k: self.pool(7, (0.36, 0.36, 2.5), name=f"col{k}", line=0.016, notes=False) for k in ("add", "delta")}
        faint = S.glow_material("grid", "#5A6484", 0.4)
        self.grid = [Tube(self, [(-8.0, 3.6, v * self.H + 0.05), (8.0, 3.6, v * self.H + 0.05)], 0.012, faint) for v in (0, 0.5, 1.0)]

    def born(self, i):
        c = self.s.c
        return c("n64") - 0.7 + 0.13 * i if i < 4 else c("n64", "再往后") - 0.1 + 0.28 * (i - 4)

    def update(self, t):
        c = self.s.c
        D = c("finite", "只有六十四")
        for n, o in enumerate(self.pins):
            i, j = n % 16, n // 16
            g = ease((t - self.a + 0.6 - 0.01 * n) / 0.7) * (1 - ramp(t, c("n64") + 0.2, c("n64") + 1.0))   # 开场第一帧就要有东西，否则是一帧全黑
            q = D - 0.4 + 0.03 * n
            on = ramp(t, q, q + 0.35)
            fl = math.exp(-((t - q - 0.3) / 0.2) ** 2)
            show(o, ((i - 7.5) * 0.72, -10 + (1.5 - j) * 0.9, 0.10 + 0.78 * on * g - 0.62 + 0.45 * g * 0), (0.06 + 0.34 * on + 0.4 * fl, 1, 1, 0 if g > 0 else 1))
        for g in self.grid:
            g.set(ramp(t, c("n64") - 0.8, c("n64") + 0.6))
        h4 = ramp(t, c("n128", "写到一百") - 0.2, c("n128", "写到一百") + 0.4) * (1 - 0.7 * ramp(t, c("trade"), c("trade") + 0.5))
        h3 = ramp(t, c("n64"), c("n64") + 0.5) * (1 - ramp(t, c("n64", "再往后"), c("n64", "再往后") + 0.4))
        hurt = c("n128", "都会误伤")
        for k, (y, hue) in {"add": (2.0, 0), "delta": (0.6, 1)}.items():
            for i, o in enumerate(self.cols[k]):
                a = self.born(i) + (0.12 if k == "delta" else 0)
                g = pop(t, a, 0.7) if t > a else 0
                hot = h3 * (i == 3) + h4 * (i == 4)
                shake = 0.05 * math.sin(40 * t) * math.exp(-max(0, t - hurt) / 0.5) * (t > hurt) * (k == "delta") * (i >= 4)
                show(o, (self.X(i), y, self.v[k][i] * self.H * g - 2.5 + shake), (0.13 + 0.5 * hot, 1, hue, 0 if g > 0 else 1))

    def tags(self, t):
        c, out = self.s.c, []
        for i, n in enumerate(self.n):
            a = self.born(i) + 0.4
            out.append((self.X(i), -0.2, -0.06, str(n), -26, ramp(t, a, a + 0.4) * 0.8, LIGHT))
        N, M, OFF = c("n64", "还能读对"), c("n128", "只累加"), c("trade")
        out += [(self.X(3), 0.2, self.H + 0.8, "92%", -40, ramp(t, N, N + 0.4) * (1 - ramp(t, c("n64", "再往后") - 0.1, c("n64", "再往后") + 0.3)), LIGHT),
                (self.X(4), 1.7, self.v["add"][4] * self.H + 0.75, T("只累加 98%", "add only 98%"), -36, ramp(t, M, M + 0.4), LIGHT), (self.X(4) + 0.1, 0.1, self.v["delta"][4] * self.H - 0.35, "53%", -36, ramp(t, M, M + 0.4), LIGHT)]
        return out


# ── 排队 → 三角方程组 ─────────────────────────────────────────────────
class Solve(World):
    M, P = 24, 0.42

    def __init__(self, s):
        c = s.c
        super().__init__(s, "solve", s.end("trade") + 0.7, s.end("check") + 0.7)
        Q, G, U, W, K, b = c("queue"), c("queue", "可 GPU"), c("solve"), c("solve", "整段可以"), c("check"), self.b
        self.cams = [
            (self.a, (-9.5, -6.5, 1.8), (-3.6, 0, 0.7), 33), (G, (-3.5, -8.5, 2.6), (0.4, 0, 0.7), 33), (s.end("queue"), (-0.5, -9.0, 3.0), (1.6, 0, 0.7), 33), (U + 1.2, (0.5, -13.5, 10.0), (-0.8, 0.5, 0.6), 32), (W + 0.6, (-2.5, -13.0, 10.4), (-1.0, 0.5, 0.6), 32), (K, (-5.0, -12.6, 8.6), (-1.2, 0.5, 0.8), 32), (b, (-8.5, -10.8, 6.4), (-1.0, 0.5, 0.8), 32)]
        self.fstops = [(0, 3), (U, 9)]
        self.steps = [Q + 0.4 + 0.24 * k for k in range(self.M)]
        self.sfx = [(self.a, "whoosh", 0.12), *[(a, "tick", 0.05) for a in self.steps if a < U - 0.3], (U, "whoosh", 0.2), (W + 0.4, "boom", 0.45), (c("check", "只差在"), "boom", 0.2)]

    def build(self):
        self.tri = [(i, j) for i in range(self.M) for j in range(i + 1)]
        self.cells = self.pool(len(self.tri), (0.17, 0.17, 0.30), name="cell", line=0.014, notes=False)

    def update(self, t):
        c = self.s.c
        U, W, K = c("solve"), c("solve", "整段可以"), c("check")
        fold = ramp(t, U - 0.2, U + 1.3)
        solve = W + 0.35
        half = (self.M - 1) / 2
        for (i, j), o in zip(self.tri, self.cells):
            gx, gy = (j - half) * self.P, (half - i) * self.P + 0.5
            if i == j:                                         # 队列里的每一步 = 对角线
                x, y = (i - half) * 0.62 * (1 - fold) + gx * fold, gy * fold
                a = self.steps[i]
                done = ramp(t, a, a + 0.2) * (1 - fold)
                b = 0.06 + 0.12 * done + 0.75 * math.exp(-((t - a - 0.1) / 0.13) ** 2) * (t < U) + 0.25 * fold
                g, hop = ease((t - self.a - 0.02 * i) / 0.6), 0.35 * math.exp(-((t - a - 0.1) / 0.13) ** 2) * (t < U)
                hue = 1.0
            else:
                x, y = gx, gy
                g, hop, hue = ease((t - U - 0.5 - 0.03 * (i - j)) / 0.6), 0, 1.0
                b = 0.10 + 0.16 * ((i * 7 + j * 5) % 9) / 9
            fl = math.exp(-((t - solve) / 0.3) ** 2) if t < solve else math.exp(-(t - solve) / 0.9)
            after = 0.22 * ramp(t, solve, solve + 0.3)
            h = 0.32 + hop + 0.30 * fl
            show(o, (x, y, h - 0.62 * (1 - g)), (b + 0.6 * fl * (t > U) + after, 1, hue, 0 if g > 0 else 1))


# ── 四个小模型：塔在左，成绩在右 ───────────────────────────────────────
class Exam(World):
    H = 3.6
    ORDER = ("add", "delta", "hybrid", "full")
    lights = (("key", (-9, -20, 17), (0, 0, 2), (12, 3), 3000, "#DDE6FF", 0.2), ("rim", (6, 24, 9), (0, 2, 2), (20, 1.6), 2600, "#9DB8FF", 0.2))

    def __init__(self, s):
        c = s.c
        super().__init__(s, "exam", s.end("check") + 0.7, s.end("onelayer") + 0.7)
        A, F, M, T3, L, b = c("small"), c("few"), c("few", "但变量多到"), c("three1"), c("onelayer"), self.b
        self.cams = [
            (self.a, (-13.5, -9.0, 2.6), (-7.0, 1.0, 1.2), 33), (s.end("small"), (-10.6, -12.0, 4.4), (-5.4, 1.4, 1.5), 33), (F + 0.8, (-4.6, -14.6, 6.4), (-2.0, 1.4, 2.0), 32), (c("few", "只累加"), (-3.0, -14.6, 6.4), (-1.6, 1.4, 2.0), 32), (M + 1.0, (5.0, -13.0, 5.8), (1.4, 1.4, 1.9), 32), (s.end("few"), (5.6, -12.6, 5.6), (1.6, 1.4, 1.9), 32),
            (T3 + 1.0, (-10.6, -6.4, 3.6), (-7.9, 2.4, 1.5), 33), (s.end("three1"), (-9.8, -6.8, 3.6), (-7.6, 2.4, 1.6), 33), (L + 1.4, (3.0, -14.6, 7.2), (0.2, 2.0, 2.0), 32), (c("onelayer", "全注意力是") + 0.6, (6.2, -13.4, 7.4), (1.4, 2.4, 2.1), 32), (b, (4.0, -15.6, 7.8), (0.2, 2.2, 2.1), 32)]
        self.fstops = [(0, 6), (F, 12), (T3, 6), (L, 12)]
        self.sfx = [*[(self.a + 0.3 + 0.35 * k, "boom", 0.18) for k in range(4)], (F - 0.2, "whoosh", 0.18), (c("few", "先擦再写"), "boom", 0.25), (M, "whoosh", 0.18), (c("few", "两个都"), "boom", 0.3), (T3, "whoosh", 0.18), (c("three1", "配一层"), "boom", 0.35), (L, "whoosh", 0.18), (c("onelayer", "把成绩") + 0.5, "boom", 0.4), (c("onelayer", "全注意力是"), "boom", 0.22)]

    Y = {"add": -1.8, "delta": 0.2, "hybrid": 2.4, "full": 4.6}
    X = staticmethod(lambda i: -3.6 + 1.9 * i)

    def sunk(self, t):
        """讲“三加一”时，前两座塔先沉下去让路"""
        c = self.s.c
        return ramp(t, c("three1") - 0.3, c("three1") + 0.7) * (1 - ramp(t, c("onelayer") + 0.2, c("onelayer") + 1.2))

    def build(self):
        self.tow = {k: self.pool(4, (0.95, 0.62, 0.20), name=f"tow{k}", line=0.02, notes=False) for k in self.ORDER}
        self.cols = {k: self.pool(6, (0.50, 0.42, 2.0), name=f"col{k}", line=0.018, notes=False) for k in self.ORDER}

    def update(self, t):
        c = self.s.c
        F, M, T3, L = c("few"), c("few", "但变量多到"), c("three1"), c("onelayer")
        one = ramp(t, c("three1", "配一层") - 0.1, c("three1", "配一层") + 0.4)
        lin = ramp(t, c("three1", "每三层") - 0.1, c("three1", "每三层") + 0.4) * (1 - one)
        for q, k in enumerate(self.ORDER):
            for l, o in enumerate(self.tow[k]):
                g = ease((t - self.a - 0.2 - 0.3 * q - 0.10 * l) / 0.7)
                hue = 0 if k == "full" or (k == "hybrid" and l == 3) else 1
                hot = k == "hybrid" and ((l == 3) * one * 0.55 + (l < 3) * lin * 0.4)
                hot = hot * (1 - 0.6 * ramp(t, L + 1.0, L + 2.0)) if hot else 0
                lift = 0.45 * (k == "hybrid" and l == 3) * one * (1 - ramp(t, L, L + 0.8))
                show(o, (-7.4, self.Y[k], 0.22 + 0.48 * l + 2.4 * (1 - g) + lift - 2.3 * self.sunk(t) * (q < 2)), (0.14 + hot, 1, hue, 1 - g))
            y = self.Y[k]
            for i, o in enumerate(self.cols[k]):
                if k in ("add", "delta"):
                    a = F - 0.5 + 0.10 * i + (0.3 if k == "delta" else 0) if i < 2 else (M - 0.4 + 0.16 * (i - 2))
                else:
                    a = (L + 0.1 + 0.14 * i) if k == "hybrid" else c("onelayer", "全注意力是") - 0.5 + 0.10 * i
                g = pop(t, a, 0.7) if t > a else 0
                h8 = ramp(t, F, F + 0.5) * (1 - ramp(t, M - 0.2, M + 0.3)) * (i == 1)
                h128 = ramp(t, c("few", "两个都") - 0.2, c("few", "两个都") + 0.3) * (1 - 0.6 * ramp(t, T3, T3 + 0.5)) * (i == 5) if k in ("add", "delta") else (i == 5) * ramp(t, a + 0.3, a + 0.9)
                show(o, (self.X(i), y, R["latest"][k][i] * self.H * g - 2.0), (0.12 + 0.45 * max(h8, h128), 1, 0 if k == "full" else 1, 0 if g > 0 else 1))

    def tags(self, t):
        c, out = self.s.c, []
        F, M, B2, L, FU = c("few", "先擦再写"), c("few", "只累加"), c("few", "两个都"), c("onelayer", "把成绩"), c("onelayer", "全注意力是")
        names = {"add": T("只累加", "Add only"), "delta": T("先擦再写", "Erase, write"), "hybrid": T("3 : 1 混合", "Hybrid 3 : 1"), "full": T("全注意力", "Full attention")}
        for q, k in enumerate(self.ORDER):
            a = self.a + 0.8 + 0.3 * q
            up = 0.45 * ramp(t, c("three1", "配一层") - 0.1, c("three1", "配一层") + 0.4) * (1 - ramp(t, c("onelayer"), c("onelayer") + 0.8)) if k == "hybrid" else 0
            out.append((-7.4, self.Y[k] - 0.63, 1.80 + up, names[k], -26, ramp(t, a, a + 0.4) * (1 - (k != "hybrid") * self.sunk(t)), LIGHT))
        for i, k in enumerate(R["ks"]):
            a = c("few") - 0.1 if i < 2 else c("few", "但变量多到") + 0.16 * (i - 2)
            out.append((self.X(i), -2.7, -0.06, str(k), -26, ramp(t, a, a + 0.4) * 0.8, LIGHT))
        val = lambda k, i: R["latest"][k][i] * self.H + 0.62
        w = lambda a, b: ramp(t, a, a + 0.35) * (1 - ramp(t, b - 0.3, b))
        N = c("few", "但变量多到")
        out += [(self.X(1), 0.0, val("delta", 1), "96%", -38, w(F, N), LIGHT), (self.X(1), -2.25, val("add", 1) - 1.0, "71%", -38, w(M, N), LIGHT), (self.X(5), 0.0, val("delta", 5), T("24% / 25%", "24% / 25%"), -38, w(B2, c("three1")), LIGHT),
                (self.X(5), 1.95, val("hybrid", 5) - 1.0, "84%", -40, ramp(t, L + 0.5, L + 0.9), LIGHT), (self.X(5) + 1.0, 4.6, val("full", 5) - 0.6, "98%", "L38", ramp(t, FU, FU + 0.4), LIGHT)]
        return out


# ── 八十倍，还是六倍 ─────────────────────────────────────────────────
class Speed(World):
    K = 0.60
    lights = World.lights + (("k2", (-9, 8, 17), (0, 26, 0), (9, 3), 2600, "#DDE6FF", 0.3), ("r2", (10, 46, 9), (0, 28, 0), (16, 1.6), 2600, "#9DB8FF", 0.3))

    def __init__(self, s):
        c = s.c
        super().__init__(s, "speed", s.end("onelayer") + 0.7, s.end("whole") + 0.7)
        A, SH, FAR, G, W, SIX, OT, b = c("fast"), c("fast", "历史短"), c("fast", "到了二十六万"), c("fast", "差距有"), c("whole"), c("whole", "是最多"), c("whole", "因为还有"), self.b
        self.cams = [
            (self.a, (-12.0, -7.0, 2.4), (-7.6, 0, 0.8), 34), (SH, (-9.6, -4.4, 1.4), (-8.0, 0, 0.45), 38), (s.end("fast") - 3.6, (-8.8, -3.8, 1.1), (-7.9, 0, 0.40), 40), (FAR + 0.9, (0.5, -15.4, 4.0), (-0.4, 0, 2.6), 33), (s.end("fast"), (2.4, -15.6, 4.2), (-0.2, 0, 2.6), 33),
            (W + 1.1, (-2.6, 7.6, 4.8), (-0.4, 26, 3.3), 33), (SIX + 0.6, (0.6, 7.4, 4.6), (0.2, 26, 3.3), 33), (OT + 1.0, (6.0, 9.6, 4.2), (2.6, 26, 3.2), 34), (b, (7.0, 9.8, 4.2), (2.7, 26, 3.2), 34)]
        self.fstops = [(0, 4), (SH, 3), (FAR, 12), (W + 1, 9)]
        self.sfx = [(self.a, "whoosh", 0.12), (SH, "boom", 0.18), (FAR - 0.2, "whoosh", 0.24), (G, "boom", 0.42), (W, "whoosh", 0.22), (SIX, "boom", 0.35), (OT, "whoosh", 0.14), (OT + 0.5, "boom", 0.2)]

    def build(self):
        self.cols = self.pool(8, (0.42, 0.42, 2.7), name="col", line=0.012, notes=False)
        self.big = self.pool(6, (1.0, 1.0, 0.44), name="big", line=0.02, notes=False)
        self.part = self.pool(3, (1.0, 1.0, 0.147), name="part", line=0.016, notes=False)

    def update(self, t):
        c = self.s.c
        ms = list(R["decode_ms"].values())
        for i in range(4):
            for j in (0, 1):
                a = self.a + 0.05 + 0.12 * j if i == 0 else c("fast", "到了二十六万") - 0.9 + 0.3 * i + 0.1 * j
                g = ease((t - a) / 1.0)
                hot = 0.25 * (i == 3) * ramp(t, c("fast", "差距有") - 0.1, c("fast", "差距有") + 0.4)
                show(self.cols[2 * i + j], (-8.2 + 4.6 * i + 0.95 * j, 0, ms[i][j] * self.K * g - 2.7), (0.28 + 0.1 * i / 3 + hot, 1, j, 0 if g > 0 else 1))
        W, SIX, OT = c("whole"), c("whole", "是最多"), c("whole", "因为还有")
        for k, o in enumerate(self.big):
            g = ease((t - W + 0.4 - 0.09 * k) / 0.7)
            show(o, (0.4, 26, 0.46 + 0.92 * k + 2.5 * (1 - g)), (0.16 + 0.03 * k + 0.2 * math.exp(-((t - SIX - 0.1 * k) / 0.25) ** 2), 1, 0, 1 - g))
        open_ = ramp(t, OT - 0.1, OT + 0.9)
        other = c("whole", "还有别的")
        for k, o in enumerate(self.part):                      # 从下到上：线性层、全局层、其他开销（示意，不按比例）
            g = ease((t - SIX + 0.7 - 0.1 * k) / 0.7)
            hot = 0.45 * (ramp(t, OT, OT + 0.4) * (k == 1) + ramp(t, other - 0.1, other + 0.3) * (k == 2))
            show(o, (5.2, 26, 0.157 + 0.305 * k + 0.62 * k * open_ + 2.5 * (1 - g)), (0.20 + hot, 1, (1, 0, 0.5)[k], 1 - g))

    def tags(self, t):
        c, out = self.s.c, []
        for i, (n, (d, s)) in enumerate(R["decode_ms"].items()):
            a = self.a + 1.3 if i == 0 else c("fast", "到了二十六万") + 0.3 * i
            v = ramp(t, a, a + 0.4) * (1 - ramp(t, c("whole") - 0.3, c("whole") + 0.1))
            x = -8.2 + 4.6 * i
            out.append((x + 0.47, -0.6, -0.04, f"{int(n) // 1024}K", 170, v, LIGHT))
            for j, y in enumerate((d, s)):
                out.append((x + 0.95 * j, 0, y * self.K + 0.12, f"{y:.2f} ms" if y < 1 else f"{y:.1f} ms", 110 if i == 0 else -24, v * 0.9, LIGHT))
        W, SIX, OT, O2 = c("whole"), c("whole", "是最多"), c("whole", "因为还有"), c("whole", "还有别的")
        out += [(0.4, 24.9, -0.06, T("全注意力", "Full attention"), -32, ramp(t, W + 0.5, W + 0.9) * (1 - ramp(t, OT, OT + 0.4)), LIGHT), (5.2, 24.9, -0.06, "Kimi Linear", -32, ramp(t, SIX, SIX + 0.4), LIGHT)]
        z = lambda k: 0.157 + 0.305 * k + 0.62 * k
        out += [(6.5, 26, z(0), T("线性层", "linear layers"), "L32", ramp(t, OT + 0.5, OT + 0.9), LIGHT), (6.5, 26, z(1), T("全局层", "global layers"), "L32", ramp(t, OT + 0.3, OT + 0.7), LIGHT), (6.5, 26, z(2), T("其他开销", "everything else"), "L32", ramp(t, O2, O2 + 0.4), LIGHT)]
        return out


# ── 各家结论 ─────────────────────────────────────────────────────────
class Labs2(World):
    XS = (-9.3, -3.1, 3.1, 9.3)
    lights = (("key", (-9, -18, 17), (0, 0, 2), (14, 3), 3400, "#DDE6FF", 0.3), ("rim", (4, 20, 9), (0, 2, 2), (30, 1.6), 3400, "#9DB8FF", 0.3))
    MIX = ("TTTO", "TTTO", "TOTO", "")                        # 每四层里哪几层是全局；最后一家报告没给比例

    def __init__(self, s):
        c = s.c
        super().__init__(s, "labs2", s.end("whole") + 0.7, s.end("flash") + 0.7)
        A, KQ, G, N, F, b = c("labs"), c("labs", "Kimi 和 Qwen"), c("glm"), c("glm", "注意条件"), c("flash"), self.b
        self.cams = [
            (self.a, (-15.5, -9.0, 2.8), (-8.0, 0, 1.4), 33), (KQ + 1.0, (-7.8, -14.0, 4.0), (-5.2, 0, 1.6), 32), (s.end("labs"), (-5.4, -14.4, 4.0), (-4.6, 0, 1.6), 32), (G + 1.4, (4.6, -13.4, 3.8), (2.0, 0, 1.5), 32), (N + 0.6, (6.0, -12.4, 3.6), (2.4, 0, 1.4), 32), (s.end("glm"), (4.6, -13.0, 3.8), (2.0, 0, 1.4), 32), (F + 1.2, (2.0, -22.0, 5.0), (0.4, 0, 1.7), 32), (b, (0.0, -23.0, 5.2), (0.0, 0, 1.7), 32)]
        self.fstops = [(0, 5), (F, 12)]
        self.sfx = [(self.a, "whoosh", 0.14), (KQ, "boom", 0.22), (c("labs", "混合模型"), "whoosh", 0.14), (c("labs", "混合模型") + 0.4, "boom", 0.25), (G, "whoosh", 0.18), (c("glm", "长文检索") + 0.5, "sink", 0.22), (c("glm", "它是拿"), "boom", 0.2), (F, "whoosh", 0.18), (c("flash", "也用上"), "boom", 0.3)]
        self.t0 = [KQ - 0.5, KQ - 0.1, G - 0.3, F]

    def build(self):
        self.base = self.pool(4, (2.5, 1.4, 0.10), name="plinth", line=0.02, notes=False)
        self.lay = [self.pool(4, (0.95, 0.75, 0.20), name=f"lay{k}", line=0.02, notes=False) for k in range(4)]
        good, bad = S.glow_material("up1", S.COOL, 1.3), S.glow_material("up2", "#FF4A3C", 1.3)
        self.arrow = [Tube(self, [(x + 1.75, 0, 0.5), (x + 1.75, 0, 2.9)], 0.05, m) for x, m in zip(self.XS, (good, good, bad, good))]
        import bpy
        self.heads = []
        for m in (good, good, bad):
            bpy.ops.mesh.primitive_cone_add(radius1=0.20, depth=0.45, vertices=48)
            me = bpy.context.object.data
            bpy.data.objects.remove(bpy.context.object)
            me.materials.append(m)
            self.heads.append(self.add("head", me))

    def update(self, t):
        c = self.s.c
        for k, x in enumerate(self.XS):
            g = ease((t - self.a - 0.15 * k) / 0.9)
            show(self.base[k], (x, 0, 0.10 - 0.3 * (1 - g)), (0.03, 1, 0, 1 - g))
            for l, o in enumerate(self.lay[k]):
                q = ease((t - self.t0[k] - 0.12 * l) / 0.7)
                hue = 1 if k == 3 or self.MIX[k][l] == "T" else 0
                hot = 0.35 * ramp(t, c("glm", "它是拿") - 0.1, c("glm", "它是拿") + 0.4) * (1 - ramp(t, c("flash") - 0.4, c("flash"))) * (k == 2)
                show(o, (x - 0.35, 0, 0.44 + 0.50 * l + 2.6 * (1 - q)), (0.20 + hot + 0.4 * max(0, 1 - max(0, t - self.t0[k] - 0.12 * l - 0.6) / 0.6) * (q > 0), 1, hue, 1 - q))
        good = c("labs", "混合模型")
        at = (good, good + 0.25, c("glm", "长文检索") + 0.3)
        for k in range(3):
            g = ramp(t, at[k], at[k] + 0.8)
            if k < 2:
                self.arrow[k].set(g, 1)
                z, rot = 0.5 + 2.4 * g, 0
            else:                                              # 向下：从上往下长
                self.arrow[k].o.hide_render = g <= 0.01
                self.arrow[k].o.data.bevel_factor_start, self.arrow[k].o.data.bevel_factor_end = 1 - g, 1.0
                self.arrow[k].o.color = (1, 0, 0, 0)
                z, rot = 2.9 - 2.4 * g, math.pi
            self.heads[k].location, self.heads[k].rotation_euler = (self.XS[k] + 1.75, 0, z), (rot, 0, 0)
            self.heads[k].hide_render, self.heads[k].color = bool(g <= 0.01), (1, 0, 0, 0)
        self.arrow[3].o.hide_render = True

    def tags(self, t):
        c, out = self.s.c, []
        M, L, N, N2, F = c("labs", "混合模型"), c("glm", "长文检索"), c("glm", "它是拿"), c("glm", "考的又"), c("flash", "也用上")
        rows = [("Kimi Linear", T("总体更好", "better overall"), T("48B · 从头训练 · 3 : 1", "48B · from scratch · 3 : 1"), (M, self.t0[0] + 0.8)), ("Qwen GDN", T("9 项赢 8 项", "wins 8 of 9"), T("25B · 从头训练 · 3 : 1", "25B · from scratch · 3 : 1"), (M + 0.25, self.t0[1] + 0.8)),
                (T("GLM-5 论文", "GLM-5 paper"), T("长文检索 −11.3 分", "retrieval −11.3 points"), T("9B · 现成模型改造 · 1 : 1", "9B · converted · 1 : 1"), (L, N)), ("GLM-5.3-Flash", T("用上了 KDA", "adopted KDA"), T("据 NVIDIA 模型卡", "per NVIDIA's model card"), (F, F + 0.5))]
        off = 1 - ramp(t, self.b - 0.4, self.b - 0.05)
        for k, (x, (a, p, q, (tp, tq))) in enumerate(zip(self.XS, rows)):
            for text, z, size, at, dim in ((a, -0.25, -34, self.t0[k] + 0.3, 1), (p, -0.95, -30, tp, 0.95), (q, -1.55, -24, tq, 0.75)):
                out.append((x, -1.5, z, text, size, ramp(t, at, at + 0.4) * dim * off, LIGHT))
        return out


# ── 收尾 ─────────────────────────────────────────────────────────────
class Recap(Board):
    reach = 60.0

    def __init__(self, s):
        c = s.c
        super().__init__(s, "recap", s.end("flash") + 0.7, s.ref_total)
        A, B1, B2, B3, E, MV, b = c("recap"), c("recap", "一块固定"), c("recap", "先擦再写"), c("recap", "再留一层"), c("exercise"), c("exercise", "把全局层"), self.b
        end = s.end("exercise")
        self.real = [(end - 0.2, end + 1.4, False)]
        self.cams = [
            (self.a, (7.0, -13.0, 5.0), (0.4, 0, 0.9), 32), (B1 + 0.6, (2.0, -14.0, 6.6), (-0.2, 0, 1.2), 32), (B2 + 0.8, (-3.0, -13.6, 6.4), (-0.4, 0, 1.2), 32), (B3 + 1.2, (-5.0, -15.4, 6.6), (-0.6, 0, 1.9), 32), (E + 0.6, (-6.6, -14.6, 5.4), (-0.8, 0, 2.0), 32), (s.end("exercise"), (-3.0, -15.6, 6.6), (-0.6, 0, 1.9), 32), (end + 1.4, (-6.0, -1.2, 27.0), (-6.0, 0, 0), 38), (b, (-6.4, -0.6, 29.0), (-6.4, 0, 0), 38)]
        self.fstops = [(0, 10), (end, 20), (end + 1, 30)]
        self.sfx = [(self.a, "whoosh", 0.14), (B1, "boom", 0.25), (B2 + 0.2, "whoosh", 0.16), (B2 + 0.6, "boom", 0.25), (B3 + 0.4, "boom", 0.4), (MV + 0.3, "whoosh", 0.2), (c("exercise", "挪到第一") + 0.8, "boom", 0.3), (end - 0.2, "whoosh", 0.2)]

    def build(self):
        self.make()
        self.plates = self.pool(4, (6.45, 2.85, 0.09), name="plate", line=0.03, notes=False)

    def update(self, t):
        c = self.s.c
        B1, B2, B3, MV, M2 = c("recap", "一块固定"), c("recap", "先擦再写"), c("recap", "再留一层"), c("exercise", "把全局层"), c("exercise", "挪到第一")
        end = self.s.end("exercise")
        w, fix = ramp(t, B1 - 0.2, B1 + 0.8), ramp(t, B2, B2 + 0.9)
        calm = ramp(t, end - 0.3, end + 0.8)
        for o in (*self.keys, *self.pix[0]):
            show(o, (0, 0, -9), (0, 0, 0, 1))
        s, hue = state(w * (1 - fix), w, fix)
        xs = np.arange(COLS)[None] / COLS
        glow = 0.45 * np.exp(-((xs - (-0.1 + 1.25 * clamp((t - B2) / 1.0))) / 0.06) ** 2) * (KX[:, None] > 0) * (B2 < t < B2 + 1.0)
        # 白板的三层副本 + 一层橙色的全局注意力
        up = ramp(t, B3 - 0.3, B3 + 0.8)
        self.board(t, s * (1 - calm), hue, glow=glow, born=self.a - 0.2)
        order = [ease((t - B3 + 0.3 - 0.15 * k) / 0.9) for k in range(4)]
        z = [1.5, 2.2, 2.9]
        swap = ramp(t, MV + 0.4, M2 + 0.9)
        gone = ramp(t, end - 0.6, end + 0.2)
        for k, o in enumerate(self.plates):
            if k < 2:                                          # 另外两层线性
                h = 1.65 + 0.85 * k
                show(o, (0, 0, h + 1.0 * (1 - order[k])), (0.10, 1, 1, max(1 - order[k] * 0.55, gone)))
            elif k == 2:                                       # 全局层：从最上面挪到最下面
                out = math.sin(math.pi * swap)
                show(o, (0, 6.6 * out, 3.35 * (1 - swap) + 0.0 * swap + 1.0 * (1 - order[2]) - 0.02 + 0.10 * swap * 0), (0.55, 1, 0, max(1 - order[2] * 0.85, gone)))
            else:
                show(o, (0, 0, -9), (0, 0, 0, 1))

    def tags(self, t):
        c = self.s.c
        q, end = c("recap", "再留一层"), self.s.end("exercise")
        return []


T = None


def film(lang):
    global T
    T = (lambda zh, en: zh) if lang == "zh" else (lambda zh, en: en)
    s = Story(EP, lang, LINES)
    c, e = s.c, s.end
    worlds = [Intro(s), Layers(s), Rw(s), Delta(s), Gate(s), Capacity(s), Solve(s), Exam(s), Speed(s), Labs2(s), Recap(s)]
    B, M, G = "Semibold", "Medium", "Regular"
    cap = lambda text, at: (28, G, [(text, at)])
    X, Y = 0.06, 0.08
    big = lambda key, end, *rows: (c(key), end, X, Y, LIGHT, list(rows))
    texts = [
        (1.2, c("prog") - 0.45, 0.07, 0.36, INK, [(34, M, [(T("前沿模型拆解  ·  第二集", "Frontier LLMs, Dissected  ·  Episode 2"), 1.4)]), (T(112, 92), B, [(T("线性注意力", "The Return of"), c("title", "线性注意力"))]), (T(112, 92), B, [(T("的回归", "Linear Attention"), c("title", "线性注意力") + 0.5)])]),
        (c("prog") + 0.2, c("keep") - 0.05, X, Y, INK, [(72, B, [(T("现在 x 是多少？", "What is x now?"), c("prog", "现在问你"))])]),
        (c("keep"), c("board") - 0.05, X, Y, INK, [(72, B, [(T("全注意力：", "Full attention: "), c("keep")), (T("每行都留着", "keep every line"), c("keep", "是把每一行"))])]),
        (c("board") + 0.5, e("board") + 0.4, X, Y, LIGHT, [(72, B, [(T("线性注意力：", "Linear attention: "), c("board") + 0.5), (T("一块白板", "one whiteboard"), c("board", "只用一块"))]), (40, M, [(T("大小固定，写新的就擦掉旧的", "Fixed size; writing erases the old"), c("board", "写新的"))])]),
        big("save", e("save") + 0.2, (72, B, [(T("缓存会长大，", "The cache grows, "), c("save", "KV Cache")), (T("白板不会", "the board doesn't"), c("save", "而白板"))])),
        big("k3", e("k3") + 0.4, (72, B, [(T("93 层 = ", "93 layers = "), c("k3")), (T("69 层线性 ", "69 linear "), c("k3", "其中六十九")), (T("+ 24 层全局", "+ 24 global"), c("k3", "只剩下"))]), cap(T("Kimi K3 技术报告，arXiv 2607.24653", "Kimi K3 technical report, arXiv 2607.24653"), c("k3") + 0.4)),
        big("matrix", c("write") - 0.05, (72, B, [(T("白板 = 一个矩阵 S", "The whiteboard = a matrix S"), c("matrix"))])),
        big("write", c("read") - 0.05, (72, B, [(T("写：", "Write: "), c("write")), ("S ← S + k × v", c("write", "把键和值"))]), (40, M, [(T("一张小图，叠加到白板上", "One small pattern, added to the board"), c("write", "叠加到"))])),
        big("read", e("read") + 0.4, (72, B, [(T("读：", "Read: "), c("read")), ("k × S = v", c("read", "拿着同一个"))]), (40, M, [(T("历史再长，代价都一样", "Same cost, however long the history"), c("read", "不管历史"))])),
        big("issue", c("smear") - 0.05, (72, B, [(T("x 从 3 变成 7", "x changes from 3 to 7"), c("issue", "后来变成"))]), (40, M, [(T("如果只会往上加……", "If all we can do is add…"), c("issue", "如果只会"))])),
        big("smear", e("smear") + 0.3, (72, B, [(T("3 和 7 糊在一起", "3 and 7, smeared"), c("smear", "就是三和七"))])),
        big("delta", c("erase") - 0.05, (72, B, [(T("Delta 规则：", "Delta rule: "), c("delta")), (T("只补差值", "add only the difference"), c("delta", "然后只补"))]), (40, M, [(T("先看这个键上原来写了什么", "First check what this key already holds"), c("delta", "这个键上"))])),
        big("erase", e("erase") + 0.4, (72, B, [(T("先擦，再写", "Erase, then write"), c("erase"))])),
        big("knob", c("ver") - 0.05, (60, B, [(T("α：旧内容留多少", "α: how much old content stays"), c("knob", "阿尔法"))]), (60, B, [(T("β：新内容写多重", "β: how strongly to write"), c("knob", "贝塔"))])),
        big("ver", c("chan") - 0.05, (72, B, [(T("遗忘，可粗可细", "Forgetting, coarse or fine"), c("ver"))]), cap(T("Gated DeltaNet（Qwen）与 Kimi Delta Attention；衰减速度为示意", "Gated DeltaNet (Qwen) and Kimi Delta Attention; decay rates are illustrative"), c("ver") + 0.4)),
        big("chan", e("chan") + 0.4, (72, B, [(T("有的记得久，", "Some remember, "), c("chan")), (T("有的忘得快", "some forget"), c("chan", "有的忘得快"))]), (40, M, [(T("都由模型自己学", "All learned by the model"), c("chan", "这些系数"))])),
        big("finite", c("n64") - 0.05, (72, B, [(T("64 维的键，", "64-dim keys, "), c("finite", "六十四维")), (T("只有 64 个垂直方向", "64 orthogonal directions"), c("finite", "只有六十四"))])),
        big("n64", c("n128") - 0.05, (72, B, [(T("写满 64 条之后，", "Past 64 entries, "), c("n64")), (T("很快糊掉", "it blurs fast"), c("n64", "再往后"))]), cap(T("读对的比例；横轴是写入条数（Notebook 第 3 节）", "Share read back correctly, by entries written (notebook section 3)"), c("n64") + 0.4)),
        big("n128", c("trade") - 0.05, (72, B, [(T("每次擦除，", "Every erase "), c("n128", "因为每次")), (T("都会误伤邻居", "hurts its neighbors"), c("n128", "都会误伤"))]), cap(T("读对的比例；横轴是写入条数（Notebook 第 3 节）", "Share read back correctly, by entries written (notebook section 3)"), c("n128"))),
        big("trade", e("trade") + 0.4, (72, B, [(T("能更新 ", "Updating "), c("trade")), (T("和记得多，", "or remembering a lot: "), c("trade", "和记得多")), (T("只能取舍", "a trade-off"), c("trade", "是一对"))])),
        big("queue", c("solve") - 0.05, (72, B, [(T("一步一步写，", "One step at a time, "), c("queue", "白板要一步")), (T("GPU 只能排队", "the GPU waits"), c("queue", "可 GPU"))])),
        big("solve", c("check") - 0.05, (72, B, [(T("下三角方程组，", "A triangular system, "), c("solve", "就是一个")), (T("一次解完", "solved at once"), c("solve", "整段可以"))])),
        big("check", e("check") + 0.4, (72, B, [(T("两种算法，相差 ", "Two methods, apart by "), c("check", "两种算法")), ("2e-15", c("check", "只差在"))]), cap(T("Notebook 第 4 节", "Notebook section 4"), c("check"))),
        big("small", c("few") - 0.05, (72, B, [(T("四个 4 层小模型", "Four 4-layer models"), c("small"))]), (40, M, [(T("任务：查变量的最新值", "Task: look up a variable's latest value"), c("small", "任务就是"))])),
        big("few", c("three1") - 0.05, (72, B, [(T("变量少，差别大；", "Few variables: a gap; "), c("few")), (T("变量多，都不行", "many: both fail"), c("few", "但变量多到"))]), cap(T("横轴是变量个数（Notebook 第 5 节，单个随机种子）", "x axis: number of variables (notebook section 5, single seed)"), c("few") + 0.3)),
        big("three1", c("onelayer") - 0.05, (72, B, [(T("三层线性 ", "Three linear "), c("three1", "每三层")), (T("+ 一层全局", "+ one global"), c("three1", "配一层"))])),
        big("onelayer", e("onelayer") + 0.4, (72, B, [(T("一层就拉回 84%，", "One layer brings back 84%, "), c("onelayer", "把成绩")), (T("但不是免费的", "not for free"), c("onelayer", "所以省"))])),
        big("fast", c("whole") - 0.05, (72, B, [(T("单层：", "One layer: "), c("fast", "只看单层")), (T("约 80 倍", "about 80×"), c("fast", "差距有"))]), cap(T("全注意力（橙）与线性注意力（青），CPU 实测，因机器而异", "Full (orange) vs linear (teal) attention, measured on a CPU; varies by machine"), c("fast", "只看单层"))),
        big("whole", e("whole") + 0.4, (72, B, [(T("整个模型：", "Whole model: "), c("whole")), (T("最多约 6 倍", "up to ~6×"), c("whole", "是最多"))]), cap(T("Kimi Linear 论文，100 万上下文；拆分为示意，不按比例", "Kimi Linear paper, 1M context; the breakdown is illustrative"), c("whole") + 0.4)),
        big("labs", c("glm") - 0.05, (72, B, [(T("结论并不一致", "The labs do not agree"), c("labs"))])),
        big("glm", c("flash") - 0.05, (72, B, [(T("注意条件", "Mind the conditions"), c("glm", "注意条件"))]), (40, M, [(T("现成模型改造，", "A converted model, "), c("glm", "它是拿")), (T("又正好考精确检索", "tested on precise retrieval"), c("glm", "考的又"))])),
        big("flash", e("flash") + 0.4, (72, B, [(T("后来，GLM 也用上了", "Later, GLM adopted it too"), c("flash"))]), cap("arXiv 2510.26692 · 2608.30320 · 2602.15763", c("flash") + 0.4)),
        big("recap", c("exercise") - 0.05, (60, B, [(T("一块白板 ", "One whiteboard "), c("recap", "一块固定")), (T("· 先擦再写 ", "· erase, then write "), c("recap", "先擦再写")), (T("· 留一层全局", "· keep one global"), c("recap", "再留一层"))])),
        big("exercise", e("exercise") - 0.1, (60, B, [(T("练习：把全局层挪到第一层", "Exercise: move the global layer first"), c("exercise", "把全局层"))]), (40, M, [(T("准确率会怎么变？", "How does accuracy change?"), c("exercise", "看看"))])),
        (e("exercise") + 1.4, s.ref_total + 2, 0.07, 0.38, INK, [(34, M, [(T("下一集", "Next"), e("exercise") + 1.5)]), (T(100, 84), B, [(T("KV Cache", "Extreme KV Cache"), e("exercise") + 1.7)]), (T(100, 84), B, [(T("极限压缩", "Compression"), e("exercise") + 1.9)])]),
    ]
    return s, worlds, texts
