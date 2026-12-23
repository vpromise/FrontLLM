"""第 11 集《低精度与软硬协同》。一条线索：一个数用几个 bit，省下的是什么。"""
import json
import math

import stage as S
from stage import ease, ramp
from story import ROOT, Story
from world import INK, LIGHT, World, show, end_card

EP = "ep11-low-precision"
R = json.loads((ROOT / EP / "results.json").read_text())
LINES = [
    ("title", "欢迎收看", 0.7, [("第十一集", "This is episode"), ("低精度与软硬协同", "low precision")]),
    ("mem", "模型里每个数", 0.5, [("多少显存", "how much memory")]),
    ("years", "这几年从十六位", 0.6, [("到了四位", "now to four")]),
    ("levels", "八位浮点最大", 0.6, [("四百四十八", "four hundred and forty eight"), ("只有八个", "only eight")]),
    ("share", "只有八档", 0.5, [("共享一个缩放因子", "share one scale")]),
    ("mx", "开放计算组织", 0.6, [("三十二个数一组", "groups of thirty two"), ("四点二五", "four point two five")]),
    ("nv", "英伟达的", 0.5, [("十六个", "sixteen")]),
    ("why", "为什么组要小", 0.6, [("离群值", "Outliers"), ("挤成零", "squashed to zero")]),
    ("demo", "在小例子里", 0.6, [("二十八个变成了零", "into zero")]),
    ("smaller", "组越小", 0.6, [("代价是", "The price is")]),
    ("v3", "DeepSeek V3 用八位", 0.5, [("权重按", "weights in blocks")]),
    ("tiles", "我们的实验里： 整张矩阵", 0.7, [("三分之一", "a third"), ("几乎一个不丢", "almost none are lost")]),
    ("ptq", "光有格式还不够", 0.5, [("没见过这种舍入误差", "never seen this kind")]),
    ("master", "量化感知训练的办法是", 0.5, [("主权重", "master copy")]),
    ("ste", "反向传播时", 0.6, [("原样传回", "passes the gradient straight")]),
    ("acc", "我们的小模型", 0.7, [("掉到九十一点九", "drops it to"), ("回到九十二点九", "recovers to")]),
    ("post", "DeepSeek V4 把它放在", 0.5, [("后训练", "post-training")]),
    ("trick", "而且有个巧妙的地方", 0.6, [("再还原成八位", "converts back to eight bits")]),
    ("exact", "这一步是无损的", 0.6, [("两个指数位", "two more exponent bits")]),
    ("native", "到了推理", 0.6, [("原生的四位权重", "native four-bit weights")]),
    ("oss", "公开模型里", 0.6, [("四点二五", "four point two five"), ("八十 G B", "eighty gigabyte")]),
    ("v4use", "DeepSeek V4 的专家权重", 0.6, [("查索引", "index lookup")]),
    ("v41", "V4 点一 Flash 更进一步", 0.6, [("几乎减半", "nearly halving")]),
    ("swa", "但滑动窗口", 0.6, [("仍然保留八位", "stays at eight bits")]),
    ("co", "这就是软硬协同", 0.5, [("跟着硬件走", "follows the hardware")]),
    ("peak", "V4 的报告说得很直白", 0.7, [("四位乘八位", "four by eight"), ("快三分之一", "a third more")]),
    ("save", "所以今天四位省下的", 0.6, [("显存和搬运", "memory and data movement")]),
    ("cache", "V4 点一的缓存就是这样", 0.6, [("读出来先还原", "converted back when read")]),
    ("recap", "记住三件事", 0.6, [("分块缩放", "block scaling"), ("适应舍入误差", "adapt to rounding error"), ("硬件支持什么", "what the hardware supports")]),
    ("exercise", "给你留一道题", 3.8, [("Hadamard", "Hadamard"), ("误差会变成多少", "What does the error become")]),
]
SOFT = (("key", (-9, -16, 17), (0, 0, 0), (9, 3), 2600, "#DDE6FF", 0.25), ("rim", (10, 22, 9), (0, 2, 0), (16, 1.6), 1500, "#9DB8FF", 0.0), ("kick", (-22, 8, 6), (0, 0, 1), (8, 1.2), 1100, "#FFC9A0", 0.0))
E2 = (0, 0.5, 1, 1.5, 2, 3, 4, 6)


def path(keys):
    return [(t, (x, -d, h), (lx, 0, lz), f) for t, x, d, h, lx, lz, f in keys]


def orbit(a, b, marks, dist=14.0, h=5.8, z=1.6, start=-7.4):
    """按时刻表在左右两侧缓慢换机位"""
    xs = (-2.2, 2.2, -1.2, 1.4, -1.8, 1.0)
    keys = [(a, start, dist - 0.8, h - 0.4, -1.2, z - 0.1, 33)]
    keys += [(m + 0.9, xs[i % len(xs)], dist + 0.25 * i, h + 0.08 * i, xs[i % len(xs)] * 0.2, z, 31) for i, m in enumerate(marks)]
    keys.append((b, 0.0, dist + 0.25 * len(marks) + 0.3, h + 0.3, 0, z, 31))
    return path(keys)


# ── 一个数几个 bit ─────────────────────────────────────────────────
class Bits(World):
    lights = SOFT
    dark_at_start = False

    def __init__(self, s):
        c = s.c
        super().__init__(s, "bits", 0.0, s.end("levels") + 0.7)
        A, HOW, YR, FOUR, LV, BIG, ONLY, b = c("mem"), c("mem", "多少显存"), c("years"), c("years", "到了四位"), c("levels"), c("levels", "四百四十八"), c("levels", "只有八个"), self.b
        self.real = [(A - 0.2, A + (3.2 if s.lang == "zh" else 2.6), True)]
        self.cams = path([(0.0, -5.4, 17.0, 7.4, -4.2, 1.4, 34), (A - 0.3, -6.6, 16.4, 7.0, -4.0, 1.4, 34), (A + 1.6, -5.4, 13.0, 5.6, -0.8, 1.6, 33),
                          (YR + 0.8, -1.8, 13.4, 6.0, -0.3, 1.7, 32), (FOUR + 1.0, 1.4, 13.6, 6.0, 0.3, 1.6, 31), (LV + 0.8, -1.2, 14.4, 6.4, 0, 1.7, 31),
                          (ONLY + 1.0, 1.2, 14.6, 6.2, 0, 1.6, 31), (b, 0.0, 15.0, 6.4, 0, 1.7, 31)])
        self.fstops = [(0, 30), (A + 1.2, 12), (LV, 18)]
        self.sfx = [*[(0.5 + 0.08 * k, "tick", 0.02) for k in range(6)], (A - 0.3, "whoosh", 0.18), (HOW, "scan", 0.12), (YR, "whoosh", 0.16),
                    (FOUR, "boom", 0.3), (LV, "tick", 0.06), *[(ONLY + 0.12 * k, "tick", 0.04) for k in range(8)]]

    def build(self):
        self.rows = [self.pool(n, (0.19, 0.3, 0.19), name=f"b{n}", line=0.006, notes=False) for n in (16, 8, 4)]
        self.lv = self.pool(15, (0.10, 0.3, 0.5), name="bl", line=0.005, notes=False)

    def update(self, t):
        c = self.s.c
        A, HOW, YR, FOUR, LV, ONLY = c("mem"), c("mem", "多少显存"), c("years"), c("years", "到了四位"), c("levels"), c("levels", "只有八个")
        away = ramp(t, LV - 0.4, LV + 0.3)
        lit_row = (ramp(t, HOW, HOW + 0.5) * (1 - ramp(t, YR + 0.5, YR + 1.0)), ramp(t, YR + 0.6, YR + 1.1) * (1 - ramp(t, FOUR, FOUR + 0.4)), ramp(t, FOUR, FOUR + 0.5))
        for j, row in enumerate(self.rows):
            for k, o in enumerate(row):
                g = ease((t - self.a + 0.6 - 0.03 * k - 0.25 * j) / 0.8)
                x = -3.6 + k * 0.48
                show(o, (x, 0, 2.9 - j * 1.1), (0.11 + 0.30 * lit_row[j], 1, 0.0 if j == 0 else 1.0, max(1 - g, away)))
        mags = [-v for v in E2[:0:-1]] + list(E2)                    # 15 根：-6…6
        for k, o in enumerate(self.lv):
            v = mags[k]
            g = ease((t - ONLY + 0.3 - 0.05 * k) / 0.5)
            pre = ease((t - LV + 0.2 - 0.03 * k) / 0.5)
            show(o, (v * 0.66, 0, 0.9), (0.08 + 0.34 * g * (v >= 0), 1, 1.0 if v >= 0 else 0.0, 1 - max(g, 0.5 * pre)), scale=(1, 1, 1.8))

    def tags(self, t):
        c = self.s.c
        A, HOW, YR, FOUR, LV, BIG, ONLY = c("mem"), c("mem", "多少显存"), c("years"), c("years", "到了四位"), c("levels"), c("levels", "四百四十八"), c("levels", "只有八个")
        off = 1 - ramp(t, LV - 0.4, LV)
        out = [(4.6, 0, 2.9 - j * 1.1, v, "L28", ramp(t, at, at + 0.5) * off, LIGHT) for j, (v, at) in enumerate((("16 bit", HOW), ("8 bit", YR + 0.6), ("4 bit", FOUR)))]
        out += [(v * 0.66, 0, -0.35, f"{v:g}", -24, ramp(t, ONLY + 0.3 + 0.1 * i, ONLY + 0.7 + 0.1 * i), LIGHT) for i, v in enumerate(E2)]
        return out + [
            (0, 0, 3.0, T("FP8（E4M3）：最大 448", "FP8 (E4M3): up to 448"), -29, ramp(t, BIG + 0.3, BIG + 0.8) * (1 - ramp(t, ONLY, ONLY + 0.4)), LIGHT),
            (0, 0, 3.0, T("FP4（E2M1）：非负取值只有 8 个", "FP4 (E2M1): only 8 non-negative values"), -29, ramp(t, ONLY + 0.4, ONLY + 0.9), LIGHT)]


# ── 分块缩放与离群值 ───────────────────────────────────────────────
class Block(World):
    lights = SOFT
    N = 32

    def __init__(self, s):
        c = s.c
        super().__init__(s, "block", s.end("levels") + 0.6, s.end("smaller") + 0.7)
        A, SH, MX, G32, BITS, NV, S16, WHY, OUT, ZERO, DM, D28, SM, PRICE, b = (
            c("share"), c("share", "共享一个缩放因子"), c("mx"), c("mx", "三十二个数一组"), c("mx", "四点二五"), c("nv"), c("nv", "十六个"),
            c("why"), c("why", "离群值"), c("why", "挤成零"), c("demo"), c("demo", "二十八个变成了零"), c("smaller"), c("smaller", "代价是"), self.b)
        self.cams = orbit(self.a, b, [SH, BITS, NV, OUT, D28, PRICE], dist=14.6, h=6.0, z=1.4)
        self.fstops = [(0, 16)]
        self.sfx = [(self.a, "whoosh", 0.16), (SH, "boom", 0.22), (G32, "scan", 0.1), (NV, "tick", 0.06), (OUT, "boom", 0.32), (ZERO, "sink", 0.3), (D28, "sink", 0.22), (PRICE, "tick", 0.06)]
        rnd = [((math.sin(12.9898 * (k + 1)) * 43758.5453) % 1.0) for k in range(self.N)]
        self.v = [0.15 + 0.85 * r for r in rnd]

    def build(self):
        self.bars = self.pool(self.N, (0.11, 0.3, 0.5), name="kb", line=0.004, notes=False)
        self.scale = self.pool(2, (1.0, 0.35, 0.16), name="ks", line=0.008, notes=False)

    def x(self, k):
        return (k - 15.5) * 0.27

    def update(self, t):
        c = self.s.c
        SH, G32, NV, S16, OUT, ZERO, SM = c("share", "共享一个缩放因子"), c("mx", "三十二个数一组"), c("nv"), c("nv", "十六个"), c("why", "离群值"), c("why", "挤成零"), c("smaller")
        split = ramp(t, S16 - 0.2, S16 + 0.4)                        # 一组 32 → 两组 16
        out = ramp(t, OUT - 0.1, OUT + 0.4)
        squash = ramp(t, ZERO - 0.3, ZERO + 0.5)
        heal = ramp(t, SM, SM + 0.8)                                 # 组变小：只牵连一小段
        for k, o in enumerate(self.bars):
            g = ease((t - self.a + 0.5 - 0.012 * k) / 0.7)
            hv = 0.25 + 2.0 * self.v[k]
            gap = (0.45 if k >= 16 else -0.0) * split
            if k == 5:
                hv = hv + (4.2 - hv) * out
                show(o, (self.x(k) - 0.2 * split, 0, hv * 0.5), (0.14 + 0.30 * out, 1, 0.0 if out > 0.3 else 1.0, 1 - g), scale=(1, 1, hv))
                continue
            dead = squash * (self.v[k] < 0.9) * (1.0 if k < 8 else (1 - heal))
            hv = hv * (1 - 0.94 * dead)
            show(o, (self.x(k) - 0.2 * split + gap, 0, hv * 0.5), (0.13 + 0.10 * (1 - dead) - 0.05 * dead, 1, 0.0 if dead > 0.5 else 1.0, 1 - g), scale=(1, 1, max(hv, 0.001)))
        for j, o in enumerate(self.scale):
            g = ease((t - SH + 0.3 - 0.1 * j) / 0.6) if j == 0 else split
            w = 1.0 if j == 0 else 1.0
            show(o, (-2.3 * split + j * 4.8 * split, -1.5, 0.3), (0.15 + 0.22 * ramp(t, SH, SH + 0.6), 1, 0.0, 1 - g), scale=(w, 1, 1))

    def tags(self, t):
        c = self.s.c
        SH, MX, G32, BITS, NV, S16, WHY, OUT, ZERO, DM, D28, SM, PRICE = (
            c("share", "共享一个缩放因子"), c("mx"), c("mx", "三十二个数一组"), c("mx", "四点二五"), c("nv"), c("nv", "十六个"),
            c("why"), c("why", "离群值"), c("why", "挤成零"), c("demo"), c("demo", "二十八个变成了零"), c("smaller"), c("smaller", "代价是"))
        head = (0, -1.5, -1.05)
        return [
            (0, -1.5, -0.3, T("一组共享一个缩放因子", "one shared scale per group"), -26, ramp(t, SH + 0.3, SH + 0.8) * (1 - ramp(t, OUT, OUT + 0.4)), LIGHT),
            (*head, T("MXFP4：32 个一组，4 + 8/32 = 4.25 bit", "MXFP4: groups of 32, 4 + 8/32 = 4.25 bit"), -28, ramp(t, G32 + 0.3, G32 + 0.8) * (1 - ramp(t, NV, NV + 0.4)), LIGHT),
            (*head, T("NVFP4：16 个一组，约 4.5 bit", "NVFP4: groups of 16, about 4.5 bit"), -28, ramp(t, S16 + 0.3, S16 + 0.8) * (1 - ramp(t, WHY, WHY + 0.4)), LIGHT),
            (*head, T("一个离群值撑大缩放，别的数被舍成 0", "one outlier stretches the scale; others round to 0"), -28, ramp(t, ZERO + 0.3, ZERO + 0.8) * (1 - ramp(t, D28 - 0.3, D28 + 0.2)), LIGHT),
            (*head, T(f"32 个一组：其余 31 个里 {R['outlier']['outlier_zeros']} 个变成 0", f"block of 32: {R['outlier']['outlier_zeros']} of the other 31 become 0"), -28, ramp(t, D28 + 0.3, D28 + 0.8) * (1 - ramp(t, SM, SM + 0.4)), LIGHT),
            (*head, T("组越小，牵连越少；缩放因子占的 bit 越多", "smaller groups: less damage, more bits on scales"), -28, ramp(t, PRICE + 0.3, PRICE + 0.8), LIGHT),
            (0, -1.5, -1.75, T("示意图", "illustration"), -19, ramp(t, OUT, OUT + 0.5), LIGHT)]


# ── FP8 分块缩放 ───────────────────────────────────────────────────
class Tile(World):
    lights = SOFT
    N = 8

    def __init__(self, s):
        c = s.c
        super().__init__(s, "tile", s.end("smaller") + 0.6, s.end("tiles") + 0.7)
        A, WT, EX, THIRD, NONE, b = c("v3"), c("v3", "权重按"), c("tiles"), c("tiles", "三分之一"), c("tiles", "几乎一个不丢"), self.b
        self.cams = orbit(self.a, b, [WT, EX, THIRD, NONE], dist=13.8, h=7.4, z=0.8)
        self.fstops = [(0, 16)]
        self.sfx = [(self.a, "whoosh", 0.16), (WT, "scan", 0.12), (THIRD, "sink", 0.3), (NONE, "boom", 0.3)]
        self.z = [r["zero"] for r in R["fp8_tile"]]

    def build(self):
        self.one = self.pool(self.N * self.N, (0.24, 0.24, 0.12), name="t1", line=0.004, notes=False)
        self.many = self.pool(self.N * self.N, (0.24, 0.24, 0.12), name="t2", line=0.004, notes=False)

    def update(self, t):
        c = self.s.c
        WT, EX, THIRD, NONE = c("v3", "权重按"), c("tiles"), c("tiles", "三分之一"), c("tiles", "几乎一个不丢")
        big = {10, 45}
        for pool, side, split in ((self.one, -1, 0.0), (self.many, 1, ramp(t, WT - 0.2, WT + 0.6))):
            for n, o in enumerate(pool):
                row, col = divmod(n, self.N)
                g = ease((t - self.a + 0.5 - 0.008 * n) / 0.7)
                gx, gy = (col // 4 - 0.5) * 0.45 * split, (row // 4 - 0.5) * 0.45 * split
                x, y = side * 3.3 + (col - 3.5) * 0.52 + gx, (3.5 - row) * 0.52 - gy
                lost = 0.0
                if side < 0 and n not in big:
                    lost = ramp(t, THIRD - 0.2, THIRD + 0.6) * (((n * 37) % 100) < 100 * self.z[0])
                hot = n in big
                hv = 0.5 + 2.2 * hot
                hv = hv * (1 - 0.8 * lost)
                lit = ramp(t, NONE - 0.2, NONE + 0.5) * (side > 0)
                show(o, (x, y, hv * 0.12), (0.10 + 0.22 * lit + 0.20 * hot - 0.05 * lost, 1, 0.0 if (hot or lost > 0.4) else 1.0, 1 - g), scale=(1, 1, hv))

    def tags(self, t):
        c = self.s.c
        WT, EX, THIRD, NONE = c("v3", "权重按"), c("tiles"), c("tiles", "三分之一"), c("tiles", "几乎一个不丢")
        return [
            (-3.3, 0, 3.0, T("整张矩阵一个缩放", "one scale for the matrix"), -27, ramp(t, self.a + 0.8, self.a + 1.3), LIGHT),
            (3.3, 0, 3.0, T("分块缩放", "scaling by tiles"), -27, ramp(t, WT + 0.3, WT + 0.8), LIGHT),
            (-3.3, -2.6, 0, T(f"{self.z[0]:.0%} 的小权重变成 0", f"{self.z[0]:.0%} of small weights become 0"), -27, ramp(t, THIRD + 0.3, THIRD + 0.8), LIGHT),
            (3.3, -2.6, 0, T(f"只有 {self.z[2]:.1%}（32×32 分块）", f"only {self.z[2]:.1%} (32×32 tiles)"), -27, ramp(t, NONE + 0.3, NONE + 0.8), LIGHT),
            (0, 0, 4.1, T("DeepSeek-V3：激活 1×128，权重 128×128（arXiv 2412.19437）", "DeepSeek-V3: activations 1×128, weights 128×128 (arXiv 2412.19437)"), -23, ramp(t, WT + 0.6, WT + 1.1) * (1 - ramp(t, EX, EX + 0.4)), LIGHT),
            (0, 0, 4.1, T("模拟，Notebook 第 3 节", "simulation, notebook section 3"), -23, ramp(t, EX + 0.3, EX + 0.8), LIGHT)]


# ── 量化感知训练 ───────────────────────────────────────────────────
class Qat(World):
    lights = SOFT

    def __init__(self, s):
        c = s.c
        super().__init__(s, "qat", s.end("tiles") + 0.6, s.end("acc") + 0.7)
        A, NEVER, MA, MASTER, ST, PASS, AC, DROP, BACK, b = c("ptq"), c("ptq", "没见过这种舍入误差"), c("master"), c("master", "主权重"), c("ste"), c("ste", "原样传回"), c("acc"), c("acc", "掉到九十一点九"), c("acc", "回到九十二点九"), self.b
        self.cams = orbit(self.a, b, [NEVER, MASTER, PASS, DROP, BACK], dist=14.0, h=5.6, z=1.7)
        self.fstops = [(0, 14)]
        self.sfx = [(self.a, "whoosh", 0.16), (NEVER, "sink", 0.22), (MASTER, "boom", 0.22), (PASS, "scan", 0.14), (DROP, "sink", 0.3), (BACK, "boom", 0.3)]
        q = R["qat"]
        self.acc = (q["full"], q["ptq"], q["qat"])

    def build(self):
        self.master = self.pool(5, (1.1, 0.45, 0.17), name="qm", line=0.009, notes=False)
        self.quant = self.pool(5, (1.1, 0.45, 0.17), name="qq", line=0.009, notes=False)
        self.fwd = self.pool(10, (0.12, 0.12, 0.12), name="qf", line=0.004, notes=False)
        self.bars = self.pool(3, (0.65, 0.5, 0.5), name="qb", line=0.009, notes=False)

    def hv(self, v):
        return 0.3 + 3.0 * (v - 0.90) / 0.045                        # 纵轴自 90% 起

    def update(self, t):
        c = self.s.c
        MA, MASTER, ST, PASS, AC, DROP, BACK = c("master"), c("master", "主权重"), c("ste"), c("ste", "原样传回"), c("acc"), c("acc", "掉到九十一点九"), c("acc", "回到九十二点九")
        away = ramp(t, AC - 0.4, AC + 0.2)
        for i in range(5):
            g = ease((t - self.a + 0.5 - 0.08 * i) / 0.7)
            show(self.master[i], (-3.0, 0, 0.25 + i * 0.52), (0.11 + 0.24 * ramp(t, MASTER, MASTER + 0.5), 1, 1.0, max(1 - g, away)))
            qg = ease((t - MA + 0.3 - 0.08 * i) / 0.6)
            show(self.quant[i], (1.6, 0, 0.25 + i * 0.52), (0.13 + 0.10 * ((i + int(t * 3)) % 2) * ramp(t, MA, MA + 0.5), 1, 0.0, max(1 - max(qg, 0.4 * g), away)))
        back = t > ST
        for k, o in enumerate(self.fwd):                             # 前向向右，反向向左
            g = ease((t - MASTER + 0.2 - 0.02 * k) / 0.5)
            u = (t * 0.5 + k / 10) % 1.0
            x = (1.6 - 4.6 * u) if back else (-3.0 + 4.6 * u)
            show(o, (x, -0.9, 3.1 if back else 2.9), (0.12 + 0.28 * math.sin(math.pi * u), 1, 1.0 if back else 0.0, max(1 - g, away, 1 - 4 * u * (1 - u))))
        for k, o in enumerate(self.bars):
            at = (AC + 0.3, DROP, BACK)[k]
            g = ease((t - at + 0.3) / 0.6)
            h = self.hv(self.acc[k])
            show(o, ((k - 1) * 2.2, 0, h * 0.5), (0.13 + 0.22 * ramp(t, at, at + 0.4), 1, 0.0 if k == 1 else 1.0, 1 - g), scale=(1, 1, h))

    def tags(self, t):
        c = self.s.c
        NEVER, MA, MASTER, ST, PASS, AC, DROP, BACK = c("ptq", "没见过这种舍入误差"), c("master"), c("master", "主权重"), c("ste"), c("ste", "原样传回"), c("acc"), c("acc", "掉到九十一点九"), c("acc", "回到九十二点九")
        off = 1 - ramp(t, AC - 0.4, AC)
        out = [
            (-3.0, 0, -0.45, T("高精度主权重", "high-precision master"), -26, ramp(t, MASTER + 0.3, MASTER + 0.8) * off, LIGHT),
            (1.6, 0, -0.45, T("量化后的值", "quantized values"), -26, ramp(t, MA + 0.6, MA + 1.1) * off, LIGHT),
            (0, 0, 4.2, T("训完才量化：没见过舍入误差", "quantize afterwards: the error is new to it"), -28, ramp(t, NEVER + 0.3, NEVER + 0.8) * (1 - ramp(t, MA, MA + 0.4)), LIGHT),
            (0, 0, 4.2, T("前向用量化值", "forward with quantized values"), -28, ramp(t, MASTER + 0.4, MASTER + 0.9) * (1 - ramp(t, ST, ST + 0.4)), LIGHT),
            (0, 0, 4.2, T("反向：梯度直通回主权重（STE）", "backward: straight through to the master (STE)"), -28, ramp(t, PASS + 0.3, PASS + 0.8) * off, LIGHT),
            (0, 0, 4.4, T("玩具分类器（纵轴自 90% 起）", "toy classifier (axis starts at 90%)"), -24, ramp(t, AC + 0.5, AC + 1.0), LIGHT)]
        for k, (nm, at) in enumerate(((T("全精度", "full"), AC + 0.3), (T("直接量化", "quantized"), DROP), (T("QAT 之后", "after QAT"), BACK))):
            out.append(((k - 1) * 2.2, 0, -0.45, nm, -25, ramp(t, at, at + 0.4), LIGHT))
            out.append(((k - 1) * 2.2, 0, self.hv(self.acc[k]) + 0.4, f"{self.acc[k]:.1%}", -28, ramp(t, at + 0.2, at + 0.6), LIGHT))
        return out


# ── FP4 → FP8 无损还原 ─────────────────────────────────────────────
class Trip(World):
    lights = SOFT

    def __init__(self, s):
        c = s.c
        super().__init__(s, "trip", s.end("acc") + 0.6, s.end("native") + 0.7)
        A, POST, TR, BACK8, EX, TWO, NA, NAT, b = c("post"), c("post", "后训练"), c("trick"), c("trick", "再还原成八位"), c("exact"), c("exact", "两个指数位"), c("native"), c("native", "原生的四位权重"), self.b
        self.cams = orbit(self.a, b, [POST, BACK8, TWO, NAT], dist=14.4, h=5.8, z=1.5)
        self.fstops = [(0, 14)]
        self.sfx = [(self.a, "whoosh", 0.16), (TR, "tick", 0.06), (BACK8, "scan", 0.14), (TWO, "boom", 0.3), (NAT, "boom", 0.26)]
        self.lim = R["lossless_log2"]

    def build(self):
        self.box = [self.pool(1, (1.0, 0.5, h), name=f"r{k}", line=0.010, notes=False)[0] for k, h in enumerate((1.5, 0.45, 0.8))]
        self.dots = self.pool(16, (0.13, 0.13, 0.13), name="rd", line=0.004, notes=False)

    def update(self, t):
        c = self.s.c
        TR, BACK8, EX, TWO, NA, NAT = c("trick"), c("trick", "再还原成八位"), c("exact"), c("exact", "两个指数位"), c("native"), c("native", "原生的四位权重")
        native = ramp(t, NAT - 0.3, NAT + 0.4)
        for k, (o, h) in enumerate(zip(self.box, (1.5, 0.45, 0.8))):
            at = (self.a, TR, BACK8)[k]
            g = max(ease((t - at + 0.4) / 0.7), 0.3 * ease((t - self.a + 0.5) / 0.8))
            lit = ramp(t, at, at + 0.5) * (1 - 0.8 * native * (k != 1)) + 0.6 * native * (k == 1)
            fade = max(1 - g, 0.7 * native * (k == 2))
            show(o, ((k - 1) * 3.8, 0, h), (0.11 + 0.26 * lit, 1, (1.0, 0.0, 1.0)[k], fade))
        for n, o in enumerate(self.dots):
            g = ease((t - TR + 0.2 - 0.02 * n) / 0.5) * (1 - 0.9 * native)
            u = (t * 0.35 + n / 16) % 1.0
            show(o, (-2.8 + 5.6 * u, -1.1, 0.9 + 0.25 * math.sin(6.28 * u * 2)), (0.12 + 0.24 * (0.3 < u < 0.7), 1, 0.0 if u < 0.5 else 1.0, 1 - g * min(1.0, 5 * u, 5 * (1 - u))))

    def tags(self, t):
        c = self.s.c
        POST, TR, BACK8, EX, TWO, NA, NAT = c("post", "后训练"), c("trick"), c("trick", "再还原成八位"), c("exact"), c("exact", "两个指数位"), c("native"), c("native", "原生的四位权重")
        return [
            (-3.8, 0, -0.45, T("FP32 主权重", "FP32 master"), -26, ramp(t, self.a + 0.7, self.a + 1.2), LIGHT),
            (0, 0, -0.45, "FP4", -28, ramp(t, TR + 0.3, TR + 0.8), LIGHT),
            (3.8, 0, -0.45, T("还原成 FP8 计算", "back to FP8 to compute"), -26, ramp(t, BACK8 + 0.3, BACK8 + 0.8) * (1 - ramp(t, NAT, NAT + 0.4)), LIGHT),
            (0, 0, 4.3, T("DeepSeek-V4：后训练阶段做 QAT", "DeepSeek-V4: QAT during post-training"), -28, ramp(t, POST + 0.3, POST + 0.8) * (1 - ramp(t, TR, TR + 0.4)), LIGHT),
            (0, 0, 4.3, T("FP8 训练框架一行不用改", "the FP8 training framework is unchanged"), -28, ramp(t, BACK8 + 0.4, BACK8 + 0.9) * (1 - ramp(t, EX, EX + 0.4)), LIGHT),
            (0, 0, 4.3, T(f"无损：缩放之比 ≤ 2^{self.lim} 时逐位一致（Notebook 第 4 节）", f"lossless: bit-exact while scale ratio ≤ 2^{self.lim} (notebook §4)"), -26, ramp(t, TWO + 0.3, TWO + 0.8) * (1 - ramp(t, NA, NA + 0.4)), LIGHT),
            (0, 0, 4.3, T("推理与 RL 采样：直接用原生 FP4", "inference and RL rollouts: native FP4"), -28, ramp(t, NAT + 0.3, NAT + 0.8), LIGHT)]


# ── 公开模型里用在哪 ───────────────────────────────────────────────
class Use(World):
    lights = SOFT

    def __init__(self, s):
        c = s.c
        super().__init__(s, "use", s.end("native") + 0.6, s.end("swa") + 0.7)
        A, BITS, CARD, V4, IDX, V41, HALF, SW, KEEP, b = c("oss"), c("oss", "四点二五"), c("oss", "八十 G B"), c("v4use"), c("v4use", "查索引"), c("v41"), c("v41", "几乎减半"), c("swa"), c("swa", "仍然保留八位"), self.b
        self.cams = orbit(self.a, b, [BITS, CARD, IDX, HALF, KEEP], dist=14.2, h=5.8, z=1.6)
        self.fstops = [(0, 14)]
        self.sfx = [(self.a, "whoosh", 0.16), (BITS, "tick", 0.06), (CARD, "boom", 0.3), (V4, "whoosh", 0.18), (IDX, "scan", 0.12), (HALF, "boom", 0.3), (KEEP, "tick", 0.07)]

    def build(self):
        self.w = self.pool(8, (1.5, 0.5, 0.16), name="uw", line=0.008, notes=False)
        self.card = self.pool(1, (2.0, 0.7, 0.08), name="uc", line=0.010, notes=False)[0]
        self.idx = self.pool(5, (0.4, 0.4, 0.4), name="ui", line=0.007, notes=False)
        self.kv = self.pool(16, (0.30, 0.4, 0.22), name="uk", line=0.006, notes=False)

    def update(self, t):
        c = self.s.c
        BITS, CARD, V4, IDX, V41, HALF, SW, KEEP = c("oss", "四点二五"), c("oss", "八十 G B"), c("v4use"), c("v4use", "查索引"), c("v41"), c("v41", "几乎减半"), c("swa"), c("swa", "仍然保留八位")
        away = ramp(t, V41 - 0.4, V41 + 0.2)
        shrink = ramp(t, BITS - 0.3, BITS + 0.6)
        for k, o in enumerate(self.w):                               # 专家权重：8 层 → 约一半
            g = ease((t - self.a + 0.5 - 0.05 * k) / 0.7)
            gone = shrink * (k >= 4)
            show(o, (-2.2, 0, 0.55 + k * 0.40), (0.12 + 0.24 * shrink * (k < 4), 1, 1.0 if shrink > 0.5 else 0.0, max(1 - g, gone, away)))
        g0 = ease((t - self.a + 0.5) / 0.8)
        show(self.card, (-2.2, 0, 0.1), (0.14 + 0.24 * ramp(t, CARD, CARD + 0.5), 1, 1.0, max(1 - g0, away)))
        for k, o in enumerate(self.idx):
            g = ease((t - IDX + 0.3 - 0.08 * k) / 0.5)
            show(o, (1.4 + k * 0.95, 0, 1.4), (0.13 + 0.28 * ramp(t, IDX + 0.08 * k, IDX + 0.4 + 0.08 * k), 1, 1.0, max(1 - g, away)))
        half = ramp(t, HALF - 0.4, HALF + 0.5)
        keep = ramp(t, KEEP - 0.3, KEEP + 0.4)
        for n, o in enumerate(self.kv):                              # 主缓存 12 块减半，滑动窗口 4 块不变
            main = n < 12
            k = n if main else n - 12
            g = ease((t - V41 + 0.3 - 0.03 * n) / 0.5)
            if main:
                sz = 1.0 - 0.47 * half
                show(o, (-4.2 + (k % 6) * 0.72, 0, 0.3 + (k // 6) * 0.7), (0.13 + 0.22 * half, 1, 1.0 if half > 0.5 else 0.0, 1 - g), scale=(1, 1, sz))
            else:
                show(o, (2.6 + k * 0.72, 0, 0.3), (0.11 + 0.26 * keep, 1, 0.0, 1 - g), scale=(1, 1, 1))

    def tags(self, t):
        c = self.s.c
        BITS, CARD, V4, IDX, V41, HALF, SW, KEEP = c("oss", "四点二五"), c("oss", "八十 G B"), c("v4use"), c("v4use", "查索引"), c("v41"), c("v41", "几乎减半"), c("swa"), c("swa", "仍然保留八位")
        off = 1 - ramp(t, V41 - 0.4, V41)
        return [
            (-2.2, 0, 2.7, T("gpt-oss：专家权重 MXFP4，4.25 bit", "gpt-oss: expert weights in MXFP4, 4.25 bit"), -27, ramp(t, BITS + 0.3, BITS + 0.8) * (1 - ramp(t, V4, V4 + 0.4)), LIGHT),
            (-2.2, 0, -0.5, T("一张 80 GB 的卡（120B）", "one 80 GB card (120B)"), -26, ramp(t, CARD + 0.3, CARD + 0.8) * off, LIGHT),
            (-2.2, 0, 2.7, T("DeepSeek-V4：专家权重 FP4", "DeepSeek-V4: expert weights in FP4"), -27, ramp(t, V4 + 0.4, V4 + 0.9) * off, LIGHT),
            (3.3, 0, 2.5, T("稀疏注意力的索引通路 FP4", "sparse-attention index path in FP4"), -26, ramp(t, IDX + 0.4, IDX + 0.9) * off, LIGHT),
            (-2.4, 0, 2.1, T("V4.1-Flash 主 KV cache：FP4", "V4.1-Flash main KV cache: FP4"), -27, ramp(t, V41 + 0.6, V41 + 1.1), LIGHT),
            (-2.4, 0, -0.5, T("比 FP8 几乎减半", "nearly half of FP8"), -26, ramp(t, HALF + 0.3, HALF + 0.8), LIGHT),
            (3.7, 0, 1.1, T("滑动窗口缓存：仍用 FP8", "sliding-window cache: stays FP8"), -26, ramp(t, KEEP + 0.3, KEEP + 0.8), LIGHT)]


# ── 软硬协同 ───────────────────────────────────────────────────────
class Co(World):
    lights = SOFT

    def __init__(self, s):
        c = s.c
        super().__init__(s, "co", s.end("swa") + 0.6, s.end("cache") + 0.7)
        A, HW, PK, F48, THIRD, SV, MOVE, CA, READ, b = c("co"), c("co", "跟着硬件走"), c("peak"), c("peak", "四位乘八位"), c("peak", "快三分之一"), c("save"), c("save", "显存和搬运"), c("cache"), c("cache", "读出来先还原"), self.b
        self.cams = orbit(self.a, b, [HW, F48, THIRD, MOVE, READ], dist=14.0, h=5.6, z=1.6)
        self.fstops = [(0, 14)]
        self.sfx = [(self.a, "whoosh", 0.16), (HW, "boom", 0.22), (F48, "tick", 0.06), (THIRD, "scan", 0.14), (MOVE, "boom", 0.28), (READ, "tick", 0.07)]

    def build(self):
        self.pk = self.pool(3, (0.65, 0.5, 0.5), name="cp", line=0.009, notes=False)
        self.store = self.pool(1, (1.0, 0.5, 0.5), name="cs", line=0.010, notes=False)[0]
        self.unit = self.pool(1, (1.0, 0.5, 1.0), name="cu", line=0.010, notes=False)[0]
        self.pkt = self.pool(8, (0.20, 0.20, 0.20), name="cd", line=0.005, notes=False)

    def update(self, t):
        c = self.s.c
        PK, F48, THIRD, SV, MOVE, CA, READ = c("peak"), c("peak", "四位乘八位"), c("peak", "快三分之一"), c("save"), c("save", "显存和搬运"), c("cache"), c("cache", "读出来先还原")
        away = ramp(t, SV - 0.4, SV + 0.2)
        for k, o in enumerate(self.pk):                              # 8×8、4×8 今天、4×8 未来
            at = (PK, F48, THIRD)[k]
            g = max(ease((t - at + 0.3) / 0.6), 0.35 * ease((t - self.a + 0.5 - 0.1 * k) / 0.7))
            h = (2.0, 2.0, 2.66)[k]
            show(o, ((k - 1) * 2.4, 0, h * 0.5), (0.11 + 0.24 * ramp(t, at, at + 0.4), 1, (0.0, 1.0, 1.0)[k], max(1 - g, away)), scale=(1, 1, h))
        sg = ease((t - SV + 0.3) / 0.6)
        show(self.store, (-3.4, 0, 1.0), (0.13 + 0.24 * ramp(t, MOVE, MOVE + 0.5), 1, 1.0, 1 - sg))
        show(self.unit, (3.4, 0, 1.0), (0.11 + 0.24 * ramp(t, READ, READ + 0.5), 1, 0.0, 1 - sg))
        for n, o in enumerate(self.pkt):
            g = ease((t - MOVE + 0.3 - 0.04 * n) / 0.5)
            u = (t * 0.4 + n / 8) % 1.0
            x = -2.2 + 4.4 * u
            grow = ramp(x, -0.3, 0.3) * ramp(t, CA, CA + 0.5)        # 读出时从 4 bit 还原成 8 bit
            show(o, (x, 0, 1.0), (0.15 + 0.20 * grow, 1, 0.0 if grow > 0.5 else 1.0, 1 - g * min(1.0, 6 * u, 6 * (1 - u))), scale=(1, 1, 0.8 + 1.0 * grow))

    def tags(self, t):
        c = self.s.c
        HW, PK, F48, THIRD, SV, MOVE, CA, READ = c("co", "跟着硬件走"), c("peak"), c("peak", "四位乘八位"), c("peak", "快三分之一"), c("save"), c("save", "显存和搬运"), c("cache"), c("cache", "读出来先还原")
        off = 1 - ramp(t, SV - 0.4, SV)
        return [
            (0, 0, 4.3, T("格式要跟着硬件走", "the format follows the hardware"), -30, ramp(t, HW + 0.2, HW + 0.7) * (1 - ramp(t, PK, PK + 0.4)), LIGHT),
            (-2.4, 0, -0.45, "FP8 × FP8", -26, ramp(t, PK + 0.3, PK + 0.8) * off, LIGHT),
            (0, 0, -0.45, T("FP4 × FP8（现在）", "FP4 × FP8 (today)"), -25, ramp(t, F48 + 0.3, F48 + 0.8) * off, LIGHT),
            (2.4, 0, -0.45, T("FP4 × FP8（未来）", "FP4 × FP8 (future)"), -25, ramp(t, THIRD + 0.3, THIRD + 0.8) * off, LIGHT),
            (0, 0, 4.3, T("峰值算力（DeepSeek-V4 报告）", "peak throughput (DeepSeek-V4 report)"), -26, ramp(t, F48 + 0.5, F48 + 1.0) * off, LIGHT),
            (-3.4, 0, -0.45, T("FP4 存储：省显存和搬运", "stored in FP4: less memory and traffic"), -25, ramp(t, MOVE + 0.3, MOVE + 0.8), LIGHT),
            (3.4, 0, -0.45, T("注意力计算", "attention"), -26, ramp(t, CA + 0.3, CA + 0.8), LIGHT),
            (0, 0, 2.6, T("读出来先还原，再算", "converted back on read, then used"), -28, ramp(t, READ + 0.3, READ + 0.8), LIGHT)]


# ── 小结 ───────────────────────────────────────────────────────────
class Recap(World):
    lights = SOFT

    def __init__(self, s):
        c = s.c
        super().__init__(s, "recap", s.end("cache") + 0.6, s.ref_total)
        R1, R2, R3, E, HAD, ERR, b = c("recap", "分块缩放"), c("recap", "适应舍入误差"), c("recap", "硬件支持什么"), c("exercise"), c("exercise", "Hadamard"), c("exercise", "误差会变成多少"), self.b
        end = s.end("exercise")
        self.cams = orbit(self.a, b, [R1, R2, R3, E, ERR], dist=14.6, h=5.6, z=1.4, start=-8.0)
        self.fstops = [(0, 14)]
        self.sfx = [(self.a, "whoosh", 0.14), (R1, "sink", 0.2), (R2, "boom", 0.25), (R3, "boom", 0.3), (E, "whoosh", 0.16), (HAD, "scan", 0.12), (end - 0.2, "whoosh", 0.2)]

    def build(self):
        self.blk = self.pool(8, (0.17, 0.35, 0.5), name="ra", line=0.006, notes=False)
        self.two = self.pool(6, (0.55, 0.45, 0.17), name="rb", line=0.008, notes=False)
        self.hw = self.pool(3, (0.55, 0.45, 0.5), name="rc", line=0.008, notes=False)

    def update(self, t):
        c = self.s.c
        R1, R2, R3, HAD = c("recap", "分块缩放"), c("recap", "适应舍入误差"), c("recap", "硬件支持什么"), c("exercise", "Hadamard")
        flat = ramp(t, HAD, HAD + 0.9)                               # 练习：离群值被摊开
        for k, o in enumerate(self.blk):
            g = ease((t - self.a + 0.5 - 0.04 * k) / 0.7)
            h = (0.8, 1.1, 0.6, 2.8, 0.9, 1.2, 0.7, 1.0)[k]
            h = h * (1 - flat) + 1.14 * flat
            show(o, (-4.8 + k * 0.40, 0, h * 0.5), (0.13 + 0.22 * ramp(t, R1 + 0.04 * k, R1 + 0.5 + 0.04 * k), 1, 0.0 if (k == 3 and flat < 0.5) else 1.0, 1 - g), scale=(1, 1, h))
        for k, o in enumerate(self.two):
            g = ease((t - self.a + 0.5 - 0.05 * k) / 0.7)
            col, row = divmod(k, 3)
            show(o, (-0.7 + col * 1.4, 0, 0.3 + row * 0.55), (0.12 + 0.24 * ramp(t, R2 + 0.1 * row, R2 + 0.5 + 0.1 * row), 1, 0.0 if col else 1.0, 1 - g))
        for k, o in enumerate(self.hw):
            g = ease((t - self.a + 0.5 - 0.08 * k) / 0.7)
            h = (1.2, 1.2, 1.8)[k]
            show(o, (3.4 + k * 1.3, 0, h * 0.5), (0.12 + 0.24 * ramp(t, R3 + 0.12 * k, R3 + 0.5 + 0.12 * k), 1, 1.0 if k else 0.0, 1 - g), scale=(1, 1, h))

    def tags(self, t):
        c = self.s.c
        R1, R2, R3, HAD = c("recap", "分块缩放"), c("recap", "适应舍入误差"), c("recap", "硬件支持什么"), c("exercise", "Hadamard")
        off = 1 - ramp(t, HAD - 0.4, HAD)
        return [
            (-3.4, 0, 3.6, T("分块缩放", "block scaling"), -27, ramp(t, R1 + 0.3, R1 + 0.8) * off, LIGHT),
            (0, 0, 3.0, T("量化感知训练", "quantization-aware training"), -27, ramp(t, R2 + 0.3, R2 + 0.8), LIGHT),
            (4.7, 0, 3.0, T("省什么看硬件", "hardware decides the saving"), -27, ramp(t, R3 + 0.3, R3 + 0.8), LIGHT),
            (-3.4, 0, 2.4, T("Hadamard 变换：离群值摊开", "Hadamard: spread the outlier"), -27, ramp(t, HAD + 0.6, HAD + 1.1), LIGHT)]


T = None


def film(lang):
    global T
    T = (lambda zh, en: zh) if lang == "zh" else (lambda zh, en: en)
    s = Story(EP, lang, LINES)
    c, e = s.c, s.end
    worlds = [Bits(s), Block(s), Tile(s), Qat(s), Trip(s), Use(s), Co(s), Recap(s)]
    end_card(worlds[-1], s.end("exercise"))
    B, M, G = "Semibold", "Medium", "Regular"
    cap = lambda text, at: (28, G, [(text, at)])
    X, Y = 0.06, 0.08
    big = lambda key, end, text, at, *more: (c(key), end, X, Y, LIGHT, [(72, B, [(text, at)]), *more])
    nxt = lambda key: c(key) - 0.05
    v4 = T("DeepSeek-V4 技术报告 §5.2.1", "DeepSeek-V4 report, section 5.2.1")
    texts = [
        (1.2, c("mem") - 0.5, 0.07, 0.36, INK, [(34, M, [(T("前沿模型拆解  ·  第十一集", "Frontier LLMs, Dissected  ·  Episode 11"), 1.4)]), (T(104, 90), B, [(T("低精度与", "Low Precision"), c("title", "低精度与软硬协同"))]), (T(104, 90), B, [(T("软硬协同", "and Co-Design"), c("title", "低精度与软硬协同") + 0.6)])]),
        (c("mem") + 1.4, nxt("years"), X, Y, INK, [(72, B, [(T("一个数，占几个 bit？", "How many bits per number?"), c("mem", "多少显存"))])]),
        big("years", nxt("levels"), T("16 → 8 → 4 bit", "16 → 8 → 4 bits"), c("years", "到了四位")),
        big("levels", e("levels") + 0.4, T("四位浮点，只有这几档", "Four bits give very few levels"), c("levels", "只有八个")),
        big("share", nxt("mx"), T("几个数共享一个缩放因子", "A group shares one scale"), c("share", "共享一个缩放因子")),
        big("mx", nxt("nv"), T("MXFP4：平均 4.25 bit", "MXFP4: 4.25 bits on average"), c("mx", "三十二个数一组"), cap(T("OCP Microscaling，arXiv 2310.10537", "OCP Microscaling, arXiv 2310.10537"), c("mx", "四点二五"))),
        big("nv", nxt("why"), T("NVFP4：组缩到 16 个", "NVFP4: groups of 16"), c("nv", "十六个"), cap("arXiv 2509.25149", c("nv", "十六个") + 0.6)),
        big("why", nxt("demo"), T("敌人是离群值", "The enemy is the outlier"), c("why", "离群值")),
        big("demo", nxt("smaller"), T("一个离群值，毁掉一组", "One outlier ruins a group"), c("demo", "二十八个变成了零"), cap(T("模拟，Notebook 第 2 节", "Simulation, notebook section 2"), c("demo", "二十八个变成了零") + 0.4)),
        big("smaller", e("smaller") + 0.4, T("组越小，代价是更多 bit", "Smaller groups cost more bits"), c("smaller", "代价是")),
        big("v3", nxt("tiles"), T("FP8 训练：按小块缩放", "FP8 training: scale by tiles"), c("v3", "权重按")),
        big("tiles", e("tiles") + 0.4, T("分块之后，小权重保住了", "Tiles keep the small weights"), c("tiles", "几乎一个不丢")),
        big("ptq", nxt("master"), T("训完再量化，模型没见过误差", "Quantize after training: an unseen error"), c("ptq", "没见过这种舍入误差")),
        big("master", nxt("ste"), T("量化感知训练（QAT）", "Quantization-aware training (QAT)"), c("master", "主权重")),
        big("ste", nxt("acc"), T("直通估计：梯度假装没舍入", "Straight-through estimator"), c("ste", "原样传回")),
        big("acc", e("acc") + 0.4, "93.9% → 91.9% → 92.9%", c("acc", "掉到九十一点九"), cap(T("玩具分类器，Notebook 第 5 节", "toy classifier, notebook section 5"), c("acc", "回到九十二点九"))),
        big("post", nxt("trick"), T("DeepSeek-V4：后训练做 QAT", "DeepSeek-V4: QAT in post-training"), c("post", "后训练"), cap(v4, c("post", "后训练") + 0.4)),
        big("trick", nxt("exact"), T("FP4 → 还原成 FP8 → 计算", "FP4 → back to FP8 → compute"), c("trick", "再还原成八位")),
        big("exact", nxt("native"), T("这一步无损", "That step is lossless"), c("exact", "两个指数位")),
        big("native", e("native") + 0.4, T("部署和采样用原生 FP4", "Deploy and sample in native FP4"), c("native", "原生的四位权重")),
        big("oss", nxt("v4use"), T("gpt-oss：专家权重 4.25 bit", "gpt-oss: experts at 4.25 bits"), c("oss", "四点二五"), cap(T("gpt-oss 模型卡，arXiv 2508.10925", "gpt-oss model card, arXiv 2508.10925"), c("oss", "八十 G B"))),
        big("v4use", nxt("v41"), T("DeepSeek-V4：权重与索引通路", "DeepSeek-V4: weights and index path"), c("v4use", "查索引")),
        big("v41", nxt("swa"), T("V4.1-Flash：主 KV cache 也用 FP4", "V4.1-Flash: main KV cache in FP4"), c("v41", "几乎减半"), cap("arXiv 2609.19969", c("v41", "几乎减半") + 0.4)),
        big("swa", e("swa") + 0.4, T("敏感的部分，留在 FP8", "The sensitive part stays in FP8"), c("swa", "仍然保留八位")),
        big("co", nxt("peak"), T("软硬协同", "Co-design"), c("co", "跟着硬件走")),
        big("peak", nxt("save"), T("今天的硬件：4×8 不比 8×8 快", "Today, 4×8 peaks no higher than 8×8"), c("peak", "四位乘八位"), cap(T("未来硬件理论上快 1/3（DeepSeek-V4 报告）", "in theory 1/3 faster on future hardware (DeepSeek-V4)"), c("peak", "快三分之一"))),
        big("save", nxt("cache"), T("省的主要是显存和搬运", "The saving is memory and movement"), c("save", "显存和搬运")),
        big("cache", e("cache") + 0.4, T("存四位，算之前还原", "Store in 4 bits, restore before use"), c("cache", "读出来先还原")),
        (c("recap"), nxt("exercise"), X, Y, LIGHT, [(56, B, [(T("分块缩放 ", "block scaling "), c("recap", "分块缩放")), (T("· 训练时适应 ", "· train for it "), c("recap", "适应舍入误差")), (T("· 看硬件", "· ask the hardware"), c("recap", "硬件支持什么"))])]),
        (c("exercise"), e("exercise") - 0.1, X, Y, LIGHT, [(60, B, [(T("练习：先做 Hadamard 变换", "Exercise: a Hadamard transform first"), c("exercise", "Hadamard"))]), (40, M, [(T("误差会变成多少？", "what does the error become?"), c("exercise", "误差会变成多少"))])]),
        (e("exercise") + 1.4, s.ref_total + 2, 0.07, 0.38, INK, [(34, M, [(T("下一集", "Next"), e("exercise") + 1.5)]), (T(100, 80), B, [(T("多教师", "Multi-Teacher"), e("exercise") + 1.7)]), (T(100, 80), B, [(T("在线蒸馏", "Distillation"), e("exercise") + 1.9)])]),
    ]
    return s, worlds, texts
