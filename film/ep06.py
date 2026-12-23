"""第 6 集《MoE 新形态》。贯穿全集的例子：一片专家格子——越来越多、越来越小、越来越难管。"""
import json
import math

import numpy as np

import stage as S
from stage import ease, ramp
from story import ROOT, Story
from world import INK, LIGHT, Tube, World, clamp, pop, show, end_card

EP = "ep06-moe-new-shapes"
R = json.loads((ROOT / EP / "results.json").read_text())
LINES = [
    ("title", "欢迎收看", 0.7, [("第六集", "This is episode"), ("MoE 新形态", "New Shapes")]),
    ("many", "去年的混合", 0.5, [("两百五十六个", "two hundred fifty six"), ("今年的 Kimi", "This year, Kimi")]),
    ("ratio", "专家在变多", 0.5, [("真正在变的", "What really changes"), ("从三十二", "From thirty two")]),
    ("why", "为什么要更稀疏", 0.5, [("装得下的知识", "hold more knowledge")]),
    ("cost", "可激活十六个", 1.1, [("贵的不是乘法", "The expensive part")]),
    ("latent", "K3 的办法", 0.5, [("又宽又贵", "that wide, expensive")]),
    ("shrink", "先把七千", 0.5, [("在这个潜空间", "run the experts in there")]),
    ("small", "单个专家从", 0.5, [("小了三点五倍", "three and a half")]),
    ("budget", "同样的搬运", 1.1, [("现在够激活七个", "Now you can afford")]),
    ("blow", "专家一多", 0.5, [("激活值会炸", "activations blow up")]),
    ("swiglu", "SwiGLU 是两个", 0.5, [("输出没有上界", "no upper bound"), ("最大能到九百", "it reaches nine hundred")]),
    ("fp8", "而现在的训练", 0.5, [("四百四十八", "four hundred forty eight"), ("可一次就够", "but one is enough")]),
    ("situ", "K3 换了一个", 0.5, [("两边各自封顶", "Each side is capped")]),
    ("keep", "封顶之后", 0.5, [("零点八五的相关性", "zero point eight five")]),
    ("clampc", "DeepSeek V4 用的", 1.1, [("直接把输入截在", "clamp the input")]),
    ("fair", "第三个问题最烦人", 0.5, [("怎么让它们不偏食", "how do you keep them")]),
    ("bias", "老办法是给每个", 0.5, [("每步走固定的", "a fixed small step")]),
    ("slow", "步子小了", 0.5, [("还拿着平均值的七倍", "still takes seven times")]),
    ("jitter", "步子大了", 0.5, [("可是一路在抖", "but it jitters")]),
    ("quant", "K3 不走固定", 0.5, [("分位数落在哪", "sits in the distribution"), ("一步把偏置", "in one shot")]),
    ("five", "到第五步", 1.1, [("只剩一点二倍", "one point two times")]),
    ("where", "可分位数是个", 0.5, [("每张只看得见", "only sees its own")]),
    ("hist", "办法是每张卡", 0.5, [("在桶里头找", "inside a bucket")]),
    ("err", "通信量从几十万", 1.1, [("小于一个桶的宽度", "smaller than one bucket")]),
    ("spike", "路由还会从另一个", 0.6, [("把训练带崩", "break training")]),
    ("jump", "参数一更新", 0.5, [("完全不同的专家", "completely different experts"), ("loss 就跳一下", "And the loss jumps")]),
    ("ahead", "DeepSeek 的做法", 0.5, [("上一步的参数", "the previous step's"), ("还是用新参数", "still uses the new")]),
    ("only", "这要多花两成", 0.5, [("才打开", "only when a spike")]),
    ("adam", "还有一个细节", 1.1, [("单独用 AdamW", "its own AdamW")]),
    ("eye", "最后一个问题只在", 0.5, [("长得太像了", "look too much alike")]),
    ("pile", "token 越像", 0.5, [("平均值的十六倍", "sixteen times the average")]),
    ("flip", "MiniMax M4 把这件事", 0.5, [("而是专家挑 token", "experts pick tokens")]),
    ("immune", "每个专家挑固定的", 0.5, [("负载上限就是定死的", "holds by definition"), ("完全免疫", "completely immune")]),
    ("drop", "代价出在另一头", 1.1, [("一个专家都没选中", "picked by nobody"), ("图像丢得起", "Images can afford")]),
    ("recap", "记住三件事", 0.6, [("瓶颈是搬运", "the bottleneck is traffic"), ("激活必须有上界", "must have an upper bound"), ("负载要一步拉平", "flattened in one shot")]),
    ("exercise", "给你留一道题", 3.8, [("桶数从两千", "Cut the histogram"), ("负载还能不能", "whether the load")]),
]
SOFT = (("key", (-9, -16, 17), (0, 0, 0), (9, 3), 2600, "#DDE6FF", 0.25), ("rim", (10, 22, 9), (0, 2, 0), (16, 1.6), 1500, "#9DB8FF", 0.0), ("kick", (-22, 8, 6), (0, 0, 1), (8, 1.2), 1100, "#FFC9A0", 0.0))
CONF = {d["name"]: d for d in R["conf"]}


# ── 开场：专家越来越多，越来越小 ───────────────────────────────────
class Many(World):
    dark_at_start = False
    lights = SOFT                                                    # 平板朝上，默认灯的高光会把格子打到纯白
    BIG, SML, SB, SS = 16, 64, 4, 8

    def __init__(self, s):
        c = s.c
        super().__init__(s, "many", 0.0, s.end("cost") + 0.7)
        A, N256, K3, RA, REAL, F32, WHY, KNOW, CO, MU, b = c("many"), c("many", "两百五十六个"), c("many", "今年的 Kimi"), c("ratio"), c("ratio", "真正在变的"), c("ratio", "从三十二"), c("why"), c("why", "装得下的知识"), c("cost"), c("cost", "贵的不是乘法"), self.b
        self.real = [(A - 0.2, A + 1.9, True)]
        self.cams = [
            (0.0, (0.0, -1.2, 25.0), (0.0, 0, 0), 40), (A - 0.3, (0.3, -1.4, 24.0), (0.3, 0, 0), 40), (A + 1.5, (-6.0, -11.0, 8.4), (-0.4, 0, 0.6), 34), (N256 + 1.0, (-2.4, -10.0, 7.0), (0.0, 0, 0.5), 34),
            (K3 + 1.0, (3.0, -12.8, 10.6), (0.4, 0, 0.5), 31), (RA + 0.8, (-0.8, -13.8, 11.8), (0, 0, 0.5), 31), (F32 + 1.0, (-4.2, -12.8, 9.8), (-0.6, 0, 0.6), 31),
            (WHY + 0.8, (1.8, -12.2, 8.8), (0.3, 0, 0.7), 31), (KNOW + 1.0, (-0.6, -13.4, 11.0), (0, 0, 0.8), 31), (CO + 0.8, (-5.0, -10.4, 5.4), (-0.4, 0, 1.4), 32), (MU + 1.0, (2.6, -11.2, 6.2), (0.3, 0, 1.6), 32), (b, (-1.4, -12.0, 7.4), (0, 0, 1.2), 32)]
        self.fstops = [(0, 30), (A + 1.2, 10), (RA, 15)]
        self.sfx = [*[(0.5 + 0.04 * k, "tick", 0.02) for k in range(0, 16, 2)], (A - 0.3, "whoosh", 0.18), (N256, "boom", 0.26), (K3, "whoosh", 0.24), *[(K3 + 0.3 + 0.02 * k, "tick", 0.012) for k in range(24)], (RA, "scan", 0.09), (F32, "boom", 0.3), (WHY, "whoosh", 0.14), (CO, "whoosh", 0.2), (MU, "sink", 0.26)]
        self.hot = (18, 27, 36, 45)
        if s.lang == "en":                                           # 英文片名更宽，网格要让开
            self.cams[:2] = [(0.0, (-2.4, -1.2, 27.5), (-2.4, 0, 0), 38), (A - 0.3, (-2.2, -1.4, 26.5), (-2.2, 0, 0), 38)]

    def place(self, i, n, pitch):
        k = int(math.sqrt(n))
        return ((i % k - (k - 1) / 2) * pitch, (i // k - (k - 1) / 2) * pitch)

    def build(self):
        self.big = self.pool(self.BIG, (0.72, 0.72, 0.15), name="eb", line=0.016)
        self.sml = self.pool(self.SML, (0.33, 0.33, 0.085), name="es", line=0.010)
        self.tok = self.pool(1, (0.26, 0.26, 0.26), name="tk", line=0.010, notes=False)[0]
        wire = S.glow_material("fetch", "#FFC08A", 2.0)
        self.wires = [Tube(self, [(*self.place(h, self.SML, 1.00), 0.4), (0, 0, 3.0)], 0.035, wire) for h in self.hot]

    def update(self, t):
        c = self.s.c
        A, N256, K3, RA, WHY, KNOW, CO, MU = c("many"), c("many", "两百五十六个"), c("many", "今年的 Kimi"), c("ratio"), c("why"), c("why", "装得下的知识"), c("cost"), c("cost", "贵的不是乘法")
        swap = ease((t - K3 + 0.1) / 0.9)
        for i, o in enumerate(self.big):
            g = ease((t - self.a + 0.5 - 0.05 * i) / 0.7)            # 开场第一帧就要有东西
            x, y = self.place(i, self.BIG, 1.98)
            on = (i in (5, 10)) * ramp(t, N256 - 0.1, N256 + 0.5)
            show(o, (x, y, 0.15 + 0.5 * on), (0.13 + 0.25 * on, 1, 0.0, max(1 - g, swap)))
        for i, o in enumerate(self.sml):
            g = ease((t - K3 + 0.1 - 0.012 * i) / 0.6)
            x, y = self.place(i, self.SML, 1.00)
            turn = int((t - WHY) * 1.1) if WHY < t < CO - 0.4 else 0
            lit = i in self.hot if t > CO - 0.4 else (i + 9 * turn) % self.SML in (3, 17, 38, 52)
            on = lit * ramp(t, K3 + 0.5, K3 + 1.0)
            rise = on * (0.45 + 0.35 * ramp(t, CO, CO + 0.6))
            show(o, (x, y, 0.085 + rise), (0.12 + 0.28 * on + 0.09 * ramp(t, KNOW, KNOW + 0.8) * math.sin(2.2 * t + i), 1, 1.0, 1 - g))
        up = ease((t - CO + 0.2) / 0.8)
        show(self.tok, (0, 0, 3.0 - 0.6 * (1 - up)), (0.2 + 0.3 * pop(t, MU, 0.6), 1, 0.0, 1 - up))
        for k, w in enumerate(self.wires):                           # 搬运：从十六个地方取参数
            w.set(ease((t - MU + 0.3 - 0.12 * k) / 0.6), 0.5 + 0.5 * math.sin(5.0 * t - 2.2 * k), 1 - up)

    def tags(self, t):
        c = self.s.c
        N256, K3, F32 = c("many", "两百五十六个"), c("many", "今年的 Kimi"), c("ratio", "从三十二")
        v3, k3 = CONF["DeepSeek-V3"], CONF["Kimi K3"]
        off = 1 - ramp(t, K3 - 0.5, K3 - 0.1)
        return [
            (0, 4.6, 0.6, T(f"{v3['experts']} 个专家 · 激活 {v3['active']}", f"{v3['experts']} experts · {v3['active']} active"), -34, ramp(t, N256 + 0.1, N256 + 0.6) * off, LIGHT),
            (0, 4.1, 0.6, T(f"{k3['experts']} 个专家 · 激活 {k3['active']}", f"{k3['experts']} experts · {k3['active']} active"), -34, ramp(t, K3 + 0.6, K3 + 1.1), LIGHT),
            (0, -4.4, 0.6, T(f"总数 ÷ 激活 = {k3['sparsity']:g}", f"total ÷ active = {k3['sparsity']:g}"), -40, ramp(t, F32 + 0.2, F32 + 0.7), LIGHT)]


# ── 潜空间专家：让“激活更多”变便宜 ─────────────────────────────────
class Latent(World):
    lights = SOFT

    def __init__(self, s):
        c = s.c
        super().__init__(s, "latent", s.end("cost") + 0.6, s.end("budget") + 0.7)
        A, WIDE, SH, IN, SM, RAT, BU, SEVEN, b = c("latent"), c("latent", "又宽又贵"), c("shrink"), c("shrink", "在这个潜空间"), c("small"), c("small", "小了三点五倍"), c("budget"), c("budget", "现在够激活七个"), self.b
        self.cams = [
            (self.a, (-10.0, -10.6, 5.0), (-1.6, 0, 0.9), 33), (WIDE + 0.7, (-2.0, -11.4, 4.2), (0, 0, 0.9), 33), (SH + 0.8, (3.0, -10.0, 5.6), (0.6, 0, 0.9), 33), (IN + 1.0, (-1.2, -9.0, 4.0), (0, 0, 0.9), 32),
            (SM + 0.8, (-4.4, -9.6, 3.4), (-0.8, 0, 0.8), 32), (RAT + 1.0, (2.2, -10.2, 4.6), (0.4, 0, 0.8), 32), (BU + 0.8, (0.0, -12.4, 7.2), (0, 0, 0.6), 31), (SEVEN + 1.0, (-2.0, -12.0, 6.4), (-0.3, 0, 0.6), 31), (b, (0.6, -12.6, 7.0), (0, 0, 0.6), 31)]
        self.fstops = [(0, 8), (BU, 15)]
        self.sfx = [(self.a, "whoosh", 0.16), (WIDE, "boom", 0.24), (SH, "sink", 0.3), (IN, "whoosh", 0.2), (SM, "tick", 0.06), (RAT, "boom", 0.28), (BU, "whoosh", 0.18), *[(SEVEN + 0.1 + 0.09 * k, "tick", 0.03) for k in range(7)], (SEVEN + 0.9, "boom", 0.3)]
        self.L = R["latent"]

    def build(self):
        self.stream = self.pool(1, (4.3, 0.60, 0.10), name="ls", line=0.014)[0]
        self.pipe = self.pool(1, (4.3, 0.60, 0.10), name="lp", line=0.014)[0]
        self.big = self.pool(2, (0.60, 0.60, 0.60), name="lb", line=0.014)
        self.small = self.pool(7, (0.395, 0.395, 0.395), name="lm", line=0.010)
        self.slot = self.pool(2, (2.9, 0.75, 0.06), name="lt", line=0.012, notes=False)
        self.fill = self.pool(9, (0.5, 0.62, 0.17), name="lf", line=0.010, notes=False)

    def update(self, t):
        c = self.s.c
        A, WIDE, SH, IN, SM, RAT, BU, SEVEN = c("latent"), c("latent", "又宽又贵"), c("shrink"), c("shrink", "在这个潜空间"), c("small"), c("small", "小了三点五倍"), c("budget"), c("budget", "现在够激活七个")
        born = ease((t - self.a + 0.5) / 0.8)
        squeeze = ease((t - SH + 0.1) / 1.1)
        gone = ramp(t, BU - 0.6, BU - 0.1)
        narrow = 1 - (1 - 1 / self.L["ratio"]) * squeeze
        show(self.stream, (0, 1.5, 0.10 - 0.9 * (1 - born)), (0.13 + 0.2 * ramp(t, WIDE, WIDE + 0.6), 1, 0.0, max(1 - born, gone)))
        show(self.pipe, (0, -1.3, 0.10 - 0.9 * (1 - born)), (0.12 + 0.26 * squeeze, 1, 1.0, max(1 - born, gone)), scale=(narrow, 1, 1))
        for k, o in enumerate(self.big):                             # 宽流上的大专家
            g = ease((t - self.a + 0.4 - 0.2 * k) / 0.7)
            show(o, ((k - 0.5) * 2.4, 1.5, 0.78), (0.15 + 0.22 * ramp(t, SM, SM + 0.5) * (k == 0), 1, 0.0, max(1 - g, gone)))
        for k, o in enumerate(self.small):                           # 潜空间里的小专家
            g = ease((t - IN + 0.2 - 0.07 * k) / 0.6)
            show(o, ((k - 3) * 1.02 * narrow, -1.3, 0.56), (0.14 + 0.26 * ramp(t, RAT, RAT + 0.5) * (k == 0) + 0.14 * math.sin(2.6 * t + k), 1, 1.0, max(1 - g, gone)))
        for r, o in enumerate(self.slot):                            # 同一条搬运预算
            g = ease((t - BU + 0.3 - 0.2 * r) / 0.7)
            show(o, (0, 1.4 - 2.8 * r, 0.06), (0.09, 1, float(r), 1 - g))
        for n, o in enumerate(self.fill):
            old = n < 2
            k, r = (n, 0) if old else (n - 2, 1)
            wide = 1.42 if old else 0.405
            g = ease((t - (BU if old else SEVEN) + 0.2 - (0.22 if old else 0.09) * k) / 0.6)
            x = (k - 0.5) * 2.9 if old else (k - 3) * 0.825
            show(o, (x, 1.4 - 2.8 * r, 0.30), (0.15 + 0.3 * (not old) * ramp(t, SEVEN + 0.3, SEVEN + 0.9), 1, float(r), 1 - g), scale=(wide, 1, 1))

    def tags(self, t):
        c = self.s.c
        SH, IN, SM, RAT, BU, SEVEN = c("shrink"), c("shrink", "在这个潜空间"), c("small"), c("small", "小了三点五倍"), c("budget"), c("budget", "现在够激活七个")
        L, off = self.L, 1 - ramp(t, BU - 0.6, BU - 0.2)
        return [
            (0, 2.6, 0.5, T(f"残差流 {L['d']} 维", f"residual stream, {L['d']}"), -32, ramp(t, SH + 0.1, SH + 0.6) * off, LIGHT),
            (0, -2.5, 0.5, T(f"潜空间 {L['ell']} 维", f"latent space, {L['ell']}"), -32, ramp(t, IN + 0.2, IN + 0.7) * off, LIGHT),
            (-1.2, 1.5, 1.9, "28 KB", -34, ramp(t, SM + 0.2, SM + 0.7) * off, LIGHT),
            (-3.0, -1.3, 1.5, "8 KB", -34, ramp(t, RAT + 0.2, RAT + 0.7) * off, LIGHT),
            (3.8, 1.4, 0.9, T(f"{L['budget_kb']:g} KB 预算 · {L['k_old']} 个", f"{L['budget_kb']:g} KB · {L['k_old']} experts"), "L28", ramp(t, BU + 0.4, BU + 0.9), LIGHT),
            (3.8, -1.4, 0.9, T(f"同样预算 · {L['k_new']:g} 个", f"same budget · {L['k_new']:g} experts"), "L28", ramp(t, SEVEN + 0.5, SEVEN + 1.0), LIGHT)]


# ── 激活值会炸：SwiGLU → SiTU-GLU ─────────────────────────────────
class Blow(World):
    lights = SOFT
    N = 28
    CAP, ROOF = 1.75, 2.75

    def __init__(self, s):
        c = s.c
        super().__init__(s, "blow", s.end("budget") + 0.6, s.end("clampc") + 0.7)
        A, BL, SW, NOB, N936, FP, F448, ONCE, SI, TWO, KE, CORR, CL, TEN, b = c("blow"), c("blow", "激活值会炸"), c("swiglu"), c("swiglu", "输出没有上界"), c("swiglu", "最大能到九百"), c("fp8"), c("fp8", "四百四十八"), c("fp8", "可一次就够"), c("situ"), c("situ", "两边各自封顶"), c("keep"), c("keep", "零点八五的相关性"), c("clampc"), c("clampc", "直接把输入截在"), self.b
        self.cams = [
            (self.a, (-9.0, -11.0, 3.2), (-1.2, 0, 1.2), 33), (BL + 0.8, (-1.0, -12.0, 3.6), (0, 0, 1.3), 33), (SW + 0.8, (3.2, -11.0, 3.0), (0.8, 0, 1.2), 33), (N936 + 0.8, (0.6, -13.4, 5.4), (0, 0, 2.2), 31),
            (FP + 0.8, (-3.0, -12.0, 3.8), (-0.4, 0, 1.6), 32), (ONCE + 1.0, (2.0, -11.0, 3.2), (0.4, 0, 1.4), 32), (SI + 0.8, (-2.0, -12.6, 4.2), (0, 0, 1.5), 32), (TWO + 1.0, (1.4, -11.6, 3.4), (0.3, 0, 1.3), 32),
            (KE + 0.8, (-3.6, -11.2, 3.0), (-0.5, 0, 1.2), 32), (CORR + 1.0, (0.4, -12.2, 3.6), (0, 0, 1.3), 32), (CL + 0.8, (2.8, -11.8, 3.2), (0.5, 0, 1.2), 32), (TEN + 1.0, (-1.2, -12.4, 3.6), (0, 0, 1.3), 32), (b, (0.2, -12.8, 3.8), (0, 0, 1.4), 32)]
        self.fstops = [(0, 8), (N936, 16), (SI, 9)]
        self.sfx = [(self.a, "whoosh", 0.16), *[(BL + 0.1 + 0.03 * k, "tick", 0.02) for k in range(14)], (SW, "whoosh", 0.18), (N936, "boom", 0.42), (FP, "scan", 0.1), (ONCE, "boom", 0.3), (SI, "sink", 0.3), (TWO, "boom", 0.24), (KE, "whoosh", 0.14), (CL, "sink", 0.26), (TEN, "boom", 0.26)]
        g = np.random.default_rng(6)
        v = np.abs(g.normal(size=self.N)) ** 2.6
        self.vals = (v / v.max() * 0.66).tolist()
        self.vals[17] = 0.78                                          # 那一个离群值
        self.glu = R["glu"]

    def build(self):
        self.bars = self.pool(self.N, (0.17, 0.46, 0.5), name="bb", line=0.010, notes=False)
        self.roof = self.pool(1, (5.4, 0.62, 0.025), name="br", line=0.008, notes=False)[0]
        self.lid = self.pool(1, (5.4, 0.62, 0.05), name="bl", line=0.010, notes=False)[0]
        self.jaws = self.pool(2, (0.13, 0.70, 1.9), name="bj", line=0.008, notes=False)

    def update(self, t):
        c = self.s.c
        BL, SW, NOB, N936, FP, F448, ONCE, SI, TWO, KE, CL, TEN = c("blow", "激活值会炸"), c("swiglu"), c("swiglu", "输出没有上界"), c("swiglu", "最大能到九百"), c("fp8"), c("fp8", "四百四十八"), c("fp8", "可一次就够"), c("situ"), c("situ", "两边各自封顶"), c("keep"), c("clampc"), c("clampc", "直接把输入截在")
        blowup = ease((t - N936 + 0.1) / 0.8)
        capped = ease((t - TWO + 0.1) / 0.9)                          # SiTU-GLU 封顶
        clamped = ease((t - TEN + 0.1) / 0.8)                         # V4：输入截断
        for i, o in enumerate(self.bars):
            g = ease((t - self.a + 0.4 - 0.025 * i) / 0.6)
            v = self.vals[i]
            h = 0.30 + 2.5 * v
            if i == 17:
                h += 5.4 * blowup * (1 - capped)
            h = min(h, self.CAP) * capped + h * (1 - capped)          # 相关性还在：高的还是高的
            h *= 1 - 0.18 * clamped
            over = (h > self.ROOF) * ramp(t, F448 - 0.1, F448 + 0.4) * (1 - capped)
            hue = 1.0 if t > TWO - 0.2 else 0.0
            show(o, ((i - (self.N - 1) / 2) * 0.38, 0, h * 0.5), (0.13 + 0.5 * over * (0.6 + 0.4 * math.sin(9 * t)) + 0.22 * (i == 17) * blowup * (1 - capped) + 0.12 * capped, 1, hue, 1 - g), scale=(1, 1, max(h / 1.0, 0.001)))
        rf = ramp(t, F448 - 0.3, F448 + 0.3) * (1 - ramp(t, SI, SI + 0.5))
        show(self.roof, (0, 0, self.ROOF), (0.14 + 0.3 * ramp(t, ONCE, ONCE + 0.5), 1, 0.0, 1 - rf))
        show(self.lid, (0, 0, self.CAP + 1.6 * (1 - capped)), (0.16, 1, 1.0, 1 - ease((t - TWO + 0.5) / 0.7)))
        for k, o in enumerate(self.jaws):
            g = ease((t - TEN + 0.2) / 0.7)
            show(o, ((k * 2 - 1) * (5.6 - 1.0 * g), 0, 1.0), (0.15, 1, 1.0, 1 - g))

    def tags(self, t):
        c = self.s.c
        N936, F448, TWO, CORR, TEN = c("swiglu", "最大能到九百"), c("fp8", "四百四十八"), c("situ", "两边各自封顶"), c("keep", "零点八五的相关性"), c("clampc", "直接把输入截在")
        g, off = self.glu, 1 - ramp(t, TWO - 0.2, TWO + 0.2)
        return [
            (-2.3, 0, 7.2, f"SwiGLU  {g['SwiGLU']['amax']:,.0f}", "L32", ramp(t, N936 + 0.2, N936 + 0.7) * off, LIGHT),
            (3.2, 0, self.ROOF + 0.38, T("FP8 上限 448", "FP8 ceiling, 448"), "R30", ramp(t, F448 + 0.1, F448 + 0.6) * off, LIGHT),
            (3.2, 0, self.CAP + 0.42, T(f"SiTU-GLU 上界 {g['SiTU-GLU']['amax']:.0f}", f"SiTU-GLU, max {g['SiTU-GLU']['amax']:.0f}"), "R30", ramp(t, TWO + 0.5, TWO + 1.0), LIGHT),
            (-3.4, 0, 1.0, T(f"与 SwiGLU 相关性 {g['SiTU-GLU']['corr']:.2f}", f"correlation {g['SiTU-GLU']['corr']:.2f}"), "L28", ramp(t, CORR + 0.2, CORR + 0.7) * (1 - ramp(t, TEN, TEN + 0.4)), LIGHT),
            (0, 0, -0.45, T("DeepSeek-V4：输入截在 ±10", "DeepSeek-V4: clamp input to ±10"), -28, ramp(t, TEN + 0.3, TEN + 0.8), LIGHT)]


# ── 近千个专家，一步拉平 ───────────────────────────────────────────
class Fair(World):
    lights = SOFT
    K = 8

    def __init__(self, s):
        c = s.c
        super().__init__(s, "fair", s.end("clampc") + 0.6, s.end("five") + 0.7)
        A, PICK, BI, STEP, SL, SEVEN, JI, SHAKE, QU, WHERE, ONE, FIVE, TWO, b = c("fair"), c("fair", "怎么让它们不偏食"), c("bias"), c("bias", "每步走固定的"), c("slow"), c("slow", "还拿着平均值的七倍"), c("jitter"), c("jitter", "可是一路在抖"), c("quant"), c("quant", "分位数落在哪"), c("quant", "一步把偏置"), c("five"), c("five", "只剩一点二倍"), self.b
        self.cams = [
            (self.a, (-9.4, -11.2, 7.4), (-1.0, 0, 1.0), 33), (PICK + 0.8, (-2.0, -12.4, 8.2), (0, 0, 1.2), 33), (BI + 0.8, (3.4, -11.8, 6.8), (0.8, 0, 0.9), 32), (STEP + 1.0, (0.4, -11.2, 6.2), (0, 0, 0.9), 32),
            (SL + 0.8, (-3.4, -12.0, 7.6), (-0.4, 0, 1.2), 32), (SEVEN + 1.0, (1.8, -12.6, 8.4), (0.4, 0, 1.3), 32), (JI + 0.8, (-1.0, -11.6, 6.6), (0, 0, 1.0), 32), (SHAKE + 1.0, (2.8, -12.2, 7.2), (0.6, 0, 1.1), 32),
            (QU + 0.8, (-2.6, -12.4, 8.4), (0, 0, 1.2), 31), (ONE + 1.0, (1.2, -11.4, 6.6), (0.3, 0, 1.1), 31), (FIVE + 0.8, (-1.6, -12.8, 8.0), (0, 0, 1.0), 31), (TWO + 1.0, (0.8, -13.2, 8.6), (0, 0, 1.0), 31), (b, (-0.6, -13.0, 8.2), (0, 0, 1.0), 31)]
        self.fstops = [(0, 9), (SEVEN, 16), (QU, 11)]
        self.sfx = [(self.a, "whoosh", 0.16), (PICK, "boom", 0.3), (BI, "tick", 0.05), *[(STEP + 0.1 + 0.07 * k, "tick", 0.018) for k in range(10)], (SL, "scan", 0.1), (SEVEN, "boom", 0.26), *[(JI + 0.1 + 0.11 * k, "tick", 0.03) for k in range(9)], (QU, "sink", 0.34), (ONE, "whoosh", 0.2), (FIVE, "boom", 0.34)]
        g = np.random.default_rng(13)
        base = 0.55 + 0.5 * g.random(self.K * self.K)
        self.base = (base / base.mean()).tolist()
        self.hot = 27
        self.curves = {k: R["balance"][k] for k in R["balance"]}

    def load(self, t, SL, JI, QU, FIVE):
        """最热专家的倍数：固定步长（慢）→ 固定步长（抖）→ 分位数（一步到位）"""
        peak = self.curves["fixed γ=0.001"][0]
        if t < SL - 0.2:
            return peak, 0.0
        if t < JI - 0.2:
            k = int(clamp((t - SL + 0.2) / max(JI - SL, 0.1)) * 59)
            return self.curves["fixed γ=0.001"][k], 0.0
        if t < QU - 0.2:
            k = int(clamp((t - JI + 0.2) / max(QU - JI, 0.1)) * 59)
            return self.curves["fixed γ=0.01"][k], 0.55
        k = int(clamp((t - QU + 0.2) / max(FIVE + 0.9 - QU, 0.1)) * 10)
        return self.curves["quantile"][min(k, 59)], 0.0

    def build(self):
        self.cells = self.pool(self.K * self.K, (0.33, 0.33, 0.5), name="fc", line=0.010, notes=False)
        self.pads = self.pool(self.K * self.K, (0.36, 0.36, 0.05), name="fp", line=0.006, notes=False)
        self.plane = self.pool(1, (4.6, 0.07, 0.04), name="fq", line=0.008, notes=False)[0]

    def update(self, t):
        c = self.s.c
        A, BI, STEP, SL, JI, QU, ONE, FIVE = c("fair"), c("bias"), c("bias", "每步走固定的"), c("slow"), c("jitter"), c("quant"), c("quant", "一步把偏置"), c("five")
        hot, shake = self.load(t, SL, JI, QU, FIVE)
        rest = max((self.K * self.K - hot) / (self.K * self.K - 1), 0.1)
        flat = ramp(t, ONE, FIVE + 0.6)
        for i, o in enumerate(self.cells):
            g = ease((t - self.a + 0.5 - 0.008 * i) / 0.7)
            v = hot if i == self.hot else self.base[i] * rest
            v += shake * 0.4 * math.sin(4.0 * t + 1.7 * i) * (1 if i == self.hot else 0.35)
            h = 0.22 + 0.28 * max(v, 0.05)
            x, y = (i % self.K - 3.5) * 1.10, (i // self.K - 3.5) * 1.10
            heat = 0.34 * clamp((v - 1.6) / 6.0) * (1 - flat)
            show(o, (x, y, h * 0.5), (0.12 + heat + 0.10 * flat, 1, 0.0 if t < QU - 0.2 else 1.0, 1 - g), scale=(1, 1, max(h, 0.001)))
            pg = ease((t - BI + 0.2 - 0.006 * i) / 0.6)
            bias = (-0.26 * clamp((v - 1.0) / 6.0) + 0.1) * ramp(t, STEP, STEP + 0.5)
            show(self.pads[i], (x, y, -0.06 + bias), (0.10 + 0.16 * (i == self.hot), 1, 1.0, 1 - pg))
        pl = ease((t - QU + 0.1) / 0.9)
        z = 3.4 - 2.6 * pl                                             # 目标负载线，落到位就停住
        show(self.plane, (0, -4.9, max(z, 0.22 + 0.28 * 1.0)), (0.17, 1, 1.0, 1 - pl))

    def tags(self, t):
        c = self.s.c
        SEVEN, SHAKE, QU, TWO = c("slow", "还拿着平均值的七倍"), c("jitter", "可是一路在抖"), c("quant", "分位数落在哪"), c("five", "只剩一点二倍")
        q, f1 = self.curves["quantile"], self.curves["fixed γ=0.001"]
        return [
            (-4.8, 3.6, 1.2, T(f"第 60 步还有 {f1[-1]:.1f}×", f"step 60: still {f1[-1]:.1f}×"), "L28", ramp(t, SEVEN + 0.2, SEVEN + 0.7) * (1 - ramp(t, SHAKE, SHAKE + 0.4)), LIGHT),
            (-4.8, 3.6, 1.2, T("追得上，可是在抖", "it catches up, but jitters"), "L28", ramp(t, SHAKE + 0.2, SHAKE + 0.7) * (1 - ramp(t, QU, QU + 0.4)), LIGHT),
            (4.8, -3.6, 1.0, T(f"分位数：第 5 步 {q[4]:.2f}×", f"quantile: {q[4]:.2f}× by step 5"), "R28", ramp(t, TWO + 0.2, TWO + 0.7), LIGHT)]


# ── 分位数怎么在几千张卡上算 ───────────────────────────────────────
class Hist(World):
    lights = SOFT
    CARDS, BINS = 24, 24

    def __init__(self, s):
        c = s.c
        super().__init__(s, "hist", s.end("five") + 0.6, s.end("err") + 0.7)
        A, OWN, HI, IN, ER, WID, b = c("where"), c("where", "每张只看得见"), c("hist"), c("hist", "在桶里头找"), c("err"), c("err", "小于一个桶的宽度"), self.b
        self.cams = [
            (self.a, (-9.0, -10.0, 7.6), (-0.8, 0, 0.6), 33), (OWN + 0.8, (2.6, -10.8, 6.4), (0.6, 0, 0.6), 33), (HI + 0.8, (-1.4, -11.6, 8.8), (0, 0, 0.8), 32), (IN + 1.0, (1.6, -9.4, 4.4), (0.4, 0, 1.0), 31),
            (ER + 0.8, (-2.8, -10.0, 5.0), (-0.4, 0, 1.0), 31), (WID + 1.0, (0.8, -8.6, 3.8), (0.2, 0, 1.0), 30), (b, (-0.8, -9.6, 4.6), (0, 0, 1.0), 31)]
        self.fstops = [(0, 10), (IN, 7)]
        self.sfx = [(self.a, "whoosh", 0.16), *[(OWN + 0.1 + 0.04 * k, "tick", 0.02) for k in range(12)], (HI, "whoosh", 0.22), *[(HI + 0.4 + 0.05 * k, "tick", 0.025) for k in range(12)], (IN, "sink", 0.3), (ER, "scan", 0.1), (WID, "boom", 0.3)]
        self.h = R["hist"]
        self.pick = 17
        self.shape = [math.exp(-((i - 11.5) / 5.4) ** 2) for i in range(self.BINS)]

    def build(self):
        self.cards = self.pool(self.CARDS, (0.30, 0.22, 0.09), name="hc", line=0.008, notes=False)
        self.bits = self.pool(self.CARDS, (0.11, 0.11, 0.3), name="hb", line=0.006, notes=False)
        self.bins = self.pool(self.BINS, (0.19, 0.5, 0.5), name="hh", line=0.008, notes=False)
        self.qline = self.pool(1, (0.035, 0.62, 0.9), name="hq", line=0.006, notes=False)[0]
        self.err = self.pool(1, (0.1, 0.1, 0.1), name="he", line=0.006, notes=False)[0]

    def update(self, t):
        c = self.s.c
        A, OWN, HI, IN, ER, WID = c("where"), c("where", "每张只看得见"), c("hist"), c("hist", "在桶里头找"), c("err"), c("err", "小于一个桶的宽度")
        fly = ease((t - HI + 0.2) / 1.2)
        shrink = ramp(t, IN - 0.4, IN + 0.4)
        for k, o in enumerate(self.cards):
            g = ease((t - self.a + 0.5 - 0.02 * k) / 0.7)
            ang = 2 * math.pi * k / self.CARDS
            rr = 5.6 - 1.4 * shrink
            show(o, (rr * math.cos(ang), rr * math.sin(ang), 0.09), (0.11 + 0.22 * ramp(t, OWN + 0.05 * k, OWN + 0.5 + 0.05 * k) * (1 - fly), 1, 0.0 if t < HI - 0.2 else 1.0, 1 - g), rot=(0, 0, ang))
            bg = ease((t - HI + 0.3 - 0.03 * k) / 0.5)
            f = ease((t - HI - 0.2 - 0.03 * k) / 0.9)
            x, y = rr * math.cos(ang) * (1 - f), rr * math.sin(ang) * (1 - f)
            show(self.bits[k], (x, y, 0.4 + 0.9 * f * (1 - f) * 4), (0.18, 1, 1.0, max(1 - bg, f)))
        for i, o in enumerate(self.bins):
            g = ease((t - HI + 0.1 - 0.03 * i) / 0.6)
            h = (0.18 + 1.9 * self.shape[i]) * fly
            on = (i == self.pick) * ramp(t, IN, IN + 0.5)
            show(o, ((i - (self.BINS - 1) / 2) * 0.42, 0, h * 0.5), (0.12 + 0.34 * on, 1, 1.0, 1 - g), scale=(1, 1, max(h, 0.001)))
        ql = ease((t - IN + 0.1) / 0.8)
        show(self.qline, ((self.pick - (self.BINS - 1) / 2) * 0.42 + 0.1, 0, 0.9), (0.2, 1, 1.0, 1 - ql))
        eg = ease((t - WID + 0.2) / 0.7)
        w = max(self.h["bins"]["2048"]["err"] / self.h["bins"]["64"]["width"], 0.06)
        show(self.err, ((self.pick - (self.BINS - 1) / 2) * 0.42 - 0.1, 0, 1.25), (0.22, 1, 0.0, 1 - eg), scale=(4.2 * w, 1, 0.18))

    def tags(self, t):
        c = self.s.c
        OWN, HI, IN, ER, WID = c("where", "每张只看得见"), c("hist"), c("hist", "在桶里头找"), c("err"), c("err", "小于一个桶的宽度")
        b64, b2k = self.h["bins"]["64"], self.h["bins"]["2048"]
        off = 1 - ramp(t, IN - 0.5, IN - 0.1)
        return [
            (0, 7.0, 0.8, T("几千张卡，各看一片", "thousands of cards, one slice each"), -32, ramp(t, OWN + 0.2, OWN + 0.7) * off, LIGHT),
            (0, -3.2, 0.8, T(f"{self.BINS} 个桶，加起来", f"{self.BINS} buckets, summed"), -30, ramp(t, HI + 0.6, HI + 1.1) * off, LIGHT),
            (1.4, 0, 1.3, T(f"分位数 {self.h['exact']:.2f}", f"quantile {self.h['exact']:.2f}"), "L30", ramp(t, IN + 0.3, IN + 0.8) * (1 - ramp(t, WID, WID + 0.4)), LIGHT),
            (1.4, 0, 2.7, T(f"误差 {b2k['err']:.3f} < 桶宽 {b64['width']:.2f}", f"error {b2k['err']:.3f} < bucket {b64['width']:.2f}"), "L28", ramp(t, WID + 0.3, WID + 0.8), LIGHT)]


# ── 路由把训练带崩：提前一步算索引 ─────────────────────────────────
class Ahead(World):
    lights = SOFT
    NC, NE = 44, 8

    def __init__(self, s):
        c = s.c
        super().__init__(s, "ahead", s.end("err") + 0.6, s.end("adam") + 0.7)
        A, BRK, JU, DIFF, LOSS, AH, PREV, NEW, ON, OPEN, AD, ADW, b = c("spike"), c("spike", "把训练带崩"), c("jump"), c("jump", "完全不同的专家"), c("jump", "loss 就跳一下"), c("ahead"), c("ahead", "上一步的参数"), c("ahead", "还是用新参数"), c("only"), c("only", "才打开"), c("adam"), c("adam", "单独用 AdamW"), self.b
        self.cams = [
            (self.a, (-10.0, -10.6, 4.4), (-1.4, 0, 1.2), 33), (BRK + 0.8, (-2.4, -11.4, 4.0), (0, 0, 1.3), 33), (JU + 0.8, (3.0, -10.4, 3.4), (0.8, 0, 1.4), 32), (DIFF + 1.0, (0.2, -9.6, 4.6), (0, 0, 1.8), 32),
            (LOSS + 1.0, (-3.2, -11.0, 4.2), (-0.6, 0, 1.6), 32), (AH + 0.8, (1.4, -12.0, 5.0), (0.2, 0, 1.4), 31), (PREV + 1.0, (-2.0, -10.0, 3.6), (-0.4, 0, 1.2), 31), (NEW + 1.0, (2.4, -10.8, 4.0), (0.5, 0, 1.3), 31),
            (ON + 0.8, (-1.0, -11.8, 4.6), (0, 0, 1.4), 31), (OPEN + 1.0, (1.8, -11.2, 4.2), (0.4, 0, 1.3), 31), (AD + 0.8, (-2.8, -11.6, 4.4), (-0.5, 0, 1.3), 31), (ADW + 1.0, (0.6, -12.0, 4.6), (0, 0, 1.4), 31), (b, (-0.8, -12.2, 4.6), (0, 0, 1.4), 31)]
        self.fstops = [(0, 9), (DIFF, 14), (AH, 10)]
        self.sfx = [(self.a, "whoosh", 0.16), *[(BRK + 0.1 + 0.025 * k, "tick", 0.015) for k in range(16)], (JU, "whoosh", 0.2), (DIFF, "boom", 0.3), (LOSS, "boom", 0.42), (AH, "sink", 0.28), (PREV, "tick", 0.06), (NEW, "whoosh", 0.18), (ON, "scan", 0.09), (OPEN, "boom", 0.24), (AD, "whoosh", 0.16), (ADW, "boom", 0.26)]
        self.spike = 0.60

    def curve(self, u, bump):
        """loss 随训练下降，路由一换就冒一个尖峰"""
        return 1.5 * math.exp(-2.1 * u) + 0.25 + bump * 1.6 * math.exp(-(((u - self.spike) / 0.075) ** 2))

    def build(self):
        self.pts = self.pool(self.NC, (0.085, 0.085, 0.085), name="ac", line=0.006, notes=False)
        self.exp = self.pool(self.NE, (0.30, 0.30, 0.22), name="ae", line=0.008, notes=False)
        self.theta = self.pool(2, (0.34, 0.34, 0.34), name="at", line=0.010, notes=False)
        self.lamp = self.pool(1, (0.16, 0.16, 0.16), name="al", line=0.006, notes=False)[0]
        self.router = self.pool(1, (0.34, 0.34, 0.18), name="ar", line=0.008, notes=False)[0]

    def update(self, t):
        c = self.s.c
        A, BRK, JU, DIFF, LOSS, AH, PREV, NEW, ON, OPEN, AD, ADW = c("spike"), c("spike", "把训练带崩"), c("jump"), c("jump", "完全不同的专家"), c("jump", "loss 就跳一下"), c("ahead"), c("ahead", "上一步的参数"), c("ahead", "还是用新参数"), c("only"), c("only", "才打开"), c("adam"), c("adam", "单独用 AdamW")
        bump = ramp(t, LOSS - 0.1, LOSS + 0.4) * (1 - ramp(t, NEW, NEW + 0.7))
        for i, o in enumerate(self.pts):
            g = ease((t - self.a + 0.5 - 0.02 * i) / 0.7)
            u = i / (self.NC - 1)
            near = math.exp(-(((u - self.spike) / 0.11) ** 2))
            show(o, ((u - 0.5) * 8.6, 0, 0.35 + 1.5 * self.curve(u, bump)), (0.13 + 0.40 * near * bump, 1, 0.0 if bump > 0.3 else 1.0, 1 - g))
        swapped = ramp(t, DIFF - 0.1, DIFF + 0.5) * (1 - ramp(t, NEW, NEW + 0.6))
        for k, o in enumerate(self.exp):
            g = ease((t - self.a + 0.5 - 0.05 * k) / 0.7)
            lit = (k in (1, 5)) * ramp(t, JU, JU + 0.4) * (1 - swapped) + (k in (3, 6)) * swapped
            show(o, ((k - (self.NE - 1) / 2) * 1.10, 1.6, 3.7), (0.11 + 0.34 * lit, 1, 0.0 if swapped > 0.4 else 1.0, 1 - g))
        for k, o in enumerate(self.theta):                            # θ(t-Δt) 取索引，θ(t) 做计算
            g = ease((t - AH + 0.3 - 0.2 * k) / 0.6)
            use = ramp(t, PREV, PREV + 0.5) if k == 0 else ramp(t, NEW, NEW + 0.5)
            show(o, ((k * 2 - 1) * 1.9, -2.6, 0.36), (0.12 + 0.3 * use, 1, float(1 - k), 1 - g))
        lg = ease((t - ON + 0.3) / 0.6)
        blink = ramp(t, OPEN, OPEN + 0.3)
        show(self.lamp, (4.8, -2.6, 0.4), (0.12 + 0.45 * blink * (0.5 + 0.5 * math.sin(7 * t)), 1, 0.0, 1 - lg))
        rg = ease((t - AD + 0.3) / 0.6)
        show(self.router, (-4.6, -2.6, 0.4 + 0.3 * ramp(t, ADW, ADW + 0.5)), (0.13 + 0.3 * ramp(t, ADW, ADW + 0.6), 1, 1.0, 1 - rg))

    def tags(self, t):
        c = self.s.c
        DIFF, LOSS, PREV, NEW, OPEN, ADW = c("jump", "完全不同的专家"), c("jump", "loss 就跳一下"), c("ahead", "上一步的参数"), c("ahead", "还是用新参数"), c("only", "才打开"), c("adam", "单独用 AdamW")
        off = 1 - ramp(t, PREV - 0.4, PREV - 0.1)
        return [
            (0, 1.6, 4.4, T("同一个 token，换了专家", "same token, different experts"), -30, ramp(t, DIFF + 0.2, DIFF + 0.7) * off, LIGHT),
            ((self.spike - 0.5) * 8.6, 0, 0.35 + 1.5 * self.curve(self.spike, 1.0) + 0.5, T("loss 尖峰", "loss spike"), -32, ramp(t, LOSS + 0.1, LOSS + 0.6) * off, LIGHT),
            (-1.9, -2.6, 1.0, T("θ(t−Δt)：只用来取索引", "θ(t−Δt): indices only"), -28, ramp(t, PREV + 0.2, PREV + 0.7) * (1 - ramp(t, ADW - 0.8, ADW - 0.3)), LIGHT),
            (1.9, -2.6, 1.0, T("θ(t)：真正的计算", "θ(t): the actual math"), -28, ramp(t, NEW + 0.2, NEW + 0.7) * (1 - ramp(t, ADW - 0.8, ADW - 0.3)), LIGHT),
            (4.8, -2.6, 1.0, T("+20% 开销，只在尖峰时开", "+20%, only during spikes"), "R26", ramp(t, OPEN + 0.3, OPEN + 0.8), LIGHT),
            (-4.6, -2.6, 1.2, T("路由器：单独用 AdamW", "router: its own AdamW"), "L26", ramp(t, ADW + 0.3, ADW + 0.8), LIGHT)]


# ── 视觉 token 扎堆：让专家来挑 ────────────────────────────────────
class Eye(World):
    lights = SOFT
    K, NE, STACK = 8, 12, 10

    def __init__(self, s):
        c = s.c
        super().__init__(s, "eye", s.end("adam") + 0.6, s.end("drop") + 0.7)
        A, ALIKE, PI, X16, FL, PICK, IM, DEF, FREE, DR, NONE, IMG, b = c("eye"), c("eye", "长得太像了"), c("pile"), c("pile", "平均值的十六倍"), c("flip"), c("flip", "而是专家挑 token"), c("immune"), c("immune", "负载上限就是定死的"), c("immune", "完全免疫"), c("drop"), c("drop", "一个专家都没选中"), c("drop", "图像丢得起"), self.b
        self.cams = [
            (self.a, (-9.6, -10.4, 4.6), (-1.2, 0, 1.6), 33), (ALIKE + 0.8, (-2.0, -9.4, 4.0), (0, 0, 1.6), 32), (PI + 0.8, (3.2, -10.6, 5.2), (0.8, 0, 2.0), 32), (X16 + 1.0, (0.4, -12.4, 7.0), (0, 0, 2.6), 31),
            (FL + 0.8, (-3.0, -10.6, 4.4), (-0.5, 0, 1.8), 31), (PICK + 1.0, (2.0, -9.8, 4.0), (0.4, 0, 1.7), 31), (IM + 0.8, (-1.2, -11.4, 5.4), (0, 0, 2.0), 31), (DEF + 1.0, (2.6, -11.0, 5.0), (0.5, 0, 1.9), 31),
            (DR + 0.8, (-2.2, -9.0, 3.4), (-0.4, 0, 1.5), 30), (NONE + 1.0, (1.0, -8.6, 3.0), (0.2, 0, 1.4), 30), (IMG + 1.0, (-0.6, -10.4, 4.4), (0, 0, 1.7), 31), (b, (0.4, -10.8, 4.6), (0, 0, 1.7), 31)]
        self.fstops = [(0, 9), (X16, 16), (DR, 7)]
        self.sfx = [(self.a, "whoosh", 0.16), *[(ALIKE + 0.1 + 0.02 * k, "tick", 0.012) for k in range(16)], (PI, "whoosh", 0.22), (X16, "boom", 0.4), (FL, "sink", 0.3), (PICK, "whoosh", 0.2), (IM, "boom", 0.24), (DEF, "tick", 0.06), (DR, "scan", 0.1), (NONE, "boom", 0.3)]
        self.hot, self.miss = 6, 29
        self.R = R["hot"]

    def build(self):
        self.patch = self.pool(self.K * self.K, (0.275, 0.015, 0.275), name="ep", line=0.008, notes=False)
        self.exp = self.pool(self.NE, (0.30, 0.30, 0.16), name="ee", line=0.008, notes=False)
        self.pile = self.pool(self.STACK, (0.26, 0.26, 0.13), name="es", line=0.006, notes=False)
        self.cap = self.pool(self.NE, (0.26, 0.26, 0.13), name="ec", line=0.006, notes=False)

    def update(self, t):
        c = self.s.c
        A, ALIKE, PI, X16, FL, PICK, IM, DEF, FREE, DR, NONE = c("eye"), c("eye", "长得太像了"), c("pile"), c("pile", "平均值的十六倍"), c("flip"), c("flip", "而是专家挑 token"), c("immune"), c("immune", "负载上限就是定死的"), c("immune", "完全免疫"), c("drop"), c("drop", "一个专家都没选中")
        flip = ease((t - PICK + 0.1) / 0.9)
        for i, o in enumerate(self.patch):
            g = ease((t - self.a + 0.5 - 0.008 * i) / 0.7)
            x, z = (i % self.K - 3.5) * 0.60, 4.25 - (i // self.K) * 0.60       # 整面墙都要在地平面以上
            same = 0.14 + 0.035 * math.sin(1.3 * i) + 0.02 * math.sin(0.4 * i * i)   # 相邻块长得太像
            dark = 0.88 * (i == self.miss) * ramp(t, NONE, NONE + 0.5)
            lift = 0.26 * ramp(t, PI, PI + 0.6) * (1 - flip) * math.exp(-(((i % self.K - 4) / 3.0) ** 2))
            show(o, (x, -lift + 0.42 * dark, z), (same * (1 - dark) + 0.20 * ramp(t, ALIKE, ALIKE + 0.6) * (1 - ramp(t, PI, PI + 0.4)), 1, 0.0 if t < PICK else 1.0, 1 - g))
        for k, o in enumerate(self.exp):
            g = ease((t - PI + 0.3 - 0.04 * k) / 0.6)
            lit = (k == self.hot) * (1 - flip) + flip * 0.55
            show(o, ((k - (self.NE - 1) / 2) * 0.72, -2.3, 0.26), (0.11 + 0.32 * lit, 1, 0.0 if flip < 0.4 else 1.0, 1 - g))
        for n, o in enumerate(self.pile):                              # token 选专家：全挤到一个上
            g = ease((t - X16 + 0.2 - 0.06 * n) / 0.5) * (1 - flip)
            show(o, ((self.hot - (self.NE - 1) / 2) * 0.72, -2.3, 0.70 + n * 0.30), (0.14 + 0.26 * (n > 6), 1, 0.0, 1 - g))
        for k, o in enumerate(self.cap):                               # 专家选 token：高度定死
            g = ease((t - DEF + 0.2 - 0.04 * k) / 0.5) * flip
            show(o, ((k - (self.NE - 1) / 2) * 0.72, -2.3, 0.68), (0.13, 1, 1.0, 1 - g))

    def tags(self, t):
        c = self.s.c
        X16, PICK, DEF, FREE, NONE, IMG = c("pile", "平均值的十六倍"), c("flip", "而是专家挑 token"), c("immune", "负载上限就是定死的"), c("immune", "完全免疫"), c("drop", "一个专家都没选中"), c("drop", "图像丢得起")
        hot9, off = self.R["0.9"], 1 - ramp(t, PICK - 0.3, PICK + 0.1)
        return [
            ((self.hot - (self.NE - 1) / 2) * 0.72, -2.3, 4.3, T(f"最热专家 {hot9['token_choice']:.0f}×", f"hottest expert, {hot9['token_choice']:.0f}×"), "L30", ramp(t, X16 + 0.2, X16 + 0.7) * off, LIGHT),
            (0, -2.3, 1.3, T("专家挑 token：上限定死", "expert choice: ceiling by definition"), -30, ramp(t, DEF + 0.3, DEF + 0.8) * (1 - ramp(t, NONE, NONE + 0.4)), LIGHT),
            (-3.8, -2.3, 1.1, T("对“token 像不像”免疫", "immune to how alike tokens are"), "R26", ramp(t, FREE + 0.3, FREE + 0.8) * (1 - ramp(t, NONE, NONE + 0.4)), LIGHT),
            ((self.miss % self.K - 3.5) * 0.60, 0, 4.25 - (self.miss // self.K) * 0.60 - 0.42, T(f"{hot9['dropped']:.1%} 没人选", f"{hot9['dropped']:.1%} picked by nobody"), -28, ramp(t, NONE + 0.3, NONE + 0.8), LIGHT)]


# ── 小结 ───────────────────────────────────────────────────────────
class Recap(World):
    lights = SOFT

    def __init__(self, s):
        c = s.c
        super().__init__(s, "recap", s.end("drop") + 0.6, s.ref_total)
        A, R1, R2, R3, E, BINS, SEE, b = c("recap"), c("recap", "瓶颈是搬运"), c("recap", "激活必须有上界"), c("recap", "负载要一步拉平"), c("exercise"), c("exercise", "桶数从两千"), c("exercise", "负载还能不能"), self.b
        end = s.end("exercise")
        self.cams = [
            (self.a, (-11.0, -11.0, 5.0), (-2.0, 0, 1.2), 32), (R1 + 0.6, (-4.2, -12.0, 5.4), (-0.4, 0, 1.2), 32), (R2 + 0.8, (1.0, -12.6, 5.0), (0.2, 0, 1.3), 32), (R3 + 0.8, (3.8, -12.0, 5.2), (0.6, 0, 1.2), 32),
            (E + 0.4, (-1.0, -13.6, 6.0), (0, 0, 1.3), 32), (BINS + 1.0, (-3.2, -12.6, 5.4), (-0.4, 0, 1.2), 32), (SEE + 1.0, (1.6, -13.0, 5.6), (0.2, 0, 1.2), 32), (end + 0.6, (0.0, -14.0, 6.0), (0, 0, 1.3), 32), (b, (-1.0, -14.6, 6.2), (0, 0, 1.3), 32)]
        self.fstops = [(0, 8), (E, 14)]
        self.sfx = [(self.a, "whoosh", 0.14), (R1, "sink", 0.2), (R2, "boom", 0.25), (R3, "boom", 0.3), (E, "whoosh", 0.16), (BINS, "tick", 0.05), (SEE, "boom", 0.3), (end - 0.2, "whoosh", 0.2)]
        self.end = end

    def build(self):
        self.many = self.pool(36, (0.26, 0.26, 0.09), name="rm", line=0.008, notes=False)
        self.bars = self.pool(10, (0.16, 0.16, 0.5), name="rb", line=0.008, notes=False)
        self.lid = self.pool(1, (2.0, 0.3, 0.05), name="rl", line=0.008, notes=False)[0]
        self.flat = self.pool(12, (0.22, 0.22, 0.4), name="rf", line=0.008, notes=False)

    def update(self, t):
        c = self.s.c
        A, R1, R2, R3, E, BINS, SEE = c("recap"), c("recap", "瓶颈是搬运"), c("recap", "激活必须有上界"), c("recap", "负载要一步拉平"), c("exercise"), c("exercise", "桶数从两千"), c("exercise", "负载还能不能")
        coarse = ramp(t, BINS, SEE + 0.8)                              # 练习：桶变粗，分位数就估不准
        for i, o in enumerate(self.many):
            g = ease((t - self.a + 0.5 - 0.015 * i) / 0.7)
            fade = ramp(t, R2 - 0.2, R2 + 0.4)
            x, y = (i % 6 - 2.5) * 0.66, (i // 6 - 2.5) * 0.66
            show(o, (x - 3.6, y, 0.09), (0.12 + 0.2 * ramp(t, R1, R1 + 0.6) * (i % 7 == 0), 1, 1.0, max(1 - g, 0.45 * fade)))
        for k, o in enumerate(self.bars):
            g = ease((t - R2 + 0.2 - 0.04 * k) / 0.6)
            h = 0.3 + 1.0 * (0.4 + 0.5 * math.sin(1.9 * k))
            h = min(h, 1.15)
            show(o, (-0.2 + (k - 4.5) * 0.36, 0, h * 0.5), (0.13, 1, 1.0, 1 - g), scale=(1, 1, max(h, 0.001)))
        show(self.lid, (-0.2, 0, 1.25), (0.16, 1, 1.0, 1 - ease((t - R2 + 0.1) / 0.8)))
        for k, o in enumerate(self.flat):
            g = ease((t - R3 + 0.2 - 0.03 * k) / 0.6)
            drift = coarse * 0.55 * math.sin(2.3 * t + 1.9 * k)        # 桶粗了，又开始偏食
            h = 0.5 + max(drift, -0.35)
            show(o, (3.9 + (k % 4 - 1.5) * 0.62, (k // 4 - 1) * 0.62, h * 0.5), (0.12 + 0.3 * clamp(drift), 1, 0.0 if coarse > 0.35 else 1.0, 1 - g), scale=(1, 1, max(h, 0.001)))

    def tags(self, t):
        return []


T = None


def film(lang):
    global T
    T = (lambda zh, en: zh) if lang == "zh" else (lambda zh, en: en)
    s = Story(EP, lang, LINES)
    c, e = s.c, s.end
    worlds = [Many(s), Latent(s), Blow(s), Fair(s), Hist(s), Ahead(s), Eye(s), Recap(s)]
    end_card(worlds[-1], s.end("exercise"))
    B, M, G = "Semibold", "Medium", "Regular"
    cap = lambda text, at: (28, G, [(text, at)])
    X, Y = 0.06, 0.08
    big = lambda key, end, *rows: (c(key), end, X, Y, LIGHT, list(rows))
    k3_src = T("Kimi K3 技术报告", "Kimi K3 technical report")
    v4_src = T("DeepSeek-V4 技术报告", "DeepSeek-V4 technical report")
    m4_src = T("MiniMax M4 技术报告", "MiniMax M4 technical report")
    nb = lambda n: T(f"模拟，Notebook 第 {n} 节", f"Simulation, notebook section {n}")
    texts = [
        (1.2, c("many") - 0.5, 0.07, 0.36, INK, [(34, M, [(T("前沿模型拆解  ·  第六集", "Frontier LLMs, Dissected  ·  Episode 6"), 1.4)]), (T(112, 92), B, [(T("MoE", "New Shapes"), c("title", "MoE 新形态"))]), (T(112, 92), B, [(T("新形态", "of MoE"), c("title", "MoE 新形态") + 0.6)])]),
        (c("many") + 1.0, c("ratio") - 0.05, X, Y, INK, [(72, B, [(T("256 个专家 → 896 个", "256 experts → 896"), c("many", "两百五十六个"))]), (40, M, [(T("激活 8 个 → 16 个", "8 active → 16"), c("many", "今年的 Kimi"))])]),
        big("ratio", c("why") - 0.05, (72, B, [(T("总数 ÷ 激活：32 → 56", "total ÷ active: 32 → 56"), c("ratio", "真正在变的"))]), cap(T("V3 32 · GLM-5 32 · Qwen 51 · K3 56（Notebook 第 1 节）", "V3 32 · GLM-5 32 · Qwen 51 · K3 56 (notebook section 1)"), c("ratio", "从三十二"))),
        big("why", c("cost") - 0.05, (72, B, [(T("同样算力，更多知识", "Same compute, more knowledge"), c("why", "装得下的知识"))])),
        big("cost", e("cost") + 0.4, (72, B, [(T("贵的不是算，是搬", "The cost is traffic, not math"), c("cost", "贵的不是乘法"))])),
        big("latent", c("shrink") - 0.05, (72, B, [(T("别在宽流上干活", "Don't work on the wide stream"), c("latent", "又宽又贵"))])),
        big("shrink", c("small") - 0.05, (72, B, [("7168 → 2048", c("shrink", "在这个潜空间"))]), cap(T("Kimi K3 的 Stable LatentMoE", "Stable LatentMoE, Kimi K3"), c("shrink") + 0.4)),
        big("small", c("budget") - 0.05, (72, B, [(T("单个专家 28 KB → 8 KB", "28 KB per expert → 8 KB"), c("small", "小了三点五倍"))]), cap(nb(2), c("small") + 0.4)),
        big("budget", e("budget") + 0.4, (72, B, [(T("同样预算：2 个 → 7 个", "Same budget: 2 experts → 7"), c("budget", "现在够激活七个"))])),
        big("blow", c("swiglu") - 0.05, (72, B, [(T("第二个问题：激活会炸", "Problem two: activations blow up"), c("blow", "激活值会炸"))])),
        big("swiglu", c("fp8") - 0.05, (72, B, [(T("SwiGLU 没有上界", "SwiGLU has no upper bound"), c("swiglu", "输出没有上界"))]), (40, M, [(T("模拟里最大 936", "936 at most, in simulation"), c("swiglu", "最大能到九百"))])),
        big("fp8", c("situ") - 0.05, (72, B, [(T("FP8 的上限是 448", "FP8 tops out at 448"), c("fp8", "四百四十八"))]), cap(T("百万分之几越界，一次就够（Notebook 第 3 节）", "A few per million go past it; one is enough (notebook section 3)"), c("fp8", "可一次就够"))),
        big("situ", c("keep") - 0.05, (72, B, [(T("SiTU-GLU：两边都封顶", "SiTU-GLU: both sides capped"), c("situ", "两边各自封顶"))]), cap(T(k3_src + "，β₁=4、β₂=25，上界 100", k3_src + ", β₁=4, β₂=25, bound 100"), c("situ") + 0.4)),
        big("keep", c("clampc") - 0.05, (72, B, [(T("封顶后相关性 0.85", "Still correlates at 0.85"), c("keep", "零点八五的相关性"))])),
        big("clampc", e("clampc") + 0.4, (72, B, [(T("V4 更省事：输入截 ±10", "V4, simpler: clamp input to ±10"), c("clampc", "直接把输入截在"))]), cap(T(v4_src, v4_src), c("clampc") + 0.4)),
        big("fair", c("bias") - 0.05, (72, B, [(T("896 个专家，怎么不偏食", "896 experts, no favorites?"), c("fair", "怎么让它们不偏食"))])),
        big("bias", c("slow") - 0.05, (72, B, [(T("老办法：每步挪一小点", "The old way: nudge each step"), c("bias", "每步走固定的"))])),
        big("slow", c("jitter") - 0.05, (72, B, [(T("步子小：60 步后还有 7.3×", "Small steps: 7.3× after 60"), c("slow", "还拿着平均值的七倍"))]), cap(nb(4), c("slow") + 0.4)),
        big("jitter", c("quant") - 0.05, (72, B, [(T("步子大：追得上，但在抖", "Big steps: catches up, jitters"), c("jitter", "可是一路在抖"))])),
        big("quant", c("five") - 0.05, (72, B, [(T("Quantile Balancing", "Quantile Balancing"), c("quant", "分位数落在哪"))]), (40, M, [(T("一步把偏置挪到位", "one step, straight to the target"), c("quant", "一步把偏置"))])),
        big("five", e("five") + 0.4, (72, B, [(T("第 5 步：1.23×", "By step five: 1.23×"), c("five", "只剩一点二倍"))]), cap(T(k3_src, k3_src), c("five") + 0.4)),
        big("where", c("hist") - 0.05, (72, B, [(T("分位数是全局的量", "A quantile is global"), c("where", "每张只看得见"))])),
        big("hist", c("err") - 0.05, (72, B, [(T("每张卡只报一个直方图", "Each card reports a histogram"), c("hist", "在桶里头找"))])),
        big("err", e("err") + 0.4, (72, B, [(T("误差 < 一个桶宽", "Error < one bucket"), c("err", "小于一个桶的宽度"))]), cap(T("64–2048 个桶，误差 0.113→0.004（Notebook 第 5 节）", "64–2048 buckets, error 0.113→0.004 (notebook section 5)"), c("err") + 0.4)),
        big("spike", c("jump") - 0.05, (72, B, [(T("路由也会带崩训练", "Routing breaks training too"), c("spike", "把训练带崩"))])),
        big("jump", c("ahead") - 0.05, (72, B, [(T("参数一动，专家就换了", "Parameters move, experts change"), c("jump", "完全不同的专家"))])),
        big("ahead", c("only") - 0.05, (72, B, [(T("Anticipatory Routing", "Anticipatory Routing"), c("ahead", "上一步的参数"))]), (40, M, [(T("索引用旧参数，计算用新参数", "old parameters index, new ones compute"), c("ahead", "还是用新参数"))])),
        big("only", c("adam") - 0.05, (72, B, [(T("+20% 开销，只在尖峰时开", "+20%, only during spikes"), c("only", "才打开"))]), cap(T(v4_src, v4_src), c("only") + 0.4)),
        big("adam", e("adam") + 0.4, (72, B, [(T("路由器单独用 AdamW", "The router gets its own AdamW"), c("adam", "单独用 AdamW"))]), cap(T("Qwen3.8-Next 技术报告", "Qwen3.8-Next technical report"), c("adam") + 0.4)),
        big("eye", c("pile") - 0.05, (72, B, [(T("相邻图像块长得太像", "Neighboring patches look alike"), c("eye", "长得太像了"))])),
        big("pile", c("flip") - 0.05, (72, B, [(T("最热的专家 16×", "The hottest expert: 16×"), c("pile", "平均值的十六倍"))]), cap(nb(7), c("pile") + 0.4)),
        big("flip", c("immune") - 0.05, (72, B, [(T("反过来：专家挑 token", "Flip it: experts pick tokens"), c("flip", "而是专家挑 token"))]), cap(T(m4_src, m4_src), c("flip") + 0.4)),
        big("immune", c("drop") - 0.05, (72, B, [(T("上限定死，且对相似免疫", "Ceiling fixed, immune to similarity"), c("immune", "负载上限就是定死的"))])),
        big("drop", e("drop") + 0.4, (72, B, [(T("代价：1.5% 的 token 没人选", "Cost: 1.5% of tokens unpicked"), c("drop", "一个专家都没选中"))]), cap(T("图像丢得起，文字丢不起", "Images can afford it, text cannot"), c("drop", "图像丢得起"))),
        big("recap", c("exercise") - 0.05, (60, B, [(T("更多更小，瓶颈在搬运 ", "More, smaller, traffic-bound "), c("recap", "瓶颈是搬运")), (T("· 激活要有上界 ", "· bound the activations "), c("recap", "激活必须有上界")), (T("· 一步拉平", "· flatten in one step"), c("recap", "负载要一步拉平"))])),
        big("exercise", e("exercise") - 0.1, (60, B, [(T("练习：桶数 2048 → 16", "Exercise: 2048 buckets → 16"), c("exercise", "桶数从两千"))]), (40, M, [(T("分位数偏多远？负载还平吗？", "How far does the quantile drift? Still flat?"), c("exercise", "负载还能不能"))])),
        (e("exercise") + 1.4, s.ref_total + 2, 0.07, 0.38, INK, [(34, M, [(T("下一集", "Next"), e("exercise") + 1.5)]), (T(100, 84), B, [(T("查表式", "Lookup-Table"), e("exercise") + 1.7)]), (T(100, 84), B, [(T("记忆", "Memory"), e("exercise") + 1.9)])]),
    ]
    return s, worlds, texts
