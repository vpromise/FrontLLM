"""番外《扩散语言模型》。一条线索：一整段空白，每一步同时填好几个位置——填多少、填哪里。"""
import json
import math

import stage as S
from stage import ease, ramp
from story import ROOT, Story
from world import INK, LIGHT, World, show, end_card

EP = "ep14-diffusion-lm"
R = json.loads((ROOT / EP / "results.json").read_text())
LINES = [
    ("title", "欢迎收看", 0.7, [("番外篇", "bonus episode"), ("扩散语言模型", "diffusion language models")]),
    ("ar", "前面十三集里的模型", 0.5, [("从左往右写", "left to right")]),
    ("idea", "扩散语言模型换了一种写法", 0.6, [("一整段空白", "whole stretch of blanks"), ("同时猜很多个位置", "guess many positions at once")]),
    ("toy", "我们用一个小玩具来看", 0.6, [("六个地名", "six place names"), ("精确算", "exact")]),
    ("llada", "人民大学和蚂蚁集团", 0.5, [("八十亿参数", "eight billion parameter")]),
    ("remask", "它每一步把所有空位一起猜一遍", 0.5, [("最有把握的几个", "most confident few"), ("重新盖回去", "masks the rest again")]),
    ("steps6", "六步之后", 0.7, [("全部填好了", "all twelve words")]),
    ("train", "训练时， 随机挑一个比例", 0.5, [("让模型去猜", "have the model guess")]),
    ("weight", "损失要乘上一除以", 0.6, [("上界", "upper bound")]),
    ("check", "用完美的预测器验证", 0.7, [("十点八", "ten point eight"), ("六点四", "six point four")]),
    ("fast", "扩散模型快", 0.5, [("好几个词", "several words")]),
    ("indep", "但被选中的位置", 0.6, [("各自独立地抽词", "draw their word independently"), ("New Diego", "New Diego")]),
    ("random", "随机挑位置", 0.6, [("七成二", "seventy two"), ("一成七", "only seventeen")]),
    ("conf", "改成最有把握的先填", 0.7, [("几乎全对", "almost always right"), ("首词", "first words")]),
    ("thresh", "英伟达和港大的一项加速工作", 0.5, [("超过阈值", "passes a threshold")]),
    ("dial", "阈值是个旋钮", 0.6, [("零点二", "zero point two"), ("零点一", "zero point one")]),
    ("theory", "原文的定理说", 0.6, [("结果一样", "same result")]),
    ("real", "真实文本里有大量几乎确定的词", 0.7, [("加速就来自这些位置", "that is where the speedup")]),
    ("cache", "纯扩散还有个麻烦", 0.5, [("整段都要重算", "recomputed every step"), ("用不上", "can't be used")]),
    ("block", "分块扩散的折中是", 0.6, [("块内并行", "parallel inside a block"), ("就能缓存", "can be cached")]),
    ("count", "粗略算一笔账", 0.6, [("将近二十万", "nearly two hundred thousand"), ("不到九千", "under nine thousand")]),
    ("fastx", "那项加速工作配上近似缓存", 0.7, [("二十七点六倍", "twenty seven point six")]),
    ("deployed", "已经上线的有", 0.5, [("Mercury", "Mercury"), ("Seed Diffusion", "Seed Diffusion")]),
    ("speeds", "Mercury 报告每秒", 0.7, [("不能直接比", "can't be compared")]),
    ("disagree", "这个方向还新", 0.5, [("并不一致", "don't agree")]),
    ("sampling", "有的发现纯扩散采样最好", 0.6, [("块之间保留从左往右", "keep left-to-right order")]),
    ("quality", "有的报告质量和自回归相当", 0.6, [("还不如自回归", "still trail them")]),
    ("drafter", "一个折中是第十集讲过的", 0.7, [("草稿器", "drafter"), ("输出不变", "output unchanged")]),
    ("recap", "记住三件事", 0.5, []),
    ("recap1", "扩散模型一步填很多个位置", 0.5, [("一除以 t", "one over t")]),
    ("recap2", "并行会撞车", 0.5, [("有把握的位置", "confident positions")]),
    ("recap3", "分块让缓存回来", 0.6, [("长度变得灵活", "length flexible")]),
    ("exercise", "给你留一道题", 3.8, [("不能相同", "same"), ("还管用吗", "still help")]),
]
SOFT = (("key", (-9, -16, 17), (0, 0, 0), (9, 3), 2600, "#DDE6FF", 0.25), ("rim", (10, 22, 9), (0, 2, 0), (16, 1.6), 1500, "#9DB8FF", 0.0), ("kick", (-22, 8, 6), (0, 0, 1), (8, 1.2), 1100, "#FFC9A0", 0.0))
SENT = "San Francisco Los Angeles San Diego San Diego San Francisco New Delhi".split()
ORDER = [(2, 8), (3, 6), (4, 10), (0, 11), (1, 7), (5, 9)]          # Notebook 第 1 节那次去噪：每一步填的两个位置


def path(keys):
    return [(t, (x, -d, h), (lx, 0, lz), f) for t, x, d, h, lx, lz, f in keys]


def orbit(a, b, marks, dist=14.0, h=5.8, z=1.6, start=-7.4):
    """按时刻表在左右两侧缓慢换机位"""
    xs = (-2.2, 2.2, -1.2, 1.4, -1.8, 1.0)
    keys = [(a, start, dist - 0.8, h - 0.4, -1.2, z - 0.1, 33)]
    keys += [(m + 0.9, xs[i % len(xs)], dist + 0.25 * i, h + 0.08 * i, xs[i % len(xs)] * 0.2, z, 31) for i, m in enumerate(marks)]
    keys.append((b, 0.0, dist + 0.25 * len(marks) + 0.3, h + 0.3, 0, z, 31))
    return path(keys)


def slot_x(i):
    """12 个词排成一行，每个地名两个词靠在一起"""
    return -5.6 + i * 0.86 + (i // 2) * 0.22


# ── 一整段空白，逐步填满 ────────────────────────────────────────────
class Row(World):
    lights = SOFT
    dark_at_start = False

    def __init__(self, s):
        c = s.c
        super().__init__(s, "row", 0.0, s.end("steps6") + 0.7)
        AR, IDEA, TOY, LL, RM, ST, b = c("ar"), c("idea"), c("toy"), c("llada"), c("remask"), c("steps6"), self.b
        self.real = [(AR - 0.2, AR + (3.2 if s.lang == "zh" else 2.6), True)]
        self.cams = path([(0.0, -3.6, 15.4, 6.4, -1.0, 1.0, 33), (AR - 0.3, -3.0, 14.6, 6.0, -0.6, 1.0, 32), (IDEA + 0.6, 1.4, 14.2, 5.6, 0.4, 1.0, 31),
                          (TOY + 0.8, -1.2, 13.8, 5.8, -0.2, 1.0, 31), (RM + 0.8, 1.6, 14.0, 5.6, 0.3, 1.0, 31), (b, 0.0, 14.6, 5.8, 0, 1.0, 31)])
        self.fstops = [(0, 16), (AR + 1.4, 20)]
        # 每个位置在“自回归”段、“扩散”段、“LLaDA 去噪”段里各自被填上的时刻
        a_end = c("idea") - 0.6
        self.t_ar = [AR + 0.8 + (a_end - AR - 0.8) * i / 12 for i in range(12)]
        rnd = [5, 9, 1, 7, 3, 11, 0, 8, 4, 10, 2, 6]
        i_end = c("toy") - 0.3
        self.t_idea = [0.0] * 12
        for k, i in enumerate(rnd):
            self.t_idea[i] = IDEA + 1.2 + (i_end - IDEA - 1.2) * (k // 3) / 4
        step0, step_end = RM + 0.6, s.end("steps6") - 0.4
        self.t_den = [0.0] * 12
        self.t_step = [step0 + (step_end - step0) * k / 6 for k in range(6)]
        for k, pair in enumerate(ORDER):
            for i in pair:
                self.t_den[i] = self.t_step[k]
        self.sfx = [(0.6, "whoosh", 0.18), (AR, "scan", 0.12), (IDEA, "whoosh", 0.16), *[(t, "tick", 0.04) for t in self.t_step], (ST, "boom", 0.28)]

    def build(self):
        self.slabs = self.pool(12, (0.38, 0.38, 0.30), name="rw", line=0.007, notes=False)

    def filled(self, t, i):
        """这个位置此刻填好了多少（0–1）：自回归段、扩散示意段、去噪段依次淡入淡出"""
        c = self.s.c
        IDEA, LL = c("idea"), c("llada")
        f_ar = ramp(t, self.t_ar[i], self.t_ar[i] + 0.3) * (1 - ramp(t, IDEA - 0.2, IDEA + 0.4))
        f_idea = ramp(t, self.t_idea[i], self.t_idea[i] + 0.3) * (1 - ramp(t, LL - 0.2, LL + 0.4))
        f_den = ramp(t, self.t_den[i], self.t_den[i] + 0.3)
        return max(f_ar, f_idea, f_den)

    def update(self, t):
        c = self.s.c
        AR, IDEA, LL, RM = c("ar"), c("idea"), c("llada"), c("remask")
        for i, o in enumerate(self.slabs):
            g = ease((t - AR + 0.9 - 0.03 * i) / 0.8)                      # 标题淡出后再长出来
            f = self.filled(t, i)
            guess = 0.10 * (0.5 + 0.5 * math.sin(9 * t + i)) * ramp(t, RM, RM + 0.4) * (1 - f)        # 每一步所有空位都在被猜
            show(o, (slot_x(i), 0, 0.30 + 0.25 * f), (0.08 + 0.30 * f + guess, 1, 1.0 if f > 0.5 else 0.0, 1 - g), scale=(1, 1, 1 + 0.6 * f))

    def tags(self, t):
        c = self.s.c
        AR, IDEA, TOY, LL, RM, ST = c("ar"), c("idea"), c("toy"), c("llada"), c("remask"), c("steps6")
        out = []
        for i in range(12):
            f = self.filled(t, i)
            out.append((slot_x(i), 0, 1.55, SENT[i], -20, f * ramp(t, AR + 0.5, AR + 1.0), LIGHT))
            out.append((slot_x(i), 0, 1.15, "[MASK]", -15, (1 - f) * ramp(t, IDEA + 0.6, IDEA + 1.1) * (1 - ramp(t, ST + 1.0, ST + 1.4)), LIGHT))
        out += [
            (0, 0, 3.0, T("自回归：一个一个，从左往右", "autoregressive: one at a time, left to right"), -27, ramp(t, AR + 0.4, AR + 0.9) * (1 - ramp(t, IDEA - 0.4, IDEA)), LIGHT),
            (0, 0, 3.0, T("扩散：每一步同时填好几个位置", "diffusion: several positions per step"), -27, ramp(t, IDEA + 0.8, IDEA + 1.3) * (1 - ramp(t, LL - 0.4, LL)), LIGHT),
            (0, 0, 3.0, T("每步猜所有空位，只留最有把握的", "guess every blank, keep the most confident"), -27, ramp(t, RM + 0.6, RM + 1.1), LIGHT)]
        for k, ts in enumerate(self.t_step):
            out.append((-5.6, 0, -0.6 - 0.0, T(f"第 {k + 1} 步", f"step {k + 1}"), -22, ramp(t, ts, ts + 0.2) * (1 - ramp(t, ts + 0.9, ts + 1.1) if k < 5 else 1), LIGHT))
        return out


# ── 训练目标：乘 1/t ────────────────────────────────────────────────
class Loss(World):
    lights = SOFT

    def __init__(self, s):
        c = s.c
        super().__init__(s, "loss", s.end("steps6") + 0.6, s.end("check") + 0.7)
        TR, W, CK, b = c("train"), c("weight"), c("check"), self.b
        self.cams = orbit(self.a, b, [TR, W, CK], dist=13.6, h=5.8, z=1.6)
        self.fstops = [(0, 16)]
        self.sfx = [(self.a, "whoosh", 0.16), (TR, "scan", 0.12), (W, "tick", 0.06), (CK, "boom", 0.28)]
        lo = R["loss"]
        self.vals = (lo["entropy"], lo["with_weight"], lo["without_weight"])

    def build(self):
        self.row = self.pool(12, (0.26, 0.3, 0.22), name="lr", line=0.006, notes=False)
        self.bars = self.pool(3, (0.6, 0.45, 0.5), name="lb", line=0.009, notes=False)

    def update(self, t):
        c = self.s.c
        TR, W, CK = c("train"), c("weight"), c("check")
        away = ramp(t, CK - 0.3, CK + 0.3)
        tt = 0.25 + 0.6 * (0.5 + 0.5 * math.sin(1.3 * (t - TR)))           # 掩码比例 t 在 0–1 间缓慢变化
        for i, o in enumerate(self.row):
            g = ease((t - self.a + 0.4 - 0.02 * i) / 0.6)
            masked = ((i * 7) % 12) / 12 < tt
            show(o, (-4.2 + i * 0.76, 0, 0.22), (0.10 + 0.22 * (not masked) * ramp(t, TR, TR + 0.5), 1, 0.0 if masked else 1.0, max(1 - g, away)))
        for k, o in enumerate(self.bars):
            at = CK + (0.2, 0.7, 1.6)[k]
            g = ease((t - at + 0.3) / 0.6)
            h = 0.32 * self.vals[k]
            show(o, ((k - 1) * 2.4, 0, h * 0.5), (0.12 + 0.26 * ramp(t, at, at + 0.4), 1, (1.0, 1.0, 0.0)[k], 1 - g), scale=(1, 1, h))

    def tags(self, t):
        c = self.s.c
        TR, W, CK = c("train"), c("weight"), c("check")
        names = (T("真实的熵", "true entropy"), T("带 1/t", "with 1/t"), T("去掉 1/t", "without 1/t"))
        out = [(0, 0, 1.5, T("随机比例 t 的词被盖住，模型去猜", "a random fraction t is masked; the model guesses"), -27, ramp(t, TR + 0.3, TR + 0.8) * (1 - ramp(t, CK - 0.3, CK)), LIGHT),
               (0, 0, 2.3, T("损失 × 1/t  →  负对数似然的上界", "loss × 1/t  →  an upper bound on the NLL"), -27, ramp(t, W + 0.4, W + 0.9) * (1 - ramp(t, CK - 0.3, CK)), LIGHT)]
        for k in range(3):
            at = CK + (0.2, 0.7, 1.6)[k]
            out.append(((k - 1) * 2.4, 0, -0.5, names[k], -24, ramp(t, at, at + 0.4), LIGHT))
            out.append(((k - 1) * 2.4, 0, 0.32 * self.vals[k] + 0.4, f"{self.vals[k]:.1f}", -26, ramp(t, at + 0.3, at + 0.7), LIGHT))
        out.append((0, 0, 4.4, T("完美预测器，玩具语言（Notebook 第 2 节）", "perfect predictor, toy language (notebook section 2)"), -22, ramp(t, CK + 0.6, CK + 1.1), LIGHT))
        return out


# ── 并行会撞车 ─────────────────────────────────────────────────────
class Collide(World):
    lights = SOFT

    def __init__(self, s):
        c = s.c
        super().__init__(s, "collide", s.end("check") + 0.6, s.end("conf") + 0.7)
        F, IN, ND, RA, CO, b = c("fast"), c("indep"), c("indep", "New Diego"), c("random"), c("conf"), self.b
        self.cams = orbit(self.a, b, [IN, ND, RA, CO], dist=14.0, h=5.8, z=1.5)
        self.fstops = [(0, 16)]
        self.sfx = [(self.a, "whoosh", 0.16), (IN, "scan", 0.12), (ND, "sink", 0.3), (RA, "tick", 0.06), (CO, "boom", 0.28)]
        cl = R["collision"]
        self.per = [12 // s for s in cl["steps"]]
        self.rand, self.conf = cl["random"], cl["confidence"]

    def build(self):
        self.pair = self.pool(2, (0.55, 0.4, 0.3), name="cp", line=0.009, notes=False)
        self.rb = self.pool(6, (0.3, 0.35, 0.5), name="cr", line=0.006, notes=False)
        self.cb = self.pool(6, (0.3, 0.35, 0.5), name="cc", line=0.006, notes=False)

    def update(self, t):
        c = self.s.c
        F, IN, ND, RA, CO = c("fast"), c("indep"), c("indep", "New Diego"), c("random"), c("conf")
        away = ramp(t, RA - 0.4, RA + 0.1)
        for j, o in enumerate(self.pair):
            g = ease((t - F - 0.3 - 0.1 * j) / 0.6)
            bad = ramp(t, ND - 0.2, ND + 0.4)
            show(o, ((j - 0.5) * 1.3, 0, 0.6 + 0.08 * math.sin(6 * t) * bad), (0.14 + 0.26 * bad, 1, 0.0 if bad > 0.5 else 1.0, max(1 - g, away)))
        for k in range(6):
            g = ease((t - RA + 0.3 - 0.08 * k) / 0.6)
            h = 0.25 + 2.8 * self.rand[k]
            show(self.rb[k], (-5.2 + k * 0.72, 0, h * 0.5), (0.12 + 0.24 * ramp(t, RA + 0.08 * k, RA + 0.5 + 0.08 * k), 1, 0.0, 1 - g), scale=(1, 1, h))
            g2 = ease((t - CO + 0.3 - 0.08 * k) / 0.6)
            h2 = 0.25 + 2.8 * self.conf[k]
            show(self.cb[k], (1.6 + k * 0.72, 0, h2 * 0.5), (0.12 + 0.24 * ramp(t, CO + 0.08 * k, CO + 0.5 + 0.08 * k), 1, 1.0, 1 - g2), scale=(1, 1, h2))

    def tags(self, t):
        c = self.s.c
        F, IN, ND, RA, CO = c("fast"), c("indep"), c("indep", "New Diego"), c("random"), c("conf")
        off = 1 - ramp(t, RA - 0.4, RA)
        out = [(-0.65, 0, 1.5, "New", -26, ramp(t, ND, ND + 0.4) * off, LIGHT), (0.65, 0, 1.5, "Diego", -26, ramp(t, ND + 0.1, ND + 0.5) * off, LIGHT),
               (0, 0, 2.4, T("两个位置各自独立地抽词", "each position draws its word independently"), -27, ramp(t, IN + 0.4, IN + 0.9) * off, LIGHT),
               (-3.4, 0, 3.7, T("随机挑位置", "random positions"), -25, ramp(t, RA + 0.3, RA + 0.8), LIGHT),
               (3.4, 0, 3.7, T("最有把握的先填", "most confident first"), -25, ramp(t, CO + 0.3, CO + 0.8), LIGHT),
               (0, 0, 4.4, T("合法句子的比例，按每步填几个词", "valid sentences, by words filled per step"), -23, ramp(t, RA + 0.6, RA + 1.1), LIGHT)]
        for k in range(6):
            out.append((-5.2 + k * 0.72, 0, -0.45, str(self.per[k]), -21, ramp(t, RA + 0.3, RA + 0.8), LIGHT))
            out.append((1.6 + k * 0.72, 0, -0.45, str(self.per[k]), -21, ramp(t, CO + 0.3, CO + 0.8), LIGHT))
            out.append((-5.2 + k * 0.72, 0, 0.25 + 2.8 * self.rand[k] + 0.35, f"{self.rand[k]:.0%}", -18, ramp(t, RA + 0.6 + 0.08 * k, RA + 1.0 + 0.08 * k), LIGHT))
            out.append((1.6 + k * 0.72, 0, 0.25 + 2.8 * self.conf[k] + 0.35, f"{self.conf[k]:.0%}", -18, ramp(t, CO + 0.6 + 0.08 * k, CO + 1.0 + 0.08 * k), LIGHT))
        return out


# ── 置信度阈值 ─────────────────────────────────────────────────────
class Thresh(World):
    lights = SOFT

    def __init__(self, s):
        c = s.c
        super().__init__(s, "thresh", s.end("conf") + 0.6, s.end("real") + 0.7)
        TH, DI, D2, D1, THE, RE, b = c("thresh"), c("dial"), c("dial", "零点二"), c("dial", "零点一"), c("theory"), c("real"), self.b
        self.cams = orbit(self.a, b, [TH, D2, D1, THE, RE], dist=13.8, h=5.6, z=1.6)
        self.fstops = [(0, 16)]
        self.sfx = [(self.a, "whoosh", 0.16), (TH, "tick", 0.06), (D2, "boom", 0.24), (D1, "sink", 0.28), (THE, "scan", 0.12), (RE, "tick", 0.06)]
        self.rows = R["threshold"]                                           # τ = 0.1, 0.2, 0.4, 0.5, 0.9

    def build(self):
        self.bars = self.pool(len(self.rows), (0.5, 0.4, 0.5), name="tb", line=0.008, notes=False)

    def at(self, k):
        c = self.s.c
        TH, D2, D1 = c("thresh"), c("dial", "零点二"), c("dial", "零点一")
        return (D1, D2, TH + 1.2, TH + 1.4, TH + 1.6)[k]

    def update(self, t):
        for k, o in enumerate(self.bars):
            r = self.rows[k]
            at = self.at(k)
            g = max(ease((t - at + 0.3) / 0.6), 0.3 * ease((t - self.a + 0.5 - 0.06 * k) / 0.7))
            h = 0.3 + 0.24 * r["steps"]
            show(o, (-3.6 + k * 1.8, 0, h * 0.5), (0.12 + 0.26 * ramp(t, at, at + 0.4), 1, 1.0 if r["valid"] > 0.99 else 0.0, 1 - g), scale=(1, 1, h))

    def tags(self, t):
        c = self.s.c
        TH, THE, RE = c("thresh"), c("theory"), c("real")
        out = [(0, 0, 4.4, T("每一步：置信度 > τ 的位置全部填上", "each step: fill every position with confidence > τ"), -26, ramp(t, TH + 0.4, TH + 0.9) * (1 - ramp(t, THE, THE + 0.4)), LIGHT),
               (0, 0, 4.4, T("都足够有把握时，并行 = 逐个（原文定理 1）", "when all are confident enough, parallel = one at a time (Theorem 1)"), -25, ramp(t, THE + 0.4, THE + 0.9) * (1 - ramp(t, RE, RE + 0.4)), LIGHT),
               (0, 0, 4.4, T("真实文本：大量几乎确定的词", "real text: many nearly certain tokens"), -26, ramp(t, RE + 0.4, RE + 0.9), LIGHT)]
        for k, r in enumerate(self.rows):
            at = self.at(k)
            out.append((-3.6 + k * 1.8, 0, -0.5, f"τ={r['tau']:g}", -23, ramp(t, at, at + 0.4), LIGHT))
            n = f"{r['steps']:.1f}".rstrip("0").rstrip(".")
            out.append((-3.6 + k * 1.8, 0, 0.3 + 0.24 * r["steps"] + 0.4, T(f"{n} 步", f"{n} steps"), -21, ramp(t, at + 0.3, at + 0.7), LIGHT))
            if r["valid"] < 0.5:
                out.append((-3.6 + k * 1.8, 0, 0.3 + 0.24 * r["steps"] + 0.9, T("几乎全错", "nearly all wrong"), -21, ramp(t, at + 0.5, at + 0.9), LIGHT))
        return out


# ── 分块扩散与缓存 ─────────────────────────────────────────────────
class Block(World):
    lights = SOFT
    NB, BS = 6, 4

    def __init__(self, s):
        c = s.c
        super().__init__(s, "block", s.end("real") + 0.6, s.end("fastx") + 0.7)
        CA, RC, BL, CN, FX, b = c("cache"), c("cache", "整段都要重算"), c("block"), c("count"), c("fastx"), self.b
        self.cams = orbit(self.a, b, [RC, BL, CN, FX], dist=14.2, h=5.8, z=1.4)
        self.fstops = [(0, 16)]
        self.sfx = [(self.a, "whoosh", 0.16), (RC, "scan", 0.14), (BL, "tick", 0.06), (CN, "boom", 0.28), (FX, "tick", 0.06)]
        cost = R["cost"]["1"]
        self.full, self.blk = cost["full"]["tokens"], cost["block"]["tokens"]

    def build(self):
        self.cells = self.pool(self.NB * self.BS, (0.18, 0.32, 0.24), name="bc", line=0.006, notes=False)
        self.bars = self.pool(2, (0.6, 0.45, 0.5), name="bb", line=0.009, notes=False)

    def x(self, n):
        blk, j = divmod(n, self.BS)
        return -5.4 + blk * 1.95 + j * 0.44

    def update(self, t):
        c = self.s.c
        CA, RC, BL, CN = c("cache"), c("cache", "整段都要重算"), c("block"), c("count")
        away = ramp(t, CN - 0.3, CN + 0.3)
        span = max(CN - BL - 0.8, 1.0)
        for n, o in enumerate(self.cells):
            blk = n // self.BS
            g = ease((t - self.a + 0.4 - 0.015 * n) / 0.6)
            redo = (0.5 + 0.5 * math.sin(10 * t + n)) * ramp(t, RC, RC + 0.4) * (1 - ramp(t, BL - 0.3, BL))   # 纯扩散：整段每一步都在重算
            done = ramp(t, BL + 0.6 + span * blk / self.NB, BL + 0.9 + span * blk / self.NB)
            show(o, (self.x(n), 0, 0.24 + 0.2 * done), (0.08 + 0.22 * redo + 0.26 * done, 1, 1.0 if done > 0.5 else 0.0, max(1 - g, away)), scale=(1, 1, 1 + 0.6 * done))
        for k, o in enumerate(self.bars):
            at = CN + (0.3, 1.1)[k]
            g = ease((t - at + 0.3) / 0.6)
            h = 0.2 + 3.4 * (self.full, self.blk)[k] / self.full
            show(o, ((k - 0.5) * 3.0, 0, h * 0.5), (0.12 + 0.26 * ramp(t, at, at + 0.4), 1, (0.0, 1.0)[k], 1 - g), scale=(1, 1, h))

    def tags(self, t):
        c = self.s.c
        CA, RC, BL, CN, FX = c("cache"), c("cache", "整段都要重算"), c("block"), c("count"), c("fastx")
        off = 1 - ramp(t, CN - 0.3, CN)
        out = [(0, 0, 1.6, T("双向注意力：每一步整段重算", "bidirectional: everything recomputed every step"), -26, ramp(t, RC + 0.3, RC + 0.8) * (1 - ramp(t, BL, BL + 0.4)), LIGHT),
               (0, 0, 1.6, T("块之间从左往右，块内并行；写完的块进缓存", "left to right between blocks, parallel inside; finished blocks cached"), -25, ramp(t, BL + 0.4, BL + 0.9) * off, LIGHT)]
        for k, (nm, v) in enumerate(((T("纯扩散", "pure diffusion"), self.full), (T("分块扩散", "block diffusion"), self.blk))):
            at = CN + (0.3, 1.1)[k]
            out.append(((k - 0.5) * 3.0, 0, -0.5, nm, -24, ramp(t, at, at + 0.4), LIGHT))
            out.append(((k - 0.5) * 3.0, 0, 0.2 + 3.4 * v / self.full + 0.4, f"{v:,}", -24, ramp(t, at + 0.3, at + 0.7), LIGHT))
        out.append((0, 0, 4.5, T("网络要处理的 token 数（计数模型，不是实测）", "tokens the network processes (a count, not a measurement)"), -22, ramp(t, CN + 0.5, CN + 1.0), LIGHT))
        return out


# ── 已上线 · 说法不一 ──────────────────────────────────────────────
class Field(World):
    lights = SOFT

    def __init__(self, s):
        c = s.c
        super().__init__(s, "field", s.end("fastx") + 0.6, s.end("drafter") + 0.7)
        DP, SP, DG, SA, QU, DR, b = c("deployed"), c("speeds"), c("disagree"), c("sampling"), c("quality"), c("drafter"), self.b
        self.cams = orbit(self.a, b, [DP, SP, SA, QU, DR], dist=14.4, h=5.8, z=1.5)
        self.fstops = [(0, 14)]
        self.sfx = [(self.a, "whoosh", 0.16), (DP, "tick", 0.06), (SP, "scan", 0.12), (DG, "whoosh", 0.16), (SA, "tick", 0.06), (QU, "tick", 0.06), (DR, "boom", 0.3)]

    def build(self):
        self.models = self.pool(2, (0.7, 0.5, 1.2), name="fm", line=0.009, notes=False)
        self.sides = self.pool(4, (1.2, 0.4, 0.14), name="fs", line=0.009, notes=False)
        self.mid = self.pool(1, (0.6, 0.5, 1.0), name="fd", line=0.009, notes=False)[0]

    def update(self, t):
        c = self.s.c
        DP, SP, DG, SA, QU, DR = c("deployed"), c("speeds"), c("disagree"), c("sampling"), c("quality"), c("drafter")
        away = ramp(t, DG - 0.3, DG + 0.3)
        for j, o in enumerate(self.models):                                   # 两个同样高的柱子：只是标记，不是比较
            at = c("deployed", ("Mercury", "Seed Diffusion")[j])
            g = ease((t - at + 0.3) / 0.6)
            show(o, ((j - 0.5) * 5.0, 0, 1.2), (0.12 + 0.26 * ramp(t, at, at + 0.5), 1, 1.0, max(1 - g, away)))
        for k, o in enumerate(self.sides):                                    # 左右两边：每一句一种说法
            row, side = divmod(k, 2)
            at = (SA, QU)[row] + 0.6 * side
            g = max(ease((t - at + 0.3) / 0.6), 0.5 * ease((t - DG - 0.2 - 0.1 * k) / 0.6))   # 先以虚影出现，念到再点亮
            show(o, ((side - 0.5) * 5.4, 0, 0.14 + row * 1.1), (0.12 + 0.24 * ramp(t, at, at + 0.5), 1, 1.0, max(1 - g, 0.7 * ramp(t, DR, DR + 0.6))))   # 两种说法同色：不评判
        g = ease((t - DR + 0.3) / 0.6)
        show(self.mid, (0, 0, 1.0), (0.14 + 0.28 * ramp(t, DR + 0.4, DR + 1.0), 1, 1.0, 1 - g))

    def tags(self, t):
        c = self.s.c
        DP, SP, DG, SA, QU, DR = c("deployed"), c("speeds"), c("disagree"), c("sampling"), c("quality"), c("drafter")
        off = 1 - ramp(t, DG - 0.3, DG)
        out = [(-2.5, 0, -0.5, "Mercury Coder", -25, ramp(t, DP + 0.3, DP + 0.8) * off, LIGHT), (2.5, 0, -0.5, "Seed Diffusion", -25, ramp(t, DP + 0.6, DP + 1.1) * off, LIGHT),
               (-2.5, 0, 2.9, T("约 1100 token/s（H100）", "~1100 tokens/s (H100)"), -23, ramp(t, SP + 0.3, SP + 0.8) * off, LIGHT),
               (2.5, 0, 2.9, T("约 2100 token/s（H20）", "~2100 tokens/s (H20)"), -23, ramp(t, SP + 0.6, SP + 1.1) * off, LIGHT),
               (0, 0, 3.8, T("硬件和测试都不同，不能直接比", "different hardware and tests: not comparable"), -26, ramp(t, SP + 1.2, SP + 1.7) * off, LIGHT),
               (-2.7, 0, 0.6, T("纯扩散采样最好", "pure diffusion sampling is best"), -22, ramp(t, SA + 0.3, SA + 0.8) * (1 - ramp(t, DR, DR + 0.4)), LIGHT),
               (2.7, 0, 0.6, T("块之间从左往右", "left to right between blocks"), -22, ramp(t, SA + 0.9, SA + 1.4) * (1 - ramp(t, DR, DR + 0.4)), LIGHT),
               (-2.7, 0, 1.7, T("和自回归相当", "on par with autoregressive"), -22, ramp(t, QU + 0.3, QU + 0.8) * (1 - ramp(t, DR, DR + 0.4)), LIGHT),
               (2.7, 0, 1.7, T("还不如自回归", "still behind autoregressive"), -22, ramp(t, QU + 0.9, QU + 1.4) * (1 - ramp(t, DR, DR + 0.4)), LIGHT),
               (0, 0, 2.5, T("扩散草稿 + 自回归验证", "diffusion draft + autoregressive verify"), -25, ramp(t, DR + 0.5, DR + 1.0), LIGHT)]
        return out


# ── 小结 ───────────────────────────────────────────────────────────
class Recap(World):
    lights = SOFT

    def __init__(self, s):
        c = s.c
        super().__init__(s, "recap", s.end("drafter") + 0.6, s.ref_total)
        R1, R2, R3, E = c("recap1"), c("recap2"), c("recap3"), c("exercise")
        self.cams = orbit(self.a, self.b, [R1, R2, R3, E], dist=14.6, h=5.6, z=1.4, start=-8.0)
        self.fstops = [(0, 14)]
        self.sfx = [(self.a, "whoosh", 0.14), (R1, "sink", 0.2), (R2, "boom", 0.25), (R3, "boom", 0.3), (E, "whoosh", 0.2)]

    def build(self):
        self.a1 = self.pool(6, (0.2, 0.3, 0.24), name="ra", line=0.006, notes=False)
        self.a2 = self.pool(2, (0.36, 0.35, 0.26), name="rb", line=0.007, notes=False)
        self.a3 = self.pool(8, (0.18, 0.3, 0.22), name="rc", line=0.006, notes=False)

    def update(self, t):
        c = self.s.c
        R1, R2, R3 = c("recap1"), c("recap2"), c("recap3")
        for k, o in enumerate(self.a1):
            g = ease((t - self.a + 0.4 - 0.04 * k) / 0.6)
            f = ramp(t, R1 + 0.15 * (k % 3), R1 + 0.5 + 0.15 * (k % 3))
            show(o, (-5.0 + k * 0.48, 0, 0.24 + 0.2 * f), (0.10 + 0.26 * f, 1, 1.0 if f > 0.5 else 0.0, 1 - g))
        for k, o in enumerate(self.a2):
            g = ease((t - self.a + 0.4 - 0.06 * k) / 0.6)
            f = ramp(t, R2, R2 + 0.6)
            show(o, (-0.45 + k * 0.9, 0, 0.3), (0.12 + 0.24 * f, 1, 1.0 if f > 0.5 else 0.0, 1 - g))
        for k, o in enumerate(self.a3):
            g = ease((t - self.a + 0.4 - 0.03 * k) / 0.6)
            f = ramp(t, R3 + 0.1 * (k // 4), R3 + 0.5 + 0.1 * (k // 4))
            show(o, (2.6 + k * 0.4 + (k // 4) * 0.3, 0, 0.22 + 0.2 * f), (0.10 + 0.26 * f, 1, 1.0 if f > 0.5 else 0.0, 1 - g))

    def tags(self, t):
        c = self.s.c
        R1, R2, R3 = c("recap1"), c("recap2"), c("recap3")
        return [(-3.8, 0, 1.4, T("一步填很多个，损失 × 1/t", "many per step; loss × 1/t"), -25, ramp(t, R1 + 0.3, R1 + 0.8), LIGHT),
                (0, 0, 1.4, T("只填有把握的", "fill only the confident"), -25, ramp(t, R2 + 0.3, R2 + 0.8), LIGHT),
                (4.2, 0, 1.4, T("分块：缓存回来", "blocks: the cache returns"), -25, ramp(t, R3 + 0.3, R3 + 0.8), LIGHT)]


T = None


def film(lang):
    global T
    T = (lambda zh, en: zh) if lang == "zh" else (lambda zh, en: en)
    s = Story(EP, lang, LINES)
    c, e = s.c, s.end
    worlds = [Row(s), Loss(s), Collide(s), Thresh(s), Block(s), Field(s), Recap(s)]
    end_card(worlds[-1], s.end("exercise"))
    B, M, G = "Semibold", "Medium", "Regular"
    cap = lambda text, at: (28, G, [(text, at)])
    X, Y = 0.06, 0.08
    big = lambda key, end, text, at, *more: (c(key), end, X, Y, LIGHT, [(72, B, [(text, at)]), *more])
    nxt = lambda key: c(key) - 0.05
    texts = [
        (1.2, c("ar") - 0.5, 0.07, 0.36, INK, [(34, M, [(T("前沿模型拆解  ·  番外", "Frontier LLMs, Dissected  ·  Bonus"), 1.4)]), (T(104, 90), B, [(T("扩散", "Diffusion"), c("title", "扩散语言模型"))]), (T(104, 90), B, [(T("语言模型", "Language Models"), c("title", "扩散语言模型") + 0.6)])]),
        (c("ar") + 1.4, nxt("idea"), X, Y, INK, [(72, B, [(T("一个字一个字，从左往右", "One token at a time, left to right"), c("ar", "从左往右写"))])]),
        big("idea", nxt("toy"), T("先摆一整段空白，再一起填", "Lay out blanks, then fill them together"), c("idea", "同时猜很多个位置")),
        big("toy", nxt("llada"), T("玩具：6 个地名，12 个词", "A toy: 6 place names, 12 words"), c("toy", "六个地名"), cap(T("概率可以精确算，不训练模型", "exact probabilities, no model trained"), c("toy", "精确算"))),
        big("llada", nxt("remask"), T("LLaDA：从头训练的扩散模型", "LLaDA: a diffusion model trained from scratch"), c("llada", "八十亿参数"), cap(T("8B 参数，2.3T token · arXiv 2502.09992", "8B parameters, 2.3T tokens · arXiv 2502.09992"), c("llada", "八十亿参数") + 0.5)),
        big("remask", nxt("steps6"), T("低置信度的重新盖回去", "Remask the low-confidence ones"), c("remask", "重新盖回去")),
        big("steps6", e("steps6") + 0.4, T("6 步，12 个词", "6 steps, 12 words"), c("steps6", "全部填好了")),
        big("train", nxt("weight"), T("随机盖住比例 t，让模型猜", "Mask a random fraction t, guess it back"), c("train", "让模型去猜")),
        big("weight", nxt("check"), T("损失 × 1/t", "Loss × 1/t"), c("weight", "上界")),
        big("check", e("check") + 0.4, T("带 1/t 落在真实熵上", "With 1/t it lands on the true entropy"), c("check", "十点八")),
        big("fast", nxt("indep"), T("一步填好几个词", "Several words per step"), c("fast", "好几个词")),
        big("indep", nxt("random"), T("各自独立地抽词 → New Diego", "Independent draws → New Diego"), c("indep", "New Diego"), cap(T("Fast-dLLM 称之为条件独立假设 · arXiv 2505.22618", "Fast-dLLM calls it the conditional independence assumption · arXiv 2505.22618"), c("indep", "New Diego") + 0.5)),
        big("random", nxt("conf"), T("随机挑：填得越多，错得越多", "Random positions: more per step, more errors"), c("random", "七成二")),
        big("conf", e("conf") + 0.4, T("先填最有把握的", "Most confident first"), c("conf", "几乎全对")),
        big("thresh", nxt("dial"), T("只填置信度过阈值的", "Fill only what passes a threshold"), c("thresh", "超过阈值"), cap("Fast-dLLM · arXiv 2505.22618", c("thresh", "超过阈值") + 0.5)),
        big("dial", nxt("theory"), T("阈值是个旋钮", "The threshold is a dial"), c("dial", "零点二")),
        big("theory", nxt("real"), T("够有把握时，并行 = 逐个", "Confident enough: parallel = sequential"), c("theory", "结果一样")),
        big("real", e("real") + 0.4, T("加速来自几乎确定的词", "Speed comes from nearly certain tokens"), c("real", "加速就来自这些位置")),
        big("cache", nxt("block"), T("纯扩散：缓存用不上", "Pure diffusion: no KV cache"), c("cache", "用不上")),
        big("block", nxt("count"), T("分块扩散：块间从左往右", "Block diffusion: left to right between blocks"), c("block", "块内并行"), cap("Block Diffusion · arXiv 2503.09573", c("block", "块内并行") + 0.5)),
        big("count", nxt("fastx"), T("196,608 → 8,960 token", "196,608 → 8,960 tokens"), c("count", "不到九千"), cap(T("提示 512，输出 256，块 32 · Notebook 第 5 节", "prompt 512, output 256, block 32 · notebook section 5"), c("count", "不到九千") + 0.4)),
        big("fastx", e("fastx") + 0.4, T("最高 27.6 倍吞吐", "Up to 27.6× throughput"), c("fastx", "二十七点六倍"), cap(T("Fast-dLLM，在 LLaDA 和 Dream 上", "Fast-dLLM, on LLaDA and Dream"), c("fastx", "二十七点六倍") + 0.4)),
        big("deployed", nxt("speeds"), T("已经上线的代码模型", "Code models already deployed"), c("deployed", "Mercury"), cap("Mercury · arXiv 2506.17298   Seed Diffusion · arXiv 2508.02193", c("deployed", "Seed Diffusion") + 0.4)),
        big("speeds", e("speeds") + 0.4, T("速度数字不能直接比", "The speed figures aren't comparable"), c("speeds", "不能直接比")),
        big("disagree", nxt("sampling"), T("论文之间说法不一", "Where the papers disagree"), c("disagree", "并不一致")),
        big("sampling", nxt("quality"), T("采样：纯扩散，还是分块？", "Sampling: pure diffusion or blocks?"), c("sampling", "块之间保留从左往右")),
        big("quality", nxt("drafter"), T("质量：相当，还是还不如？", "Quality: on par, or still behind?"), c("quality", "还不如自回归"), cap(T("DFlash 的看法 · arXiv 2602.06036", "DFlash's view · arXiv 2602.06036"), c("quality", "还不如自回归") + 0.4)),
        big("drafter", e("drafter") + 0.4, T("折中：扩散当草稿器", "A middle path: diffusion as drafter"), c("drafter", "草稿器")),
        (c("recap"), nxt("recap1"), X, Y, LIGHT, [(56, B, [(T("记住三件事", "Remember three things"), c("recap"))])]),
        (c("recap1"), nxt("recap2"), X, Y, LIGHT, [(50, B, [(T("一步填很多个，损失乘 1/t", "Many per step; the loss carries 1/t"), c("recap1", "一除以 t"))])]),
        (c("recap2"), nxt("recap3"), X, Y, LIGHT, [(50, B, [(T("并行会撞车，只填有把握的", "Parallel collides; fill only the confident"), c("recap2", "有把握的位置"))])]),
        (c("recap3"), nxt("exercise"), X, Y, LIGHT, [(50, B, [(T("分块让缓存回来", "Blocks bring the cache back"), c("recap3", "长度变得灵活"))])]),
        (c("exercise"), e("exercise") - 0.1, X, Y, LIGHT, [(60, B, [(T("练习：相邻地名不能相同", "Exercise: no two neighbours alike"), c("exercise", "不能相同"))]), (40, M, [(T("先填最有把握的，还管用吗？", "does most-confident-first still help?"), c("exercise", "还管用吗"))])]),
        (e("exercise") + 1.4, s.ref_total + 2, 0.07, 0.38, INK, [(34, M, [(T("前沿模型拆解", "Frontier LLMs, Dissected"), e("exercise") + 1.5)]), (T(92, 80), B, [(T("感谢收看", "Thanks for watching"), e("exercise") + 1.7)])]),
    ]
    return s, worlds, texts
