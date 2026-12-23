"""第 10 集《新一代投机解码》。一条线索：一次大模型前向，能换回几个字。"""
import json
import math

import stage as S
from stage import ease, ramp
from story import ROOT, Story
from world import INK, LIGHT, World, show, end_card

EP = "ep10-speculative-decoding"
R = json.loads((ROOT / EP / "results.json").read_text())
LINES = [
    ("title", "欢迎收看", 0.7, [("第十集", "This is episode"), ("投机解码", "speculative decoding")]),
    ("slow", "大模型写字是一个", 0.5, [("整个模型过一遍", "a full pass through the whole model")]),
    ("idea", "投机解码的办法是", 0.5, [("先猜一段", "guess a whole stretch first"), ("全验了", "checks all of it")]),
    ("keep", "猜对几个就收几个", 0.5, [("第一个猜错的地方", "At the first wrong one")]),
    ("lossless", "关键是， 它是无损的", 0.6, [("概率比", "ratio of the two probabilities"), ("一模一样", "exactly what the large model")]),
    ("safe", "草稿器再差", 0.6, [("不会答错", "never changes the answers")]),
    ("time", "时间账很简单", 0.5, [("除以这一轮拿到的字数", "divide by the number of tokens")]),
    ("three", "要更快", 0.6, [("猜得快", "draft faster"), ("猜得准", "draft better"), ("验得巧", "verify smarter")]),
    ("first", "第一代做法", 0.5, [("一个字接一个字", "one token after another")]),
    ("serial", "问题是", 0.6, [("就要跑八遍", "take eight passes")]),
    ("dflash", "D Flash 换了个思路", 0.5, [("整块一起出", "the whole block in a single pass")]),
    ("hidden", "它还直接读", 0.6, [("超过六倍", "more than a six times")]),
    ("flaw", "但一次并行猜出来", 0.5, [("先天的毛病", "built-in flaw")]),
    ("blind", "猜第二个字的时候", 0.5, [("不知道第一个字", "does not know")]),
    ("example", "比如后面可以接", 0.6, [("拼出 of problem", "produce, of problem")]),
    ("half", "在我们这个小例子里", 0.5, [("一半的草稿", "half of all drafts")]),
    ("decay", "所以越往后", 0.6, [("掉得越快", "faster acceptance drops")]),
    ("dspark", "DeepSeek 的 D Spark", 0.5, [("很轻的 Markov 头", "very light Markov head")]),
    ("head", "这个头只看一件事", 0.5, [("加一个偏置", "adds a bias")]),
    ("lift", "抽到了 of", 0.6, [("抬高 course", "lifts, course")]),
    ("lowrank", "这一步必须按顺序做", 0.6, [("两个低秩矩阵", "two low-rank matrices")]),
    ("curve", "在我们的小实验里", 0.6, [("三成左右", "around thirty percent"), ("八成上下", "near eighty")]),
    ("tau", "每一轮拿到的字数", 0.7, [("五点二个", "five point two")]),
    ("ask", "还有最后一问", 0.5, [("全部验", "every drafted token")]),
    ("load", "服务器空闲的时候", 0.6, [("繁忙的时候", "When it is busy")]),
    ("conf", "D Spark 给每个位置", 0.5, [("置信度头", "confidence head")]),
    ("sched", "调度器按存活概率", 0.6, [("就停手", "stops as soon as")]),
    ("adapt", "于是好猜的请求多验", 0.6, [("越忙", "The busier")]),
    ("live", "D Spark 已经用在", 0.5, [("线上服务", "production serving")]),
    ("speed", "论文报告", 0.7, [("百分之六十到八十五", "sixty to eighty five percent")]),
    ("v41", "到了 DeepSeek V4", 0.6, [("只有三层", "just three layers"), ("一次提议五个位置", "proposes five positions")]),
    ("after", "而且它是预训练", 0.6, [("大模型冻住不动", "with the large model frozen")]),
    ("recap", "记住三件事", 0.6, [("不改输出分布", "does not change the output distribution"), ("补上依赖", "has to be restored"), ("忙不忙", "how busy the server is")]),
    ("exercise", "给你留一道题", 3.8, [("还够用吗", "still enough"), ("R N N 头", "R N N head")]),
]
SOFT = (("key", (-9, -16, 17), (0, 0, 0), (9, 3), 2600, "#DDE6FF", 0.25), ("rim", (10, 22, 9), (0, 2, 0), (16, 1.6), 1500, "#9DB8FF", 0.0), ("kick", (-22, 8, 6), (0, 0, 1), (8, 1.2), 1100, "#FFC9A0", 0.0))


def path(a, b, keys):
    """相机机位表：keys = [(时刻, x, 距离, 高, 看向x, 看向z, 焦距)]"""
    return [(t, (x, -d, h), (lx, 0, lz), f) for t, x, d, h, lx, lz, f in keys]


# ── 猜一段，验一次 ─────────────────────────────────────────────────
class Draft(World):
    lights = SOFT
    dark_at_start = False
    L, K = 6, 7

    def __init__(self, s):
        c = s.c
        super().__init__(s, "draft", 0.0, s.end("keep") + 0.7)
        A, PASS, ID, GUESS, ALL, KEEP, WRONG, b = c("slow"), c("slow", "整个模型过一遍"), c("idea"), c("idea", "先猜一段"), c("idea", "全验了"), c("keep"), c("keep", "第一个猜错的地方"), self.b
        self.real = [(A - 0.2, A + (3.2 if s.lang == "zh" else 2.6), True)]
        self.cams = path(0, b, [(0.0, -2.6, 14.0, 6.6, -0.3, 1.9, 34), (A - 0.3, -4.4, 13.6, 6.2, -0.5, 1.9, 34), (A + 1.6, -5.6, 13.0, 5.6, -0.8, 1.8, 33),
                                (PASS + 1.0, -2.0, 13.4, 6.0, -0.4, 1.9, 32), (GUESS + 0.8, 1.6, 14.0, 6.4, 0.4, 2.0, 32), (ALL + 1.0, -1.0, 14.6, 6.8, 0, 2.1, 31),
                                (KEEP + 0.8, 2.6, 13.8, 6.0, 0.6, 1.9, 31), (b, 0.0, 14.4, 6.4, 0, 2.0, 31)])
        self.fstops = [(0, 30), (A + 1.2, 12), (ALL, 18)]
        self.sfx = [*[(0.5 + 0.08 * k, "tick", 0.02) for k in range(6)], (A - 0.3, "whoosh", 0.18), (PASS, "scan", 0.12), (ID, "whoosh", 0.16),
                    *[(GUESS + 0.12 * k, "tick", 0.04) for k in range(self.K)], (ALL, "boom", 0.32), (KEEP, "tick", 0.06), (WRONG, "sink", 0.3)]

    def build(self):
        self.big = self.pool(self.L, (1.5, 0.5, 0.20), name="dm", line=0.012, notes=False)
        self.tok = self.pool(self.K, (0.62, 0.42, 0.42), name="dt", line=0.010, notes=False)
        self.small = self.pool(1, (1.0, 0.45, 0.30), name="ds", line=0.010, notes=False)[0]

    def tx(self, k):
        return -1.7 + k * 0.90

    def update(self, t):
        c = self.s.c
        A, PASS, ID, GUESS, ALL, KEEP, WRONG = c("slow"), c("slow", "整个模型过一遍"), c("idea"), c("idea", "先猜一段"), c("idea", "全验了"), c("keep"), c("keep", "第一个猜错的地方")
        verify = ramp(t, ALL - 0.2, ALL + 0.4) * (1 - ramp(t, KEEP + 0.3, KEEP + 0.9))
        for i, o in enumerate(self.big):                             # 大模型
            g = ease((t - self.a + 0.5 - 0.08 * i) / 0.7)
            one = 0.0
            if PASS - 1.6 < t < ID:                                  # 一个字一遍：波从下往上扫
                u = ((t - PASS) * 0.8) % 1.0
                one = max(0.0, 1 - 4.0 * abs(u - (i + 0.5) / self.L))
            show(o, (-4.6, 0, 0.24 + i * 0.56), (0.11 + 0.24 * one + 0.30 * verify, 1, 1.0, 1 - g))
        sg = ease((t - ID + 0.4) / 0.6)
        show(self.small, (-1.6, 0, 3.6), (0.12 + 0.24 * ramp(t, GUESS - 0.2, GUESS + 0.4), 1, 0.0, 1 - max(sg, 0.45 * ease((t - self.a) / 1.0))))
        judged = ramp(t, KEEP - 0.1, KEEP + 0.4)
        for k, o in enumerate(self.tok):                             # 草稿出来的一排字
            g = ease((t - GUESS + 0.2 - 0.12 * k) / 0.5)
            ok = k < 4
            hue = 0.0 if (judged < 0.5 or not ok) else 1.0
            fade_bad = 0.75 * ramp(t, WRONG, WRONG + 0.6) * (k > 4)
            z = 0.45 + 0.9 * ramp(t, WRONG + 0.2, WRONG + 0.9) * (k == 4)
            hue = 1.0 if (k == 4 and t > WRONG + 0.6) else hue
            glow = 0.13 + 0.26 * judged * ok + 0.20 * verify + 0.25 * (k == 4) * ramp(t, WRONG, WRONG + 0.4)
            show(o, (self.tx(k), 0, z), (glow, 1, hue, max(1 - max(g, 0.35 * ease((t - self.a) / 1.0)), fade_bad)))

    def tags(self, t):
        c = self.s.c
        PASS, ID, GUESS, ALL, KEEP, WRONG = c("slow", "整个模型过一遍"), c("idea"), c("idea", "先猜一段"), c("idea", "全验了"), c("keep"), c("keep", "第一个猜错的地方")
        return [
            (-4.6, 0, 3.9, T("大模型", "large model"), -27, ramp(t, PASS + 0.3, PASS + 0.8), LIGHT),
            (-1.6, 0, 4.4, T("草稿器（很小）", "drafter (tiny)"), -27, ramp(t, ID + 0.5, ID + 1.0), LIGHT),
            (1.0, 0, 1.6, T("猜出一段", "a drafted stretch"), -26, ramp(t, GUESS + 0.6, GUESS + 1.1) * (1 - ramp(t, ALL, ALL + 0.4)), LIGHT),
            (1.0, 0, 1.6, T("一次前向，全部验完", "one forward pass checks them all"), -27, ramp(t, ALL + 0.3, ALL + 0.8) * (1 - ramp(t, KEEP, KEEP + 0.4)), LIGHT),
            (self.tx(1.5), 0, -0.45, T("收下", "accepted"), -24, ramp(t, KEEP + 0.4, KEEP + 0.9), LIGHT),
            (self.tx(4), 0, 2.45, T("大模型重新给一个", "the large model supplies its own"), -25, ramp(t, WRONG + 0.5, WRONG + 1.0), LIGHT),
            (self.tx(5.5), 0, -0.45, T("后面作废", "discarded"), -24, ramp(t, WRONG + 0.5, WRONG + 1.0), LIGHT)]


# ── 无损：三组分布 ─────────────────────────────────────────────────
class Lossless(World):
    lights = SOFT
    V = 8

    def __init__(self, s):
        c = s.c
        super().__init__(s, "lossless", s.end("keep") + 0.6, s.end("safe") + 0.7)
        A, RATIO, SAME, SF, NEVER, b = c("lossless"), c("lossless", "概率比"), c("lossless", "一模一样"), c("safe"), c("safe", "不会答错"), self.b
        self.cams = path(self.a, b, [(self.a, -7.6, 13.4, 5.4, -1.4, 1.4, 33), (RATIO + 0.8, -1.6, 14.2, 5.8, -0.4, 1.6, 32), (SAME + 1.0, 2.4, 14.6, 6.0, 0.6, 1.6, 31),
                                     (NEVER + 1.0, -1.2, 14.8, 5.8, 0, 1.5, 31), (b, 0.4, 15.0, 6.0, 0, 1.6, 31)])
        self.fstops = [(0, 12), (SAME, 18)]
        self.sfx = [(self.a, "whoosh", 0.16), (RATIO, "scan", 0.12), (SAME, "boom", 0.3), (NEVER, "tick", 0.06)]
        p = [0.24, 0.05, 0.17, 0.09, 0.21, 0.04, 0.13, 0.07]
        q = [0.05, 0.22, 0.06, 0.20, 0.07, 0.16, 0.05, 0.19]
        self.dist = [p, q, p]                                        # 第三组：验完之后，和第一组一样

    def build(self):
        self.bars = [self.pool(self.V, (0.19, 0.4, 0.5), name=f"lb{j}", line=0.006, notes=False) for j in range(3)]

    def gx(self, j):
        return (j - 1) * 3.7

    def update(self, t):
        c = self.s.c
        A, RATIO, SAME, SF = c("lossless"), c("lossless", "概率比"), c("lossless", "一模一样"), c("safe")
        for j in range(3):
            for i, o in enumerate(self.bars[j]):
                g = ease((t - self.a + 0.5 - 0.03 * i - 0.1 * j) / 0.7)
                grow = 1.0 if j < 2 else ramp(t, RATIO + 0.1 * i, SAME + 0.1 * i)
                v = self.dist[j][i]
                if j == 2:
                    v = self.dist[1][i] + (self.dist[0][i] - self.dist[1][i]) * grow
                hv = 0.2 + 9.0 * v
                lit = 0.24 * ramp(t, SAME, SAME + 0.6) * (j != 1)
                show(o, (self.gx(j) + (i - 3.5) * 0.40, 0, hv * 0.5), (0.11 + lit, 1, 0.0 if j == 1 else 1.0, 1 - g * (1.0 if j < 2 else max(0.35, ramp(t, RATIO - 0.3, RATIO + 0.3)))), scale=(1, 1, max(hv, 0.001)))

    def tags(self, t):
        c = self.s.c
        A, RATIO, SAME, SF, NEVER = c("lossless"), c("lossless", "概率比"), c("lossless", "一模一样"), c("safe"), c("safe", "不会答错")
        return [
            (self.gx(0), 0, -0.45, T("大模型 p", "large model p"), -26, ramp(t, A + 0.4, A + 0.9), LIGHT),
            (self.gx(1), 0, -0.45, T("草稿器 q（故意很差）", "drafter q (deliberately poor)"), -26, ramp(t, A + 0.7, A + 1.2), LIGHT),
            (self.gx(2), 0, -0.45, T("验完之后实际抽到的", "what comes out after verify"), -26, ramp(t, RATIO + 0.3, RATIO + 0.8), LIGHT),
            (0, 0, 3.7, T("以 min(1, p/q) 接受，否则从 max(0, p−q) 重抽", "accept with min(1, p/q), else resample from max(0, p−q)"), -27, ramp(t, RATIO + 0.5, RATIO + 1.0) * (1 - ramp(t, SAME, SAME + 0.4)), LIGHT),
            (0, 0, 3.7, T("左右两组一模一样", "the outer two are identical"), -29, ramp(t, SAME + 0.4, SAME + 0.9) * (1 - ramp(t, NEVER - 0.3, NEVER + 0.2)), LIGHT),
            (0, 0, 3.7, T("草稿差只会变慢，不会答错", "a poor drafter is slower, never wrong"), -29, ramp(t, NEVER + 0.3, NEVER + 0.8), LIGHT)]


# ── 时间账与两代草稿器 ─────────────────────────────────────────────
class Time(World):
    lights = SOFT
    G = 8

    def __init__(self, s):
        c = s.c
        super().__init__(s, "time", s.end("safe") + 0.6, s.end("hidden") + 0.7)
        A, DIV, TH, FAST, ACC, SMART, FI, ONE, SE, EIGHT, DF, BLOCK, HI, SIX, b = (
            c("time"), c("time", "除以这一轮拿到的字数"), c("three"), c("three", "猜得快"), c("three", "猜得准"), c("three", "验得巧"),
            c("first"), c("first", "一个字接一个字"), c("serial"), c("serial", "就要跑八遍"), c("dflash"), c("dflash", "整块一起出"), c("hidden"), c("hidden", "超过六倍"), self.b)
        self.cams = path(self.a, b, [(self.a, -8.0, 13.4, 5.6, -1.4, 1.6, 33), (DIV + 0.8, -2.4, 14.0, 6.0, -0.4, 1.7, 32), (SMART + 0.8, 2.0, 14.2, 6.0, 0.4, 1.7, 31),
                                     (ONE + 0.8, -2.8, 13.8, 6.2, -0.4, 2.0, 31), (EIGHT + 1.0, 2.2, 14.4, 6.4, 0.4, 2.0, 31), (BLOCK + 0.8, -1.6, 14.2, 6.0, -0.2, 1.8, 31),
                                     (SIX + 1.0, 1.4, 14.6, 6.2, 0.3, 1.8, 31), (b, -0.4, 14.8, 6.2, 0, 1.8, 31)])
        self.fstops = [(0, 12), (ONE, 18)]
        self.sfx = [(self.a, "whoosh", 0.16), (DIV, "tick", 0.06), (FAST, "tick", 0.06), (ACC, "tick", 0.06), (SMART, "tick", 0.06), (FI, "whoosh", 0.16),
                    *[(ONE + 0.42 * k, "tick", 0.05) for k in range(self.G)], (EIGHT, "sink", 0.28), (DF, "whoosh", 0.2), (BLOCK, "boom", 0.34), (SIX, "boom", 0.24)]

    def build(self):
        self.draft = self.pool(1, (0.5, 0.45, 0.45), name="td", line=0.010, notes=False)[0]
        self.verify = self.pool(1, (1.2, 0.45, 0.45), name="tv", line=0.010, notes=False)[0]
        self.serial = self.pool(self.G, (0.55, 0.40, 0.30), name="ts", line=0.008, notes=False)
        self.par = self.pool(self.G, (0.55, 0.40, 0.30), name="tp", line=0.008, notes=False)
        self.tgt = self.pool(3, (1.6, 0.5, 0.18), name="th", line=0.010, notes=False)

    def sx(self, k):
        return -3.4 + k * 0.96

    def update(self, t):
        c = self.s.c
        A, TH, FAST, ACC, SMART, FI, ONE, EIGHT, DF, BLOCK, HI = (
            c("time"), c("three"), c("three", "猜得快"), c("three", "猜得准"), c("three", "验得巧"), c("first"), c("first", "一个字接一个字"),
            c("serial", "就要跑八遍"), c("dflash"), c("dflash", "整块一起出"), c("hidden"))
        away = ramp(t, FI - 0.5, FI + 0.2)                           # 时间账退场
        g0 = ease((t - self.a + 0.5) / 0.7)
        wf = ramp(t, FAST - 0.2, FAST + 0.4) * (1 - ramp(t, ACC, ACC + 0.4))
        ws = ramp(t, SMART - 0.2, SMART + 0.4)
        show(self.draft, (-2.0, 0, 1.6), (0.14 + 0.28 * wf, 1, 0.0, max(1 - g0, away)))
        show(self.verify, (0.0, 0, 1.6), (0.14 + 0.28 * ws, 1, 1.0, max(1 - g0, away)))
        for k, o in enumerate(self.serial):                          # 自回归：一个接一个
            g = ease((t - FI + 0.2 - 0.04 * k) / 0.5)
            lit = ramp(t, ONE + 0.42 * k, ONE + 0.3 + 0.42 * k)
            show(o, (self.sx(k), 0, 2.9), (0.07 + 0.30 * lit, 1, 0.0, 1 - g))
        for k, o in enumerate(self.par):                             # 并行：整块一起亮
            g = ease((t - DF + 0.3 - 0.02 * k) / 0.5)
            lit = ramp(t, BLOCK - 0.1, BLOCK + 0.3)
            show(o, (self.sx(k), 0, 1.2), (0.07 + 0.32 * lit, 1, 1.0, 1 - g))
        for i, o in enumerate(self.tgt):                             # 大模型隐藏特征
            g = ease((t - HI + 0.3 - 0.08 * i) / 0.6)
            show(o, (0, 0, -0.05 + i * 0.001 + 0.0), (0.0, 1, 1.0, 1.0)) if False else show(o, (-6.0, 0, 0.3 + i * 0.5), (0.12 + 0.18 * ramp(t, HI, HI + 0.8), 1, 1.0, 1 - g))

    def tags(self, t):
        c = self.s.c
        A, DIV, TH, FAST, ACC, SMART, FI, ONE, SE, EIGHT, DF, BLOCK, HI, SIX = (
            c("time"), c("time", "除以这一轮拿到的字数"), c("three"), c("three", "猜得快"), c("three", "猜得准"), c("three", "验得巧"),
            c("first"), c("first", "一个字接一个字"), c("serial"), c("serial", "就要跑八遍"), c("dflash"), c("dflash", "整块一起出"), c("hidden"), c("hidden", "超过六倍"))
        off = 1 - ramp(t, FI - 0.5, FI)
        return [
            (-2.0, 0, 2.5, T("猜", "draft"), -28, ramp(t, A + 0.4, A + 0.9) * off, LIGHT),
            (0.0, 0, 2.5, T("验", "verify"), -28, ramp(t, A + 0.6, A + 1.1) * off, LIGHT),
            (0, 0, 3.6, T("每个字耗时 = (猜 + 验) ÷ τ", "time per token = (draft + verify) / τ"), -30, ramp(t, DIV + 0.3, DIV + 0.8) * off, LIGHT),
            (-2.0, 0, 0.55, T("猜得快", "faster"), -25, ramp(t, FAST, FAST + 0.4) * off, LIGHT),
            (2.6, 0, 1.6, T("猜得准：τ 变大", "better: larger τ"), "L25", ramp(t, ACC, ACC + 0.4) * off, LIGHT),
            (0.0, 0, 0.55, T("验得巧", "smarter"), -25, ramp(t, SMART, SMART + 0.4) * off, LIGHT),
            (0, 0, 3.75, T("自回归草稿：MTP、EAGLE-3，一个接一个", "autoregressive: MTP, EAGLE-3, one by one"), -27, ramp(t, ONE + 0.3, ONE + 0.8), LIGHT),
            (self.sx(7) + 0.9, 0, 2.9, T("8 遍", "8 passes"), "L27", ramp(t, EIGHT + 0.3, EIGHT + 0.8), LIGHT),
            (0, 0, 0.35, T("DFlash：块扩散，整块一次出", "DFlash: block diffusion, the whole block at once"), -27, ramp(t, BLOCK + 0.3, BLOCK + 0.8), LIGHT),
            (-6.0, 0, 2.3, T("大模型的隐藏特征", "target's hidden features"), -25, ramp(t, HI + 0.4, HI + 0.9), LIGHT),
            (0, 0, -0.35, T("论文报告超过 6×（arXiv 2602.06036）", "paper reports over 6× (arXiv 2602.06036)"), -24, ramp(t, SIX + 0.3, SIX + 0.8), LIGHT)]


# ── 撞车 ───────────────────────────────────────────────────────────
class Collide(World):
    lights = SOFT
    G = 8

    def __init__(self, s):
        c = s.c
        super().__init__(s, "collide", s.end("hidden") + 0.6, s.end("decay") + 0.7)
        A, BORN, BL, NOTK, EX, OFP, HA, HALF, DE, DROP, b = (
            c("flaw"), c("flaw", "先天的毛病"), c("blind"), c("blind", "不知道第一个字"), c("example"), c("example", "拼出 of problem"),
            c("half"), c("half", "一半的草稿"), c("decay"), c("decay", "掉得越快"), self.b)
        self.cams = path(self.a, b, [(self.a, -7.4, 12.8, 6.6, -1.2, 1.2, 33), (NOTK + 0.8, -2.0, 13.4, 7.2, -0.2, 1.3, 32), (OFP + 1.0, 1.8, 13.0, 7.4, 0.4, 1.2, 31),
                                     (HALF + 1.0, -1.2, 13.6, 7.6, 0, 1.2, 31), (DE + 0.8, 1.4, 14.2, 5.6, 0.2, 1.5, 31), (b, -0.6, 14.6, 5.6, 0, 1.6, 31)])
        self.fstops = [(0, 14), (DE, 18)]
        self.sfx = [(self.a, "whoosh", 0.16), (NOTK, "tick", 0.06), (EX, "scan", 0.12), (OFP, "boom", 0.32), (HALF, "sink", 0.26), (DE, "whoosh", 0.16), (DROP, "sink", 0.3)]
        self.par = R["accept"]["parallel"]

    def build(self):
        self.cell = self.pool(4, (1.35, 0.85, 0.20), name="cc", line=0.010, notes=False)
        self.bars = self.pool(self.G, (0.34, 0.4, 0.5), name="cb", line=0.007, notes=False)

    POS = ((-1.6, 1.1), (1.6, 1.1), (-1.6, -1.1), (1.6, -1.1))       # of course, of problem, no course, no problem

    def update(self, t):
        c = self.s.c
        A, BL, EX, OFP, HA, DE = c("flaw"), c("blind"), c("example"), c("example", "拼出 of problem"), c("half", "一半的草稿"), c("decay")
        away = ramp(t, DE - 0.5, DE + 0.2)
        for k, o in enumerate(self.cell):
            g = ease((t - self.a + 0.5 - 0.1 * k) / 0.7)
            good = k in (0, 3)
            bad = (not good) * ramp(t, OFP - 0.2, OFP + 0.4)
            ok = good * ramp(t, EX - 0.2, EX + 0.4)
            x, y = self.POS[k]
            show(o, (x, y, 0.22 + 0.5 * bad), (0.09 + 0.24 * ok + 0.30 * bad, 1, 0.0 if bad > 0.3 else 1.0, max(1 - g, away)))
        for k, o in enumerate(self.bars):
            g = ease((t - DE + 0.3 - 0.07 * k) / 0.5)
            hv = 0.15 + 3.0 * self.par[k]
            show(o, ((k - 3.5) * 0.92, 0, hv * 0.5), (0.12 + 0.20 * ramp(t, DE + 0.07 * k, DE + 0.5 + 0.07 * k), 1, 0.0, 1 - g), scale=(1, 1, max(hv, 0.001)))

    def tags(self, t):
        c = self.s.c
        BORN, BL, NOTK, EX, OFP, HA, HALF, DE, DROP = (
            c("flaw", "先天的毛病"), c("blind"), c("blind", "不知道第一个字"), c("example"), c("example", "拼出 of problem"),
            c("half"), c("half", "一半的草稿"), c("decay"), c("decay", "掉得越快"))
        off = 1 - ramp(t, DE - 0.5, DE)
        words = ("of course", "of problem", "no course", "no problem")
        out = [(x, y, 0.75 + 0.5 * ((k in (1, 2)) * ramp(t, OFP - 0.2, OFP + 0.4)), w, -30, ramp(t, EX + 0.3 + 0.15 * k, EX + 0.8 + 0.15 * k) * off, LIGHT)
               for k, ((x, y), w) in enumerate(zip(self.POS, words))]
        out += [((k - 3.5) * 0.92, 0, 0.15 + 3.0 * v + 0.45, f"{v:.2f}", -22, ramp(t, DROP + 0.05 * k, DROP + 0.5 + 0.05 * k), LIGHT) for k, v in enumerate(self.par)]
        out += [((k - 3.5) * 0.92, 0, -0.3, f"{k + 1}", -21, ramp(t, DE + 0.3, DE + 0.8), LIGHT) for k in range(self.G)]
        return out + [
            (0, 1.1, 2.6, T("第 2 个字不知道第 1 个字抽到了什么", "word 2 does not know what word 1 sampled"), -27, ramp(t, NOTK + 0.3, NOTK + 0.8) * (1 - ramp(t, OFP, OFP + 0.4)), LIGHT),
            (0, 1.1, 2.6, T("大模型绝不会说的组合", "combinations the model would never say"), -28, ramp(t, OFP + 0.4, OFP + 0.9) * (1 - ramp(t, HALF - 0.2, HALF + 0.2)), LIGHT),
            (0, 1.1, 2.6, T("一半的草稿撞车", "half of the drafts collide"), -28, ramp(t, HALF + 0.3, HALF + 0.8) * off, LIGHT),
            (0, 0, 4.3, T("块内每个位置的接受率（模拟）", "acceptance by position in the block (simulation)"), -26, ramp(t, DE + 0.4, DE + 0.9), LIGHT)]


# ── DSpark：Markov 头 ──────────────────────────────────────────────
class Markov(World):
    lights = SOFT
    G = 8

    def __init__(self, s):
        c = s.c
        super().__init__(s, "markov", s.end("decay") + 0.6, s.end("tau") + 0.7)
        A, LIGHTH, HD, BIAS, LF, COURSE, LR, TWO, CU, THIRTY, EIGHTY, TAU, FIVE, b = (
            c("dspark"), c("dspark", "很轻的 Markov 头"), c("head"), c("head", "加一个偏置"), c("lift"), c("lift", "抬高 course"),
            c("lowrank"), c("lowrank", "两个低秩矩阵"), c("curve"), c("curve", "三成左右"), c("curve", "八成上下"), c("tau"), c("tau", "五点二个"), self.b)
        self.cams = path(self.a, b, [(self.a, -7.8, 13.2, 5.8, -1.2, 1.6, 33), (LIGHTH + 0.8, -2.2, 13.8, 6.0, -0.2, 1.7, 32), (COURSE + 0.8, 2.2, 13.4, 5.6, 0.6, 1.6, 31),
                                     (TWO + 0.8, -1.8, 13.8, 6.2, -0.2, 1.7, 31), (CU + 0.8, 1.2, 14.6, 6.0, 0.2, 1.7, 31), (EIGHTY + 1.0, -1.4, 14.8, 5.8, -0.2, 1.7, 31),
                                     (FIVE + 1.0, 0.8, 15.0, 6.0, 0.2, 1.7, 31), (b, -0.4, 15.2, 6.0, 0, 1.7, 31)])
        self.fstops = [(0, 14), (CU, 18)]
        self.sfx = [(self.a, "whoosh", 0.16), (LIGHTH, "boom", 0.24), (BIAS, "tick", 0.06), (COURSE, "scan", 0.12), (TWO, "sink", 0.26), (CU, "whoosh", 0.16),
                    *[(EIGHTY + 0.1 * k, "tick", 0.03) for k in range(8)], (FIVE, "boom", 0.34)]
        self.par, self.mk = R["accept"]["parallel"], R["accept"]["markov"]
        self.taus = R["accept"]["tau_parallel"], R["accept"]["tau_markov"]

    def build(self):
        self.back = self.pool(1, (2.4, 0.5, 0.55), name="mb", line=0.012, notes=False)[0]
        self.head = self.pool(1, (0.7, 0.45, 0.30), name="mh", line=0.010, notes=False)[0]
        self.word = self.pool(2, (0.55, 0.4, 0.5), name="mw", line=0.008, notes=False)
        self.w1 = self.pool(1, (0.16, 0.45, 1.3), name="m1", line=0.008, notes=False)[0]
        self.w2 = self.pool(1, (1.3, 0.45, 0.16), name="m2", line=0.008, notes=False)[0]
        self.pb = self.pool(self.G, (0.26, 0.35, 0.5), name="mp", line=0.006, notes=False)
        self.mb = self.pool(self.G, (0.26, 0.35, 0.5), name="mm", line=0.006, notes=False)

    def bx(self, k, side):
        return side * 3.6 + (k - 3.5) * 0.66

    def update(self, t):
        c = self.s.c
        A, LIGHTH, HD, BIAS, LF, COURSE, LR, TWO, CU, THIRTY, EIGHTY = (
            c("dspark"), c("dspark", "很轻的 Markov 头"), c("head"), c("head", "加一个偏置"), c("lift"), c("lift", "抬高 course"),
            c("lowrank"), c("lowrank", "两个低秩矩阵"), c("curve"), c("curve", "三成左右"), c("curve", "八成上下"))
        away = ramp(t, CU - 0.5, CU + 0.2)
        g0 = ease((t - self.a + 0.5) / 0.7)
        show(self.back, (-2.6, 0, 1.4), (0.14 + 0.14 * ramp(t, A, A + 0.8), 1, 1.0, max(1 - g0, away)))
        hg = ease((t - LIGHTH + 0.3) / 0.6)
        show(self.head, (1.2, 0, 1.4), (0.15 + 0.28 * ramp(t, BIAS - 0.2, BIAS + 0.4), 1, 0.0, max(1 - hg, away)))
        lift = ramp(t, COURSE - 0.2, COURSE + 0.6)
        for k, o in enumerate(self.word):                            # course 抬高，problem 压低
            g = ease((t - LF + 0.3 - 0.1 * k) / 0.5)
            hv = 1.2 + (1.3 if k == 0 else -0.85) * lift
            show(o, (3.6 + k * 1.5, 0, hv * 0.5), (0.13 + 0.28 * lift * (k == 0), 1, 1.0 if k == 0 else 0.0, max(1 - g, ramp(t, LR - 0.4, LR + 0.1))), scale=(1, 1, hv))
        lg = ease((t - LR + 0.3) / 0.6)
        split = ramp(t, TWO - 0.2, TWO + 0.6)
        show(self.w1, (3.4, 0, 1.55), (0.14 + 0.20 * split, 1, 1.0, max(1 - lg, away)))
        show(self.w2, (3.4 + 0.5 + 1.0 * split + 0.6, 0, 2.7), (0.14 + 0.20 * split, 1, 1.0, max(1 - lg, away)))
        for k in range(self.G):
            g = ease((t - CU + 0.3 - 0.05 * k) / 0.5)
            hv = 0.15 + 3.0 * self.par[k]
            show(self.pb[k], (self.bx(k, -1), 0, hv * 0.5), (0.12 + 0.20 * ramp(t, THIRTY - 0.2, THIRTY + 0.4), 1, 0.0, 1 - g), scale=(1, 1, hv))
            g2 = ease((t - EIGHTY + 0.5 - 0.08 * k) / 0.5)
            hm = 0.15 + 3.0 * self.mk[k]
            show(self.mb[k], (self.bx(k, 1), 0, hm * 0.5), (0.12 + 0.22 * ramp(t, EIGHTY, EIGHTY + 0.6), 1, 1.0, 1 - max(g2, 0.25 * g)), scale=(1, 1, hm))

    def tags(self, t):
        c = self.s.c
        A, LIGHTH, HD, BIAS, LF, COURSE, LR, TWO, CU, THIRTY, EIGHTY, TAU, FIVE = (
            c("dspark"), c("dspark", "很轻的 Markov 头"), c("head"), c("head", "加一个偏置"), c("lift"), c("lift", "抬高 course"),
            c("lowrank"), c("lowrank", "两个低秩矩阵"), c("curve"), c("curve", "三成左右"), c("curve", "八成上下"), c("tau"), c("tau", "五点二个"))
        off = 1 - ramp(t, CU - 0.5, CU)
        out = [
            (-2.6, 0, 2.8, T("并行主干（DFlash）", "parallel backbone (DFlash)"), -27, ramp(t, A + 0.5, A + 1.0) * off, LIGHT),
            (1.2, 0, 2.4, T("Markov 头", "Markov head"), -27, ramp(t, LIGHTH + 0.3, LIGHTH + 0.8) * off, LIGHT),
            (1.2, 0, 0.55, T("只看前一个字 → 加偏置", "previous token → bias"), -24, ramp(t, BIAS + 0.3, BIAS + 0.8) * off * (1 - ramp(t, LR, LR + 0.4)), LIGHT),
            (3.6, 0, 3.2, "course ↑", -28, ramp(t, COURSE + 0.3, COURSE + 0.8) * (1 - ramp(t, LR - 0.3, LR + 0.1)), LIGHT),
            (5.1, 0, 1.0, "problem ↓", -28, ramp(t, COURSE + 0.5, COURSE + 1.0) * (1 - ramp(t, LR - 0.3, LR + 0.1)), LIGHT),
            (4.4, 0, 3.7, T("V×V 的转移表 ≈ W₁ (V×r) · W₂ (r×V)", "V×V table ≈ W1 (V×r) · W2 (r×V)"), -27, ramp(t, TWO + 0.3, TWO + 0.8) * off, LIGHT),
            (-3.6, 0, 4.0, T("并行草稿", "parallel draft"), -27, ramp(t, CU + 0.4, CU + 0.9), LIGHT),
            (3.6, 0, 4.0, T("加 Markov 头", "+ Markov head"), -27, ramp(t, EIGHTY + 0.3, EIGHTY + 0.8), LIGHT),
            (-3.6, 0, -0.4, T(f"每轮 {self.taus[0]:.1f} 个字", f"{self.taus[0]:.1f} tokens per round"), -28, ramp(t, TAU + 0.3, TAU + 0.8), LIGHT),
            (3.6, 0, -0.4, T(f"每轮 {self.taus[1]:.1f} 个字", f"{self.taus[1]:.1f} tokens per round"), -28, ramp(t, FIVE + 0.1, FIVE + 0.6), LIGHT),
            (0, 0, 4.8, T("横轴：块内第 1…8 个位置的接受率（Notebook 第 4 节）", "acceptance at positions 1–8 (notebook section 4)"), -22, ramp(t, TAU + 0.6, TAU + 1.1), LIGHT)]
        return out


# ── 验几个，看负载 ─────────────────────────────────────────────────
class Sched(World):
    lights = SOFT
    Q, G = 5, 8

    def __init__(self, s):
        c = s.c
        super().__init__(s, "sched", s.end("tau") + 0.6, s.end("adapt") + 0.7)
        A, ALL, LD, BUSY, CF, HEAD, SC, STOP, AD, BUSIER, b = (
            c("ask"), c("ask", "全部验"), c("load"), c("load", "繁忙的时候"), c("conf"), c("conf", "置信度头"), c("sched"), c("sched", "就停手"), c("adapt"), c("adapt", "越忙"), self.b)
        self.cams = path(self.a, b, [(self.a, -6.4, 12.4, 7.0, -0.8, 0.6, 33), (LD + 0.8, -2.2, 13.0, 7.4, -0.2, 0.6, 32), (HEAD + 0.8, 2.6, 12.8, 7.4, 0.4, 0.6, 31),
                                     (STOP + 1.0, -1.2, 13.4, 7.8, 0, 0.6, 31), (BUSIER + 1.0, 1.4, 13.6, 7.6, 0.2, 0.6, 31), (b, -0.2, 13.8, 7.8, 0, 0.6, 31)])
        self.fstops = [(0, 18)]
        self.sfx = [(self.a, "whoosh", 0.16), (BUSY, "tick", 0.06), (CF, "scan", 0.12), *[(SC + 0.09 * k, "tick", 0.025) for k in range(18)], (STOP, "sink", 0.3), (BUSIER, "boom", 0.3)]
        ease_ = (0.94, 0.86, 0.72, 0.55, 0.40)                       # 从好猜到难猜
        self.conf = [[ease_[r] * (1 - 0.015 * k) for k in range(self.G)] for r in range(self.Q)]
        cand = []
        for r in range(self.Q):
            a = 1.0
            for k in range(self.G):
                a *= self.conf[r][k]
                cand.append((a, r, k))
        self.order = [(r, k) for _, r, k in sorted(cand, reverse=True)]      # 按存活概率排队

    def build(self):
        self.cell = self.pool(self.Q * self.G, (0.54, 0.54, 0.18), name="sc", line=0.007, notes=False)

    def xy(self, r, k):
        return (k - 3.5) * 0.92, (2 - r) * 0.92

    def update(self, t):
        c = self.s.c
        A, ALL, LD, CF, SC, STOP, AD, BUSIER = c("ask"), c("ask", "全部验"), c("load"), c("conf", "置信度头"), c("sched"), c("sched", "就停手"), c("adapt"), c("adapt", "越忙")
        rank = {rk: i for i, rk in enumerate(self.order)}
        for n, o in enumerate(self.cell):
            r, k = divmod(n, self.G)
            g = ease((t - self.a + 0.5 - 0.012 * n) / 0.7)
            show_conf = ramp(t, CF - 0.2 + 0.015 * n, CF + 0.4 + 0.015 * n)
            i = rank[(r, k)]
            chosen = ramp(t, SC + 0.09 * i, SC + 0.25 + 0.09 * i) if i < 24 else 0.0
            busy = ramp(t, BUSIER, BUSIER + 0.8)
            chosen *= 1 - busy * (i >= 12)
            surv = math.prod(self.conf[r][:k + 1])
            all_lit = ramp(t, ALL - 0.2, ALL + 0.4) * (1 - ramp(t, LD - 0.2, LD + 0.4))
            z = 0.2 + 2.3 * surv * show_conf
            show(o, (*self.xy(r, k), z * 0.5), (0.08 + 0.34 * chosen + 0.20 * all_lit, 1, 1.0 if chosen > 0.3 else 0.0, 1 - g), scale=(1, 1, max(z / 0.36, 0.001)))

    def tags(self, t):
        c = self.s.c
        ALL, LD, BUSY, CF, HEAD, SC, STOP, AD, BUSIER = (
            c("ask", "全部验"), c("load"), c("load", "繁忙的时候"), c("conf"), c("conf", "置信度头"), c("sched"), c("sched", "就停手"), c("adapt"), c("adapt", "越忙"))
        out = [(-4.4, (2 - r) * 0.92, 0.3, T(("好猜", "", "中等", "", "难猜")[r], ("easy", "", "medium", "", "hard")[r]), "R24", ramp(t, self.a + 0.6, self.a + 1.1), LIGHT) for r in (0, 2, 4)]
        head = (0, 2.9, 3.9)
        return out + [
            (*head, T("5 个请求，各猜了 8 个字", "5 requests, 8 drafted tokens each"), -27, ramp(t, ALL, ALL + 0.4) * (1 - ramp(t, BUSY - 0.3, BUSY + 0.2)), LIGHT),
            (*head, T("繁忙时，多验一个废字就是挤占别人", "when busy, a doomed token steals room"), -27, ramp(t, BUSY + 0.3, BUSY + 0.8) * (1 - ramp(t, HEAD - 0.3, HEAD + 0.2)), LIGHT),
            (*head, T("柱高 = 存活概率（置信度连乘）", "height = survival probability"), -27, ramp(t, HEAD + 0.4, HEAD + 0.9) * (1 - ramp(t, SC, SC + 0.4)), LIGHT),
            (*head, T("从最高的开始放进批里，吞吐一降就停", "add the tallest first; stop when throughput falls"), -27, ramp(t, SC + 0.4, SC + 0.9) * (1 - ramp(t, BUSIER - 0.3, BUSIER + 0.2)), LIGHT),
            (*head, T("越忙，整体验得越短", "the busier, the shorter"), -29, ramp(t, BUSIER + 0.3, BUSIER + 0.8), LIGHT),
            (0, -2.9, 0.0, T("示意图", "illustration"), -20, ramp(t, STOP, STOP + 0.5), LIGHT)]


# ── 上线 ───────────────────────────────────────────────────────────
class Live(World):
    lights = SOFT

    def __init__(self, s):
        c = s.c
        super().__init__(s, "live", s.end("adapt") + 0.6, s.end("after") + 0.7)
        A, PROD, SP, PCT, V4, THREE, FIVE, AF, FROZEN, b = (
            c("live"), c("live", "线上服务"), c("speed"), c("speed", "百分之六十到八十五"), c("v41"), c("v41", "只有三层"), c("v41", "一次提议五个位置"), c("after"), c("after", "大模型冻住不动"), self.b)
        self.cams = path(self.a, b, [(self.a, -7.6, 13.0, 5.6, -1.2, 1.6, 33), (SP + 0.8, -2.0, 13.8, 6.0, -0.4, 1.7, 32), (PCT + 1.0, 1.6, 14.0, 6.0, 0.4, 1.8, 31),
                                     (V4 + 0.8, -2.4, 13.6, 6.0, -0.2, 1.8, 31), (FIVE + 1.0, 1.8, 14.0, 6.2, 0.4, 1.8, 31), (AF + 0.8, -1.2, 14.4, 6.2, -0.2, 1.8, 31), (b, 0.4, 14.8, 6.2, 0, 1.8, 31)])
        self.fstops = [(0, 14)]
        self.sfx = [(self.a, "whoosh", 0.16), (PCT, "boom", 0.32), (V4, "whoosh", 0.18), *[(THREE + 0.15 * k, "tick", 0.05) for k in range(3)],
                    *[(FIVE + 0.1 * k, "tick", 0.04) for k in range(5)], (FROZEN, "sink", 0.3)]

    def build(self):
        self.bars = self.pool(3, (0.65, 0.5, 0.5), name="vb", line=0.009, notes=False)
        self.blocks = self.pool(3, (1.1, 0.5, 0.20), name="vk", line=0.009, notes=False)
        self.slots = self.pool(5, (0.40, 0.4, 0.40), name="vs", line=0.008, notes=False)
        self.main = self.pool(7, (1.4, 0.5, 0.17), name="vm", line=0.009, notes=False)

    def update(self, t):
        c = self.s.c
        SP, PCT, V4, THREE, FIVE, AF, FROZEN = c("speed"), c("speed", "百分之六十到八十五"), c("v41"), c("v41", "只有三层"), c("v41", "一次提议五个位置"), c("after"), c("after", "大模型冻住不动")
        away = ramp(t, V4 - 0.5, V4 + 0.2)
        for k, o in enumerate(self.bars):                            # 原 MTP = 1，快 60%～85%
            g = ease((t - self.a + 0.5 - 0.1 * k) / 0.7)
            up = ramp(t, PCT - 0.3, PCT + 0.5)
            v = (1.0, 1.0 + 0.60 * up, 1.0 + 0.85 * up)[k]
            hv = 1.7 * v
            show(o, ((k - 1) * 2.2, 0, hv * 0.5), (0.12 + 0.26 * up * (k > 0), 1, 0.0 if k == 0 else 1.0, max(1 - g, away)), scale=(1, 1, hv))
        for k, o in enumerate(self.blocks):
            g = ease((t - V4 + 0.3 - 0.12 * k) / 0.5)
            show(o, (2.2, 0, 0.3 + k * 0.56), (0.13 + 0.24 * ramp(t, THREE + 0.15 * k, THREE + 0.4 + 0.15 * k), 1, 0.0, 1 - g))
        for k, o in enumerate(self.slots):
            g = ease((t - FIVE + 0.2 - 0.1 * k) / 0.5)
            show(o, (0.2 + k * 1.0, 0, 2.9), (0.13 + 0.28 * ramp(t, FIVE + 0.1 * k, FIVE + 0.35 + 0.1 * k), 1, 0.0, 1 - g))
        froz = ramp(t, FROZEN - 0.2, FROZEN + 0.6)
        for k, o in enumerate(self.main):
            g = ease((t - V4 + 0.4 - 0.05 * k) / 0.6)
            show(o, (-3.2, 0, 0.22 + k * 0.48), (0.14 - 0.07 * froz + 0.02 * math.sin(2 * t + k) * (1 - froz), 1, 1.0, 1 - g))

    def tags(self, t):
        c = self.s.c
        A, PROD, SP, PCT, V4, THREE, FIVE, AF, FROZEN = (
            c("live"), c("live", "线上服务"), c("speed"), c("speed", "百分之六十到八十五"), c("v41"), c("v41", "只有三层"), c("v41", "一次提议五个位置"), c("after"), c("after", "大模型冻住不动"))
        off = 1 - ramp(t, V4 - 0.5, V4)
        return [
            (0, 0, 4.4, T("DeepSeek V4 线上服务", "DeepSeek V4 production serving"), -29, ramp(t, PROD + 0.3, PROD + 0.8) * off, LIGHT),
            (-2.2, 0, -0.4, T("原来的 MTP", "previous MTP"), -25, ramp(t, SP + 0.3, SP + 0.8) * off, LIGHT),
            (0, 0, -0.4, "DSpark +60%", -25, ramp(t, PCT, PCT + 0.5) * off, LIGHT),
            (2.2, 0, -0.4, "DSpark +85%", -25, ramp(t, PCT + 0.2, PCT + 0.7) * off, LIGHT),
            (0, 0, 3.75, T("V4-Flash 单用户速度，总吞吐相同（arXiv 2607.05147）", "V4-Flash per-user speed at equal throughput (arXiv 2607.05147)"), -23, ramp(t, PCT + 0.6, PCT + 1.1) * off, LIGHT),
            (-3.2, 0, 4.1, T("主干", "backbone"), -27, ramp(t, V4 + 0.5, V4 + 1.0), LIGHT),
            (2.2, 0, -0.45, T("草稿器：3 层，只看最近 128 个字", "drafter: 3 layers, last 128 tokens"), -25, ramp(t, THREE + 0.4, THREE + 0.9), LIGHT),
            (2.2, 0, 3.9, T("一次提议 5 个位置", "5 positions per pass"), -26, ramp(t, FIVE + 0.4, FIVE + 0.9), LIGHT),
            (-3.2, 0, -0.45, T("训草稿器时主干冻结", "frozen while the drafter trains"), -25, ramp(t, FROZEN + 0.3, FROZEN + 0.8), LIGHT)]


# ── 小结 ───────────────────────────────────────────────────────────
class Recap(World):
    lights = SOFT

    def __init__(self, s):
        c = s.c
        super().__init__(s, "recap", s.end("after") + 0.6, s.ref_total)
        A, R1, R2, R3, E, ENOUGH, RNN, b = c("recap"), c("recap", "不改输出分布"), c("recap", "补上依赖"), c("recap", "忙不忙"), c("exercise"), c("exercise", "还够用吗"), c("exercise", "R N N 头"), self.b
        end = s.end("exercise")
        self.end = end
        self.cams = path(self.a, b, [(self.a, -8.6, 13.0, 5.4, -1.6, 1.3, 32), (R1 + 0.6, -3.6, 13.8, 5.6, -0.6, 1.3, 32), (R2 + 0.8, 0.6, 14.4, 5.6, 0.2, 1.3, 32),
                                     (R3 + 0.8, 3.4, 14.0, 5.6, 0.8, 1.3, 32), (E + 0.4, -0.8, 15.0, 6.0, 0, 1.4, 32), (RNN + 1.0, 1.4, 14.8, 5.8, 0.3, 1.4, 32), (end + 0.6, 0.0, 15.4, 6.0, 0, 1.4, 32), (b, -0.8, 16.0, 6.2, 0, 1.4, 32)])
        self.fstops = [(0, 12), (E, 18)]
        self.sfx = [(self.a, "whoosh", 0.14), (R1, "sink", 0.2), (R2, "boom", 0.25), (R3, "boom", 0.3), (E, "whoosh", 0.16), (RNN, "tick", 0.06), (end - 0.2, "whoosh", 0.2)]

    def build(self):
        self.eq = self.pool(6, (0.24, 0.4, 0.5), name="re", line=0.007, notes=False)
        self.link = self.pool(7, (0.24, 0.4, 0.30), name="rl", line=0.007, notes=False)
        self.load = self.pool(6, (0.30, 0.4, 0.5), name="rd", line=0.007, notes=False)

    def update(self, t):
        c = self.s.c
        A, R1, R2, R3, E = c("recap"), c("recap", "不改输出分布"), c("recap", "补上依赖"), c("recap", "忙不忙"), c("exercise")
        for k, o in enumerate(self.eq):                              # 左：两组一样高
            g = ease((t - self.a + 0.5 - 0.05 * k) / 0.7)
            hv = (1.5, 0.7, 1.1)[k % 3]
            show(o, (-4.6 + (k % 3) * 0.55 + (k // 3) * 2.0 - 1.0, 0, hv * 0.5), (0.13 + 0.22 * ramp(t, R1, R1 + 0.6), 1, 1.0, 1 - g), scale=(1, 1, hv))
        for k, o in enumerate(self.link):                            # 中：位置之间连起来
            g = ease((t - self.a + 0.5 - 0.05 * k) / 0.7)
            link = k % 2 == 1
            lit = ramp(t, R2 + 0.08 * k, R2 + 0.5 + 0.08 * k)
            show(o, ((k - 3) * 0.55, 0, 0.9), (0.12 + 0.24 * lit, 1, 0.0 if link else 1.0, max(1 - g, link * (1 - lit))), scale=(0.6 if link else 1, 1, 0.3 if link else 1))
        for k, o in enumerate(self.load):                            # 右：忙了就验得短
            g = ease((t - self.a + 0.5 - 0.05 * k) / 0.7)
            busy = ramp(t, R3, R3 + 0.8)
            hv = (2.0, 1.75, 1.5, 1.25, 1.0, 0.75)[k] * (1 - busy * (k >= 3) * 0.75)
            show(o, (4.6 + (k - 2.5) * 0.66, 0, hv * 0.5), (0.12 + 0.20 * busy * (k < 3), 1, 0.0 if (k >= 3 and busy > 0.4) else 1.0, 1 - g), scale=(1, 1, hv))

    def tags(self, t):
        c = self.s.c
        R1, R2, R3, ENOUGH, RNN = c("recap", "不改输出分布"), c("recap", "补上依赖"), c("recap", "忙不忙"), c("exercise", "还够用吗"), c("exercise", "R N N 头")
        off = 1 - ramp(t, ENOUGH - 0.5, ENOUGH - 0.1)
        return [
            (-4.6, 0, 2.6, T("输出分布不变", "same output distribution"), -26, ramp(t, R1 + 0.3, R1 + 0.8) * off, LIGHT),
            (0, 0, 2.6, T("位置之间补上依赖", "restore the dependency"), -26, ramp(t, R2 + 0.3, R2 + 0.8) * off, LIGHT),
            (4.6, 0, 2.9, T("忙了就少验", "verify less when busy"), -26, ramp(t, R3 + 0.3, R3 + 0.8) * off, LIGHT),
            (0, 0, 2.6, T("只看前一个字，还够用吗？", "is one token of memory enough?"), -28, ramp(t, ENOUGH + 0.3, ENOUGH + 0.8) * (1 - ramp(t, RNN, RNN + 0.4)), LIGHT),
            (0, 0, 2.6, T("试试 RNN 头", "try the RNN head"), -29, ramp(t, RNN + 0.3, RNN + 0.8), LIGHT)]


T = None


def film(lang):
    global T
    T = (lambda zh, en: zh) if lang == "zh" else (lambda zh, en: en)
    s = Story(EP, lang, LINES)
    c, e = s.c, s.end
    worlds = [Draft(s), Lossless(s), Time(s), Collide(s), Markov(s), Sched(s), Live(s), Recap(s)]
    end_card(worlds[-1], s.end("exercise"))
    B, M, G = "Semibold", "Medium", "Regular"
    cap = lambda text, at: (28, G, [(text, at)])
    X, Y = 0.06, 0.08
    big = lambda key, end, text, at, *more: (c(key), end, X, Y, LIGHT, [(72, B, [(text, at)]), *more])
    nxt = lambda key: c(key) - 0.05
    ds = T("DSpark，arXiv 2607.05147", "DSpark, arXiv 2607.05147")
    texts = [
        (1.2, c("slow") - 0.5, 0.07, 0.36, INK, [(34, M, [(T("前沿模型拆解  ·  第十集", "Frontier LLMs, Dissected  ·  Episode 10"), 1.4)]), (T(104, 90), B, [(T("新一代", "Speculative"), c("title", "投机解码"))]), (T(104, 90), B, [(T("投机解码", "Decoding"), c("title", "投机解码") + 0.6)])]),
        (c("slow") + 1.4, nxt("idea"), X, Y, INK, [(72, B, [(T("一个字，过一遍整个模型", "One token, one full pass"), c("slow", "整个模型过一遍"))])]),
        big("idea", nxt("keep"), T("先猜一段，再一次验完", "Guess a stretch, check it in one go"), c("idea", "先猜一段")),
        big("keep", e("keep") + 0.4, T("猜对就收，猜错就换", "Keep the hits, replace the first miss"), c("keep", "第一个猜错的地方")),
        big("lossless", nxt("safe"), T("无损：输出分布完全一样", "Lossless: the same output distribution"), c("lossless", "概率比")),
        big("safe", e("safe") + 0.4, T("草稿差，只会慢", "A poor drafter only costs speed"), c("safe", "不会答错")),
        big("time", nxt("three"), T("每个字耗时 = (猜 + 验) ÷ τ", "time per token = (draft + verify) / τ"), c("time", "除以这一轮拿到的字数")),
        big("three", nxt("first"), T("猜得快 · 猜得准 · 验得巧", "Faster · better · smarter"), c("three", "猜得快")),
        big("first", nxt("serial"), T("第一代：小头，一个接一个", "First generation: a small head, one by one"), c("first", "一个字接一个字")),
        big("serial", nxt("dflash"), T("猜八个字，跑八遍", "Eight guesses, eight passes"), c("serial", "就要跑八遍")),
        big("dflash", nxt("hidden"), T("DFlash：整块一次出", "DFlash: the whole block in one pass"), c("dflash", "整块一起出")),
        big("hidden", e("hidden") + 0.4, T("读大模型的隐藏特征", "It reads the target's hidden features"), c("hidden"), cap(T("DFlash，arXiv 2602.06036", "DFlash, arXiv 2602.06036"), c("hidden", "超过六倍"))),
        big("flaw", nxt("blind"), T("并行猜，有个先天的毛病", "Parallel guessing has a flaw"), c("flaw", "先天的毛病")),
        big("blind", nxt("example"), T("位置之间互不知情", "Positions cannot see each other"), c("blind", "不知道第一个字")),
        big("example", nxt("half"), T("of course / no problem → of problem", "of course / no problem → of problem"), c("example", "拼出 of problem")),
        big("half", nxt("decay"), T("小例子里，一半草稿撞车", "In the tiny example, half of drafts collide"), c("half", "一半的草稿")),
        big("decay", e("decay") + 0.4, T("越往后，接受率越低", "The later the position, the lower"), c("decay", "掉得越快")),
        big("dspark", nxt("head"), T("DSpark：并行主干 + Markov 头", "DSpark: parallel backbone + Markov head"), c("dspark", "很轻的 Markov 头"), cap(T(ds, ds), c("dspark", "很轻的 Markov 头") + 0.5)),
        big("head", nxt("lift"), T("只看前一个字，加一个偏置", "One previous token, one bias"), c("head", "加一个偏置")),
        big("lift", nxt("lowrank"), T("抽到 of → 抬高 course", "Sampled “of” → lift “course”"), c("lift", "抬高 course")),
        big("lowrank", nxt("curve"), T("低秩分解，保证够轻", "Low rank keeps it light"), c("lowrank", "两个低秩矩阵")),
        big("curve", nxt("tau"), T("接受率：三成 → 八成", "Acceptance: about 30% → 80%"), c("curve", "三成左右"), cap(T("模拟，Notebook 第 4 节", "Simulation, notebook section 4"), c("curve", "八成上下"))),
        big("tau", e("tau") + 0.4, T("每轮 2.8 个字 → 5.2 个字", "2.8 → 5.2 tokens per round"), c("tau", "五点二个")),
        big("ask", nxt("load"), T("猜出来的，要全部验吗？", "Should every guess be verified?"), c("ask", "全部验")),
        big("load", nxt("conf"), T("看服务器忙不忙", "It depends on how busy the server is"), c("load", "繁忙的时候")),
        big("conf", nxt("sched"), T("置信度头：这一位能过吗", "Confidence head: will this one pass?"), c("conf", "置信度头")),
        big("sched", nxt("adapt"), T("按存活概率放进批里", "Fill the batch by survival probability"), c("sched"), cap(ds + " §3.2", c("sched", "就停手"))),
        big("adapt", e("adapt") + 0.4, T("好猜多验，难猜少验", "Longer for easy, shorter for hard"), c("adapt")),
        big("live", nxt("speed"), T("已经在线上跑", "Already in production"), c("live", "线上服务")),
        big("speed", nxt("v41"), T("单用户速度快 60%–85%", "Per-user speed up 60%–85%"), c("speed", "百分之六十到八十五"), cap(ds + T("（对比 MTP-1）", " (vs MTP-1)"), c("speed", "百分之六十到八十五") + 0.5)),
        big("v41", nxt("after"), T("V4.1-Flash：3 层草稿器，5 个位置", "V4.1-Flash: 3-layer drafter, 5 positions"), c("v41", "只有三层"), cap(T("DeepSeek-V4.1-Flash，arXiv 2609.19969", "DeepSeek-V4.1-Flash, arXiv 2609.19969"), c("v41", "一次提议五个位置"))),
        big("after", e("after") + 0.4, T("预训练之后单独训", "Trained separately, after pre-training"), c("after", "大模型冻住不动")),
        (c("recap"), nxt("exercise"), X, Y, LIGHT, [(56, B, [(T("分布不变 ", "same distribution "), c("recap", "不改输出分布")), (T("· 补上依赖 ", "· restore dependency "), c("recap", "补上依赖")), (T("· 看负载验", "· verify by load"), c("recap", "忙不忙"))])]),
        (c("exercise"), e("exercise") - 0.1, X, Y, LIGHT, [(60, B, [(T("练习：只看前一个字，够吗？", "Exercise: is one token enough?"), c("exercise", "还够用吗"))]), (40, M, [(T("试试论文里的 RNN 头", "try the paper's RNN head"), c("exercise", "R N N 头"))])]),
        (e("exercise") + 1.4, s.ref_total + 2, 0.07, 0.38, INK, [(34, M, [(T("下一集", "Next"), e("exercise") + 1.5)]), (T(100, 80), B, [(T("低精度与", "Low Precision"), e("exercise") + 1.7)]), (T(100, 80), B, [(T("软硬协同", "and Co-Design"), e("exercise") + 1.9)])]),
    ]
    return s, worlds, texts
