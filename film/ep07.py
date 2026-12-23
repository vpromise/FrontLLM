"""第 7 集《查表式记忆》。贯穿全集的例子：一个名字——模型是把它算出来，还是查出来。"""
import json
import math

import numpy as np

import stage as S
from stage import ease, ramp
from story import ROOT, Story
from world import INK, LIGHT, Tube, World, clamp, pop, show, end_card

EP = "ep07-lookup-memory"
R = json.loads((ROOT / EP / "results.json").read_text())
LINES = [
    ("title", "欢迎收看", 0.7, [("第七集", "This is episode"), ("查表式记忆", "Lookup-Table Memory")]),
    ("spell", "模型要认出", 0.5, [("它没有别的办法", "a model has no other"), ("一点点拼出来", "piece by piece")]),
    ("sim", "这是在用计算", 0.5, [("从来就没有", "has never had")]),
    ("axis", "MoE 解决的是", 0.5, [("叫条件记忆", "conditional memory")]),
    ("engram", "名字叫 Engram", 1.1, [("查一行表", "one row of a table"), ("不花一个浮点", "not a single floating")]),
    ("key", "键是什么", 0.5, [("最近的几个 token", "The last few tokens")]),
    ("split", "可子词分词器", 0.5, [("分成不同的 ID", "three different ids")]),
    ("slice", "同一个词被拆成", 0.5, [("每把只分到", "each getting only")]),
    ("fold", "所以第一步是", 0.6, [("折叠成同一个 ID", "fold them into one"), ("有效规模掉两成三", "drops by twenty three")]),
    ("space", "第二步是哈希", 0.5, [("不可能逐个开参数", "cannot give each one")]),
    ("prime", "一个轻量的", 0.5, [("砸进一张表", "into a table"), ("取素数", "a prime number")]),
    ("heads", "单头一定会撞车", 0.5, [("每个阶开八个头", "each order gets eight")]),
    ("pow", "两个 N-gram 要在", 1.1, [("才会被模型真的", "only truly confused"), ("八次方", "eighth power")]),
    ("prior", "查出来的东西是", 0.5, [("哈希会撞", "Hashes collide")]),
    ("gate", "所以它不直接", 0.5, [("当前的隐状态当查询", "hidden state is the Query"), ("算出一个标量门", "one scalar gate")]),
    ("shut", "对得上", 0.5, [("门趋近零", "drives it toward zero")]),
    ("three", "模拟里这三种", 1.1, [("一致的门是一", "a match gives one"), ("矛盾的门是零", "a contradiction gives zero")]),
    ("ask", "那么问题来了", 0.5, [("多少给专家", "how much goes to experts")]),
    ("ushape", "论文把这个比例", 0.5, [("画出来是一条 U 形", "traces a U")]),
    ("allexp", "全给专家不好", 0.5, [("只能靠深度", "rebuilt layer by layer")]),
    ("allmem", "全给记忆也不好", 0.5, [("要动脑子的事", "anything that needs thinking")]),
    ("best", "最低点在百分之", 0.5, [("两成到两成五", "twenty to twenty five")]),
    ("loss", "十B 的规模上", 0.5, [("一点七一零九", "one point seven one zero nine")]),
    ("toy", "Notebook 里的玩具", 1.1, [("同样落在百分之八十", "also lands at eighty")]),
    ("eng", "这件事还有一个", 0.5, [("MoE 给不了的", "MoE cannot give you")]),
    ("wait", "MoE 选哪个专家", 0.5, [("只取决于输入的 token", "only on the input tokens")]),
    ("known", "序列一进来", 0.5, [("就全定了", "already fixed")]),
    ("pre", "于是可以在前面", 0.5, [("从主机内存搬过来", "from host memory")]),
    ("drop", "论文把一千亿", 0.6, [("只掉百分之一点九", "only one point nine")]),
    ("zipf", "还有一个帮忙的", 0.5, [("挡掉了九成", "ninety percent of the slow")]),
    ("tier", "热的留在显存", 1.1, [("再长的尾放硬盘", "very long tail on disk")]),
    ("blunt", "最有意思的证据", 0.5, [("很粗暴的实验", "very blunt experiment")]),
    ("zero", "训练完之后", 0.5, [("骨干一个字不改", "leaving the backbone")]),
    ("fact", "事实知识塌了", 0.5, [("只剩两成九", "keeps only twenty nine")]),
    ("read", "可阅读理解", 0.5, [("保住八成一", "holding eighty one")]),
    ("moved", "知识真的被搬进", 1.1, [("还留在骨干里", "stayed in the backbone")]),
    ("recap", "记住三件事", 0.6, [("缺的是一个查表原语", "was a lookup primitive"), ("必须先规范化", "normalized before"), ("两成的参数拿去记忆", "twenty percent of your")]),
    ("exercise", "给你留一道题", 3.8, [("改成“用隐状态选槽位”", "picking a slot with"), ("还能不能提前预取", "can you still prefetch")]),
]
SOFT = (("key", (-9, -16, 17), (0, 0, 0), (9, 3), 2600, "#DDE6FF", 0.25), ("rim", (10, 22, 9), (0, 2, 0), (16, 1.6), 1500, "#9DB8FF", 0.0), ("kick", (-22, 8, 6), (0, 0, 1), (8, 1.2), 1100, "#FFC9A0", 0.0))


# ── 开场：用计算把一个名字拼出来 ───────────────────────────────────
class Spell(World):
    dark_at_start = False
    LAYERS, PIECES = 7, 5

    def __init__(self, s):
        c = s.c
        super().__init__(s, "spell", 0.0, s.end("engram") + 0.7)
        A, NOWAY, BIT, SIM, NEVER, AX, COND, EN, ROW, FREE, b = c("spell"), c("spell", "它没有别的办法"), c("spell", "一点点拼出来"), c("sim"), c("sim", "从来就没有"), c("axis"), c("axis", "叫条件记忆"), c("engram"), c("engram", "查一行表"), c("engram", "不花一个浮点"), self.b
        self.real = [(A - 0.2, A + (2.2 if s.lang == "zh" else 1.5), True)]   # 中文这几秒画面是静止的，天空变暗要更缓
        self.cams = [
            (0.0, (-3.0, -13.6, 7.6), (-0.3, 0, 2.3), 34), (A - 0.3, (-4.6, -13.0, 7.0), (-0.5, 0, 2.3), 34), (A + 1.5, (-6.6, -12.0, 6.4), (-0.6, 0, 2.4), 33), (NOWAY + 1.0, (-2.0, -11.0, 5.6), (0, 0, 2.2), 33),
            (BIT + 1.0, (3.6, -12.4, 6.8), (0.6, 0, 2.6), 32), (SIM + 0.8, (-1.0, -13.0, 7.4), (0, 0, 2.6), 32), (NEVER + 1.0, (-4.4, -11.6, 5.8), (-0.8, 0, 2.2), 32),
            (AX + 0.8, (2.2, -12.6, 6.4), (0.4, 0, 2.2), 32), (COND + 1.0, (-1.6, -13.4, 7.0), (0, 0, 2.2), 31), (EN + 0.8, (-4.0, -12.0, 5.2), (-0.6, 0, 1.8), 31), (ROW + 1.0, (2.6, -12.2, 5.6), (0.5, 0, 1.8), 31), (FREE + 1.0, (-0.6, -13.0, 6.2), (0, 0, 2.0), 31), (b, (0.6, -13.4, 6.4), (0, 0, 2.0), 31)]
        self.fstops = [(0, 30), (A + 1.2, 9), (SIM, 14)]
        self.sfx = [*[(0.5 + 0.05 * k, "tick", 0.02) for k in range(8)], (A - 0.3, "whoosh", 0.18), *[(NOWAY + 0.1 + 0.16 * k, "tick", 0.04) for k in range(7)], (BIT, "boom", 0.3), (SIM, "scan", 0.1), (NEVER, "whoosh", 0.18), (AX, "whoosh", 0.16), (COND, "boom", 0.3), (EN, "sink", 0.28), (ROW, "tick", 0.07), (FREE, "boom", 0.32)]

    def build(self):
        self.stack = self.pool(self.LAYERS, (1.9, 0.5, 0.17), name="sl", line=0.014)
        self.bits = self.pool(self.PIECES, (0.3, 0.3, 0.3), name="sb", line=0.010, notes=False)
        self.name = self.pool(1, (1.5, 0.36, 0.36), name="sn", line=0.014)[0]
        self.table = self.pool(14, (1.5, 0.19, 0.055), name="st", line=0.008, notes=False)
        self.hit = self.pool(1, (1.55, 0.21, 0.075), name="sh", line=0.010, notes=False)[0]

    def update(self, t):
        c = self.s.c
        A, NOWAY, BIT, SIM, NEVER, AX, COND, EN, ROW, FREE = c("spell"), c("spell", "它没有别的办法"), c("spell", "一点点拼出来"), c("sim"), c("sim", "从来就没有"), c("axis"), c("axis", "叫条件记忆"), c("engram"), c("engram", "查一行表"), c("engram", "不花一个浮点")
        gone = ramp(t, EN - 0.4, EN + 0.3)                           # 计算那一摞让位给查表
        for i, o in enumerate(self.stack):                           # 前几层：全被拿去拼这个名字
            g = ease((t - self.a + 0.5 - 0.09 * i) / 0.7)
            busy = ramp(t, NOWAY + 0.16 * i, NOWAY + 0.6 + 0.16 * i) * (1 - ramp(t, BIT + 0.8, BIT + 1.4))
            moe = ramp(t, AX, AX + 0.6) * (1 - ramp(t, EN - 0.8, EN - 0.3))      # 条件计算：只有少数几层在动
            spark = moe * (0.10 + 0.26 * (i % 3 == int(t * 1.1) % 3)) * (0.6 + 0.4 * math.sin(2.6 * t + 1.9 * i))
            show(o, (0, 0, 0.17 + i * 0.52), (0.12 + 0.30 * busy + spark, 1, 0.0, max(1 - g, gone)))
        done = ease((t - BIT + 0.1) / 0.8)
        for k, o in enumerate(self.bits):                            # 一块块碎片，拼到顶上才成一个名字
            g = ease((t - NOWAY + 0.1 - 0.14 * k) / 0.5)
            up = ease((t - NOWAY - 0.2 - 0.18 * k) / 0.9)
            x = (k - (self.PIECES - 1) / 2) * 0.84
            show(o, (x * (1 - 0.55 * up), 0, 0.5 + 3.6 * up), (0.13 + 0.26 * up, 1, 0.0, max(1 - g, done, gone)))
        show(self.name, (0, 0, 4.1), (0.16 + 0.26 * pop(t, BIT + 0.6, 0.7) + 0.07 * ramp(t, BIT + 1.2, BIT + 1.8) * (1 + math.sin(2.1 * t)), 1, 0.0, max(1 - done, gone)))
        born = ease((t - EN + 0.2) / 0.8)
        for n, o in enumerate(self.table):                           # 换成一张表：只亮一行
            g = ease((t - EN + 0.1 - 0.03 * n) / 0.6)
            show(o, (0, 0, 0.3 + n * 0.42), (0.10, 1, 1.0, 1 - g))
        lit = ease((t - ROW + 0.1) / 0.5)
        show(self.hit, (0, -0.22, 0.3 + 9 * 0.42), (0.18 + 0.50 * lit * (0.75 + 0.25 * math.sin(4.0 * t)), 1, 1.0, 1 - lit))

    def tags(self, t):
        c = self.s.c
        BIT, COND, ROW, FREE = c("spell", "一点点拼出来"), c("axis", "叫条件记忆"), c("engram", "查一行表"), c("engram", "不花一个浮点")
        off = 1 - ramp(t, COND + 0.6, COND + 1.0)
        return [
            (0, 0, 4.9, T("七层算出一个名字", "seven layers to spell one name"), -32, ramp(t, BIT + 0.6, BIT + 1.0) * off, LIGHT),
            (0, 0, -0.5, T("条件计算（MoE） + 条件记忆（Engram）", "conditional compute (MoE) + conditional memory (Engram)"), -28, ramp(t, COND + 0.3, COND + 0.8) * (1 - ramp(t, ROW - 0.4, ROW)), LIGHT),
            (2.0, 0, 0.3 + 9 * 0.42, T("一次哈希，查一行", "one hash, one row"), "L30", ramp(t, ROW + 0.3, ROW + 0.8), LIGHT),
            (2.0, 0, 0.3 + 9 * 0.42 - 0.75, T(f"每 token 取 {R['cost']['rows_per_token']} 行 · 0 FLOPs", f"{R['cost']['rows_per_token']} rows per token · 0 FLOPs"), "L26", ramp(t, FREE + 0.3, FREE + 0.8), LIGHT)]


# ── 词表投影：几种写法折叠成一把钥匙 ───────────────────────────────
class Fold(World):
    lights = SOFT
    N = 6

    def __init__(self, s):
        c = s.c
        super().__init__(s, "fold", s.end("engram") + 0.6, s.end("fold") + 0.7)
        A, TOK, SPL, IDS, SLI, EACH, FO, ONE, CUT, b = c("key"), c("key", "最近的几个 token"), c("split"), c("split", "分成不同的 ID"), c("slice"), c("slice", "每把只分到"), c("fold"), c("fold", "折叠成同一个 ID"), c("fold", "有效规模掉两成三"), self.b
        self.cams = [
            (self.a, (-9.6, -10.0, 4.4), (-1.4, 0, 1.2), 33), (TOK + 0.8, (-2.4, -10.8, 4.0), (0, 0, 1.2), 33), (SPL + 0.8, (3.2, -10.0, 4.6), (0.8, 0, 1.4), 32), (IDS + 1.0, (0.4, -11.6, 5.2), (0, 0, 1.5), 32),
            (SLI + 0.8, (-3.6, -10.4, 4.2), (-0.6, 0, 1.3), 32), (EACH + 1.0, (2.0, -11.0, 4.6), (0.4, 0, 1.3), 32), (FO + 0.8, (-1.2, -11.8, 5.0), (0, 0, 1.3), 31), (ONE + 1.0, (2.6, -11.2, 4.4), (0.5, 0, 1.2), 31), (CUT + 1.0, (-1.6, -12.2, 5.4), (0, 0, 1.2), 31), (b, (0.4, -12.0, 5.2), (0, 0, 1.2), 31)]
        self.fstops = [(0, 9), (ONE, 13)]
        self.sfx = [(self.a, "whoosh", 0.16), *[(TOK + 0.1 + 0.1 * k, "tick", 0.03) for k in range(5)], (SPL, "boom", 0.26), (IDS, "scan", 0.1), (SLI, "whoosh", 0.16), (FO, "sink", 0.3), *[(ONE + 0.1 + 0.08 * k, "tick", 0.035) for k in range(6)], (ONE + 0.9, "boom", 0.32), (CUT, "boom", 0.26)]
        self.C = R["compress"]

    def build(self):
        self.gram = self.pool(4, (0.52, 0.34, 0.2), name="fg", line=0.012)
        self.keys = self.pool(self.N, (0.40, 0.30, 0.16), name="fk", line=0.010, notes=False)
        self.one = self.pool(1, (0.62, 0.42, 0.26), name="fo", line=0.014, notes=False)[0]
        self.sig = self.pool(self.N, (0.08, 0.08, 0.3), name="fs", line=0.006, notes=False)

    def update(self, t):
        c = self.s.c
        A, TOK, SPL, IDS, SLI, EACH, FO, ONE, CUT = c("key"), c("key", "最近的几个 token"), c("split"), c("split", "分成不同的 ID"), c("slice"), c("slice", "每把只分到"), c("fold"), c("fold", "折叠成同一个 ID"), c("fold", "有效规模掉两成三")
        merge = ease((t - ONE + 0.1) / 1.0)
        for k, o in enumerate(self.gram):                            # 最近的几个 token = 键
            g = ease((t - self.a + 0.5 - 0.12 * k) / 0.7)
            on = ramp(t, TOK + 0.1 * k, TOK + 0.5 + 0.1 * k)
            show(o, ((k - 1.5) * 1.22, 2.9, 0.20), (0.12 + 0.24 * on, 1, 0.0, max(1 - g, 0.55 * merge)))
        for i, o in enumerate(self.keys):                            # 同一个词的六种写法，各占一个 ID
            g = ease((t - self.a + 0.5 - 0.05 * i) / 0.7)            # 早早暗着在场，说到分词才点亮
            lit = ramp(t, SPL + 0.07 * i, SPL + 0.5 + 0.07 * i)
            x = (i - (self.N - 1) / 2) * 1.08
            show(o, (x * (1 - merge), 0, 0.16), (0.07 + 0.05 * lit + 0.25 * ramp(t, IDS, IDS + 0.5) * (1 - merge), 1, 0.0 if t < FO else 1.0, max(1 - g, merge)))
            sg = ease((t - SLI + 0.2 - 0.06 * i) / 0.5)              # 训练信号被摊薄
            lv = (0.22 + 0.16 * math.sin(2.2 * t + i)) * (1 - merge) + 1.25 * merge
            show(self.sig[i], (x * (1 - merge), 0, 0.5 + lv * 0.5), (0.13 + 0.22 * merge, 1, 0.0 if t < FO else 1.0, max(1 - sg, 0.75 * merge)), scale=(1, 1, max(lv, 0.001)))
        show(self.one, (0, 0, 0.26), (0.14 + 0.30 * ramp(t, ONE + 0.5, ONE + 1.0), 1, 1.0, 1 - merge))

    def tags(self, t):
        c = self.s.c
        IDS, SLI, ONE, CUT = c("split", "分成不同的 ID"), c("slice"), c("fold", "折叠成同一个 ID"), c("fold", "有效规模掉两成三")
        off = 1 - ramp(t, ONE - 0.2, ONE + 0.3)
        return [
            (0, 0, 2.1, T("Apple · _apple · APPLE …", "Apple · _apple · APPLE …"), -30, ramp(t, IDS + 0.2, IDS + 0.7) * off, LIGHT),
            (0, 0, -0.5, T("一个词，六把钥匙", "one word, six keys"), -28, ramp(t, SLI + 0.3, SLI + 0.8) * off, LIGHT),
            (0, 0, 2.1, T("一把钥匙", "one key"), -34, ramp(t, ONE + 0.6, ONE + 1.1), LIGHT),
            (0, 0, -0.5, T("128k 词表，有效规模 −23%", "128k vocabulary, −23% effective size"), -28, ramp(t, CUT + 0.3, CUT + 0.8), LIGHT)]


# ── 多头哈希：砸进素数长度的表 ─────────────────────────────────────
class Hash(World):
    lights = SOFT
    ROWS, HEADS = 18, 8

    def __init__(self, s):
        c = s.c
        super().__init__(s, "hash", s.end("fold") + 0.6, s.end("pow") + 0.7)
        A, NOP, PR, INTO, PRIME, HD, EIGHT, PW, CONF, POW, b = c("space"), c("space", "不可能逐个开参数"), c("prime"), c("prime", "砸进一张表"), c("prime", "取素数"), c("heads"), c("heads", "每个阶开八个头"), c("pow"), c("pow", "才会被模型真的"), c("pow", "八次方"), self.b
        self.cams = [
            (self.a, (-9.0, -11.0, 5.6), (-1.2, 0, 1.8), 33), (NOP + 0.8, (-1.6, -12.0, 6.2), (0, 0, 2.0), 33), (PR + 0.8, (3.4, -10.6, 4.8), (0.8, 0, 1.6), 32), (INTO + 1.0, (0.2, -10.0, 4.2), (0, 0, 1.6), 32),
            (PRIME + 1.0, (-3.4, -10.8, 5.0), (-0.6, 0, 1.7), 32), (HD + 0.8, (1.8, -12.4, 6.6), (0.4, 0, 2.0), 31), (EIGHT + 1.0, (-1.0, -13.0, 7.2), (0, 0, 2.1), 31), (PW + 0.8, (2.8, -11.6, 5.4), (0.6, 0, 1.8), 31), (CONF + 1.0, (-2.2, -12.0, 5.8), (-0.4, 0, 1.8), 31), (POW + 1.0, (0.6, -12.6, 6.2), (0, 0, 1.9), 31), (b, (-0.8, -12.8, 6.4), (0, 0, 1.9), 31)]
        self.fstops = [(0, 9), (EIGHT, 15)]
        self.sfx = [(self.a, "whoosh", 0.16), (NOP, "boom", 0.24), (PR, "whoosh", 0.18), (INTO, "boom", 0.3), (PRIME, "tick", 0.07), *[(HD + 0.1 + 0.1 * k, "tick", 0.03) for k in range(8)], (EIGHT, "sink", 0.3), (PW, "whoosh", 0.16), (POW, "boom", 0.34)]
        self.hz = R["hash"]

    def build(self):
        self.rows = self.pool(self.ROWS, (1.7, 0.16, 0.05), name="hr", line=0.006, notes=False)
        self.gram = self.pool(1, (0.44, 0.3, 0.18), name="hg", line=0.012, notes=False)[0]
        self.heads = self.pool(self.HEADS, (0.17, 0.17, 0.17), name="hh", line=0.008, notes=False)
        self.marks = self.pool(self.HEADS, (1.75, 0.18, 0.07), name="hm", line=0.008, notes=False)
        self.twin = self.pool(1, (0.44, 0.3, 0.18), name="ht", line=0.012, notes=False)[0]
        self.cloud = self.pool(60, (0.13, 0.13, 0.13), name="hc", line=0.004, notes=False)

    def row_z(self, i):
        return 0.3 + i * 0.40

    def update(self, t):
        c = self.s.c
        A, NOP, PR, INTO, PRIME, HD, EIGHT, PW, CONF, POW = c("space"), c("space", "不可能逐个开参数"), c("prime"), c("prime", "砸进一张表"), c("prime", "取素数"), c("heads"), c("heads", "每个阶开八个头"), c("pow"), c("pow", "才会被模型真的"), c("pow", "八次方")
        g0 = ease((t - self.a + 0.5) / 0.8)
        drop = ease((t - INTO + 0.1) / 0.7)
        for i, o in enumerate(self.rows):
            g = ease((t - self.a + 0.5 - 0.02 * i) / 0.7)
            show(o, (0, 0, self.row_z(i)), (0.09, 1, 1.0, 1 - g))
        show(self.gram, (0, 0, 5.4 - 2.2 * drop), (0.14, 1, 0.0, 1 - g0))
        for k, o in enumerate(self.heads):                           # 八个头，各自砸到不同的行
            g = ease((t - HD + 0.2 - 0.09 * k) / 0.6)
            ang = 2 * math.pi * k / self.HEADS
            r = 2.3 + 0.5 * math.sin(1.7 * t + k)
            show(o, (r * math.cos(ang), r * math.sin(ang), 5.4 - 2.2 * drop), (0.12 + 0.2 * math.sin(3.0 * t + k), 1, 1.0, 1 - g))
            row = (3 + 2 * k) % self.ROWS
            mg = ease((t - EIGHT + 0.2 - 0.07 * k) / 0.5)
            show(self.marks[k], (0, 0, self.row_z(row)), (0.13 + 0.26 * mg, 1, 1.0, 1 - mg))
        for q, o in enumerate(self.cloud):                           # 组合空间：N-gram 多到没法逐个开参数
            cg = ease((t - self.a + 0.4 - 0.012 * q) / 0.6) * (1 - ramp(t, INTO - 0.3, INTO + 0.5))
            r1, r2, r3 = (math.sin(12.9898 * (q + 1)) * 43758.5453) % 1.0, (math.sin(78.233 * (q + 1)) * 12345.6789) % 1.0, (math.sin(39.425 * (q + 1)) * 24634.6345) % 1.0
            sx = 1 if q % 2 else -1
            show(o, (sx * (1.7 + 3.3 * r1), -1.3 + 2.6 * r2, 0.5 + 6.8 * r3), (0.07 + 0.07 * math.sin(2.2 * t + q), 1, 0.0, 1 - cg), scale=(1.3, 1.3, 1.3))
        tw = ease((t - CONF + 0.2) / 0.7)                            # 另一个 N-gram：只在一个头上撞上
        show(self.twin, (2.6 * tw, 0, 5.4 - 2.2 * drop + 0.2), (0.13, 1, 0.0, 1 - tw))

    def tags(self, t):
        c = self.s.c
        PRIME, EIGHT, CONF, POW = c("prime", "取素数"), c("heads", "每个阶开八个头"), c("pow", "才会被模型真的"), c("pow", "八次方")
        h1, h3 = self.hz.get("4099x1", 0), self.hz.get("4099x3", 0)
        return [
            (2.2, 0, self.row_z(self.ROWS - 1) + 0.5, T("表长取素数", "prime table length"), "L30", ramp(t, PRIME + 0.2, PRIME + 0.7) * (1 - ramp(t, EIGHT, EIGHT + 0.4)), LIGHT),
            (2.2, 0, self.row_z(self.ROWS - 1) + 0.5, T("8 个头 · 各一张表", "8 heads · one table each"), "L30", ramp(t, EIGHT + 0.4, EIGHT + 0.9) * (1 - ramp(t, POW, POW + 0.4)), LIGHT),
            (-2.4, 0, 1.4, T(f"单头全撞 {h1:.0e} → 三头 {h3:.0e}", f"one head {h1:.0e} → three heads {h3:.0e}"), "R26", ramp(t, POW + 0.3, POW + 0.8), LIGHT)]


# ── 上下文门控：对不上就关门 ───────────────────────────────────────
class Gate(World):
    lights = SOFT
    N = 30

    def __init__(self, s):
        c = s.c
        super().__init__(s, "gate", s.end("pow") + 0.6, s.end("three") + 0.7)
        A, COL, GA, QRY, SCAL, SH, ZERO, TH, ONE, NIL, b = c("prior"), c("prior", "哈希会撞"), c("gate"), c("gate", "当前的隐状态当查询"), c("gate", "算出一个标量门"), c("shut"), c("shut", "门趋近零"), c("three"), c("three", "一致的门是一"), c("three", "矛盾的门是零"), self.b
        self.cams = [
            (self.a, (-9.4, -10.2, 4.0), (-1.2, 0, 1.4), 33), (COL + 0.8, (-2.0, -11.0, 4.4), (0, 0, 1.5), 33), (GA + 0.8, (3.0, -10.2, 3.8), (0.8, 0, 1.4), 32), (QRY + 1.0, (0.0, -9.4, 3.4), (0, 0, 1.4), 32),
            (SCAL + 1.0, (-3.2, -10.6, 4.2), (-0.6, 0, 1.5), 32), (SH + 0.8, (2.2, -11.2, 4.6), (0.4, 0, 1.5), 31), (ZERO + 1.0, (-1.4, -10.4, 4.0), (0, 0, 1.4), 31), (TH + 0.8, (1.6, -12.0, 5.4), (0.2, 0, 1.5), 31), (ONE + 1.0, (-2.4, -11.6, 5.0), (-0.4, 0, 1.4), 31), (NIL + 1.0, (2.4, -11.8, 5.2), (0.5, 0, 1.4), 31), (b, (0.0, -12.2, 5.4), (0, 0, 1.5), 31)]
        self.fstops = [(0, 8), (TH, 14)]
        self.sfx = [(self.a, "whoosh", 0.16), (COL, "boom", 0.24), (GA, "whoosh", 0.18), (QRY, "tick", 0.06), (SCAL, "sink", 0.26), (SH, "boom", 0.22), (ZERO, "sink", 0.3), (TH, "whoosh", 0.16), (ONE, "boom", 0.26), (NIL, "boom", 0.3)]
        self.G = R["gate"]

    def build(self):
        self.mem = self.pool(1, (0.56, 0.4, 0.24), name="gm", line=0.012, notes=False)[0]
        self.hid = self.pool(1, (0.56, 0.4, 0.24), name="gh", line=0.012, notes=False)[0]
        self.door = self.pool(5, (1.25, 0.10, 0.62), name="gd", line=0.010, notes=False)
        self.flow = self.pool(self.N, (0.085, 0.085, 0.085), name="gf", line=0.005, notes=False)

    def update(self, t):
        c = self.s.c
        A, COL, GA, QRY, SCAL, SH, ZERO, TH, ONE, NIL = c("prior"), c("prior", "哈希会撞"), c("gate"), c("gate", "当前的隐状态当查询"), c("gate", "算出一个标量门"), c("shut"), c("shut", "门趋近零"), c("three"), c("three", "一致的门是一"), c("three", "矛盾的门是零")
        if t < TH - 0.2:
            alpha = 1.0 - 0.95 * ramp(t, ZERO - 0.1, ZERO + 0.7)      # 先演示：对不上，门关
        elif t < NIL - 0.2:
            alpha = self.G["一致"]["mean"] if "一致" in self.G else 1.0
        else:
            alpha = self.G["矛盾"]["mean"] if "矛盾" in self.G else 0.0
        gm = ease((t - self.a + 0.5) / 0.8)
        show(self.mem, (0, 5.0, 0.5), (0.13 + 0.2 * ramp(t, COL, COL + 0.6), 1, 0.0, 1 - gm))
        hg = ease((t - self.a + 0.6) / 0.8)
        show(self.hid, (0, -2.6, 0.5), (0.08 + 0.30 * ramp(t, QRY, QRY + 0.6), 1, 1.0, 1 - hg))
        dg = ease((t - self.a + 0.3) / 0.9)
        lit = 0.08 + 0.05 * ramp(t, GA, GA + 0.6) + 0.22 * alpha * ramp(t, SCAL, SCAL + 0.6)
        show(self.door[0], (0, 0, 1.14 + 1.16 * alpha), (lit, 1, 1.0, 1 - dg))   # 上闸板：抬得多高就是 α
        show(self.door[1], (0, 0, 0.52), (lit * 0.8, 1, 1.0, 1 - dg))            # 门槛
        for k in (2, 3):                                                          # 两根门柱
            show(self.door[k], ((k * 2 - 5) * 0.86, 0, 1.49), (0.07, 1, 0.6, 1 - dg), scale=(0.11, 1, 4.8))
        show(self.door[4], (0, 0, 2.95), (0.07, 1, 0.6, 1 - dg), scale=(1.52, 1, 0.20))   # 门楣
        for n, o in enumerate(self.flow):                             # 记忆往残差流里流，流量由门决定
            g = ease((t - COL + 0.2 - 0.02 * n) / 0.6)
            u = ((t * 0.9 + n / self.N) % 1.0)
            y = 5.0 - 7.6 * u
            pass_gate = 1.0 if y > 0 else alpha
            show(o, (0.52 * math.sin(3.1 * n), y, 1.15 + 0.21 * math.sin(2.4 * n)), (0.10 + 0.3 * pass_gate, 1, 0.0 if y > 0 else 1.0, max(1 - g, 1 - pass_gate * 0.9 - 0.1)))

    def tags(self, t):
        c = self.s.c
        SCAL, TH, ONE, NIL = c("gate", "算出一个标量门"), c("three"), c("three", "一致的门是一"), c("three", "矛盾的门是零")
        G = self.G
        a1 = G.get("一致", {}).get("mean", 1.0)
        a0 = G.get("无关", {}).get("mean", 0.5)
        a2 = G.get("矛盾", {}).get("mean", 0.0)
        return [
            (0, 0, 3.5, "α = σ( RMSNorm(h)·RMSNorm(k) / √d )", -28, ramp(t, SCAL + 0.3, SCAL + 0.8) * (1 - ramp(t, TH, TH + 0.4)), LIGHT),
            (0, 5.0, 1.0, T("查出来的记忆", "retrieved memory"), -26, ramp(t, SCAL + 0.3, SCAL + 0.8) * (1 - ramp(t, TH, TH + 0.4)), LIGHT),
            (0, -2.6, 1.0, T("当前隐状态 h", "the hidden state h"), -26, ramp(t, SCAL + 0.6, SCAL + 1.1) * (1 - ramp(t, TH, TH + 0.4)), LIGHT),
            (0, 0, 3.5, T(f"一致 α={a1:.2f} · 无关 {a0:.2f}", f"match α={a1:.2f} · unrelated {a0:.2f}"), -28, ramp(t, ONE + 0.3, ONE + 0.8) * (1 - ramp(t, NIL, NIL + 0.4)), LIGHT),
            (0, 0, 3.5, T(f"矛盾 α={a2:.2f}", f"contradicting α={a2:.2f}"), -32, ramp(t, NIL + 0.3, NIL + 0.8), LIGHT)]


# ── U 形分配律 ─────────────────────────────────────────────────────
class Share(World):
    lights = SOFT

    def __init__(self, s):
        c = s.c
        super().__init__(s, "share", s.end("three") + 0.6, s.end("toy") + 0.7)
        A, HOW, U, CURVE, AE, DEEP, AM, THINK, BE, PCT, LO, NUM, TOY, SAME, b = c("ask"), c("ask", "多少给专家"), c("ushape"), c("ushape", "画出来是一条 U 形"), c("allexp"), c("allexp", "只能靠深度"), c("allmem"), c("allmem", "要动脑子的事"), c("best"), c("best", "两成到两成五"), c("loss"), c("loss", "一点七一零九"), c("toy"), c("toy", "同样落在百分之八十"), self.b
        self.cams = [
            (self.a, (-10.0, -10.4, 5.0), (-1.4, 0, 1.4), 33), (HOW + 0.8, (-2.4, -11.2, 5.4), (0, 0, 1.5), 33), (U + 0.8, (2.8, -12.0, 6.0), (0.6, 0, 1.7), 32), (CURVE + 1.0, (0.0, -12.8, 6.6), (0, 0, 1.8), 31),
            (AE + 0.8, (-4.2, -11.0, 5.0), (-1.0, 0, 1.5), 32), (DEEP + 1.0, (-2.6, -10.4, 4.4), (-0.8, 0, 1.4), 32), (AM + 0.8, (4.0, -11.2, 5.2), (1.0, 0, 1.5), 32), (THINK + 1.0, (2.6, -10.6, 4.6), (0.8, 0, 1.4), 32),
            (BE + 0.8, (0.6, -12.4, 6.2), (0.2, 0, 1.7), 31), (PCT + 1.0, (-1.0, -13.0, 6.8), (0, 0, 1.8), 31), (LO + 0.8, (1.8, -12.2, 5.8), (0.4, 0, 1.6), 31), (TOY + 0.8, (-1.6, -12.6, 6.2), (-0.2, 0, 1.7), 31), (SAME + 1.0, (0.8, -13.2, 6.6), (0.2, 0, 1.7), 31), (b, (0.0, -13.4, 6.8), (0, 0, 1.8), 31)]
        self.fstops = [(0, 9), (CURVE, 15)]
        self.sfx = [(self.a, "whoosh", 0.16), (HOW, "tick", 0.06), (U, "whoosh", 0.2), *[(CURVE + 0.1 + 0.07 * k, "tick", 0.02) for k in range(10)], (AE, "boom", 0.26), (AM, "boom", 0.26), (BE, "sink", 0.3), (PCT, "boom", 0.3), (LO, "tick", 0.06), (TOY, "whoosh", 0.16), (SAME, "boom", 0.32)]
        lo = R["alloc"]["loss"]
        self.rho, self.loss = R["alloc"]["rho"], lo
        self.top, self.bot = max(lo), min(lo)
        self.best = int(np.argmin(lo))

    def h(self, v):                                                   # √ 压缩：否则 ρ=0 那根一枝独秀，U 形看不见
        return 0.4 + 2.6 * (max(v - self.bot, 0.0) / max(self.top - self.bot, 1e-6)) ** 0.35

    def build(self):
        self.bars = self.pool(len(self.rho), (0.42, 0.42, 0.5), name="ub", line=0.010, notes=False)
        self.exp = self.pool(6, (0.22, 0.22, 0.14), name="ue", line=0.008, notes=False)
        self.mem = self.pool(6, (0.22, 0.22, 0.14), name="um", line=0.008, notes=False)

    def update(self, t):
        c = self.s.c
        A, HOW, U, CURVE, AE, DEEP, AM, THINK, BE, PCT, TOY, SAME = c("ask"), c("ask", "多少给专家"), c("ushape"), c("ushape", "画出来是一条 U 形"), c("allexp"), c("allexp", "只能靠深度"), c("allmem"), c("allmem", "要动脑子的事"), c("best"), c("best", "两成到两成五"), c("toy"), c("toy", "同样落在百分之八十")
        for i, o in enumerate(self.bars):
            g = ease((t - U + 0.2 - 0.09 * i) / 0.7)
            dim = 0.03 + 0.08 * ramp(t, CURVE - 0.2 + 0.11 * i, CURVE + 0.4 + 0.11 * i)
            hv = self.h(self.loss[i])
            end = (i == len(self.bars) - 1) * ramp(t, AE, AE + 0.5) * (1 - ramp(t, AM - 0.2, AM + 0.2)) + (i == 0) * ramp(t, AM, AM + 0.5) * (1 - ramp(t, BE - 0.2, BE + 0.2))
            win = (i == self.best) * ramp(t, BE, BE + 0.5)
            show(o, ((i - (len(self.bars) - 1) / 2) * 1.26, 0, hv * 0.5), (dim + 0.34 * win + 0.30 * end, 1, 1.0 if win > 0.3 else 0.0, 1 - g), scale=(1, 1, max(hv, 0.001)))
        for k, o in enumerate(self.exp):                              # 左边：全给专家
            g = ease((t - self.a + 0.5 - 0.06 * k) / 0.7) * (1 - ramp(t, CURVE + 0.3, CURVE + 0.9))
            show(o, (-4.6, 0, 0.14 + k * 0.46), (0.12 + 0.22 * ramp(t, HOW, HOW + 0.5), 1, 0.0, 1 - g))
        for k, o in enumerate(self.mem):                              # 右边：全给记忆
            g = ease((t - self.a + 0.5 - 0.06 * k) / 0.7) * (1 - ramp(t, CURVE + 0.3, CURVE + 0.9))
            show(o, (4.6, 0, 0.14 + k * 0.46), (0.12 + 0.22 * ramp(t, HOW + 0.3, HOW + 0.8), 1, 1.0, 1 - g))

    def tags(self, t):
        c = self.s.c
        CURVE, AE, AM, PCT, LO, SAME = c("ushape", "画出来是一条 U 形"), c("allexp"), c("allmem"), c("best", "两成到两成五"), c("loss"), c("toy", "同样落在百分之八十")
        n = len(self.rho)
        xs = lambda i: (i - (n - 1) / 2) * 1.26
        out = [(xs(i), 0, -0.35, f"{self.rho[i]*100:.0f}%", -24, ramp(t, CURVE + 0.4 + 0.1 * i, CURVE + 0.8 + 0.1 * i), LIGHT) for i in range(n)]
        return out + [
            (0, 0, -0.95, T("柱高 ∝ 验证损失高出最低值的幅度（已压缩）", "bar height ∝ excess loss over the minimum (compressed)"), -21, ramp(t, CURVE + 1.0, CURVE + 1.5), LIGHT),
            (xs(n - 1), 0, self.h(self.loss[-1]) + 0.5, T("全给专家", "all to compute"), -26, ramp(t, AE + 0.3, AE + 0.8) * (1 - ramp(t, AM, AM + 0.4)), LIGHT),
            (xs(0), 0, self.h(self.loss[0]) + 0.5, T("全给记忆", "all to memory"), -26, ramp(t, AM + 0.3, AM + 0.8) * (1 - ramp(t, PCT, PCT + 0.4)), LIGHT),
            (xs(self.best), 0, self.h(self.loss[self.best]) + 0.6, T("最低点 ρ≈75–80%", "optimum ρ≈75–80%"), -30, ramp(t, PCT + 0.3, PCT + 0.8), LIGHT),
            (0, 0, 3.5, T("10B：1.7248 → 1.7109", "10B: 1.7248 → 1.7109"), -28, ramp(t, LO + 0.3, LO + 0.8) * (1 - ramp(t, SAME, SAME + 0.4)), LIGHT),
            (0, 0, 3.5, T(f"Notebook 第 5 节：最低点 {self.rho[self.best]*100:.0f}%", f"notebook section 5: minimum at {self.rho[self.best]*100:.0f}%"), -28, ramp(t, SAME + 0.3, SAME + 0.8), LIGHT)]


# ── 确定性寻址：索引提前算好，后台搬运 ─────────────────────────────
class Fetch(World):
    lights = SOFT
    SEQ, LAYERS, ZIPF = 12, 6, 13

    def __init__(self, s):
        c = s.c
        super().__init__(s, "fetch", s.end("toy") + 0.6, s.end("tier") + 0.7)
        A, ONLY, WA, DEP, KN, FIX, PRE, HOST, DR, PT, ZI, NINE, TI, DISK, b = c("eng"), c("eng", "MoE 给不了的"), c("wait"), c("wait", "只取决于输入的 token"), c("known"), c("known", "就全定了"), c("pre"), c("pre", "从主机内存搬过来"), c("drop"), c("drop", "只掉百分之一点九"), c("zipf"), c("zipf", "挡掉了九成"), c("tier"), c("tier", "再长的尾放硬盘"), self.b
        self.cams = [
            (self.a, (-9.8, -10.6, 5.2), (-1.4, 0, 1.6), 33), (ONLY + 0.8, (-2.2, -11.4, 5.6), (0, 0, 1.7), 33), (WA + 0.8, (3.2, -10.6, 4.8), (0.8, 0, 1.6), 32), (DEP + 1.0, (0.2, -11.8, 5.6), (0, 0, 1.8), 32),
            (KN + 0.8, (-3.6, -11.0, 5.0), (-0.6, 0, 1.6), 32), (FIX + 1.0, (1.6, -12.4, 6.2), (0.3, 0, 1.9), 31), (PRE + 0.8, (-1.2, -10.4, 4.4), (0, 0, 1.6), 31), (HOST + 1.0, (2.8, -11.4, 5.2), (0.6, 0, 1.7), 31),
            (DR + 0.8, (-2.6, -12.0, 5.8), (-0.4, 0, 1.7), 31), (PT + 1.0, (0.8, -12.6, 6.2), (0.2, 0, 1.8), 31), (ZI + 0.8, (-1.8, -11.6, 5.4), (-0.2, 0, 1.7), 31), (TI + 0.8, (2.2, -12.2, 5.8), (0.5, 0, 1.7), 31), (DISK + 1.0, (-0.6, -12.8, 6.4), (0, 0, 1.8), 31), (b, (0.4, -13.0, 6.4), (0, 0, 1.8), 31)]
        self.fstops = [(0, 9), (FIX, 15)]
        self.sfx = [(self.a, "whoosh", 0.16), (ONLY, "tick", 0.06), (WA, "sink", 0.22), *[(KN + 0.1 + 0.05 * k, "tick", 0.02) for k in range(12)], (FIX, "boom", 0.3), (PRE, "whoosh", 0.2), (HOST, "boom", 0.26), (DR, "scan", 0.1), (PT, "boom", 0.28), (ZI, "whoosh", 0.16), (TI, "tick", 0.06), (DISK, "boom", 0.3)]
        self.cache = R["cache"]
        self.thr = R["throughput"]

    def build(self):
        self.tok = self.pool(self.SEQ, (0.26, 0.26, 0.10), name="ft", line=0.008, notes=False)
        self.idx = self.pool(self.SEQ, (0.19, 0.19, 0.07), name="fi", line=0.006, notes=False)
        self.lay = self.pool(self.LAYERS, (1.5, 0.42, 0.13), name="fl", line=0.010, notes=False)
        self.pkt = self.pool(10, (0.11, 0.11, 0.11), name="fp", line=0.005, notes=False)
        self.zipf = self.pool(self.ZIPF, (0.30, 0.30, 0.10), name="fz", line=0.006, notes=False)
        self.tiers = self.pool(3, (1.5, 0.5, 0.11), name="fc", line=0.010, notes=False)

    def update(self, t):
        c = self.s.c
        A, WA, DEP, KN, FIX, PRE, HOST, DR, ZI, NINE, TI, DISK = c("eng"), c("wait"), c("wait", "只取决于输入的 token"), c("known"), c("known", "就全定了"), c("pre"), c("pre", "从主机内存搬过来"), c("drop"), c("zipf"), c("zipf", "挡掉了九成"), c("tier"), c("tier", "再长的尾放硬盘")
        swap = ramp(t, ZI - 0.5, ZI + 0.2)                            # 后半段换成多级缓存
        for n, o in enumerate(self.tok):
            g = ease((t - self.a + 0.5 - 0.03 * n) / 0.7)
            show(o, (1.3 + (n - (self.SEQ - 1) / 2) * 0.55, 2.8, 0.10), (0.11 + 0.24 * ramp(t, DEP + 0.03 * n, DEP + 0.4 + 0.03 * n), 1, 0.0, max(1 - g, swap)))
            ig = ease((t - KN + 0.2 - 0.05 * n) / 0.5)                # 行号：序列一进来就全定了
            show(self.idx[n], (1.3 + (n - (self.SEQ - 1) / 2) * 0.55, 1.4, 0.07), (0.12 + 0.3 * ramp(t, FIX, FIX + 0.6), 1, 1.0, max(1 - ig, swap)))
        for k, o in enumerate(self.lay):                              # 骨干的前几层：搬运的时间窗
            g = ease((t - self.a + 0.5 - 0.06 * k) / 0.7)
            busy = ramp(t, PRE + 0.12 * k, PRE + 0.5 + 0.12 * k) * (1 - ramp(t, DR, DR + 0.5))
            wait = ramp(t, WA, WA + 0.4) * (1 - ramp(t, FIX, FIX + 0.5))          # MoE 要一层层算上去才知道选谁
            busy += 0.9 * wait * max(0.0, 1 - 3.2 * abs(((t - WA) * 0.5 % 1.0) - k / self.LAYERS))
            show(o, (-4.8, 0, 0.13 + k * 0.44), (0.11 + 0.26 * busy, 1, 0.0, max(1 - g, swap)))
        for p, o in enumerate(self.pkt):                              # 后台把那几行搬过来
            g = ease((t - PRE + 0.3 - 0.06 * p) / 0.5) * (1 - swap)
            u = ((t * 0.55 + p / 10) % 1.0)
            show(o, (3.4 - 7.0 * u, 0.4, 2.2 + 0.5 * math.sin(3.0 * u + p)), (0.13 + 0.22 * math.sin(4 * t + p), 1, 1.0, max(1 - g, 1 - 4 * u * (1 - u))))
        for i, o in enumerate(self.zipf):                             # 读取频率是 Zipf：头部几项吃掉绝大半
            g = ease((t - ZI + 0.2 - 0.05 * i) / 0.6) * (1 - ramp(t, TI - 0.3, TI + 0.3))
            h = 0.5 + 3.5 * (1.0 / (i + 1)) ** 0.85
            hot = (i < 2) * ramp(t, NINE, NINE + 0.6)                  # 前 1% 那一撮
            show(o, ((i - (self.ZIPF - 1) / 2) * 0.60, 0.3, h * 0.5), (0.10 + 0.30 * hot, 1, 1.0 if hot > 0.3 else 0.0, 1 - g), scale=(1.7, 1.7, max(h, 0.001)))
        for k, o in enumerate(self.tiers):                            # 显存 / 内存 / 硬盘：热的小而在上，冷的大而在下
            g = ease((t - TI + 0.2 - 0.16 * k) / 0.6)
            w = (0.85, 1.6, 2.5)[k]
            heat = (0.30, 0.15, 0.06)[k] * ramp(t, TI + 0.3, TI + 0.9)
            show(o, (0, 0, 0.16 + (2 - k) * 0.64), (0.08 + heat, 1, (1.0, 0.55, 0.0)[k], 1 - g), scale=(w, w, 1.2))

    def tags(self, t):
        c = self.s.c
        DEP, FIX, HOST, DR, PT, NINE, TI, DISK = c("wait", "只取决于输入的 token"), c("known", "就全定了"), c("pre", "从主机内存搬过来"), c("drop"), c("drop", "只掉百分之一点九"), c("zipf", "挡掉了九成"), c("tier"), c("tier", "再长的尾放硬盘")
        d4 = self.thr["4B-Dense"]
        hit = self.cache.get("1.0%", 0.9)
        off = 1 - ramp(t, NINE - 0.6, NINE - 0.2)
        return [
            (0, 1.5, 0.8, T("行号只看输入 token", "the row depends only on the tokens"), -28, ramp(t, FIX + 0.3, FIX + 0.8) * off, LIGHT),
            (-4.8, 0, 3.1, T("前几层的计算 = 搬运的时间窗", "earlier layers = the window to hide the transfer"), -26, ramp(t, HOST + 0.3, HOST + 0.8) * off, LIGHT),
            (3.4, 0.4, 3.2, T("100B 表放主机内存", "a 100B table in host memory"), "R26", ramp(t, DR + 0.3, DR + 0.8) * off, LIGHT),
            (3.4, 0.4, 2.6, T(f"吞吐 {d4['base']:,.0f} → {d4['engram']:,.0f} tok/s", f"{d4['base']:,.0f} → {d4['engram']:,.0f} tok/s"), "R26", ramp(t, PT + 0.3, PT + 0.8) * off, LIGHT),
            (-3.9, 0.3, 3.4, T(f"1% 的表项挡掉 {hit:.0%}", f"1% of the table absorbs {hit:.0%}"), "L28", ramp(t, NINE + 0.3, NINE + 0.8) * (1 - ramp(t, TI - 0.3, TI + 0.2)), LIGHT),
            (3.9, 0.3, 1.4, T("长尾：几乎读不到", "the long tail is almost never read"), "R24", ramp(t, NINE + 0.7, NINE + 1.2) * (1 - ramp(t, TI - 0.3, TI + 0.2)), LIGHT),
            (0, 0, 2.9, T("显存 · 内存 · 硬盘", "HBM · DRAM · SSD"), -28, ramp(t, TI + 0.5, TI + 1.0), LIGHT),
            (2.6, 0, 0.16, T("冷的长尾放硬盘", "the cold tail lives on disk"), "L24", ramp(t, DISK + 0.3, DISK + 0.8), LIGHT)]


# ── 把记忆切掉 ─────────────────────────────────────────────────────
class Cut(World):
    lights = SOFT
    N = 10

    def __init__(self, s):
        c = s.c
        super().__init__(s, "cut", s.end("tier") + 0.6, s.end("moved") + 0.7)
        A, RUDE, ZE, KEEP, FA, TRI, RD, EIGHTY, MV, STAY, b = c("blunt"), c("blunt", "很粗暴的实验"), c("zero"), c("zero", "骨干一个字不改"), c("fact"), c("fact", "只剩两成九"), c("read"), c("read", "保住八成一"), c("moved"), c("moved", "还留在骨干里"), self.b
        self.cams = [
            (self.a, (-9.6, -10.8, 5.0), (-1.2, 0, 1.6), 33), (RUDE + 0.8, (-2.0, -11.6, 5.4), (0, 0, 1.7), 33), (ZE + 0.8, (3.0, -10.8, 4.6), (0.8, 0, 1.5), 32), (KEEP + 1.0, (0.0, -12.0, 5.6), (0, 0, 1.7), 32),
            (FA + 0.8, (-3.8, -11.0, 4.8), (-0.8, 0, 1.5), 31), (TRI + 1.0, (-2.0, -10.4, 4.2), (-0.5, 0, 1.4), 31), (RD + 0.8, (3.4, -11.2, 5.0), (0.8, 0, 1.5), 31), (EIGHTY + 1.0, (1.8, -10.6, 4.4), (0.5, 0, 1.4), 31),
            (MV + 0.8, (-1.0, -12.4, 5.8), (0, 0, 1.6), 31), (STAY + 1.0, (1.2, -12.8, 6.0), (0.2, 0, 1.6), 31), (b, (-0.4, -13.0, 6.0), (0, 0, 1.6), 31)]
        self.fstops = [(0, 9), (FA, 13)]
        self.sfx = [(self.a, "whoosh", 0.16), (RUDE, "tick", 0.06), (ZE, "sink", 0.34), (KEEP, "whoosh", 0.16), (FA, "boom", 0.4), (TRI, "sink", 0.26), (RD, "whoosh", 0.18), (EIGHTY, "boom", 0.24), (MV, "boom", 0.3)]
        self.AB = R["ablate"]

    def build(self):
        self.fact = self.pool(self.N, (0.30, 0.30, 0.5), name="cf", line=0.008, notes=False)
        self.comp = self.pool(self.N, (0.30, 0.30, 0.5), name="cc", line=0.008, notes=False)
        self.table = self.pool(10, (1.4, 0.2, 0.05), name="ct", line=0.006, notes=False)

    def update(self, t):
        c = self.s.c
        A, RUDE, ZE, KEEP, FA, TRI, RD, EIGHTY, MV = c("blunt"), c("blunt", "很粗暴的实验"), c("zero"), c("zero", "骨干一个字不改"), c("fact"), c("fact", "只剩两成九"), c("read"), c("read", "保住八成一"), c("moved")
        kill = ease((t - ZE + 0.1) / 0.8)                              # 把记忆清零
        fall = ramp(t, FA - 0.2, TRI + 0.6)                            # 事实知识塌下来
        for n, o in enumerate(self.table):
            g = ease((t - self.a + 0.5 - 0.03 * n) / 0.7)
            show(o, (0, 2.6, 0.3 + n * 0.34), (0.11 * (1 - kill) + 0.02, 1, 1.0, 1 - g))
        for i, o in enumerate(self.fact):                              # 左：事实知识
            g = ease((t - self.a + 0.5 - 0.04 * i) / 0.7)
            h = 2.2 * (1 - 0.71 * fall)
            show(o, (-2.9 + (i % 5 - 2) * 0.56, (i // 5 - 0.5) * 0.9, h * 0.5), (0.12 + 0.26 * fall * (1 - 0.5 * fall), 1, 0.0 if fall > 0.3 else 1.0, 1 - g), scale=(1, 1, max(h, 0.001)))
        for i, o in enumerate(self.comp):                              # 右：阅读理解
            g = ease((t - self.a + 0.5 - 0.04 * i) / 0.7)
            h = 2.2 * (1 - 0.13 * ramp(t, RD - 0.2, EIGHTY + 0.5))
            show(o, (2.9 + (i % 5 - 2) * 0.56, (i // 5 - 0.5) * 0.9, h * 0.5), (0.12 + 0.20 * ramp(t, EIGHTY, EIGHTY + 0.6), 1, 1.0, 1 - g), scale=(1, 1, max(h, 0.001)))

    def tags(self, t):
        c = self.s.c
        ZE, FA, TRI, RD, EIGHTY, MV = c("zero"), c("fact"), c("fact", "只剩两成九"), c("read"), c("read", "保住八成一"), c("moved")
        return [
            (0, 2.6, 4.0, T("把记忆清零", "zero the memory"), -30, ramp(t, ZE + 0.3, ZE + 0.8) * (1 - ramp(t, MV, MV + 0.4)), LIGHT),
            (-2.9, 0, -0.5, T("事实知识", "factual knowledge"), -28, ramp(t, self.a + 0.8, self.a + 1.3), LIGHT),
            (2.9, 0, -0.5, T("阅读理解", "reading comprehension"), -28, ramp(t, self.a + 1.1, self.a + 1.6), LIGHT),
            (-2.9, 0, 2.6, T("只剩 29–44%", "only 29–44% left"), -30, ramp(t, TRI + 0.3, TRI + 0.8), LIGHT),
            (2.9, 0, 2.6, T("保住 81–93%", "81–93% held"), -30, ramp(t, EIGHTY + 0.3, EIGHTY + 0.8), LIGHT)]


# ── 小结 ───────────────────────────────────────────────────────────
class Recap(World):
    lights = SOFT

    def __init__(self, s):
        c = s.c
        super().__init__(s, "recap", s.end("moved") + 0.6, s.ref_total)
        A, R1, R2, R3, E, SLOT, PRE, b = c("recap"), c("recap", "缺的是一个查表原语"), c("recap", "必须先规范化"), c("recap", "两成的参数拿去记忆"), c("exercise"), c("exercise", "改成“用隐状态选槽位”"), c("exercise", "还能不能提前预取"), self.b
        end = s.end("exercise")
        self.cams = [
            (self.a, (-11.0, -11.0, 5.0), (-2.0, 0, 1.2), 32), (R1 + 0.6, (-4.2, -12.0, 5.4), (-0.4, 0, 1.2), 32), (R2 + 0.8, (1.0, -12.6, 5.0), (0.2, 0, 1.3), 32), (R3 + 0.8, (3.8, -12.0, 5.2), (0.6, 0, 1.2), 32),
            (E + 0.4, (-1.0, -13.6, 6.0), (0, 0, 1.3), 32), (SLOT + 1.0, (-3.2, -12.6, 5.4), (-0.4, 0, 1.2), 32), (PRE + 1.0, (1.6, -13.0, 5.6), (0.2, 0, 1.2), 32), (end + 0.6, (0.0, -14.0, 6.0), (0, 0, 1.3), 32), (b, (-1.0, -14.6, 6.2), (0, 0, 1.3), 32)]
        self.fstops = [(0, 8), (E, 14)]
        self.sfx = [(self.a, "whoosh", 0.14), (R1, "sink", 0.2), (R2, "boom", 0.25), (R3, "boom", 0.3), (E, "whoosh", 0.16), (SLOT, "tick", 0.05), (PRE, "boom", 0.3), (end - 0.2, "whoosh", 0.2)]
        self.end = end

    def build(self):
        self.rows = self.pool(12, (1.1, 0.17, 0.05), name="rr", line=0.006, notes=False)
        self.keys = self.pool(5, (0.30, 0.24, 0.13), name="rk", line=0.008, notes=False)
        self.split = self.pool(10, (0.26, 0.26, 0.4), name="rs", line=0.008, notes=False)

    def update(self, t):
        c = self.s.c
        A, R1, R2, R3, E, SLOT, PRE = c("recap"), c("recap", "缺的是一个查表原语"), c("recap", "必须先规范化"), c("recap", "两成的参数拿去记忆"), c("exercise"), c("exercise", "改成“用隐状态选槽位”"), c("exercise", "还能不能提前预取")
        route = ramp(t, SLOT, PRE + 0.8)                               # 练习：改成路由，索引就不确定了
        for n, o in enumerate(self.rows):
            g = ease((t - self.a + 0.5 - 0.03 * n) / 0.7)
            lit = 0.28 * (n == 7) * ramp(t, R1, R1 + 0.6)
            show(o, (-3.8, 0, 0.3 + n * 0.34), (0.10 + lit, 1, 1.0, 1 - g))
        for k, o in enumerate(self.keys):
            g = ease((t - self.a + 0.5 - 0.06 * k) / 0.7)
            merge = ramp(t, R2 + 0.3, R2 + 1.0)
            show(o, ((k - 2) * 0.74 * (1 - 0.72 * merge), 0, 0.13), (0.08 + 0.04 * ramp(t, R2 - 0.3, R2 + 0.3) + 0.2 * merge, 1, 0.0 if merge < 0.5 else 1.0, 1 - g))
        for i, o in enumerate(self.split):                             # 右：两成给记忆，八成给计算
            g = ease((t - self.a + 0.5 - 0.04 * i) / 0.7)
            mem = i < 2
            wob = route * 0.5 * math.sin(2.6 * t + 1.7 * i)            # 索引不再确定，抖起来
            h = 1.5 + 0.9 * mem + wob
            show(o, (3.9 + (i % 5 - 2) * 0.60, (i // 5 - 0.5) * 0.74, h * 0.5), (0.08 + 0.03 * ramp(t, R3 - 0.3, R3 + 0.3) + 0.26 * mem * ramp(t, R3, R3 + 0.6) + 0.22 * clamp(route), 1, 1.0 if mem and route < 0.3 else 0.0, 1 - g), scale=(1, 1, max(h, 0.001)))

    def tags(self, t):
        return []


T = None


def film(lang):
    global T
    T = (lambda zh, en: zh) if lang == "zh" else (lambda zh, en: en)
    s = Story(EP, lang, LINES)
    c, e = s.c, s.end
    worlds = [Spell(s), Fold(s), Hash(s), Gate(s), Share(s), Fetch(s), Cut(s), Recap(s)]
    end_card(worlds[-1], s.end("exercise"))
    B, M, G = "Semibold", "Medium", "Regular"
    cap = lambda text, at: (28, G, [(text, at)])
    X, Y = 0.06, 0.08
    big = lambda key, end, *rows: (c(key), end, X, Y, LIGHT, list(rows))
    eng_src = T("Engram，arXiv 2601.07372", "Engram, arXiv 2601.07372")
    flash_src = T("DeepSeek-V4.1-Flash 技术报告 §2.4.2", "DeepSeek-V4.1-Flash, section 2.4.2")
    nb = lambda n: T(f"模拟，Notebook 第 {n} 节", f"Simulation, notebook section {n}")
    texts = [
        (1.2, c("spell") - 0.5, 0.07, 0.36, INK, [(34, M, [(T("前沿模型拆解  ·  第七集", "Frontier LLMs, Dissected  ·  Episode 7"), 1.4)]), (T(112, 86), B, [(T("查表式", "Lookup-Table"), c("title", "查表式记忆"))]), (T(112, 86), B, [(T("记忆", "Memory"), c("title", "查表式记忆") + 0.6)])]),
        (c("spell") + 1.0, c("sim") - 0.05, X, Y, INK, [(72, B, [(T("“黛安娜王妃”是一个人", "“Diana, Princess of Wales” is one person"), c("spell", "它没有别的办法"))]), (40, M, [(T("前几层一点点拼出来", "spelled out by the first few layers"), c("spell", "一点点拼出来"))])]),
        big("sim", c("axis") - 0.05, (72, B, [(T("用计算模拟查表", "Computation simulating a lookup"), c("sim"))]), cap(T("Transformer 没有查表原语（Engram §2.1）", "The Transformer has no lookup primitive (Engram §2.1)"), c("sim", "从来就没有"))),
        big("axis", c("engram") - 0.05, (72, B, [(T("稀疏的第二条轴：条件记忆", "A second axis of sparsity: conditional memory"), c("axis", "叫条件记忆"))])),
        big("engram", e("engram") + 0.4, (72, B, [("Engram", c("engram")), (T("：一次哈希，查一行", ": one hash, one row"), c("engram", "查一行表"))]), cap(T(eng_src + "（DeepSeek-AI × 北大）", eng_src + " (DeepSeek-AI × Peking University)"), c("engram", "不花一个浮点"))),
        big("key", c("split") - 0.05, (72, B, [(T("键 = 最近的几个 token", "The key: the last few tokens"), c("key", "最近的几个 token"))])),
        big("split", c("slice") - 0.05, (72, B, [(T("Apple · _apple · APPLE", "Apple · _apple · APPLE"), c("split", "分成不同的 ID"))])),
        big("slice", c("fold") - 0.05, (72, B, [(T("一个词，六把钥匙", "One word, six keys"), c("slice", "每把只分到"))])),
        big("fold", e("fold") + 0.4, (72, B, [(T("先折叠，再哈希", "Fold first, then hash"), c("fold", "折叠成同一个 ID"))]), cap(T("NFKC + 小写；128k 词表有效规模 −23%（Engram §2.2）", "NFKC + lowercase; −23% effective size on 128k (Engram §2.2)"), c("fold", "有效规模掉两成三"))),
        big("space", c("prime") - 0.05, (72, B, [(T("3-gram 有 2×10¹⁵ 种", "2×10¹⁵ possible 3-grams"), c("space", "不可能逐个开参数"))])),
        big("prime", c("heads") - 0.05, (72, B, [(T("乘法异或哈希 → 素数长度的表", "Multiplicative-XOR hash → a prime-length table"), c("prime", "砸进一张表"))])),
        big("heads", c("pow") - 0.05, (72, B, [(T("每个阶 8 个哈希头", "Eight hash heads per order"), c("heads", "每个阶开八个头"))]), cap(T(flash_src, flash_src), c("heads") + 0.4)),
        big("pow", e("pow") + 0.4, (72, B, [(T("要八个头一起撞", "It takes all eight heads to collide"), c("pow", "才会被模型真的"))]), cap(nb(3), c("pow", "八次方"))),
        big("prior", c("gate") - 0.05, (72, B, [(T("查出来的是先验，不是答案", "What comes back is a prior, not an answer"), c("prior", "哈希会撞"))])),
        big("gate", c("shut") - 0.05, (72, B, [(T("h 当查询，记忆当键值", "h is the Query, memory the Key and Value"), c("gate", "当前的隐状态当查询"))]), (40, M, [(T("输出一个标量门 α", "out comes one scalar gate α"), c("gate", "算出一个标量门"))])),
        big("shut", c("three") - 0.05, (72, B, [(T("对不上，门就关", "A bad match closes the gate"), c("shut", "门趋近零"))])),
        big("three", e("three") + 0.4, (72, B, [(T("一致 1.00 · 无关 0.50 · 矛盾 0.00", "match 1.00 · unrelated 0.50 · contradicting 0.00"), c("three", "一致的门是一"))]), cap(nb(4), c("three", "矛盾的门是零"))),
        big("ask", c("ushape") - 0.05, (72, B, [(T("多少给专家，多少给记忆？", "How much to experts, how much to memory?"), c("ask", "多少给专家"))])),
        big("ushape", c("allexp") - 0.05, (72, B, [(T("验证损失是一条 U 形", "Validation loss traces a U"), c("ushape", "画出来是一条 U 形"))]), cap(T(eng_src + " §3.1", eng_src + " §3.1"), c("ushape") + 0.4)),
        big("allexp", c("allmem") - 0.05, (72, B, [(T("全给专家：静态的只能靠深度重建", "All compute: static patterns rebuilt by depth"), c("allexp", "只能靠深度"))])),
        big("allmem", c("best") - 0.05, (72, B, [(T("全给记忆：不会动脑子了", "All memory: nothing left to think with"), c("allmem", "要动脑子的事"))])),
        big("best", c("loss") - 0.05, (72, B, [(T("最低点 ρ ≈ 75–80%", "The optimum: ρ ≈ 75–80%"), c("best")), (T("，两成给记忆", ", a fifth to memory"), c("best", "两成到两成五"))])),
        big("loss", c("toy") - 0.05, (72, B, [("10B: 1.7248 → 1.7109", c("loss", "一点七一零九"))])),
        big("toy", e("toy") + 0.4, (72, B, [(T("玩具复现：最低点也在 80%", "Toy reproduction: minimum also at 80%"), c("toy", "同样落在百分之八十"))]), cap(nb(5), c("toy") + 0.4)),
        big("eng", c("wait") - 0.05, (72, B, [(T("还有一个 MoE 给不了的好处", "One advantage MoE cannot offer"), c("eng", "MoE 给不了的"))])),
        big("wait", c("known") - 0.05, (72, B, [(T("MoE 要等隐状态，Engram 不用", "MoE waits for the hidden state. Engram does not"), c("wait", "只取决于输入的 token"))])),
        big("known", c("pre") - 0.05, (72, B, [(T("行号在序列进来那一刻就定了", "Every row number is fixed the moment the sequence arrives"), c("known", "就全定了"))])),
        big("pre", c("drop") - 0.05, (72, B, [(T("前几层算着，后台就搬好了", "The earlier layers compute while the rows arrive"), c("pre", "从主机内存搬过来"))])),
        big("drop", c("zipf") - 0.05, (72, B, [(T("100B 的表放主机内存，吞吐 −1.9%", "A 100B table in host memory: −1.9% throughput"), c("drop", "只掉百分之一点九"))]), cap(T(eng_src + " §6.4 表 4", eng_src + " §6.4, table 4"), c("drop") + 0.4)),
        big("zipf", c("tier") - 0.05, (72, B, [(T("1% 的表项挡掉九成读取", "1% of the table absorbs 90% of the reads"), c("zipf", "挡掉了九成"))]), cap(nb(6), c("zipf") + 0.4)),
        big("tier", e("tier") + 0.4, (72, B, [(T("显存 · 内存 · 硬盘", "HBM · DRAM · SSD"), c("tier"))])),
        big("blunt", c("zero") - 0.05, (72, B, [(T("一个很粗暴的实验", "A very blunt experiment"), c("blunt", "很粗暴的实验"))])),
        big("zero", c("fact") - 0.05, (72, B, [(T("把记忆输出清零，骨干不动", "Zero the memory output, leave the backbone"), c("zero", "骨干一个字不改"))])),
        big("fact", c("read") - 0.05, (72, B, [(T("事实知识只剩 29–44%", "Factual knowledge: 29–44% left"), c("fact", "只剩两成九"))]), cap(T(eng_src + " §6.3", eng_src + " §6.3"), c("fact") + 0.4)),
        big("read", c("moved") - 0.05, (72, B, [(T("阅读理解保住 81–93%", "Reading comprehension: 81–93% held"), c("read", "保住八成一"))])),
        big("moved", e("moved") + 0.4, (72, B, [(T("知识在表里，理解在骨干里", "Knowledge in the table, understanding in the backbone"), c("moved", "还留在骨干里"))])),
        big("recap", c("exercise") - 0.05, (60, B, [(T("缺的是查表原语 ", "A missing lookup primitive "), c("recap", "缺的是一个查表原语")), (T("· 先规范化再哈希 ", "· normalize, then hash "), c("recap", "必须先规范化")), (T("· 两成给记忆", "· a fifth to memory"), c("recap", "两成的参数拿去记忆"))])),
        big("exercise", e("exercise") - 0.1, (60, B, [(T("练习：把哈希换成 MoE 式路由", "Exercise: swap the hash for MoE-style routing"), c("exercise", "改成“用隐状态选槽位”"))]), (40, M, [(T("还能提前预取吗？", "Can you still prefetch?"), c("exercise", "还能不能提前预取"))])),
        (e("exercise") + 1.4, s.ref_total + 2, 0.07, 0.38, INK, [(34, M, [(T("下一集", "Next"), e("exercise") + 1.5)]), (T(100, 84), B, [(T("循环", "Looped"), e("exercise") + 1.7)]), (T(100, 84), B, [(T("Transformer", "Transformers"), e("exercise") + 1.9)])]),
    ]
    return s, worlds, texts
