"""Episode 12. Follow a student's branch from the first token to the teacher's score."""
import json
from math import pi, sin

import stage as S
from stage import ramp
from story import ROOT, Story
from world import INK, LIGHT, World, Ring, Tube, show, end_card

EP = "ep12-multi-teacher-distillation"
R = json.loads((ROOT / EP / "results.json").read_text())
EX, REPORT = R["example"], R["reports"]
DRAFT = EX["draft"]
LINES = [
    ("title", "欢迎收看", .75, [("多教师在线蒸馏", "multi-teacher")]),
    ("task", "请学生写", .5, [("较大的那个", "larger")]),
    ("ref", "参考答案直接", .5, [("学生却", "The student writes")]),
    ("bug", "如果左边", .7, [("就返回左边", "return the one")]),
    ("miss", "只看参考", .65, [("这个分支", "that branch")]),
    ("policy", "在线蒸馏让", .55, [("当前的策略", "current policy")]),
    ("read", "老师沿着", .5, [("下一步的建议", "suggests")]),
    ("who", "可要是", .7, [("学数学", "learn math")]),
    ("base", "论文里的", .5, [("分头", "separately")]),
    ("freeze", "一个练编程", .55, [("参数固定", "freeze")]),
    ("route", "学生也从", .5, [("编程题", "Coding tasks"), ("数学题", "math problems")]),
    ("one", "每道题", .7, [("同一个学生", "same student")]),
    ("prefix", "回到刚才", .5, [("前缀", "prefix")]),
    ("hide", "读到返回", .5, [("还看不见", "still hidden")]),
    ("right", "既然左边", .6, [("返回右边", "return the one")]),
    ("mask", "给每个位置", .7, [("一次读完整篇", "single pass")]),
    ("prob", "具体怎么", .5, [("同一个词", "same token")]),
    ("lower", "假设学生", .55, [("概率更低", "lower probability")]),
    ("gap", "把老师的", .55, [("负数", "negative")]),
    ("flip", "这会抑制", .7, [("概率更高", "higher probability")]),
    ("tracks", "屏幕上", .55, [("二十八条", "twenty eight")]),
    ("sample", "这里老师", .6, [("选中那个词", "sampled token"), ("限制住", "clips")]),
    ("full", "另一份", .6, [("整个词表", "entire vocabulary")]),
    ("cache", "这些分数", .5, [("隐藏状态", "hidden states")]),
    ("head", "等训练", .7, [("还原", "reconstructs")]),
    ("equal", "还有个", .6, [("各出一道题", "one coding task")]),
    ("length", "如果把所有", .65, [("更长", "longer")]),
    ("recap", "记住这条", .6, [("按题目", "task picks"), ("逐步反馈", "gives feedback")]),
    ("exercise", "最后留道题", 4.2, [("改成大于号", "reversing"), ("再问一次", "ask the teacher")]),
]


def tag(x, z, text, alpha, size=35, y=0):
    return x, y, z, text, -size, alpha, LIGHT


def rise(t, at, d=.75):
    return ramp(t, at, at+d)


def tile(o, xyz, a, hue=1, light=.37, scale=(1, 1, 1), rot=0, real=1):
    show(o, xyz, (light, real, hue, 1-a), (0, 0, rot),
         scale=tuple(max(.001, v*(.05+.95*a)) for v in scale))


class Shot(World):
    """Keep enough headroom for the citation and enough floor for captions."""
    fstops = [(0, 18)]

    def __init__(self, s, name, first, after, d=13.4, h=5.7, z=1.7):
        super().__init__(s, name, s.c(first)-.18 if first else 0, s.c(after)-.18 if after else s.ref_total)
        self.c = s.c
        self.cams = [(self.a+u*(self.b-self.a), (x, -d+dy, h+dz), (.13*x, 0, z), 32)
                     for u, x, dy, dz in [(0, -3.4, -.2, .4), (.38, 1.7, .5, -.6),
                                         (.74, -.8, .1, .25), (1, 2.4, -.4, 0)]]
        self.sfx = [(self.a+.17, "whoosh", .12)]

    def boxes(self, n, half):
        return self.pool(n, half, line=.009, notes=False)

    def cue(self, key, kind="tick", level=.055, phrase=""):
        self.sfx.append((self.c(key, phrase), kind, level))


def tx(i):
    return (i-3)*1.58


class Branch(Shot):
    dark_at_start = False

    def __init__(self, s):
        super().__init__(s, "branch", None, "policy")
        a = self.c("task")
        self.real = [(a-.3, a+1.65, True)]
        self.cams = [(0, (-2, -14, 6), (0, 0, 1.6), 33),
                     (a-.25, (1, -13, 5), (0, 0, 1.6), 32), *self.cams[1:]]
        self.cue("task", "scan", .09)
        self.cue("ref")
        self.cue("bug", "sink", .20, "就返回左边")

    def build(self):
        self.rows = [self.boxes(7, (.67, .55, .26)) for _ in range(2)]
        self.halo = Ring(self, .96)

    def progress(self, t, j, i):
        if j == 0:
            return rise(t, .5+.07*i)
        return rise(t, self.c("ref", "学生却")+.19*i if i<6 else self.c("bug", "就返回左边"))

    def update(self, t):
        slide = rise(t, self.c("task")-.35, 2.1)
        wrong = rise(t, self.c("bug", "就返回左边"), .9)
        for j, row in enumerate(self.rows):
            for i, obj in enumerate(row):
                x = (4.55 + .14*i)*(1-slide)+tx(i)*slide
                z = (.38+.45*i)*(1-slide)+(2.58-2*j)*slide
                a = self.progress(t, j, i)
                lit = .21 + (.37*wrong if j and i == 6 else .05)
                tile(obj, (x, 0, z), a, 0, lit, rot=(i-3)*.13*(1-slide), real=self.realness(x, 0))
        self.halo.set((tx(6), 0, .6), (.24, .15, t*.36), glow=.05, scale=.96*wrong, fade=1-wrong)

    def tags(self, t):
        vis = rise(t, self.c("task")+1.6)
        return [tag(tx(i), 3.53-2*j, word, vis*self.progress(t, j, i), 40)
                for j, words in enumerate((EX["reference"], DRAFT)) for i, word in enumerate(words)]


class Replay(Shot):
    def __init__(self, s):
        super().__init__(s, "replay", "policy", "base", d=13, z=1.55)
        self.cue("read", "scan", .13)
        self.cue("who", "tick")

    def build(self):
        self.words = self.boxes(7, (.64, .48, .25))
        self.scores = self.boxes(7*3, (.14, .36, .4))
        self.halo = Ring(self, .96)

    def update(self, t):
        sweep = ramp(t, self.c("read"), self.s.end("read"))
        for i, o in enumerate(self.words):
            a = rise(t, self.a-.42+i*.4)
            lit = rise(t, self.c("read")+i*.51)
            tile(o, (tx(i), 0, .55), a, 1 if i<6 else 0, .21+.28*lit)
            for j in range(3):
                h = .35+.85*(.5+.5*sin(i*3+j*4))
                tile(self.scores[3*i+j], (tx(i)+.35*(j-1), 0, 1.06+h*.4), lit, light=.41, scale=(1, 1, h))
        a = rise(t, self.c("read")-.45)*(1-rise(t, self.c("who")-.55,.52))
        self.halo.set((-5.4+10.8*sweep, 0, .88), (0, pi/2, 0), scale=a, fade=1-a)

    def tags(self, t):
        return [tag(tx(i), .02, w, rise(t, self.a+i*.4), 35, -.95) for i,w in enumerate(DRAFT)] + [
            tag(0, 3.48, T("逐词反馈", "Feedback at each position"),
                rise(t, self.c("read"))*(1-rise(t, self.c("who")-.55,.52))),
            tag(0, 3.48, T("编程老师？   数学老师？", "Coding teacher?    Math teacher?"), rise(t, self.c("who")))]


class Routing(Shot):
    def __init__(self, s):
        super().__init__(s, "routing", "base", "prefix", h=4.2, z=1.95)
        self.cue("base", "scan", .09, "分头")
        self.cue("freeze", "tick", .06, "参数固定")
        self.cue("route", "tick", .06, "编程题")
        self.cue("route", "tick", .06, "数学题")
        self.cue("one", "boom", .2)

    def build(self):
        self.nodes = self.boxes(20, (.86, .57, .102))
        self.links = []
        metal = S.metal_material("link", "#3D9790", glow=1.4)
        for z in (.88, 3.14):
            for x, a, b in [(-4.85, 2, z), (0, z, 2)]:
                pts = [(x, 0, a), (x+2.4, 0, a), (x+2.45, 0, b), (x+4.85, 0, b)]
                self.links.append(Tube(self, pts, .042, metal, bez=True))
        self.orbit = Ring(self, 1.29)

    def update(self, t):
        split = self.c("base", "分头")
        code, math = self.c("route", "编程题"), self.c("route", "数学题")
        for j,(x,z,at) in enumerate([(-4.85, 2, self.a-.48), (0, .88, split+.38),
                                     (0, 3.14, split+.38), (4.85, 2, self.c("route"))]):
            for i in range(5):
                grow = rise(t, at+.09*i)
                settle = rise(t, self.c("freeze", "参数固定")) if j in (1,2) else 1
                lift = (i-2)*(.25+.1*(1-settle))
                bright = .20+.28*rise(t, (split, code, math, self.c("one"))[j]+.09*i)
                tile(self.nodes[5*j+i], (x, 0, z+lift), grow, light=bright,
                     rot=.09*(i-2)*(1-settle))
        for k, tube in enumerate(self.links):
            at = (split-.35, code, split-.35, math)[k]
            tube.set(rise(t, at, 1.16), bright=.25+.5*(k%2))
            tube.o.color[1] = 1
        a = rise(t, self.c("one"))
        self.orbit.set((4.85, 0, 2), (.25, .25, t*.33), fade=1-a, scale=a)

    def tags(self, t):
        frozen = rise(t, self.c("freeze", "参数固定"))
        return [tag(-4.85, 3.25, T("起点", "Shared checkpoint"), rise(t, self.a)),
                tag(0, 4.29, T("数学", "Math"), rise(t, self.c("base", "分头")+.55)),
                tag(0, 2.03, T("编程", "Code"), rise(t, self.c("base", "分头")+.55)),
                tag(4.85, 3.25, T("学生", "Student"), rise(t, self.c("route"))),
                tag(0, .05, T("教师参数固定", "Frozen teachers"), frozen, 31, -1)]


class Prefix(Shot):
    def __init__(self, s):
        super().__init__(s, "prefix", "prefix", "prob", d=13, h=6.6, z=1.8)
        self.cue("hide", "sink", .17)
        self.cue("right", "tick", .06, "返回右边")
        self.cue("mask", "scan", .13)

    def build(self):
        self.visible = self.boxes(28, (.57, .32, .14))
        self.choice = self.boxes(2, (.65, .44, .21))

    def update(self, t):
        # Last row first. Reveal shorter prefixes in the rows behind it.
        hide = rise(t, self.c("hide"), 1.5)
        mask = rise(t, self.c("mask"), 1.6)
        for j in range(7):
            for i in range(7-j):
                at = self.a-.35+i*.28 if j == 0 else self.c("mask")+.22*j+.04*i
                grow = rise(t, at)
                tile(self.visible[j*(15-j)//2+i],
                     (-5.25+1.47*i, .73*j, .55+.28*j), grow,
                     light=.24+.22*rise(t, self.c("hide")+.13*i))
        for i, o in enumerate(self.choice):
            a = (rise(t, self.a+1.62)*(1-hide) if i==0 else rise(t, self.c("right", "返回右边")))
            tile(o, (5.04, 0, .55+.24*i), a*(1-mask), hue=i, light=.52)

    def tags(self, t):
        m = rise(t, self.c("mask"))
        h = rise(t, self.c("hide"))
        r = rise(t, self.c("right", "返回右边")-.37,.37)
        return [tag(-5.25+1.47*i, .17, w, rise(t, self.a+i*.28), 34, -.85)
                for i, w in enumerate(["x", *DRAFT[:-1]])] + [
            tag(5.04, .17, "left", rise(t, self.a+1.62)*(1-rise(t, self.c("hide")-.52,.5))),
            tag(5.04, .17, "?", h*(1-r), 45),
            tag(5.04, .17, EX["correct"], rise(t, self.c("right","返回右边"))*(1-m), 37, -.85),
            tag(-.8, 2.7, T("题目 + 学生前缀", "Prompt + student prefix"), rise(t, self.c("prefix", "前缀"))*(1-m)),
            tag(5.04, 2.7, T("预测", "Predict"), h*(1-m)),
            tag(3.25, 3.65, T("每行只看已有的词", "Each row sees its own prefix"), m)]


class Gap(Shot):
    def __init__(self, s):
        super().__init__(s, "gap", "prob", "tracks", d=12.5, z=1.85)
        self.cue("lower", "sink", .15, "概率更低")
        self.cue("gap", "tick", .05, "负数")
        self.cue("flip", "boom", .15, "概率更高")

    def build(self):
        self.bars = self.boxes(2, (.87, .65, .5))
        self.dashes = self.boxes(19, (.095, .03, .025))
        self.difference = self.boxes(1, (.12, .12, .5))[0]

    def heights(self, t):
        low = rise(t, self.c("lower", "概率更低")-.25, 1.12)
        high = rise(t, self.c("flip", "概率更高")-.3, 1.35)
        return 2.35, 2.35-1.42*low+2.66*high

    def update(self, t):
        p, q = self.heights(t)
        for i, (o, height) in enumerate(zip(self.bars, [p,q])):
            a = rise(t, self.a-.34+.32*i, 1.1)
            tile(o, ((i-.5)*6.8, 0, a*height*.5), a, 1 if i else 0, .37, (1,1,height))
        for i,o in enumerate(self.dashes):
            tile(o, ((i-9)*.34, -.78, p), rise(t, self.c("lower")+.04*i), light=.3)
        tile(self.difference, (0,-.78,(p+q)/2), rise(t, self.c("gap")), rise(t, self.c("flip","概率更高"), .9),
             .55, (1, 1, abs(p-q)))

    def tags(self, t):
        p,q = self.heights(t)
        switch = self.c("flip", "概率更高")
        return [tag(-3.4, .08, "Student   P(left)", rise(t, self.a), 36, -1),
                tag(3.4, .08, "Teacher   P(left)", rise(t, self.a+.32), 36, -1),
                tag(0, 3.35, "Δ < 0", rise(t, self.c("gap", "负数")-.35)*(1-rise(t, switch-.38)), 48),
                tag(0, 4.38, "Δ > 0", rise(t, switch+.38), 48)]


class Sample(Shot):
    def __init__(self, s):
        super().__init__(s, "sample", "tracks", "full", h=5.2, z=1.9)
        self.cue("tracks", "scan", .12, "二十八条")
        self.cue("sample", "tick", .055, "选中那个词")

    def build(self):
        self.tracks = self.boxes(REPORT["m4"]["tracks"], (.32,.36,.30))
        self.path = self.boxes(12, (.083,.06,.045))
        self.result = self.boxes(1, (.88,.65,.44))[0]
        self.ring = Ring(self, 1.25)

    def update(self, t):
        at = self.c("sample")
        pulse = rise(t, at)
        for k, obj in enumerate(self.tracks):
            x, z = -5.35+.86*(k%7), .52+.91*(k//7)
            active = k==13
            tile(obj, (x, -.42*pulse*active, z), rise(t, self.a-.46+.077*k), light=.32+(.36 if active else -.23)*pulse)
        for i, obj in enumerate(self.path):
            tile(obj, (.40+.269*i,-.35,1.43), rise(t, at+.085*i), light=.52)
        a = rise(t, self.c("sample","选中那个词")-.35)
        tile(self.result, (4.47,0,1.43), a, light=.48)
        self.ring.set((4.47,0,1.43), (.34, .33, t*.52), fade=1-a, scale=a)

    def tags(self, t):
        return [tag(-2.76, 4.4, T("领域专家", "Domain experts"), rise(t, self.a)),
                tag(4.47, 3.27, "log T(left)", rise(t, self.c("sample","选中那个词")), 39),
                tag(4.47, .15, T("裁剪差值", "Clip the gap"), rise(t, self.c("sample", "限制住")-.46), 32)]


class Vocabulary(Shot):
    def __init__(self, s):
        super().__init__(s, "vocab", "full", "equal", h=5.7, z=1.85)
        self.cue("full", "scan", .1, "整个词表")
        self.cue("cache", "sink", .2)
        self.cue("head", "boom", .18, "还原")

    def build(self):
        self.scores = self.boxes(26, (.17,.39,.5))
        self.state = self.boxes(9, (.71,.55,.088))
        self.halo = Ring(self, 1.04)

    def phases(self, t):
        return (rise(t, self.c("cache")+1, 2.3), rise(t, self.c("head","还原")-1.1, 1.65))

    def update(self, t):
        pack, unpack = self.phases(t)
        for i, o in enumerate(self.scores):
            x = (i-12.5)*.433
            height = .6+2.43*(.5+.5*sin(i*7.84+.47*sin(2*i)))**2
            a = rise(t,self.a-.45+i*.09,1.05)*(1-pack+unpack)
            tile(o, (x*(1-pack)-3.95*pack+(4.94+.76*x)*unpack, 0, a*height/2), a, light=.4, scale=(1-.33*unpack,1,height))
        for j, o in enumerate(self.state):
            a = rise(t, self.c("cache")+1.55+.1*j)
            tile(o, (-4.05,0,.48+j*.24), a, light=.25+.16*(j%2), rot=.07*sin(t*1.7+j))
        g = rise(t, self.c("head"), 1.1)
        self.halo.set((-2.61, 0, 1.51), (0,pi/2,.28), fade=1-g, scale=g)

    def tags(self, t):
        a,b = self.phases(t)
        return [tag(0, 4, T("全词表", "Full vocabulary"), rise(t, self.a)*(1-a)),
                tag(-4.05, 3.45, T("隐藏状态", "Hidden states"), a),
                tag(1.9,4,T("还原全词表分数","Reconstructed logits"), b)]


class Balance(Shot):
    def __init__(self, s):
        super().__init__(s, "balance", "equal", "recap", d=12.6, z=1.55)
        self.cue("length", "scan", .12)
        self.cue("length", "tick", .05, "更长")

    def build(self):
        self.tokens = self.boxes(14, (.37,.36,.28))

    def update(self, t):
        for j in range(2):
            for i in range(9):
                at = self.a-.4+.3*j if i==0 else self.c("length")+.21*i
                if j==1 and i>4:
                    continue
                spread = rise(t, self.c("length")-.4, 1.15)
                x = -3.03+i*.98+3.45*(1-spread) if i==0 else -3.03+i*.98
                tile(self.tokens[9*j+i], (x,0,2.53-1.81*j), rise(t, at), light=.38,
                     scale=(1+1.15*(1-spread),1,1) if i==0 else (1,1,1))

    def tags(self, t):
        spread = rise(t, self.c("length")-.4, 1.15)
        return [tag(-4.76+3.15*(1-spread), z+.25, label, rise(t, self.a), 35)
                for z,label in [(2.53,"Code"),(.72,"Math")]] + [
            tag(5.84, 2.78, "m", rise(t,self.c("length")+2.1)),
            tag(1.92, .97, "n", rise(t,self.c("length")+1.3)),
            tag(1, 3.87, T("按词元平均", "Token average"), rise(t, self.c("length")))]


class Review(Shot):
    def __init__(self, s):
        super().__init__(s, "review", "recap", None)
        self.cue("recap", "tick", .055, "按题目")
        self.cue("exercise", "sink", .12, "改成大于号")

    def build(self):
        self.tokens = self.boxes(7, (.66,.56,.25))
        self.halo = Ring(self, .98)
        self.feedback = self.boxes(7, (.46,.28,.07))

    def update(self, t):
        scan = self.c("recap","逐步反馈")
        switch = self.c("exercise","改成大于号")
        end = self.s.end("exercise")
        out = rise(t, end-.18, 1.37)
        for i,o in enumerate(self.tokens):
            a = rise(t, self.a-.31+.26*i)*(1-out)
            change = rise(t, switch)
            tile(o, (tx(i), 0, 1.25+.4*(i==2)*change), a, (change if i==6 else 1) if i!=2 else 1-change, .37, real=self.realness(tx(i),0))
            tile(self.feedback[i], (tx(i),0,.41), rise(t, scan-.64+i*.17)*(1-rise(t, switch)), light=.43)
        g = rise(t, self.c("recap","按题目"))*(1-out)
        x = -5+10*rise(t, scan-1, 2.5)-6.58*rise(t, switch-.46, 1.4)
        self.halo.set((x,0,1.23), (.42,.12,t*.51), scale=g, fade=1-g)

    def tags(self,t):
        switch = self.c("exercise","改成大于号")
        change = rise(t, switch-.36)
        return [tag(tx(i), 2.78, word, rise(t, self.a+.26*i)*(1-change if i in (2,6) else 1), 40)
                for i,word in enumerate(DRAFT)] + [
            tag(tx(2),2.78,">",rise(t,switch+.3),46), tag(tx(6),2.78,"?",rise(t,switch+.3),46)]


def film(lang):
    global T
    T = lambda zh, en: zh if lang=="zh" else en
    s = Story(EP, lang, LINES)
    c, e = s.c, s.end
    worlds = [cls(s) for cls in (Branch, Replay, Routing, Prefix, Gap, Sample, Vocabulary, Balance, Review)]
    end_card(worlds[-1], s.end("exercise"))
    b, m = "Semibold", "Medium"
    texts = [(1, c("task")-.44, .069, .345, INK, [
        (36, m, [(T("前沿模型拆解  ·  第十二集", "Frontier LLMs, Dissected  ·  Episode 12"), 1.3)]),
        (T(97, 88), b, [(T("多教师在线蒸馏","Multi-Teacher"), 1.72)]),
        (T(40, 88), b, [(T("MOPD", "On-Policy Distillation"), 2.05)])])]
    keys = [r[0] for r in LINES]

    def head(k, zh, en, note="", delay=0):
        at = c(k)+delay
        until = c(keys[keys.index(k)+1])-.14 if k!=keys[-1] else e(k)
        rows = [(65, b, [(T(zh,en),at)])]
        if note:
            rows.append((32, m, [(note,at+.32)]))
        texts.append((at, until, .062, .066, LIGHT, rows))

    mopd = "Ma et al.   ·   arXiv 2606.30406   §3.1   Fig. 1"
    m4, v4 = REPORT["m4"], REPORT["v4"]
    head("task","返回较大的数","Return the larger number","max(left, right)",1.46)
    head("ref","同一道题，两条路径","Two paths through the same task",T("上方是参考答案，下方是学生草稿","Reference above   /   Student below"))
    head("bug","左边更小，却返回了左边","The student returns the smaller number","if left < right: return left")
    head("miss","参考答案绕过了这个分支","The reference skips this branch","GKD   ·   arXiv 2306.13649   §3.1")
    head("policy","学生用当前策略生成回答","The current student writes the answer","On-policy   ·   GKD   §3.1   Algorithm 1")
    head("read","老师读的是学生的草稿","The teacher reads the student’s draft",mopd)
    head("who","一道题该请谁来教？","Which teacher gets the task?")
    head("base","从同一个模型出发","Start from one checkpoint",mopd)
    head("freeze","分领域训练，再固定教师参数","Train specialists, then freeze them",mopd)
    head("route","按题目所属领域选择老师","Route each prompt by domain",mopd)
    head("one","一题一位老师，共同更新一个学生","One teacher per task, one shared student",mopd)
    head("prefix","前缀决定下一步","The prefix sets up the next choice","x   +   if left < right: return")
    head("hide","预测时看不到目标词","The target stays hidden","P( · | x, if left < right: return )")
    head("right","左边更小，该返回右边","The right side is larger","if left < right: return right")
    head("mask","一次前向计算，逐位置打分","Score every position in one pass","Causal prefill   ·   "+mopd)
    head("prob","比较同一个词的概率","Compare probabilities for the same token",T("示意图   ·   同一个前缀，柱高表示概率","Schematic   ·   Same prefix, bar height shows probability"))
    head("lower","老师给 left 的概率更低","The teacher is less likely to choose left","T(left) < S(left)")
    head("gap","Δ = log T(left) − log S(left)","Δ = log T(left) − log S(left)","MiniMax-M4   ·   arXiv 2612.11484   §6.3.1   (32)")
    head("flip","概率关系反过来，信号也反过来","Reverse the preference, reverse the sign","Δ = log T(left) − log S(left)")
    head("tracks",f"MiniMax-M4   ·   {m4['tracks']} 条专家训练路线",f"MiniMax-M4   ·   {m4['tracks']} specialist tracks",m4["source"])
    head("sample","只传回选中词的分数","Send back the sampled token’s score","MiniMax-M4   ·   arXiv 2612.11484   §6.3.1   (32)–(34)")
    head("full",f"DeepSeek-V4   ·   超过 {v4['teachers_gt']} 位老师",f"DeepSeek-V4   ·   More than {v4['teachers_gt']} teachers","Reverse KL   ·   KL(Student || Teacher)   ·   "+v4["source"])
    head("cache","先存下最后一层的隐藏状态","Cache the final hidden states",v4["source"])
    head("head","按需还原全词表分数","Reconstruct the scores on demand",v4["source"])
    head("equal","题目一样多，权重就一样吗？","Do equal task counts mean equal weights?", "MiniMax-M4   ·   arXiv 2612.11484   §6.3.2")
    head("length","按词元平均，长回答占比更大","Longer answers contribute more tokens", "Code share = m / (m + n)")
    head("recap","学生写，按领域选老师，逐步反馈","Student draft → Domain teacher → Feedback",mopd)
    head("exercise","练习   ·   换个条件，该返回哪边？","Exercise   ·   Which side should you return?",T("前缀变了，为什么要再问老师？","Why ask the teacher again when the prefix changes?"))
    end = e("exercise")
    texts.append((end+1.48,s.ref_total+1,.07,.38,INK,[
        (36,m,[(T("下一集   ·   第十三集","Up next   ·   Episode 13"),end+1.53)]),
        (T(86,78),b,[(T("长程 Agent 的异步 RL","Asynchronous RL for Long-Horizon Agents"),end+1.78)])]))
    return s, worlds, texts
