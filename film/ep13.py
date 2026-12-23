"""第 13 集《长程 Agent 的异步 RL》。一条线索：别等最慢的那条轨迹，但别让过时的数据带偏训练。"""
import json
import math

import stage as S
from stage import ease, ramp
from story import ROOT, Story
from world import INK, LIGHT, World, show, end_card

EP = "ep13-async-rl"
R = json.loads((ROOT / EP / "results.json").read_text())
LINES = [
    ("title", "欢迎收看", 0.7, [("第十三集", "episode thirteen"), ("长程 Agent 的异步 RL", "asynchronous R L for long-horizon agents")]),
    ("problem", "强化学习训练 Agent 时", 0.5, [("特别长的轨迹", "trajectories that run much longer")]),
    ("tailstat", "在我们的模拟里", 0.6, [("三十倍", "thirty times the median")]),
    ("sync", "同步训练要等一批里最慢的那条跑完", 0.5, [("才能更新一次参数", "before it can take one update step")]),
    ("idle", "模拟里， 等它跑完的时候", 0.6, [("九成四", "ninety four percent")]),
    ("decouple", "办法是把训练和生成解耦", 0.5, [("异步的两件事", "two asynchronous things")]),
    ("partial", "生成那边源源不断地产出轨迹", 0.6, [("凑够一个比例就立刻训一步", "a training step fires right away"), ("部分轨迹", "a partial rollout")]),
    ("lam", "Kimi 把这个比例记作", 0.5, [("lambda", "lambda")]),
    ("speedup", "模拟里， lambda 降到四分之一", 0.6, [("七倍多", "seven times faster")]),
    ("cost", "但代价是", 0.5, [("要跨好几轮才能收尾", "several rounds to wind up")]),
    ("version", "参数每隔几步就更新一次", 0.6, [("旧版本生成的", "generated under an old version"), ("新版本", "a new one")]),
    ("stale", "同一条轨迹里", 0.6, [("过时", "stale")]),
    ("ratiodef", "过时意味着", 0.7, [("重要性采样比", "the importance sampling ratio")]),
    ("sim", "我们模拟一条真实在学习的策略", 0.6, [("偏到哪去", "drifts")]),
    ("ratiores", "滞后一步时几乎不偏", 0.7, [("四十多倍", "forty times over"), ("一成五", "fifteen percent")]),
    ("more", "版本差一旦大了", 0.6, [("也跟着变多", "grows with it")]),
    ("glm", "智谱的做法是", 0.6, [("整条遮罩掉", "masked out")]),
    ("dsthresh", "DeepSeek V4.1 Flash 直接设一个滞后阈值", 0.6, [("整条丢弃", "discards the sample entirely")]),
    ("kimik3", "Kimi K3 按 token 粒度做正则", 0.6, [("极端过时的数据", "extremely stale data")]),
    ("tradeoff", "阈值定得越松", 0.6, [("不是免费的午餐", "not a free lunch")]),
    ("m4", "还有一招是预判", 0.6, [("低延迟的快速引擎", "a low-latency fast engine")]),
    ("recap", "记住三件事", 0.5, []),
    ("recap1", "同步训练会被最慢的那条拖累", 0.5, []),
    ("recap2", "部分轨迹不等全部跑完", 0.5, [("变得过时", "go stale")]),
    ("recap3", "过时要么按区间裁剪", 0.6, [("绕不开的权衡", "cannot avoid")]),
    ("exercise", "给你留一道题", 3.8, [("收紧一半", "tighten"), ("按时间定预算", "the budget were set by time")]),
]
SOFT = (("key", (-9, -16, 17), (0, 0, 0), (9, 3), 2600, "#DDE6FF", 0.25), ("rim", (10, 22, 9), (0, 2, 0), (16, 1.6), 1500, "#9DB8FF", 0.0), ("kick", (-22, 8, 6), (0, 0, 1), (8, 1.2), 1100, "#FFC9A0", 0.0))


def path(keys):
    return [(t, (x, -d, h), (lx, 0, lz), f) for t, x, d, h, lx, lz, f in keys]


def orbit(a, b, marks, dist=14.0, h=5.8, z=1.6, start=-7.4):
    """按时刻表在左右两侧缓慢换机位"""
    xs = (-2.2, 2.2, -1.2, 1.4, -1.8, 1.0)
    keys = [(a, start, dist - 0.8, h - 0.4, -1.2, z - 0.1, 33)]
    keys += [(m + 0.9, xs[i % len(xs)], dist + 0.25 * i, h + 0.08 * i, xs[i % len(xs)] * 0.2, z, 31) for i, m in enumerate(marks)]
    keys.append((b, 0.0, dist + 0.25 * len(marks) + 0.3, h + 0.3, 0, z, 31))
    return path(keys)


# ── 长尾 ───────────────────────────────────────────────────────────
class Tail(World):
    lights = SOFT
    dark_at_start = False
    N = 40

    def __init__(self, s):
        c = s.c
        super().__init__(s, "tail", 0.0, s.end("tailstat") + 0.7)
        A, LONG, b = c("problem"), c("tailstat"), self.b
        self.real = [(A - 0.2, A + (3.2 if s.lang == "zh" else 2.6), True)]
        self.cams = path([(0.0, -4.4, 15.0, 6.6, -1.4, 1.5, 33), (A - 0.3, -3.4, 14.4, 6.2, -0.8, 1.5, 32), (A + 1.4, 1.6, 14.0, 6.0, 0.6, 1.4, 31), (LONG + 1.0, 0.0, 15.0, 6.6, 0, 1.6, 31), (b, 1.0, 15.4, 6.8, 0.3, 1.6, 31)])
        self.fstops = [(0, 16), (A + 1.4, 20)]
        self.sfx = [(0.6, "whoosh", 0.18), (A, "scan", 0.12), (LONG, "boom", 0.3)]
        raw = [((math.sin(7.1 * (k + 1)) * 43758.5453) % 1.0) for k in range(self.N - 1)]
        self.h = [0.25 + 1.0 * r ** 2.2 for r in raw]
        self.h.append(4.6)                                                    # 最后一条：很长的那条尾巴

    def build(self):
        self.bars = self.pool(self.N, (0.13, 0.3, 0.5), name="tb", line=0.005, notes=False)
        self.line = self.pool(1, (4.6, 0.02, 0.02), name="tl", line=0.0, notes=False)[0]

    def x(self, k):
        return -5.6 + k * 0.29

    def update(self, t):
        c = self.s.c
        A, LONG = c("problem"), c("tailstat")
        tail_lit = ramp(t, LONG - 0.2, LONG + 0.5)
        for k, o in enumerate(self.bars):
            g = ease((t - self.a + 0.4 - 0.012 * k) / 0.7)
            hv = self.h[k]
            last = k == self.N - 1
            show(o, (self.x(k), 0, hv * 0.5), (0.12 + 0.30 * (tail_lit if last else ramp(t, A, A + 0.6)), 1, 0.0 if last else 1.0, 1 - g), scale=(1, 1, hv))
        gl = ease((t - LONG + 0.3) / 0.6)
        show(self.line, (-5.6 + (self.N - 1) * 0.145, 0, 0.99), (0.1 + 0.2 * gl, 1, 0.0, 1 - gl))

    def tags(self, t):
        c = self.s.c
        A, LONG = c("problem"), c("tailstat")
        off = 1 - ramp(t, LONG + 0.6, LONG + 1.1)
        return [
            (-5.6, 0, 4.9, T("大多数轨迹很快跑完", "most trajectories finish fast"), -27, ramp(t, A + 0.3, A + 0.8) * off, LIGHT),
            (4.3, 0, 4.9, T("一条尾巴特别长", "one long tail"), -27, ramp(t, LONG + 0.3, LONG + 0.8), LIGHT),
            (4.3, 0, -0.5, T(f"是中位的 {R['tail']['ratio']:.0f} 倍", f"{R['tail']['ratio']:.0f}x the median"), -26, ramp(t, LONG + 0.5, LONG + 1.0), LIGHT)]


# ── 同步训练在空等 ──────────────────────────────────────────────────
class Sync(World):
    lights = SOFT
    N = 24

    def __init__(self, s):
        c = s.c
        super().__init__(s, "sync", s.end("tailstat") + 0.6, s.end("idle") + 0.7)
        A, WAIT, b = c("sync"), c("idle"), self.b
        self.cams = orbit(self.a, b, [A, WAIT], dist=13.6, h=6.2, z=1.3)
        self.fstops = [(0, 16)]
        self.sfx = [(self.a, "whoosh", 0.16), (A, "tick", 0.06), (WAIT, "sink", 0.3)]
        raw = [((math.sin(5.3 * (k + 1)) * 43758.5453) % 1.0) for k in range(self.N - 1)]
        self.h = [0.3 + 1.6 * r ** 2.0 for r in raw]
        self.h.append(3.8)

    def build(self):
        self.bars = self.pool(self.N, (0.17, 0.3, 0.5), name="sb", line=0.006, notes=False)
        self.ceil = self.pool(1, (3.9, 0.02, 0.02), name="sc", line=0.0, notes=False)[0]

    def x(self, k):
        return -3.4 + k * 0.30

    def update(self, t):
        c = self.s.c
        A, WAIT = c("sync"), c("idle")
        wait = ramp(t, WAIT - 0.3, WAIT + 0.5)
        for k, o in enumerate(self.bars):
            g = ease((t - self.a + 0.5 - 0.02 * k) / 0.7)
            hv, last = self.h[k], k == self.N - 1
            top = self.h[-1]
            idle_h = (top - hv) * wait
            show(o, (self.x(k), 0, hv * 0.5), (0.13 + 0.26 * ramp(t, A, A + 0.6) * (1 - 0.6 * wait * (1 - last)), 1, 0.0 if last else 1.0, 1 - g), scale=(1, 1, hv))
        show(self.ceil, (-3.4 + (self.N - 1) * 0.15, 0, self.h[-1] + 0.01), (0.08 + 0.2 * wait, 1, 0.0, 1 - wait))

    def tags(self, t):
        c = self.s.c
        A, WAIT = c("sync"), c("idle")
        return [
            (-3.4 + (self.N - 1) * 0.15, 0, self.h[-1] + 0.5, T("等最慢的那条", "waits for the slowest"), -27, ramp(t, A + 0.3, A + 0.8) * (1 - ramp(t, WAIT, WAIT + 0.4)), LIGHT),
            (0, 0, self.h[-1] + 0.5, T(f"GPU 平均空闲 {R['sync']['idle_frac']:.0%}", f"GPU idle {R['sync']['idle_frac']:.0%} on average"), -29, ramp(t, WAIT + 0.3, WAIT + 0.8), LIGHT)]


# ── 部分轨迹 ───────────────────────────────────────────────────────
class Partial(World):
    lights = SOFT

    def __init__(self, s):
        c = s.c
        super().__init__(s, "partial", s.end("idle") + 0.6, s.end("speedup") + 0.7)
        A, GEN, LAM, SP, b = c("decouple"), c("partial"), c("lam"), c("speedup"), self.b
        self.cams = orbit(self.a, b, [A, GEN, LAM, SP], dist=14.2, h=5.8, z=1.5)
        self.fstops = [(0, 16)]
        self.sfx = [(self.a, "whoosh", 0.16), (A, "tick", 0.06), (GEN, "scan", 0.12), (LAM, "boom", 0.2), (SP, "boom", 0.3)]
        self.thr = [p["throughput"] for p in R["partial"]]                    # λ=1, .75, .5, .25

    def build(self):
        self.cols = [self.pool(4, (0.6, 0.45, 0.5), name=f"pc{j}", line=0.008, notes=False) for j in range(4)]

    def update(self, t):
        c = self.s.c
        A, GEN, LAM, SP = c("decouple"), c("partial"), c("lam"), c("speedup")
        for j, col in enumerate(self.cols):
            full = 0.5 + 2.6 * self.thr[j] / max(self.thr)
            x0 = -5.1 + j * 2.7
            at = (A, GEN, LAM, SP)[j]
            grow = 1.0 if j == 0 else ease((t - at + 0.2) / 0.9)              # 每一列在自己那句话上慢慢长高
            hv = 0.12 + (full - 0.12) * grow
            for k, o in enumerate(col):
                g = ease((t - self.a + 0.5 - 0.1 * k) / 0.7)
                lit = ramp(t, at + 0.1 * k, at + 0.6 + 0.1 * k)
                show(o, (x0 + (k - 1.5) * 0.52, 0, hv * 0.5), (0.12 + 0.26 * lit, 1, 1.0 if j else 0.0, 1 - g), scale=(1, 1, hv))

    def tags(self, t):
        c = self.s.c
        A, GEN, LAM, SP = c("decouple"), c("partial"), c("lam"), c("speedup")
        labels = (("λ=1（同步）", "λ=1 (sync)"), ("λ=0.75", "λ=0.75"), ("λ=0.5", "λ=0.5"), ("λ=0.25", "λ=0.25"))
        out = [(-5.1, 0, -0.5, T("训练 ↔ 生成分开在不同设备上", "training and generation on different devices"), -27, ramp(t, A + 0.3, A + 0.8) * (1 - ramp(t, GEN, GEN + 0.4)), LIGHT)]
        for j, (zh, en) in enumerate(labels):
            at = (A, GEN, LAM, SP)[j]
            out.append((-5.1 + j * 2.7, 0, -0.5, T(zh, en), -24, ramp(t, at + 0.3, at + 0.8), LIGHT))
            out.append((-5.1 + j * 2.7, 0, 0.75 + 2.6 * self.thr[j] / max(self.thr), f"{self.thr[j]:.1f}", -24, ramp(t, at + 0.8, at + 1.3), LIGHT))
        return out


# ── 轨迹跨版本 ─────────────────────────────────────────────────────
class Spans(World):
    lights = SOFT
    N = 16

    def __init__(self, s):
        c = s.c
        super().__init__(s, "spans", s.end("speedup") + 0.6, s.end("stale") + 0.7)
        A, VER, ST, b = c("cost"), c("version"), c("stale"), self.b
        self.cams = orbit(self.a, b, [A, VER, ST], dist=13.6, h=6.0, z=1.4)
        self.fstops = [(0, 16)]
        self.sfx = [(self.a, "whoosh", 0.16), (A, "sink", 0.2), (VER, "scan", 0.14), (ST, "boom", 0.26)]

    def build(self):
        self.seg = self.pool(self.N, (0.34, 0.45, 0.22), name="vs", line=0.006, notes=False)
        self.round_marks = self.pool(self.N, (0.06, 0.06, 0.06), name="vm", line=0.0, notes=False)

    def update(self, t):
        c = self.s.c
        A, VER, ST = c("cost"), c("version"), c("stale")
        drift = ramp(t, VER - 0.2, ST + 0.5)
        for k, o in enumerate(self.seg):
            g = ease((t - self.a + 0.4 - 0.03 * k) / 0.6)
            x = -5.2 + k * 0.70
            hue = drift * (k / (self.N - 1))                                 # 越往后，版本越新（色相从旧到新）
            show(o, (x, 0, 0.3), (0.13 + 0.22 * ramp(t, A, A + 0.6), 1, hue, 1 - g))
            show(self.round_marks[k], (x, -0.7, 0.62), (0.08 + 0.2 * ramp(t, VER + 0.03 * k, VER + 0.5 + 0.03 * k), 1, 1.0, 1 - g))

    def tags(self, t):
        c = self.s.c
        A, VER, ST = c("cost"), c("version"), c("stale")
        off = 1 - ramp(t, ST + 0.6, ST + 1.1)
        return [
            (-5.2, 0, 1.1, T("一条轨迹", "one trajectory"), -26, ramp(t, A + 0.3, A + 0.8) * (1 - ramp(t, VER, VER + 0.4)), LIGHT),
            (-5.2, 0, 1.1, T("旧版本参数生成的", "generated under an old version"), -26, ramp(t, VER + 0.3, VER + 0.8) * (1 - ramp(t, ST, ST + 0.4)), LIGHT),
            (5.3, 0, 1.1, T("新版本参数生成的", "generated under a new version"), -26, ramp(t, ST - 0.4, ST + 0.1) * off, LIGHT),
            (0, 0, 1.6, T("同一条轨迹，混着不同版本的策略", "one trajectory, several policy versions mixed in"), -27, ramp(t, ST + 0.3, ST + 0.8), LIGHT)]


# ── 重要性比值越滞后越散 ────────────────────────────────────────────
class Ratio(World):
    lights = SOFT

    def __init__(self, s):
        c = s.c
        super().__init__(s, "ratio", s.end("stale") + 0.6, s.end("more") + 0.7)
        A, SIM, RES, MORE, b = c("ratiodef"), c("sim"), c("ratiores"), c("more"), self.b
        self.cams = orbit(self.a, b, [A, SIM, RES, MORE], dist=13.8, h=6.0, z=1.4)
        self.fstops = [(0, 16)]
        self.sfx = [(self.a, "whoosh", 0.16), (SIM, "scan", 0.12), (RES, "boom", 0.26), (MORE, "sink", 0.2)]
        rr = R["staleness_ratio"]
        self.tau, self.spread, self.masked = rr["tau"], rr["spread"], rr["masked"]

    def build(self):
        self.spread_bars = self.pool(len(self.tau), (0.5, 0.4, 0.5), name="rs", line=0.008, notes=False)
        self.mask_bars = self.pool(len(self.tau), (0.5, 0.4, 0.5), name="rm", line=0.008, notes=False)

    def update(self, t):
        c = self.s.c
        SIM, RES = c("sim"), c("ratiores")
        for k in range(len(self.tau)):
            g = ease((t - self.a + 0.5 - 0.08 * k) / 0.7)
            hv = 0.3 + 10.0 * self.spread[k]
            show(self.spread_bars[k], (-4.0 + k * 1.5, 0, hv * 0.5), (0.12 + 0.26 * ramp(t, SIM + 0.1 * k, SIM + 0.6 + 0.1 * k), 1, 0.0, 1 - g), scale=(1, 1, hv))
            hv2 = 0.3 + 6.0 * self.masked[k]
            show(self.mask_bars[k], (2.0 + k * 1.5, 0, hv2 * 0.5), (0.12 + 0.26 * ramp(t, RES + 0.1 * k, RES + 0.6 + 0.1 * k), 1, 1.0, 1 - g), scale=(1, 1, max(hv2, 0.001)))

    def tags(self, t):
        c = self.s.c
        A, SIM, RES, MORE = c("ratiodef"), c("sim"), c("ratiores"), c("more")
        out = [
            (0, 0, 4.9, T("重要性比值 r = π_当前 / π_生成时", "importance ratio r = π_current / π_rollout"), -27, ramp(t, A + 0.3, A + 0.8) * (1 - ramp(t, SIM, SIM + 0.4)), LIGHT),
            (-4.0, 0, 4.9, T("r 的标准差，按滞后步数", "std of r, by lag"), -25, ramp(t, SIM + 0.5, SIM + 1.0) * (1 - ramp(t, RES, RES + 0.4)), LIGHT),
            (2.0, 0, 4.9, T("被裁掉的比例", "fraction clipped away"), -25, ramp(t, RES + 0.4, RES + 0.9), LIGHT)]
        for k, tau in enumerate(self.tau):
            out.append((-4.0 + k * 1.5, 0, -0.5, f"τ={tau}", -22, ramp(t, SIM + 0.3 + 0.1 * k, SIM + 0.8 + 0.1 * k), LIGHT))
            out.append((2.0 + k * 1.5, 0, -0.5, f"τ={tau}", -22, ramp(t, RES + 0.3 + 0.1 * k, RES + 0.8 + 0.1 * k), LIGHT))
        return out


# ── 各家做法 ───────────────────────────────────────────────────────
class Who(World):
    lights = SOFT

    def __init__(self, s):
        c = s.c
        super().__init__(s, "who", s.end("more") + 0.6, s.end("m4") + 0.7)
        GLM, DS, K3, TR, M4, b = c("glm"), c("dsthresh"), c("kimik3"), c("tradeoff"), c("m4"), self.b
        self.cams = orbit(self.a, b, [GLM, DS, K3, M4], dist=14.4, h=5.8, z=1.5)
        self.fstops = [(0, 14)]
        self.sfx = [(self.a, "whoosh", 0.16), (GLM, "sink", 0.2), (DS, "sink", 0.22), (K3, "scan", 0.12), (TR, "tick", 0.06), (M4, "boom", 0.3)]

    def build(self):
        self.pillars = [self.pool(1, (0.65, 0.5, h), name=f"wp{j}", line=0.009, notes=False)[0] for j, h in enumerate((1.6, 1.6, 1.6, 2.2))]

    def update(self, t):
        c = self.s.c
        GLM, DS, K3, M4 = c("glm"), c("dsthresh"), c("kimik3"), c("m4")
        xs = (-4.8, -1.6, 1.6, 4.8)
        ats = (GLM, DS, K3, M4)
        for j, o in enumerate(self.pillars):
            g = ease((t - self.a + 0.5 - 0.08 * j) / 0.7)
            at = ats[j]
            h = (1.6, 1.6, 1.6, 2.2)[j]
            lit = ramp(t, at, at + 0.6)
            show(o, (xs[j], 0, h * 0.5), (0.11 + 0.26 * lit, 1, 1.0 if j == 3 else (0.0 if j % 2 == 0 else 0.6), 1 - g), scale=(1, 1, h))

    def tags(self, t):
        c = self.s.c
        GLM, DS, K3, TR, M4 = c("glm"), c("dsthresh"), c("kimik3"), c("tradeoff"), c("m4")
        xs = (-4.8, -1.6, 1.6, 4.8)
        rows = (("GLM-5", GLM), ("DeepSeek-V4.1-Flash", DS), ("Kimi K3", K3), ("MiniMax M4", M4))
        out = [(xs[j], 0, -0.6, nm, -25, ramp(t, at, at + 0.6), LIGHT) for j, (nm, at) in enumerate(rows)]
        out.append((0, 0, 3.6, T("阈值越松，吞吐越高，扔掉的数据也越多", "a looser threshold means more throughput, and more data thrown away"), -27, ramp(t, TR + 0.3, TR + 0.8) * (1 - ramp(t, M4, M4 + 0.4)), LIGHT))
        return out


# ── 小结 ───────────────────────────────────────────────────────────
class Recap(World):
    lights = SOFT

    def __init__(self, s):
        c = s.c
        super().__init__(s, "recap", s.end("m4") + 0.6, s.ref_total)
        R1, R2, R3, E = c("recap1"), c("recap2"), c("recap3"), c("exercise")
        end = s.end("exercise")
        self.cams = orbit(self.a, self.b, [R1, R2, R3, E], dist=14.6, h=5.6, z=1.4, start=-8.0)
        self.fstops = [(0, 14)]
        self.sfx = [(self.a, "whoosh", 0.14), (R1, "sink", 0.2), (R2, "boom", 0.25), (R3, "boom", 0.3), (E, "whoosh", 0.2)]

    def build(self):
        self.a1 = self.pool(6, (0.17, 0.35, 0.5), name="ra", line=0.006, notes=False)
        self.a2 = self.pool(6, (0.17, 0.35, 0.22), name="rb", line=0.006, notes=False)
        self.a3 = self.pool(3, (0.5, 0.45, 0.5), name="rc", line=0.008, notes=False)

    def update(self, t):
        c = self.s.c
        R1, R2, R3 = c("recap1"), c("recap2"), c("recap3")
        for k, o in enumerate(self.a1):
            g = ease((t - self.a + 0.4 - 0.04 * k) / 0.6)
            h = (3.4, 1.2, 1.0, 0.9, 0.8, 0.7)[k]
            show(o, (-4.8 + k * 0.42, 0, h * 0.5), (0.13 + 0.22 * ramp(t, R1 + 0.04 * k, R1 + 0.5 + 0.04 * k), 1, 0.0 if k == 0 else 1.0, 1 - g), scale=(1, 1, h))
        for k, o in enumerate(self.a2):
            g = ease((t - self.a + 0.4 - 0.05 * k) / 0.6)
            x = -1.0 + k * 0.45
            hue = (k / 5)
            show(o, (x, 0, 0.3), (0.13 + 0.22 * ramp(t, R2 + 0.05 * k, R2 + 0.5 + 0.05 * k), 1, hue, 1 - g))
        for k, o in enumerate(self.a3):
            g = ease((t - self.a + 0.4 - 0.1 * k) / 0.6)
            h = (1.0, 1.8, 1.0)[k]
            show(o, (3.4 + k * 0.9, 0, h * 0.5), (0.12 + 0.24 * ramp(t, R3 + 0.1 * k, R3 + 0.6 + 0.1 * k), 1, 1.0 if k == 1 else 0.0, 1 - g), scale=(1, 1, h))

    def tags(self, t):
        c = self.s.c
        R1, R2, R3 = c("recap1"), c("recap2"), c("recap3")
        return [
            (-4.8, 0, 3.8, T("同步被最慢的拖累", "synchronous: dragged by the slowest"), -26, ramp(t, R1 + 0.3, R1 + 0.8), LIGHT),
            (-1.0, 0, 1.1, T("部分轨迹跨版本、变过时", "partial rollouts span versions, go stale"), -26, ramp(t, R2 + 0.3, R2 + 0.8), LIGHT),
            (3.4, 0, 2.4, T("裁剪或丢弃，是绕不开的权衡", "clip or discard: an unavoidable trade-off"), -26, ramp(t, R3 + 0.3, R3 + 0.8), LIGHT)]


T = None


def film(lang):
    global T
    T = (lambda zh, en: zh) if lang == "zh" else (lambda zh, en: en)
    s = Story(EP, lang, LINES)
    c, e = s.c, s.end
    worlds = [Tail(s), Sync(s), Partial(s), Spans(s), Ratio(s), Who(s), Recap(s)]
    end_card(worlds[-1], s.end("exercise"))
    B, M, G = "Semibold", "Medium", "Regular"
    cap = lambda text, at: (28, G, [(text, at)])
    X, Y = 0.06, 0.08
    big = lambda key, end, text, at, *more: (c(key), end, X, Y, LIGHT, [(72, B, [(text, at)]), *more])
    nxt = lambda key: c(key) - 0.05
    v41 = T("DeepSeek-V4.1-Flash 技术报告 §5.2.2", "DeepSeek-V4.1-Flash report, section 5.2.2")
    texts = [
        (1.2, c("problem") - 0.5, 0.07, 0.36, INK, [(34, M, [(T("前沿模型拆解  ·  第十三集", "Frontier LLMs, Dissected  ·  Episode 13"), 1.4)]), (T(94, 80), B, [(T("长程 Agent 的", "Asynchronous RL for"), c("title", "长程 Agent 的异步 RL"))]), (T(94, 80), B, [(T("异步 RL", "Long-Horizon Agents"), c("title", "长程 Agent 的异步 RL") + 0.6)])]),
        (c("problem") + 1.4, nxt("tailstat"), X, Y, INK, [(68, B, [(T("写代码、跑测试、读长文档——轨迹长短不一", "writing code, running tests, reading long documents"), c("problem", "特别长的轨迹"))])]),
        big("tailstat", e("tailstat") + 0.4, T("最慢的一条，是中位的 30 倍", "The slowest is 30x the median"), c("tailstat", "三十倍")),
        big("sync", nxt("idle"), T("同步：等最慢的那条跑完才更新", "Synchronous: wait for the slowest, then update"), c("sync", "才能更新一次参数")),
        big("idle", e("idle") + 0.4, T("GPU 平均 94% 的时间在空闲", "GPU idle 94% of the time on average"), c("idle", "九成四")),
        big("decouple", nxt("partial"), T("训练和生成解耦，变成异步", "Decouple training from generation"), c("decouple", "异步的两件事")),
        big("partial", nxt("lam"), T("部分轨迹：凑够比例就先训", "Partial rollout: train once enough is done"), c("partial", "部分轨迹"), cap("arXiv 2507.20534 §4", c("partial", "部分轨迹") + 0.4)),
        big("lam", nxt("speedup"), T("这个比例记作 lambda", "This fraction is called lambda"), c("lam", "lambda")),
        big("speedup", e("speedup") + 0.4, T("λ=0.25 比同步快 7 倍多", "λ=0.25 is more than 7x faster"), c("speedup", "七倍多")),
        big("cost", nxt("version"), T("代价：轨迹要跨好几轮才收尾", "The cost: a trajectory spans several rounds"), c("cost", "要跨好几轮才能收尾")),
        big("version", nxt("stale"), T("一条轨迹，混着不同版本的参数", "One trajectory, several parameter versions"), c("version", "新版本")),
        big("stale", e("stale") + 0.4, T("这就是过时", "This is staleness"), c("stale", "过时")),
        big("ratiodef", nxt("sim"), T("重要性采样比", "The importance sampling ratio"), c("ratiodef", "重要性采样比")),
        big("sim", nxt("ratiores"), T("滞后越久，比值偏得越多", "The longer the lag, the more it drifts"), c("sim", "偏到哪去")),
        big("ratiores", e("ratiores") + 0.4, T("滞后 60 步：标准差涨了 40 多倍", "At lag 60: the spread grows 40x over"), c("ratiores", "四十多倍"), cap(T("玩具模拟，Notebook 第 5 节", "toy simulation, notebook section 5"), c("ratiores", "一成五") + 0.4)),
        big("more", e("more") + 0.4, T("过时越久，要扔掉的也越多", "The more stale, the more gets thrown away"), c("more", "也跟着变多")),
        big("glm", nxt("dsthresh"), T("GLM-5：超区间整条遮罩", "GLM-5: mask tokens outside the range"), c("glm", "整条遮罩掉"), cap("arXiv 2508.06471 §4.1.2", c("glm", "整条遮罩掉") + 0.4)),
        big("dsthresh", nxt("kimik3"), T("DeepSeek-V4.1-Flash：超阈值整条丢弃", "DeepSeek-V4.1-Flash: discard past a threshold"), c("dsthresh", "整条丢弃"), cap(v41, c("dsthresh", "整条丢弃") + 0.4)),
        big("kimik3", nxt("tradeoff"), T("Kimi K3：按 token 粒度正则", "Kimi K3: token-level regularization"), c("kimik3", "极端过时的数据"), cap("arXiv 2602.10189", c("kimik3", "极端过时的数据") + 0.4)),
        big("tradeoff", nxt("m4"), T("阈值越松，吞吐越高，丢的也越多", "Looser threshold: more throughput, more discarded"), c("tradeoff", "不是免费的午餐")),
        big("m4", e("m4") + 0.4, T("MiniMax M4：长尾路由，提前转快速引擎", "MiniMax M4: route long-tail trajectories early"), c("m4", "低延迟的快速引擎")),
        (c("recap"), nxt("recap1"), X, Y, LIGHT, [(56, B, [(T("记住三件事", "Remember three things"), c("recap"))])]),
        (c("recap1"), nxt("recap2"), X, Y, LIGHT, [(50, B, [(T("同步训练会被最慢的那条拖累", "Synchronous training is dragged down by the slowest"), c("recap1"))])]),
        (c("recap2"), nxt("recap3"), X, Y, LIGHT, [(50, B, [(T("部分轨迹不等全部跑完，但会变过时", "Partial rollouts don't wait, but can go stale"), c("recap2", "变得过时"))])]),
        (c("recap3"), nxt("exercise"), X, Y, LIGHT, [(50, B, [(T("裁剪或丢弃，是绕不开的权衡", "Clip or discard — an unavoidable trade-off"), c("recap3", "绕不开的权衡"))])]),
        (c("exercise"), e("exercise") - 0.1, X, Y, LIGHT, [(60, B, [(T("练习：裁剪区间收紧一半", "Exercise: tighten the clip range by half"), c("exercise", "收紧一半"))]), (40, M, [(T("换成按时间定预算呢？", "What if the budget were set by time instead?"), c("exercise", "按时间定预算"))])]),
        (e("exercise") + 1.4, s.ref_total + 2, 0.07, 0.38, INK, [(34, M, [(T("后续预告", "Coming up"), e("exercise") + 1.5)]), (T(92, 80), B, [(T("敬请期待", "Stay tuned"), e("exercise") + 1.7)])]),
    ]
    return s, worlds, texts
