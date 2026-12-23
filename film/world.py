"""场景基类和常用部件。所有时间都是参考时间（见 story.py）。"""
import math

import bpy
import numpy as np
from mathutils import Vector

import stage as S
from stage import ease, put, ramp, track

INK, LIGHT = "ink", "light"
WARM, COOL = 0.0, 1.0


def clamp(x, a=0.0, b=1.0):
    return min(b, max(a, x))


def pop(t, a, d=0.5):
    x = clamp((t - a) / d)
    return 1 - (1 - x) ** 3 * (1 - 2.2 * x)


class World:
    """一个连续镜头的场景。子类实现 build / update，并填 cams、fstops。"""
    reach = 40.0
    lights = (("key", (-9, -16, 17), (0, 0, 0), (9, 3), 2600, "#DDE6FF", 0.35), ("rim", (10, 22, 9), (0, 2, 0), (16, 1.6), 2600, "#9DB8FF", 0.35), ("kick", (-22, 8, 6), (0, 0, 1), (8, 1.2), 1500, "#FFC9A0", 0.35))

    def __init__(self, story, name, a, b):
        self.s, self.name, self.a, self.b = story, name, a, b
        self.sfx, self.cuts = [], []          # 音效 (时刻, 类型, 音量)；镜头内的硬切时刻
        self.col = None

    def open(self):
        """真正建模（只有要渲染这个场景时才做）"""
        self.col = bpy.data.collections.new(self.name)
        bpy.context.scene.collection.children.link(self.col)
        for n, loc, tgt, size, power, color, spec in self.lights:
            o = S.area(n, loc, tgt, size, power, color)
            o.light_linking.receiver_collection = self.col
            o.data.specular_factor = spec
        self.build()

    def camera(self, t):
        keys = self.cams
        for cut in self.cuts:
            keys = [k for k in keys if (k[0] >= cut) == (t >= cut)]
        v = track([(k[0], (*k[1], *k[2], k[3])) for k in keys], t)
        return v[:3], v[3:6], v[6]

    fstops = [(0, 0)]

    def fstop(self, t):
        return float(track([(a, (b,)) for a, b in self.fstops], t)[0])

    # 图纸→实物：默认整场都是实物。要过渡时填 real=[(开始, 结束, True/False)…]
    real = ()
    dark_at_start = True

    def front(self, t):
        """地面上“实物”区域的半径；返回 (半径, 天空变暗程度)"""
        r, sky = (230.0, 1.0) if self.dark_at_start else (-2.0, 0.0)
        for a, b, to_real in self.real:
            if t < a:
                break
            x = (t - a) / (b - a)
            if to_real:
                r = -2 + 22 * ease(x * 1.5) + 212 * ease((x - 0.3) / 0.7) ** 2
                sky = ease((r - 65) / 110)
            else:
                r = -2 + 60 * 0.03 ** ease(x) if x > 0.06 else 230.0
                sky = 1 - ease(x / 0.8)
        return r, sky

    def realness(self, x, y, soft=1.2):
        """某处物体的“实物”程度"""
        return clamp((self.f - math.hypot(x, y)) / soft + 0.5)

    def tags(self, t):
        """贴在三维位置上的小字：[(x, y, z, 文字, 字号, 透明度, 颜色)]"""
        return []

    def add(self, name, mesh, *a, **k):
        return put(name, mesh, *a, into=self.col, **k)

    def pool(self, n, half, mat=None, **k):
        me = S.box(f"{self.name}_m{len(bpy.data.meshes)}", half, mat or S.slab_material(half, **k))
        return [self.add("p", me) for _ in range(n)]


def show(o, loc, color, rot=(0, 0, 0), scale=None):
    """更新一个物体；color=(亮度, 实物, 色相, 淡出)。完全淡出时直接隐藏。"""
    o.hide_render = bool(color[3] > 0.995)
    if not o.hide_render:
        o.location, o.rotation_euler = loc, rot
        o.color = (clamp(float(color[0])), clamp(float(color[1])), float(color[2]), clamp(float(color[3])))
        if scale is not None:
            o.scale = scale


def torus(name, R, r, mat, seg=96, sec=16, squash=1.0):
    bpy.ops.mesh.primitive_torus_add(major_radius=R, minor_radius=r, major_segments=seg, minor_segments=sec)
    o = bpy.context.object
    me = o.data
    bpy.data.objects.remove(o)
    for v in me.vertices:
        v.co.z *= squash
    for poly in me.polygons:
        poly.use_smooth = True
    me.materials.append(mat)
    return me


class Ring:
    """索引器：一只扫描环"""

    def __init__(self, w, R=0.86):
        steel, copper, lit = S.metal_material("steel", "#C9D3DC", 0.22), S.metal_material("copper", "#D98A52", 0.3), S.metal_material("lit", "#0A3A36", 0.4, glow=2.6)
        self.hub = w.add("hub", None)
        k = R / 0.86
        self.parts = [w.add("r1", torus("r1", R, 0.035 * k, steel), (0, 0, 0.085 * k)), w.add("r2", torus("r2", R, 0.035 * k, steel), (0, 0, -0.085 * k)), w.add("r3", torus("r3", R - 0.055 * k, 0.016 * k, lit, squash=1.6))]
        tooth = S.box("tooth", (0.045 * k, 0.028 * k, 0.075 * k), copper)
        for i in range(36):
            a = 2 * math.pi * i / 36
            self.parts.append(w.add("tooth", tooth, ((R + 0.005) * math.cos(a), (R + 0.005) * math.sin(a), 0), a))
        for o in self.parts:
            o.parent = self.hub

    def set(self, loc, rot, glow=0.8, real=1.0, fade=0.0, scale=1.0):
        self.hub.location, self.hub.rotation_euler, self.hub.scale = loc, rot, (scale,) * 3
        for o in self.parts:
            o.hide_render = bool(fade >= 0.995)
            o.color = (glow, real, 0, clamp(fade))


class Tube:
    """会生长的发光线。pts 是折线点；bez=True 时 pts=[起点, 控制1, 控制2, 终点]"""

    def __init__(self, w, pts, radius, mat, bez=False):
        cu = bpy.data.curves.new("tube", "CURVE")
        cu.dimensions, cu.resolution_u, cu.bevel_depth, cu.bevel_resolution = "3D", 24, radius, 3
        if bez:
            sp = cu.splines.new("BEZIER")
            sp.bezier_points.add(1)
            a, h1, h2, b = map(Vector, pts)
            for p, co, l, r in ((sp.bezier_points[0], a, a, h1), (sp.bezier_points[1], b, h2, b)):
                p.handle_left_type = p.handle_right_type = "FREE"
                p.co, p.handle_left, p.handle_right = co, l, r
        else:
            sp = cu.splines.new("POLY")
            sp.points.add(len(pts) - 1)
            for p, co in zip(sp.points, pts):
                p.co = (*co, 1)
        cu.materials.append(mat)
        self.o = w.add("tube", cu)

    def set(self, grow, bright=1.0, fade=0.0, start=0.0):
        self.o.hide_render = bool(grow <= start or fade >= 0.995)
        self.o.data.bevel_factor_end, self.o.data.bevel_factor_start = clamp(grow, 0.001), clamp(start)
        self.o.color = (bright, 0, 0, clamp(fade))


def smooth_path(pts, k=24):
    """过点的光滑折线（Catmull-Rom，按 x 单调）"""
    from story import pchip
    xs = [p[0] for p in pts]
    fy, fz = pchip(xs, [p[1] for p in pts]), pchip(xs, [p[2] for p in pts])
    return [(x, fy(x), fz(x)) for x in np.linspace(xs[0], xs[-1], k * (len(pts) - 1) + 1)]


def end_card(w, end, look_x=-2.8, back=1.32):
    """结尾的“下一集”卡片：切回浅色图纸，镜头平移把左侧让给文字，三维小标签淡出"""
    w.real = [(end - 0.2, end + 1.4, False)]
    loc, look, lens = w.camera(end - 0.3)
    loc, look = tuple(loc), tuple(look)
    to = ((look_x + 0.3 * (loc[0] - look[0]), loc[1] * back, loc[2] * (1 + 0.8 * (back - 1))), (look_x, look[1], look[2]))
    w.cams = [k for k in w.cams if k[0] < end - 0.3] + [(end - 0.3, loc, look, lens), (end + 1.6, *to, lens), (w.b, *to, lens)]
    tags = w.tags

    def faded(t):
        x = clamp((t - end - 0.2) / 0.6)
        return [(*v[:5], v[5] * (1 - x), v[6]) for v in tags(t)]

    w.tags = faded

    front = w.front

    def smooth(t):
        """图纸从地平线平滑铺过来（默认曲线第一步就跳到近处，低机位下地平线会突然弹出白带）"""
        x = (t - end + 0.2) / 1.6
        if x <= 0:
            return front(t)
        return -2 + 232 * 0.008 ** ease(x), 1 - ease(x / 0.8)

    w.front = smooth
