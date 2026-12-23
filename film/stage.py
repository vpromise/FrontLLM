"""三维舞台：同一批物体有“图纸”和“实物”两种质感，由每个物体的颜色通道逐帧控制。
obj.color = (亮度, 实物程度 0–1, 色相 0 紫 → 1 青, 淡出 0–1)"""
import math

import bpy
import numpy as np
from mathutils import Matrix, Vector


def lin(h):
    c = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return tuple(x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c) + (1.0,)


PAPER, INK = "#FBFAF7", "#322C8F"


class G:
    """少量语法糖：用函数搭节点图。"""

    def __init__(self, tree):
        self.t = tree
        tree.nodes.clear()

    def n(self, kind, ins=(), out=0, **props):
        node = self.t.nodes.new(kind)
        for k, v in props.items():
            setattr(node, k, v)
        for key, v in (ins.items() if isinstance(ins, dict) else enumerate(ins)):
            self.put(node.inputs[key], v)
        return node.outputs[out] if out is not None else node

    def put(self, sock, v):
        if isinstance(v, bpy.types.NodeSocket):
            self.t.links.new(v, sock)
        elif v is not None:
            sock.default_value = v

    def m(self, op, a, b=0.0, c=0.0, clamp=False):
        return self.n("ShaderNodeMath", (a, b, c), operation=op, use_clamp=clamp)

    def step(self, x, a, b):
        return self.n("ShaderNodeMapRange", {"Value": x, "From Min": a, "From Max": b, "To Min": 0.0, "To Max": 1.0}, interpolation_type="SMOOTHSTEP")

    def mix(self, f, a, b):
        node = self.n("ShaderNodeMix", out=None, data_type="RGBA")
        for i, v in ((0, f), (6, a), (7, b)):
            self.put(node.inputs[i], v)
        return node.outputs[2]

    def shader(self, f, a, b):
        return self.n("ShaderNodeMixShader", (f, a, b))

    def value(self, name, v=0.0):
        node = self.n("ShaderNodeValue", out=None)
        node.name = name
        node.outputs[0].default_value = v
        return node.outputs[0]


def new_material(name):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    return mat, G(mat.node_tree)


def box_edges(g, half, width):
    """盒子棱线的遮罩：到三对面的距离里第二小的那个 < width。"""
    p = g.n("ShaderNodeSeparateXYZ", (g.n("ShaderNodeTexCoord", out=3),), out=None).outputs
    a, b, c = (g.m("SUBTRACT", h, g.m("ABSOLUTE", p[i])) for i, h in enumerate(half))
    second = g.m("MAXIMUM", g.m("MINIMUM", a, b), g.m("MINIMUM", g.m("MAXIMUM", a, b), c))
    w = g.m("MULTIPLY", width, g.m("MAXIMUM", 1.0, g.m("DIVIDE", g.n("ShaderNodeCameraData", out=2), 11.0)))
    return g.m("SUBTRACT", 1.0, g.step(second, g.m("MULTIPLY", w, 0.6), w)), p


WARM, COOL = "#FF9440", "#1FD6C4"


def slab_material(half, name="slab", line=0.014, notes=True, tint="#ECEAF8"):
    """薄片。notes=True 时大面上刻着一行行“笔记”（每片长短不同）。"""
    mat, g = new_material(name)
    info = g.n("ShaderNodeObjectInfo", out=None)
    ch = g.n("ShaderNodeSeparateColor", (info.outputs["Color"],), out=None).outputs
    bright, real, hue, fade = ch[0], ch[1], ch[2], info.outputs["Alpha"]
    edge, p = box_edges(g, half, line)
    nw = g.n("ShaderNodeSeparateXYZ", (g.n("ShaderNodeNewGeometry", out=1),), out=None).outputs
    no = g.n("ShaderNodeSeparateXYZ", (g.n("ShaderNodeTexCoord", out=1),), out=None).outputs
    up = g.m("MULTIPLY_ADD", p[2], 0.5 / half[2], 0.5, clamp=True)
    text = 0.0
    if notes:
        rows = 11
        zz = g.m("MULTIPLY", up, rows)
        row, fr = g.m("FLOOR", zz), g.m("FRACT", zz)
        seed = g.m("MULTIPLY_ADD", info.outputs["Random"], 91.7, g.m("MULTIPLY", row, 3.17))
        length = g.n("ShaderNodeTexWhiteNoise", {"W": seed}, noise_dimensions="1D")
        x01 = g.m("MULTIPLY_ADD", p[0], 0.5 / half[0], 0.5)
        word = g.n("ShaderNodeTexNoise", {"W": g.m("MULTIPLY_ADD", x01, 9.0, g.m("MULTIPLY", seed, 7.0)), "Scale": 1.0, "Detail": 0.0}, noise_dimensions="1D")
        bar = g.m("MULTIPLY", g.step(fr, 0.30, 0.36), g.m("SUBTRACT", 1.0, g.step(fr, 0.60, 0.66)))
        span = g.m("MULTIPLY", g.m("GREATER_THAN", x01, 0.12), g.m("LESS_THAN", x01, g.m("MULTIPLY_ADD", length, 0.45, 0.42)))
        inner = g.m("MULTIPLY", g.m("GREATER_THAN", row, 0.5), g.m("LESS_THAN", row, rows - 1.5))
        big = g.m("GREATER_THAN", g.m("ABSOLUTE", no[1]), 0.5)
        text = g.m("MULTIPLY", g.m("MULTIPLY", g.m("MULTIPLY", bar, span), g.m("MULTIPLY", inner, big)), g.step(word, 0.34, 0.38))
    # 图纸：纸面淡彩 + 墨线
    face = g.mix(g.step(nw[2], 0.2, 0.8), g.mix(g.step(g.m("ABSOLUTE", nw[0]), 0.0, 1.0), lin(tint), lin("#F8F7FD")), lin("#FFFFFF"))
    face = g.mix(g.m("MULTIPLY", g.m("SUBTRACT", 1.0, up), 0.35), face, lin("#D5D1EE"))
    face = g.mix(g.m("MULTIPLY", bright, 0.92, clamp=True), face, g.mix(hue, lin("#FF8A3C"), lin("#17BFAF")))
    face = g.mix(g.m("MULTIPLY", text, 0.45), face, lin(INK))
    paper = g.n("ShaderNodeEmission", (g.mix(edge, face, lin(INK)), 1.0))
    # 实物：烟熏玻璃，光从内部透出来，棱边和刻字更亮
    glow = g.mix(hue, lin(WARM), lin(COOL))
    hot = g.mix(g.m("MULTIPLY", g.m("POWER", bright, 3.0), 0.45, clamp=True), glow, (1.0, 0.93, 0.82, 1))
    amount = g.m("MULTIPLY", bright, g.m("MULTIPLY_ADD", g.m("POWER", up, 1.5), 1.5, 0.35))
    amount = g.m("ADD", amount, g.m("MULTIPLY", g.m("ADD", edge, text), g.m("MULTIPLY", bright, 3.2)))
    bsdf = g.n("ShaderNodeBsdfPrincipled", {"Base Color": g.mix(g.m("MULTIPLY", text, 0.8), (0.020, 0.024, 0.036, 1), (0.16, 0.19, 0.26, 1)), "Metallic": 0.35, "Roughness": g.m("MULTIPLY_ADD", text, 0.3, 0.2), "IOR": 1.5,
                                            "Coat Weight": 0.8, "Coat Roughness": 0.06, "Emission Color": g.mix(g.m("LESS_THAN", bright, 0.004), hot, lin("#7E90C8")), "Emission Strength": g.m("ADD", amount, g.m("MULTIPLY", edge, 0.05))})
    body = g.shader(real, paper, bsdf)
    body = g.shader(fade, body, g.n("ShaderNodeBsdfTransparent"))
    g.n("ShaderNodeOutputMaterial", (body,), out=None)
    mat.surface_render_method = "DITHERED"
    return mat


def metal_material(name, color, rough=0.28, glow=0.0):
    """机械件。图纸态靠掠射角画轮廓线。"""
    mat, g = new_material(name)
    info = g.n("ShaderNodeObjectInfo", out=None)
    ch = g.n("ShaderNodeSeparateColor", (info.outputs["Color"],), out=None).outputs
    face = g.n("ShaderNodeLayerWeight", (0.5,), out=1)
    line = g.step(face, 0.62, 0.74)
    paper = g.n("ShaderNodeEmission", (g.mix(line, lin("#C9F1EC") if not glow else lin("#17BFAF"), lin(INK)), 1.0))
    bsdf = g.n("ShaderNodeBsdfPrincipled", {"Base Color": lin(color), "Metallic": 1.0, "Roughness": rough, "Emission Color": lin(COOL), "Emission Strength": g.m("MULTIPLY", ch[0], glow)})
    g.n("ShaderNodeOutputMaterial", (g.shader(info.outputs["Alpha"], g.shader(ch[1], paper, bsdf), g.n("ShaderNodeBsdfTransparent")),), out=None)
    mat.surface_render_method = "DITHERED"
    return mat


def floor_material(cell=1.0):
    """地面：图纸是坐标纸，实物是深色反光台面。半径 front 以内已变成实物。"""
    mat, g = new_material("floor")
    pos = g.n("ShaderNodeSeparateXYZ", (g.n("ShaderNodeNewGeometry"),), out=None).outputs

    def grid(c, w):
        near = [g.m("ABSOLUTE", g.m("SUBTRACT", g.m("FRACT", g.m("DIVIDE", x, c)), 0.5)) for x in pos[:2]]
        return g.step(g.m("MAXIMUM", *near), 0.5 - w / c, 0.5 - w * 0.4 / c)

    r = g.m("SQRT", g.m("ADD", g.m("MULTIPLY", pos[0], pos[0]), g.m("MULTIPLY", pos[1], pos[1])))
    reach, front, soft = g.value("reach", 40.0), g.value("front", -10.0), 0.5
    far = g.m("SUBTRACT", 1.0, g.step(r, g.m("MULTIPLY", reach, 0.3), reach))
    lines = g.m("MULTIPLY", g.m("MAXIMUM", g.m("MULTIPLY", grid(cell, 0.018), 0.16), g.m("MULTIPLY", grid(cell * 5, 0.03), 0.38)), far)
    paper = g.n("ShaderNodeEmission", (g.mix(lines, lin(PAPER), lin(INK)), 1.0))
    real = g.m("SUBTRACT", 1.0, g.step(r, g.m("SUBTRACT", front, soft), g.m("ADD", front, soft)))
    ring = g.m("MULTIPLY", g.m("MULTIPLY", real, g.m("SUBTRACT", 1.0, real)), 4.0)
    bsdf = g.n("ShaderNodeBsdfPrincipled", {"Base Color": (0.010, 0.011, 0.016, 1), "Roughness": 0.24, "Emission Color": lin(WARM), "Emission Strength": g.m("MULTIPLY_ADD", ring, 2.5, g.m("MULTIPLY", lines, 0.012))})
    edge = g.step(r, 60.0, 160.0)
    g.n("ShaderNodeOutputMaterial", (g.shader(edge, g.shader(real, paper, bsdf), g.n("ShaderNodeBsdfTransparent")),), out=None)
    mat.surface_render_method = "DITHERED"
    return mat


def glow_material(name, color, strength=8.0):
    """纯发光体（光束、查询方块）。obj.color[0] 控制亮度，alpha 控制淡出。"""
    mat, g = new_material(name)
    info = g.n("ShaderNodeObjectInfo", out=None)
    b = g.n("ShaderNodeSeparateColor", (info.outputs["Color"],), out=None).outputs[0]
    em = g.n("ShaderNodeEmission", (lin(color), g.m("MULTIPLY", b, strength)))
    g.n("ShaderNodeOutputMaterial", (g.shader(info.outputs["Alpha"], em, g.n("ShaderNodeBsdfTransparent")),), out=None)
    mat.surface_render_method = "DITHERED"
    return mat


def box(name, half, mat):
    x, y, z = half
    v = [(sx * x, sy * y, sz * z) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
    f = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    me = bpy.data.meshes.new(name)
    me.from_pydata(v, [], f)
    me.update()
    me.materials.append(mat)
    return me


def put(name, mesh, loc=(0, 0, 0), rot=0.0, scale=(1, 1, 1), color=(0, 0, 0, 0), into=None):
    o = bpy.data.objects.new(name, mesh)
    (into or bpy.context.scene.collection).objects.link(o)
    o.location, o.rotation_euler, o.scale, o.color = loc, (0, 0, rot), scale, color
    return o


def area(name, loc, target, size, power, color):
    li = bpy.data.lights.new(name, "AREA")
    li.shape, li.size, li.size_y, li.energy, li.color = "RECTANGLE", size[0], size[1], power, lin(color)[:3]
    o = put(name, li, loc)
    o.rotation_mode = "QUATERNION"
    o.rotation_quaternion = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y")
    return o


def setup(width=1920, height=1080, samples=32):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.render.engine = "BLENDER_EEVEE"
    s.render.resolution_x, s.render.resolution_y, s.render.resolution_percentage = width, height, 100
    s.eevee.taa_render_samples = samples
    s.eevee.use_raytracing = True
    s.eevee.shadow_resolution_scale = 0.25      # 实测：画面几乎无差别，快一倍
    s.view_settings.view_transform = "Standard"
    s.render.image_settings.file_format = "PNG"
    s.render.image_settings.compression = 15
    w = bpy.data.worlds.new("w")
    s.world = w
    w.use_nodes = True
    g = G(w.node_tree)
    dark = g.value("dark", 0.0)
    ray = g.n("ShaderNodeTexCoord", out=0)
    z = g.n("ShaderNodeSeparateXYZ", (ray,), out=None).outputs[2]
    night = g.mix(g.step(g.m("ABSOLUTE", z), 0.0, 0.5), lin("#141722"), lin("#040508"))
    g.n("ShaderNodeOutputWorld", (g.n("ShaderNodeBackground", (g.mix(dark, lin(PAPER), night), 1.0)),), out=None)
    cam = bpy.data.cameras.new("cam")
    o = put("cam", cam)
    o.rotation_mode = "QUATERNION"
    s.camera = o
    bloom(s)
    return s


def bloom(s, strength=0.55, threshold=1.0):
    t = bpy.data.node_groups.new("comp", "CompositorNodeTree")
    s.compositing_node_group = t
    t.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    a, gl, o = t.nodes.new("CompositorNodeRLayers"), t.nodes.new("CompositorNodeGlare"), t.nodes.new("NodeGroupOutput")
    for k, v in {"Type": "Bloom", "Threshold": threshold, "Strength": strength, "Size": 0.6}.items():
        if k in gl.inputs:
            gl.inputs[k].default_value = v
    t.links.new(a.outputs["Image"], gl.inputs["Image"])
    t.links.new(gl.outputs["Image"], o.inputs[0])


def aim(cam, pos, look, lens, roll=0.0, focus=None, fstop=0.0):
    pos, look = Vector(pos), Vector(look)
    d = (look - pos).normalized()
    k = ease((abs(d.z) - 0.8) / 0.17)          # 接近垂直俯拍时，改用 +y 作为画面上方，避免翻转
    right = d.cross(Vector((0, k, 1 - k))).normalized()
    q = Matrix((right, right.cross(d), -d)).transposed().to_quaternion()
    if roll:
        from mathutils import Quaternion
        q = q @ Quaternion((0, 0, 1), math.radians(roll))
    cam.location, cam.rotation_quaternion, cam.data.lens = pos, q, lens
    cam.data.clip_start, cam.data.clip_end = 0.05, 2000
    cam.data.dof.use_dof = fstop > 0
    if fstop > 0:
        cam.data.dof.focus_distance, cam.data.dof.aperture_fstop = focus or (look - pos).length, fstop


def ease(x):
    x = min(1.0, max(0.0, x))
    return x * x * x * (x * (6 * x - 15) + 10)


def ramp(t, a, b):
    return ease((t - a) / (b - a)) if b > a else float(t >= a)


def track(keys, t):
    """过关键点的平滑曲线（Hermite，端点速度为 0）。keys: [(时间, (数值…))]"""
    ts = [k[0] for k in keys]
    ps = [np.array(k[1], float) for k in keys]
    if t <= ts[0]:
        return ps[0]
    if t >= ts[-1]:
        return ps[-1]
    i = max(j for j in range(len(ts)) if ts[j] <= t)
    h = ts[i + 1] - ts[i]
    u = (t - ts[i]) / h

    def slope(j):
        return np.zeros_like(ps[0]) if j in (0, len(ts) - 1) else (ps[j + 1] - ps[j - 1]) / (ts[j + 1] - ts[j - 1])

    return ((2 * u**3 - 3 * u**2 + 1) * ps[i] + (u**3 - 2 * u**2 + u) * h * slope(i) + (-2 * u**3 + 3 * u**2) * ps[i + 1] + (u**3 - u**2) * h * slope(i + 1))
