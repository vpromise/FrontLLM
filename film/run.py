"""渲染入口（在 .venv-3d 里跑）
  run.py plan   ep01 zh                      写出 plan.json（文字、时间、音效、三维标签），不渲染
  run.py render ep01 zh 第几路 共几路 [宽=1920] [采样=16] [步长=1] [只渲这些场景,逗号分隔]
帧存放在 film/frames/<集>_<语言>[_低清]/<场景>/<场景内帧号>.png，已有的会跳过。"""
import importlib
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bpy  # noqa: E402
from bpy_extras.object_utils import world_to_camera_view  # noqa: E402
from mathutils import Vector  # noqa: E402

import stage as S  # noqa: E402
from story import FPS  # noqa: E402

mode, ep, lang = sys.argv[1:4]
mod = importlib.import_module(ep)
story, worlds, texts = mod.film(lang)
frame = lambda ref: round(story.to_out(ref) * FPS)
spans = [(w, frame(w.a), frame(w.b)) for w in worlds]
spans = [(w, a, spans[i + 1][1] if i + 1 < len(spans) else int(story.total * FPS)) for i, (w, a, _) in enumerate(spans)]


def setup(width=1920, samples=16):
    scene = S.setup(width, width * 9 // 16, samples)
    scene.render.use_motion_blur, scene.render.motion_blur_shutter = True, 0.45
    me = bpy.data.meshes.new("floor")
    me.from_pydata([(-400, -400, 0), (400, -400, 0), (400, 400, 0), (-400, 400, 0)], [], [(0, 1, 2, 3)])
    me.materials.append(S.floor_material())
    S.put("floor", me)
    return scene


def place(w, cam, t, key=None):
    pos, look, lens = w.camera(t)
    fs = w.fstop(t)
    S.aim(cam, pos, look, lens, fstop=0 if fs <= 0 or fs > 25 else fs)


def shutter(w, cam, n, fa, fb):
    """给相机打 3 个关键帧，运动模糊才知道它往哪里走"""
    cam.animation_data_clear()
    last = None
    cut = [frame(c) for c in w.cuts]
    for d in (-1, 0, 1):
        m = n + d
        if not fa <= m <= fb or any((m < c) != (n < c) for c in cut):
            continue
        place(w, cam, story.to_ref(m / FPS))
        if last is not None and last.dot(cam.rotation_quaternion) < 0:
            cam.rotation_quaternion.negate()
        last = cam.rotation_quaternion.copy()
        for path in ("location", "rotation_quaternion"):
            cam.keyframe_insert(path, frame=m)
    bpy.context.scene.frame_set(n)


if mode == "plan":
    out = HERE / "frames" / f"{ep}_{lang}"
    out.mkdir(parents=True, exist_ok=True)
    scene = setup()
    cam, tags = scene.camera, {}
    for w, fa, fb in spans:
        for n in range(fa, fb):
            t = story.to_ref(n / FPS)
            items = [x for x in w.tags(t) if x[5] > 0.004]
            if not items:
                continue
            place(w, cam, t)
            bpy.context.view_layer.update()
            row = []
            for x, y, z, s, size, alpha, col in items:
                v = world_to_camera_view(scene, cam, Vector((x, y, z)))
                if v.z > 0 and -0.2 < v.x < 1.2 and -0.2 < v.y < 1.2:
                    px = round(max(22, min(46, size / v.z)), 1) if not isinstance(size, str) and size > 0 else size
                    row.append((round(v.x, 5), round(1 - v.y, 5), s, px, round(alpha, 3), col))
            if row:
                tags[n] = row
    o = story.to_out
    plan = {"total": story.total, "lang": lang, "worlds": [(w.name, a, b) for w, a, b in spans], "tags": tags,
            "texts": [(o(a), o(b), x, y, col, [(size, style, [(s, o(at)) for s, at in words]) for size, style, words in lines]) for a, b, x, y, col, lines in texts],
            "lines": {k: {"at": v["at"], "end": v["end"], "wav": v["wav"], "words": v["words"]} for k, v in story.out.items()},
            "sfx": sorted((o(t), kind, g) for w in worlds for t, kind, g in w.sfx)}
    (out / "plan.json").write_text(json.dumps(plan, ensure_ascii=False))
    print(ep, lang, f"{story.total:.1f}s", *(f"\n  {w.name:9s} 帧 {a}–{b}  参考 {w.a:.1f}–{w.b:.1f}" for w, a, b in spans))
    sys.exit()

k, of = int(sys.argv[4]), int(sys.argv[5])
width, samples, step = (int(x) for x in (sys.argv[6:9] + ["1920", "16", "1"][len(sys.argv[6:9]):]))
only = sys.argv[9].split(",") if len(sys.argv) > 9 else None
base = HERE / "frames" / (f"{ep}_{lang}" + ("" if width == 1920 else "_low"))
for w, fa, fb in spans:
    if only and w.name not in only:
        continue
    d = base / w.name
    d.mkdir(parents=True, exist_ok=True)
    todo = [n for n in range(fa, fb) if n % step == 0][k::of]
    todo = [n for n in todo if not (d / f"{n - fa:05d}.png").exists()]
    if not todo:
        continue
    scene = setup(width, samples)
    w.open()
    dark, fl = scene.world.node_tree.nodes["dark"].outputs[0], bpy.data.materials["floor"].node_tree.nodes
    for n in todo:
        t = story.to_ref(n / FPS)
        shutter(w, scene.camera, n, fa, fb)
        w.f, w.sky = w.front(t)
        fl["front"].outputs[0].default_value, dark.default_value = w.f, w.sky
        fl["reach"].outputs[0].default_value = w.reach
        w.update(t)
        scene.render.filepath = str(d / f"{n - fa:05d}.png")
        bpy.ops.render.render(write_still=True)
