"""把文字层叠到渲染帧上。
  compose.py video ep01 zh out.mp4 audio.wav
  compose.py sheet ep01 zh out.png 列 起秒 止秒 步长秒 [low]     联络表（只用已渲染的帧）"""
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
FPS, W, H = 30, 1920, 1080
PF = "/System/Library/AssetsV2/com_apple_MobileAsset_Font8/86ba2c91f017a3749571a82f2c6d890ac7ffb2fb.asset/AssetData/PingFang.ttc"
FACES = {"zh": (PF, "PingFang SC", {"Semibold": "Semibold", "Medium": "Medium", "Regular": "Regular"}), "en": ("/System/Library/Fonts/HelveticaNeue.ttc", "Helvetica Neue", {"Semibold": "Medium", "Medium": "Medium", "Regular": "Regular"})}
COLORS = {"ink": (18, 17, 34), "light": (255, 255, 255)}
mode, ep, lang = sys.argv[1:4]
low = sys.argv[-1] == "low"
plan = json.loads((HERE / "frames" / f"{ep}_{lang}" / "plan.json").read_text())
root = HERE / "frames" / (f"{ep}_{lang}" + ("_low" if low else ""))


@lru_cache(None)
def font(size, style="Semibold"):
    path, family, styles = FACES[lang]
    for i in range(80):
        f = ImageFont.truetype(path, size, index=i)
        if f.getname() == (family, styles[style]):
            return f
    raise SystemExit(f"找不到字体 {family} {style}")


SPARE = "→←"          # Helvetica Neue 里没有的字形，借用苹方


def runs(s, size, style):
    """把一段文字拆成 (片段, 字体)"""
    if lang == "zh" or not any(ch in SPARE for ch in s):
        return [(s, font(size, style))]
    out = []
    for ch in s:
        f = font_zh(size) if ch in SPARE else font(size, style)
        if out and out[-1][1] is f:
            out[-1] = (out[-1][0] + ch, f)
        else:
            out.append((ch, f))
    return out


@lru_cache(None)
def font_zh(size):
    return next(f for f in (ImageFont.truetype(PF, size, index=i) for i in range(80)) if f.getname() == ("PingFang SC", "Medium"))


def write(d, x, y, s, size, style, fill):
    """以基线对齐写一段文字，返回末尾横坐标"""
    base = y + font(size, style).getmetrics()[0]
    for part, f in runs(s, size, style):
        d.text((x, base), part, font=f, fill=fill, anchor="ls")
        x += d.textlength(part, font=f)
    return x


def length(d, s, size, style):
    return sum(d.textlength(p, font=f) for p, f in runs(s, size, style))


def smooth(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def path(n):
    for name, a, b in plan["worlds"]:
        if a <= n < b:
            return root / name / f"{n - a:05d}.png"


def draw(n):
    t, im = n / FPS, Image.open(path(n)).convert("RGB")
    if im.size != (W, H):
        im = im.resize((W, H), Image.LANCZOS)
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    boxes = []
    for a, b, x, y, col, lines in plan["texts"]:
        vis = smooth((t - a) / 0.35) * (1 - smooth((t - b + 0.35) / 0.35))
        if vis <= 0:
            continue
        yy = y * H + 14 * (1 - smooth((t - a) / 0.6))
        for size, style, words in lines:
            wide = sum(length(d, s, size, style) for s, _ in words)
            if wide > (0.95 - x) * W:
                size = int(size * (0.95 - x) * W / wide)
            xx = x * W
            for s, at in words:
                on = (0.24 + 0.76 * smooth((t - at) / 0.28)) * (0.72 if size <= 34 else 1)
                xx = write(d, xx, yy, s, size, style, COLORS[col] + (int(255 * vis * on),))
            boxes.append((x * W, yy, xx, yy + size * 1.2))
            yy += size * 1.32
    for x, y, s, size, alpha, col in plan["tags"].get(str(n), []):
        anchor = "ma"
        if isinstance(size, str):
            anchor, px = {"L": "lm", "R": "rm"}[size[0]], int(size[1:])
        elif size < 0:
            px = -size
        else:
            px = size
        px = int(px)
        w_ = length(d, s, px, "Medium")
        x0 = x * W - {"m": w_ / 2, "l": 0, "r": w_}[anchor[0]]
        if x0 < 8 or x0 + w_ > W - 8 or not 0 < y < 0.985:      # 出画的标签不画半截
            continue
        write(d, x0, y * H - (px * 0.62 if anchor[1] == "m" else 0), s, px, "Medium", COLORS[col] + (int(255 * alpha),))
    im.paste(layer, (0, 0), layer)
    return im


if mode == "sheet":
    out, cols, a, b, st = sys.argv[4], int(sys.argv[5]), *map(float, sys.argv[6:9])
    ns, t = [], a
    while t < b:
        ns += [n for n in (round(t * FPS),) if path(n) and path(n).exists()]
        t += st
    w = 1920 // cols
    h = w * 9 // 16
    sheet = Image.new("RGB", (w * cols, h * -(-len(ns) // cols)))
    with ThreadPoolExecutor(10) as ex:
        for i, im in enumerate(ex.map(draw, ns)):
            im = im.resize((w, h), Image.LANCZOS)
            ImageDraw.Draw(im).text((4, h - 20), f"{ns[i] / FPS:.1f}", fill="red", font_size=15)
            sheet.paste(im, (i % cols * w, i // cols * h))
    sheet.save(out)
    print(len(ns), "frames")
else:
    dst, audio = sys.argv[4:6]
    total = plan["worlds"][-1][2]
    lost = [n for n in range(total) if not path(n).exists()]
    if lost:
        raise SystemExit(f"还差 {len(lost)} 帧，第一帧 {lost[0]}")
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-i", audio,
           "-c:v", "libx264", "-crf", "17", "-preset", "medium", "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-vf", "scale=out_color_matrix=bt709:out_range=tv",
           "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", dst]
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    with ThreadPoolExecutor(10) as ex:
        for s in range(0, total, 60):
            for im in ex.map(draw, range(s, min(total, s + 60))):
                ff.stdin.write(im.tobytes())
    ff.stdin.close()
    sys.exit(ff.wait())
