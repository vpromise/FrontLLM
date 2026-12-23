"""时间轴。画面一律按中文配音的时间来写（“参考时间”）；英文版用词级时间把参考时间平滑地拉伸过去。"""
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FPS = 30
strip = lambda s: re.sub(r"\s+", " ", s.replace("[", "").replace("]", "")).strip()


def pchip(xs, ys):
    """单调且速度连续的插值"""
    xs, ys = np.array(xs, float), np.array(ys, float)
    h, d = np.diff(xs), np.diff(ys) / np.diff(xs)
    m = np.r_[d[0], [0 if a * b <= 0 else 2 * a * b / (a + b) for a, b in zip(d, d[1:])], d[-1]]

    def f(x):
        if x <= xs[0]:
            return float(ys[0] + (x - xs[0]) * m[0])
        if x >= xs[-1]:
            return float(ys[-1] + (x - xs[-1]) * m[-1])
        i = int(np.searchsorted(xs, x, "right")) - 1
        u = (x - xs[i]) / h[i]
        return float((2 * u**3 - 3 * u**2 + 1) * ys[i] + (u**3 - 2 * u**2 + u) * h[i] * m[i] + (-2 * u**3 + 3 * u**2) * ys[i + 1] + (u**3 - u**2) * h[i] * m[i + 1])

    return f


class Story:
    """lines: [(代号, 中文句首, 停顿, [(中文短语, 英文短语), …])]"""

    def __init__(self, ep, lang, lines, lead=1.4):
        self.dir, self.lang = ROOT / ep, lang
        records = {}
        for stem, record in json.loads((self.dir / "timings.json").read_text("utf-8")).items():
            records[strip(record["text"])] = (self.dir / "voice" / f"{stem}.wav", record["words"])
        en = {}
        if lang == "en":
            import runpy
            en = {strip(k): strip(v) for k, v in runpy.run_path(str(self.dir / "en/strings_en.py"))["STRINGS"].items()}
        self.zh, self.out, knots = {}, {}, [(0.0, 0.0)]
        a = b = lead
        for key, start, gap, pairs, *en_start in lines:
            hit = [k for k in records if k.startswith(start)]
            assert len(hit) == 1, (key, start, hit)
            wav, words = records[hit[0]]
            self.zh[key] = self._line(a, wav, words, hit[0])
            z = self.zh[key]
            if lang == "zh":
                o = self.out[key] = z
            else:
                text = next(k for k in records if k.startswith(en_start[0])) if en_start else en[hit[0]]
                o = self.out[key] = self._line(b, *records[text], text)
            z["cues"] = {"": z["at"]}
            knots.append((o["at"], z["at"]))
            for p, q in pairs:
                z["cues"][p] = self._find(z, p)
                knots.append((self._find(o, p if lang == "zh" else q), z["cues"][p]))
            knots.append((o["end"], z["end"]))
            a, b = z["end"] + gap, o["end"] + gap
        self.ref_total, self.total = a, b
        knots.append((b, a))
        ks = [knots[0]]
        for k in knots[1:]:
            if k[0] > ks[-1][0] + 0.02 and k[1] > ks[-1][1] + 0.02:
                ks.append(k)
        self.to_ref = pchip([k[0] for k in ks], [k[1] for k in ks]) if lang != "zh" else (lambda t: t)
        self.to_out = pchip([k[1] for k in ks], [k[0] for k in ks]) if lang != "zh" else (lambda t: t)

    @staticmethod
    def _line(t, wav, words, text):
        return {"at": t, "wav": str(wav), "text": text, "words": [(w, t + a, t + b) for w, a, b in words], "end": t + words[-1][2]}

    @staticmethod
    def _find(line, phrase):
        """短语第一个字开口的时刻；落在一个词块中间时按字数内插"""
        full, spans = "", []
        for w, a, b in line["words"]:
            spans.append((len(full), len(full) + len(w), a, b))
            full += w + " "
        i = full.lower().find(phrase.lower())
        assert i >= 0, (phrase, full)
        for s, e, a, b in spans:
            if s <= i <= e:
                return a + (b - a) * (i - s) / max(1, e - s)
        raise ValueError(phrase)

    def c(self, key, phrase=""):
        """参考时间里某句（某短语）开口的时刻"""
        return self.zh[key]["cues"][phrase]

    def end(self, key):
        return self.zh[key]["end"]
