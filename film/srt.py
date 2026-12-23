"""字幕：srt.py ep01 zh out.srt —— 按配音的词块断句，太长的再按标点拆，时间按字数内插。"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ep, lang, dst = sys.argv[1:4]
plan = json.loads((HERE / "frames" / f"{ep}_{lang}" / "plan.json").read_text())
MAX = 26 if lang == "zh" else 84
WIDE = r"[\u3000-\u303f\u3400-\u9fff\uff00-\uffef]"
glue = lambda s: re.sub(rf"(?<={WIDE}) +(?={WIDE})", "", s).strip()
stamp = lambda x: "{:02d}:{:02d}:{:02d},{:03d}".format(*(lambda ms: (ms // 3600000, ms // 60000 % 60, ms // 1000 % 60, ms % 1000))(round(x * 1000)))
def cut(s):
    """句子太长：切成长度相近的几段，优先在标点后切。返回切点"""
    k = -(-len(s) // MAX)
    ends, a = [], 0
    for q in range(1, k):
        want = a + (len(s) - a) / (k - q + 1)
        spots = [i for i in range(a + 4, len(s) - 3) if s[i - 1] in "，：；、,:;" or (s[i - 1] == " ")]
        spots = [i for i in spots if i - a <= MAX] or [int(want)]
        a = min(spots, key=lambda i: abs(i - want) - (0.45 * MAX if s[:i].rstrip()[-1] in "；;：:" else 0.22 * MAX if s[:i].rstrip()[-1] in "，、," else 0))
        ends.append(a)
    return ends


cues = []
for v in plan["lines"].values():
    full, knots = "", []
    for s, a, b in v["words"]:
        knots += [(len(full), a), (len(full) + len(s), b)]
        full += s + " "
    full = full.rstrip()
    when = lambda i: next((a + (b - a) * (i - x) / max(1, y - x) for (x, a), (y, b) in zip(knots, knots[1:]) if x <= i <= y), knots[-1][1])
    ends = [m.end() for m in re.finditer(r"[。？！]\s*|[.?!](\s+|$)", full)]
    ends = ends + ([len(full)] if not ends or ends[-1] < len(full) else [])
    row, a = [], 0
    for e in ends:
        marks = [a] + [a + i for i in (cut(full[a:e]) if len(glue(full[a:e])) > MAX else [])] + [e]
        for x, y in zip(marks, marks[1:]):
            t = glue(full[x:y])
            if row and (len(row[-1][2]) < MAX * 0.3 or len(t) < MAX * 0.3) and len(row[-1][2]) + len(t) < MAX:
                row[-1] = [row[-1][0], when(y), glue(row[-1][2] + " " + t)]      # 太短的一句并到上一条
            else:
                row.append([when(x + (len(full[x:y]) - len(full[x:y].lstrip()))), when(y), t])
        a = e
    cues += row
for x, y in zip(cues, cues[1:]):
    x[1] = min(max(x[1], x[0] + 0.7) + 0.15, y[0] - 0.02)
Path(dst).write_text("\n".join(f"{i}\n{stamp(a)} --> {stamp(b)}\n{glue(t).replace("L L Ms", "LLMs").replace("K V", "KV")}\n" for i, (a, b, t) in enumerate(cues, 1)), "utf-8")
print(dst, len(cues), "条；最长", max(len(c[2]) for c in cues), "字；最短", f"{min(c[1] - c[0] for c in cues):.2f}s")
