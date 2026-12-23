# Blender 分镜 · Blender scenes

每集的 `timings.json` 只保留旁白文本和时间戳。可以独立生成时间轴、渲染画面和导出字幕。此目录不含配音音频。课程使用 macOS、Python 3.13 和 Blender 5.3.1 的 Python 模块。叠字工具使用本机苹方和 Helvetica Neue 字体，在其他机器上需修改 `compose.py` 顶部的字体路径。

The scene scripts use the bilingual text and timestamps in each episode's `timings.json`. You can generate a timeline, render silent frames and export subtitles without voice recordings. The examples below use macOS, Python 3.13 and Blender's Python module. To composite text on another machine, adjust the PingFang and Helvetica Neue font paths in `compose.py`.

从仓库根目录运行，替换集号与语言即可。Run from the repository root, changing the episode and language as needed.

```bash
python3.13 -m venv .venv-3d
.venv-3d/bin/python -m pip install -r film/requirements.txt
.venv-3d/bin/python film/run.py plan ep12 zh
.venv-3d/bin/python film/run.py plan ep12 en
.venv-3d/bin/python film/srt.py ep12 en /tmp/ep12.srt
film/preview.sh ep12 zh
film/sheets.sh ep12 zh 36 2 164 low
```

全清渲染会占用较多磁盘空间。两个语言版本请先后执行。Full-resolution rendering needs substantial disk space. Render the languages one at a time.

```bash
film/render.sh ep12 zh && film/render.sh ep12 en
```
