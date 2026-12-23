# Frontier LLMs, Dissected

[中文](README.md)

Why does a long conversation fill up memory? How can a small model speed up decoding? These 15 short lessons use runnable examples to unpack published work on long context, architecture, training, inference and post-training. Each notebook links to the sources behind the lesson. Numerical examples illustrate mechanisms and are not model benchmarks.

Watch on Bilibili · [English](https://www.bilibili.com/video/BV1wUUDzpENd/) · [中文](https://www.bilibili.com/video/BV1cSUDzQEwx/)

## Start here

Open a notebook in the table to read it on GitHub. To run the examples locally, use Python 3.12 and the commands below. No model weights are required.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m jupyter lab
```

| # | Lesson | Video length | Notebook | Python | Subtitles |
|---|---|---|---|---|---|
| 00 | [The Bottleneck Moved](https://www.bilibili.com/video/BV1wUUDzpENd/?p=1) | 3:27 | [IPYNB](ep00-overview/en/notebook.ipynb) | [PY](ep00-overview/en/notebook.py) | [SRT](ep00-overview/en/Ep00Overview.srt) |
| 01 | [Sparse Attention](https://www.bilibili.com/video/BV1wUUDzpENd/?p=2) | 5:25 | [IPYNB](ep01-sparse-attention/en/notebook.ipynb) | [PY](ep01-sparse-attention/en/notebook.py) | [SRT](ep01-sparse-attention/en/Ep01SparseAttention.srt) |
| 02 | [The Return of Linear Attention](https://www.bilibili.com/video/BV1wUUDzpENd/?p=3) | 4:13 | [IPYNB](ep02-linear-attention/en/notebook.ipynb) | [PY](ep02-linear-attention/en/notebook.py) | [SRT](ep02-linear-attention/en/Ep02LinearAttention.srt) |
| 03 | [Extreme KV Cache Compression](https://www.bilibili.com/video/BV1wUUDzpENd/?p=4) | 4:02 | [IPYNB](ep03-kv-cache-compression/en/notebook.ipynb) | [PY](ep03-kv-cache-compression/en/notebook.py) | [SRT](ep03-kv-cache-compression/en/Ep03KvCacheCompression.srt) |
| 04 | [The Cache Moves to Disk](https://www.bilibili.com/video/BV1wUUDzpENd/?p=5) | 3:48 | [IPYNB](ep04-cache-on-disk/en/notebook.ipynb) | [PY](ep04-cache-on-disk/en/notebook.py) | [SRT](ep04-cache-on-disk/en/Ep04CacheOnDisk.srt) |
| 05 | [Residuals, Reinvented](https://www.bilibili.com/video/BV1wUUDzpENd/?p=6) | 3:44 | [IPYNB](ep05-residual-revolution/en/notebook.ipynb) | [PY](ep05-residual-revolution/en/notebook.py) | [SRT](ep05-residual-revolution/en/Ep05ResidualRevolution.srt) |
| 06 | [New Shapes of MoE](https://www.bilibili.com/video/BV1wUUDzpENd/?p=7) | 4:31 | [IPYNB](ep06-moe-new-shapes/en/notebook.ipynb) | [PY](ep06-moe-new-shapes/en/notebook.py) | [SRT](ep06-moe-new-shapes/en/Ep06MoeNewShapes.srt) |
| 07 | [Lookup-Table Memory](https://www.bilibili.com/video/BV1wUUDzpENd/?p=8) | 4:46 | [IPYNB](ep07-lookup-memory/en/notebook.ipynb) | [PY](ep07-lookup-memory/en/notebook.py) | [SRT](ep07-lookup-memory/en/Ep07LookupMemory.srt) |
| 08 | [Looped Transformers](https://www.bilibili.com/video/BV1wUUDzpENd/?p=9) | 4:49 | [IPYNB](ep08-looped-transformers/en/notebook.ipynb) | [PY](ep08-looped-transformers/en/notebook.py) | [SRT](ep08-looped-transformers/en/Ep08LoopedTransformers.srt) |
| 09 | [The Muon Optimizer](https://www.bilibili.com/video/BV1wUUDzpENd/?p=10) | 5:26 | [IPYNB](ep09-muon-optimizer/en/notebook.ipynb) | [PY](ep09-muon-optimizer/en/notebook.py) | [SRT](ep09-muon-optimizer/en/Ep09MuonOptimizer.srt) |
| 10 | [Next-Gen Speculative Decoding](https://www.bilibili.com/video/BV1wUUDzpENd/?p=11) | 4:04 | [IPYNB](ep10-speculative-decoding/en/notebook.ipynb) | [PY](ep10-speculative-decoding/en/notebook.py) | [SRT](ep10-speculative-decoding/en/Ep10SpeculativeDecoding.srt) |
| 11 | [Low Precision & Co-Design](https://www.bilibili.com/video/BV1wUUDzpENd/?p=12) | 4:04 | [IPYNB](ep11-low-precision/en/notebook.ipynb) | [PY](ep11-low-precision/en/notebook.py) | [SRT](ep11-low-precision/en/Ep11LowPrecision.srt) |
| 12 | [Multi-Teacher On-Policy Distillation](https://www.bilibili.com/video/BV1wUUDzpENd/?p=13) | 2:58 | [IPYNB](ep12-multi-teacher-distillation/en/notebook.ipynb) | [PY](ep12-multi-teacher-distillation/en/notebook.py) | [SRT](ep12-multi-teacher-distillation/en/Ep12MultiTeacherDistillation.srt) |
| 13 | [Async RL for Long-Horizon Agents](https://www.bilibili.com/video/BV1wUUDzpENd/?p=14) | 3:11 | [IPYNB](ep13-async-rl/en/notebook.ipynb) | [PY](ep13-async-rl/en/notebook.py) | [SRT](ep13-async-rl/en/Ep13AsyncRl.srt) |
| 14 | [Diffusion Language Models](https://www.bilibili.com/video/BV1wUUDzpENd/?p=15) | 4:04 | [IPYNB](ep14-diffusion-lm/en/notebook.ipynb) | [PY](ep14-diffusion-lm/en/notebook.py) | [SRT](ep14-diffusion-lm/en/Ep14DiffusionLm.srt) |

## Working with the source

Each lesson has a Chinese source file and English translation cells in `en/nb_en.py`. The build script executes each notebook and updates its `results.json`. Run these commands from the repository root.

```bash
.venv/bin/python tools/build_nb.py ep12-multi-teacher-distillation ep12-multi-teacher-distillation/en
```

The [Blender scenes](film/) use a separate Python environment. The repository includes bilingual narration text and timing data. Audio, rendered video and paper PDFs are excluded.
