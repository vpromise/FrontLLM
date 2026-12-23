# 前沿模型拆解

[English](README_en.md)

为什么长对话会占满显存？小模型怎样帮大模型加快解码？这套课程共 15 集，用可运行的小例子拆解公开论文中的长上下文、模型架构、训练、推理与后训练技术。每集 Notebook 附有参考资料。示例中的演示数值不代表真实模型的评测结果。

在哔哩哔哩观看 · [中文版](https://www.bilibili.com/video/BV1cSUDzQEwx/) · [English](https://www.bilibili.com/video/BV1wUUDzpENd/)

## 从这里开始

点击下表中的 Notebook 即可在 GitHub 阅读。要在本地运行，建议使用 Python 3.12，在仓库根目录执行以下命令。无需下载模型权重。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m jupyter lab
```

| # | 主题 | 视频时长 | Notebook | Python | 字幕 |
|---|---|---|---|---|---|
| 00 | [瓶颈搬家了](https://www.bilibili.com/video/BV1cSUDzQEwx/?p=1) | 3:10 | [IPYNB](ep00-overview/notebook.ipynb) | [PY](ep00-overview/notebook.py) | [SRT](ep00-overview/Ep00Overview.srt) |
| 01 | [稀疏注意力](https://www.bilibili.com/video/BV1cSUDzQEwx/?p=2) | 5:10 | [IPYNB](ep01-sparse-attention/notebook.ipynb) | [PY](ep01-sparse-attention/notebook.py) | [SRT](ep01-sparse-attention/Ep01SparseAttention.srt) |
| 02 | [线性注意力的回归](https://www.bilibili.com/video/BV1cSUDzQEwx/?p=3) | 3:44 | [IPYNB](ep02-linear-attention/notebook.ipynb) | [PY](ep02-linear-attention/notebook.py) | [SRT](ep02-linear-attention/Ep02LinearAttention.srt) |
| 03 | [KV Cache 极限压缩](https://www.bilibili.com/video/BV1cSUDzQEwx/?p=4) | 3:49 | [IPYNB](ep03-kv-cache-compression/notebook.ipynb) | [PY](ep03-kv-cache-compression/notebook.py) | [SRT](ep03-kv-cache-compression/Ep03KvCacheCompression.srt) |
| 04 | [缓存住进硬盘](https://www.bilibili.com/video/BV1cSUDzQEwx/?p=5) | 3:28 | [IPYNB](ep04-cache-on-disk/notebook.ipynb) | [PY](ep04-cache-on-disk/notebook.py) | [SRT](ep04-cache-on-disk/Ep04CacheOnDisk.srt) |
| 05 | [残差连接革命](https://www.bilibili.com/video/BV1cSUDzQEwx/?p=6) | 3:35 | [IPYNB](ep05-residual-revolution/notebook.ipynb) | [PY](ep05-residual-revolution/notebook.py) | [SRT](ep05-residual-revolution/Ep05ResidualRevolution.srt) |
| 06 | [MoE 新形态](https://www.bilibili.com/video/BV1cSUDzQEwx/?p=7) | 4:01 | [IPYNB](ep06-moe-new-shapes/notebook.ipynb) | [PY](ep06-moe-new-shapes/notebook.py) | [SRT](ep06-moe-new-shapes/Ep06MoeNewShapes.srt) |
| 07 | [查表式记忆](https://www.bilibili.com/video/BV1cSUDzQEwx/?p=8) | 4:11 | [IPYNB](ep07-lookup-memory/notebook.ipynb) | [PY](ep07-lookup-memory/notebook.py) | [SRT](ep07-lookup-memory/Ep07LookupMemory.srt) |
| 08 | [循环 Transformer](https://www.bilibili.com/video/BV1cSUDzQEwx/?p=9) | 4:14 | [IPYNB](ep08-looped-transformers/notebook.ipynb) | [PY](ep08-looped-transformers/notebook.py) | [SRT](ep08-looped-transformers/Ep08LoopedTransformers.srt) |
| 09 | [Muon 优化器](https://www.bilibili.com/video/BV1cSUDzQEwx/?p=10) | 4:34 | [IPYNB](ep09-muon-optimizer/notebook.ipynb) | [PY](ep09-muon-optimizer/notebook.py) | [SRT](ep09-muon-optimizer/Ep09MuonOptimizer.srt) |
| 10 | [新一代投机解码](https://www.bilibili.com/video/BV1cSUDzQEwx/?p=11) | 3:41 | [IPYNB](ep10-speculative-decoding/notebook.ipynb) | [PY](ep10-speculative-decoding/notebook.py) | [SRT](ep10-speculative-decoding/Ep10SpeculativeDecoding.srt) |
| 11 | [低精度与软硬协同](https://www.bilibili.com/video/BV1cSUDzQEwx/?p=12) | 3:39 | [IPYNB](ep11-low-precision/notebook.ipynb) | [PY](ep11-low-precision/notebook.py) | [SRT](ep11-low-precision/Ep11LowPrecision.srt) |
| 12 | [多教师在线蒸馏](https://www.bilibili.com/video/BV1cSUDzQEwx/?p=13) | 2:43 | [IPYNB](ep12-multi-teacher-distillation/notebook.ipynb) | [PY](ep12-multi-teacher-distillation/notebook.py) | [SRT](ep12-multi-teacher-distillation/Ep12MultiTeacherDistillation.srt) |
| 13 | [长程 Agent 的异步 RL](https://www.bilibili.com/video/BV1cSUDzQEwx/?p=14) | 2:40 | [IPYNB](ep13-async-rl/notebook.ipynb) | [PY](ep13-async-rl/notebook.py) | [SRT](ep13-async-rl/Ep13AsyncRl.srt) |
| 14 | [扩散语言模型](https://www.bilibili.com/video/BV1cSUDzQEwx/?p=15) | 3:38 | [IPYNB](ep14-diffusion-lm/notebook.ipynb) | [PY](ep14-diffusion-lm/notebook.py) | [SRT](ep14-diffusion-lm/Ep14DiffusionLm.srt) |

## 修改课程

每集的中文源文件为 `notebook.py`，英文译文在 `en/nb_en.py`。以下命令会执行两种语言的 Notebook，并更新各自的 `results.json`。

```bash
.venv/bin/python tools/build_nb.py ep12-multi-teacher-distillation ep12-multi-teacher-distillation/en
```

[Blender 三维分镜](film/) 使用独立环境。仓库包含中英文旁白文本与时间轴，音频、成片和论文原件未收录。
