# SERF 剩磁与 Allan 偏差分析

本仓库用于保存 SERF 剩磁与线圈测量的分析代码、精选实验数据、结果图表及组会幻灯片。

## 项目结构

```text
reposit lab/
├─ Allan Deviation/
│  ├─ code/                 Allan 偏差与尖峰分析脚本
│  │  └─ .fonts/            绘图使用的中文字体
│  └─ pics/                 Allan 分析输出图片
└─ remanance/
   ├─ code/                 剩磁、线圈及论文对比分析脚本
   ├─ data/                 精选原始测量数据
   ├─ results/              CSV 结果与分析图
   ├─ assets/               图纸、照片及论文表格图片
   ├─ slides/               组会幻灯片
   ├─ requirements.txt      Python 依赖
   └─ README.md             剩磁与线圈分析的详细说明
```

## 环境要求

- Python 3.10 或更高版本
- 依赖见 `remanance/requirements.txt`

在仓库根目录执行：

```bash
python -m pip install -r remanance/requirements.txt
```

## Allan 偏差分析

三个脚本均通过 `pathlib` 根据脚本所在位置定位文件，不依赖当前终端的工作目录：

| 脚本 | 输入数据 | 输出图片 |
| --- | --- | --- |
| `Allan_Deviation.py` | `drift1.txt` | `Allan_Deviation.png` |
| `Allan_Deviation_2.py` | `drift2.txt` | `Allan_Deviation_2.png`、`Spikes_2.png` |
| `Allan_Deviation_34.py` | 四组长漂数据 | 消磁后分析图、尖峰图及四组对比图 |

输入数据位于：

```text
remanance/data/drift/
├─ drift1.txt
├─ drift2.txt
├─ drift3_demag.txt
└─ drift4_demag.txt
```

在仓库根目录运行：

```bash
python "Allan Deviation/code/Allan_Deviation.py"
python "Allan Deviation/code/Allan_Deviation_2.py"
python "Allan Deviation/code/Allan_Deviation_34.py"
```

图片保存到 `Allan Deviation/pics/`，同名文件会被覆盖。原始数据不会被修改。

## 剩磁与线圈分析

详细方法、数据说明及参考结果见 `remanance/README.md`。简要运行方式：

```bash
cd remanance
python code/remanence_analysis.py
python code/coil_analysis.py
python code/thesis_comparison.py
python code/prepare_figures.py
python code/annotate_drawing.py
```

这些脚本会覆盖 `remanance/results/` 中对应的生成文件，不会修改 `data/`、`assets/` 和 `slides/`。

其中 `annotate_drawing.py` 默认使用 Windows 的微软雅黑字体 `C:/Windows/Fonts/msyh.ttc`。在其他操作系统运行时，需要调整该字体路径。

## 数据与公开说明

本仓库包含实验数据、论文相关图片及演示文稿。将仓库设为公开前，请确认这些内容均已获得公开许可，并且不包含个人信息、未公开敏感数据或无权分发的材料。
