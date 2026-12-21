# -*- coding: utf-8 -*-
"""将本次线圈测量与王绍政论文表 3.4 统一到每 mA 的参数口径。"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "coil"
ours = pd.read_csv(OUTPUT / "coil_curvature.csv")
constants = pd.read_csv(OUTPUT / "coil_constant.csv")

rows = []
for (_, curvature), (_, constant) in zip(ours.iterrows(), constants.iterrows()):
    rows.append({
        "来源": "本工作",
        "线圈与扫描": f"{curvature['方向']}",
        "中心线圈常数_pT每mA": constant["中心线圈常数_pT每mA"],
        "二次项a每I_fT每mm平方每mA": curvature["曲率a均值_fT每mm平方"] / 4.0,
        "二次项SEM每I_fT每mm平方每mA": curvature["曲率a均值SEM_fT每mm平方"] / 4.0,
        "出处": "2026-12-16 测量，I=4 mA，中心55 mm",
    })

# 论文表 3.4：拟式单位为 nT/mA，位置单位为 mm。
# nT -> fT 乘 1e6；常数项 nT/mA -> pT/mA 乘 1e3。
paper_rows = [
    ("论文实验版", "By, x scan", 68, 2.1e-4),
    ("论文实验版", "By, y scan", 68, 1.32e-3),
    ("论文实验版", "By, z scan", 68, -1.03e-3),
    ("论文升级版", "By, N=9", 137, 5.2e-4),
    ("论文升级版", "By, N=3", 89, 1.9e-4),
    ("论文升级版", "By, N=1", 51, 9.9e-4),
]
for source, design, b0_nt, a_nt in paper_rows:
    rows.append({
        "来源": source,
        "线圈与扫描": design,
        "中心线圈常数_pT每mA": b0_nt * 1e3,
        "二次项a每I_fT每mm平方每mA": a_nt * 1e6,
        "二次项SEM每I_fT每mm平方每mA": None,
        "出处": "王绍政论文，PDF第85页（印刷页72），表3.4",
    })

out = OUTPUT / "thesis_coil_comparison.csv"
pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig", float_format="%.6f")
print(pd.DataFrame(rows).to_string(index=False))
print(f"\n已保存：{out}")
