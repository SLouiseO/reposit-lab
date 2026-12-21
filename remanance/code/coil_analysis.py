# -*- coding: utf-8 -*-
"""
线圈桶三方向二次拟合（2026-12-16 新 Bx 数据）

- Bx：手写记录中的四组新扫描，替换旧的有正/反向定零偏差数据；
- By、Bz：沿用 线圈桶.txt 中的四组和三组扫描；
- 每个位置：均值误差棒 = 扫描间 SD / sqrt(n)，即均值标准误 SEM；
- 原始位置刻度为 cm，统一乘 10 转换为 mm 后拟合；
- 每次扫描分别拟合 B(i) = a*(i-55)^2 + b*(i-55) + c，i 以 mm 为单位；
- 图中报告 a/I 的扫描均值 ± SEM，以 fT·mm⁻²·mA⁻¹ 显示，不显示 b 和峰峰值；
- 所有测量电流均为 4 mA，因此 a/I = a/4；a 是二次项系数，严格空间二阶导数为 B'' = 2a。

运行：python code/coil_analysis.py
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "coil" / "coil_scans.csv"
OUTPUT = ROOT / "results" / "coil"
OUTPUT.mkdir(parents=True, exist_ok=True)

scan_data = pd.read_csv(DATA_FILE)
position = np.sort(scan_data["position_mm"].unique().astype(float))
center = 55.0                  # mm
u = position - center

data = {}
for name in ("Bx", "By", "Bz"):
    subset = scan_data[scan_data["axis"] == name]
    matrix = subset.pivot(index="scan", columns="position_mm", values="field_pT")
    matrix = matrix.reindex(columns=position)
    if matrix.isna().any().any() or not (subset["current_mA"] == 4).all():
        raise ValueError(f"Incomplete scans or unexpected current for {name}")
    data[name] = matrix.to_numpy(dtype=float)

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "font.size": 10.5,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})
colors = {"Bx": "#4477AA", "By": "#619E6E", "Bz": "#CC8844"}
summary_rows = []
position_rows = []
fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.35), constrained_layout=True)

for ax, (name, scans) in zip(axes, data.items()):
    n = len(scans)
    mean_b = scans.mean(axis=0)
    sd_b = scans.std(axis=0, ddof=1)
    sem_b = sd_b / np.sqrt(n)

    # 每次扫描独立拟合，曲率的不确定度由扫描间离散性计算。
    coefficients = np.array([np.polyfit(u, row, 2) for row in scans])
    a_each = coefficients[:, 0]
    a_mean = a_each.mean()
    a_sd = a_each.std(ddof=1)
    a_sem = a_sd / np.sqrt(n)
    mean_coefficients = np.polyfit(u, mean_b, 2)
    if not np.isclose(mean_coefficients[0], a_mean, atol=1e-10):
        raise RuntimeError(f"{name} 均值曲线曲率与单次曲率均值不一致")

    dense_u = np.linspace(u.min(), u.max(), 300)
    fit_mean = np.polyval(mean_coefficients, dense_u)

    # 浅灰线只用于显示扫描重复性，不放进图例，减少遮挡。
    for row in scans:
        ax.plot(position, row, color="#C8C8C8", lw=0.8, alpha=0.65, zorder=1)
    ax.errorbar(position, mean_b, yerr=sem_b, fmt="o", ms=5, capsize=3,
                color=colors[name], ecolor=colors[name], lw=1.2,
                label="均值 ± SEM", zorder=3)
    ax.plot(dense_u + center, fit_mean, color="#333333", lw=1.5,
            label="二次拟合", zorder=2)
    ax.axvline(center, color="#AAAAAA", lw=0.8, ls=":", zorder=0)

    axis_name = name[1].lower()
    ax.set_title(f"{name}\n$a/I$ = {a_mean*1000/4:.2f} ± {a_sem*1000/4:.2f} fT·mm$^{{-2}}$·mA$^{{-1}}$")
    ax.set_xlabel(f"位置 {axis_name}（mm）")
    ax.set_ylabel("磁场 B（pT）")
    ax.grid(alpha=0.18)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="best", frameon=False, fontsize=9)

    print(f"\n{name}: n={n}")
    print("每次扫描的 a:", np.round(a_each, 6))
    print(f"a = {a_mean*1000:.4f} ± {a_sem*1000:.4f} fT/mm^2（均值 ± SEM）")
    print(f"a/I = {a_mean*1000/4:.4f} ± {a_sem*1000/4:.4f} fT·mm^-2·mA^-1（I=4 mA）")
    print(f"a 的扫描间 SD = {a_sd:.8f}；严格二阶导数 B'' = 2a = "
          f"{2*a_mean:.8f} ± {2*a_sem:.8f} pT/mm^2")
    print("位置 SEM:", np.round(sem_b, 6))

    summary_rows.append({
        "方向": name,
        "重复扫描数": n,
        "曲率a均值_pT每mm平方": a_mean,
        "曲率a扫描间SD_pT每mm平方": a_sd,
        "曲率a均值SEM_pT每mm平方": a_sem,
        "曲率a均值_fT每mm平方": 1000*a_mean,
        "曲率a均值SEM_fT每mm平方": 1000*a_sem,
        "归一化曲率a每I_fT每mm平方每mA": 1000*a_mean/4,
        "归一化曲率SEM每I_fT每mm平方每mA": 1000*a_sem/4,
        "空间二阶导数2a均值_pT每mm平方": 2*a_mean,
        "空间二阶导数2aSEM_pT每mm平方": 2*a_sem,
    })
    for pos, mean_i, sd_i, sem_i in zip(position, mean_b, sd_b, sem_b):
        position_rows.append({
            "方向": name,
            f"位置{axis_name}_mm": pos,
            "磁场均值_pT": mean_i,
            "扫描间SD_pT": sd_i,
            "均值SEM_pT": sem_i,
        })

fig.savefig(OUTPUT / "coil_curvature.png", dpi=300)
fig.savefig(OUTPUT / "coil_curvature.pdf")
plt.close(fig)

pd.DataFrame(summary_rows).to_csv(OUTPUT / "coil_curvature.csv", index=False,
                                  encoding="utf-8-sig", float_format="%.6f")
pd.DataFrame(position_rows).to_csv(OUTPUT / "coil_position_statistics.csv", index=False,
                                   encoding="utf-8-sig", float_format="%.6f")

# 中心 55 mm 的线圈常数：Bx 同样使用新数据；误差棒统一为重复扫描 SEM。
names = list(data)
constants = np.array([data[name][:, 3].mean() / 4 for name in names])
constant_sems = np.array([data[name][:, 3].std(ddof=1) / 4 / np.sqrt(len(data[name]))
                          for name in names])
fig, ax = plt.subplots(figsize=(8.4, 4.3), constrained_layout=True)
bars = ax.bar(names, constants, yerr=constant_sems, capsize=5, width=0.55,
              color=[colors[name] for name in names], edgecolor="none",
              error_kw={"ecolor": "#444444", "lw": 1.2})
ax.set_ylabel("线圈常数 B/I（pT/mA）")
ax.set_ylim(0, 430)
ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)
for bar, value, sem in zip(bars, constants, constant_sems):
    ax.text(bar.get_x() + bar.get_width()/2, value + 16,
            f"{value:.1f} ± {sem:.1f}", ha="center", va="bottom", fontsize=12)
fig.savefig(OUTPUT / "coil_constant.png", dpi=300)
fig.savefig(OUTPUT / "coil_constant.pdf")
plt.close(fig)
pd.DataFrame({"方向": names, "中心线圈常数_pT每mA": constants,
              "均值SEM_pT每mA": constant_sems}).to_csv(
    OUTPUT / "coil_constant.csv", index=False, encoding="utf-8-sig", float_format="%.6f")

print(f"\n结果已保存至：{OUTPUT}")
