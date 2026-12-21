from pathlib import Path
import shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
MEDIA = ROOT / "results" / "figures"
MEDIA.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "font.size": 12,
    "axes.labelsize": 13,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})

results = pd.read_csv(ROOT / "results" / "remanence" / "remanence_summary.csv")

for mass, color, figsize in (("质量块 1", "#4477AA", (8.2, 4.2)),
                             ("质量块 2", "#619E6E", (8.2, 4.6))):
    subset = results[results["测量对象与面"].str.startswith(mass)].copy()
    subset["面"] = subset["测量对象与面"].str.split("｜").str[1]
    labels = subset["面"].tolist()
    estimates = subset["剩磁信号_带符号_pT"].to_numpy()
    half = subset["95CI半宽_pT"].to_numpy()
    y = np.arange(len(subset))
    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    ax.errorbar(estimates, y, xerr=half, fmt="o", ms=8, color=color, ecolor=color,
                elinewidth=2.2, capsize=6, zorder=3)
    for yi, est in zip(y, estimates):
        ax.annotate(f"{est:+.1f} pT", (est, yi), xytext=(0, 14),
                    textcoords="offset points", ha="center", fontsize=12)
    ax.axvline(0, color="#222222", lw=1)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("空杆校正后的近端附加磁场 ΔB（pT）")
    ax.grid(axis="x", alpha=0.2)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    low = min((estimates-half).min(), 0)
    high = max((estimates+half).max(), 0)
    span = high-low
    ax.set_xlim(low-0.12*span, high+0.12*span)
    stem = "mass1_results" if mass == "质量块 1" else "mass2_results"
    fig.savefig(MEDIA / f"{stem}.png", dpi=300)
    fig.savefig(MEDIA / f"{stem}.pdf")
    plt.close(fig)

copies = {
    ROOT / "results" / "remanence" / "allan_drift.png": MEDIA / "allan_drift.png",
    ROOT / "results" / "coil" / "coil_curvature.png": MEDIA / "coil_curvature.png",
    ROOT / "results" / "coil" / "coil_constant.png": MEDIA / "coil_constant.png",
    ROOT / "assets" / "far_side.jpg": MEDIA / "far_side.jpg",
    ROOT / "assets" / "near_side.jpg": MEDIA / "near_side.jpg",
}
for source, target in copies.items():
    if not source.exists():
        raise FileNotFoundError(source)
    shutil.copy2(source, target)
print(f"Prepared {len(copies)} copied assets and 2 result figures in {MEDIA}")
