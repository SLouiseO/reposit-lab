# -*- coding: utf-8 -*-
"""
2026-12-16 质量块剩磁分析（SERF 轴向附加磁场，单位 pT）

运行方法（VS Code）：
1. 保持本仓库的 code、data 和 results 相对目录结构；
2. 安装依赖：numpy、pandas、matplotlib、scipy；
3. 运行：python code/remanence_analysis.py

数据分组：
- 质量块 1：最大面使用 data/old 中的历史数据；最小面、尖端使用
  data/new 中的复测数据，分别配对应的空杆组；
- 质量块 2（5 μm）：最大面、底面、尖端、最小面 C 组，统一使用
  “5微米-最小-CN*”空杆组；
- 按要求跳过“5微米-最小”中不带 C 的质量块和空杆数据；
- 所有测量前均已磁化，图和结果表不区分磁化状态。

测量顺序：N1、F1、F2、N2、N3、F3、N4、F4，即近远远近远近近远。
近端距 SERF cell 中心 6.2 mm，远端再移开 5 mm。

Allan 偏差的使用：
- 对四组长漂数据计算重叠式 Allan 偏差；
- 每个测量段约 17 s，不能用 200 Hz 采样点的普通 SEM 代表段均值的不确定度；
- 在四组长漂 Allan 曲线中，按各段实际时长插值并取中位数，作为段均值的
  1σ 不确定度估计；
- 主拟合仍为“段均值 = 线性长漂 + 近端位置系数”。位置系数的不确定度取
  “段间残差 SE”和“Allan 传播 SE”中的较大值，避免重复计入同一种噪声；
- 质量块与空杆的位置系数相减，95% CI 使用 Welch-Satterthwaite 近似自由度。

结果 ΔB 是近端相对远端的 SERF 轴向附加磁场，不是材料本征剩磁（A/m）或磁矩。
"""

from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t as student_t


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data" / "new"
OLD_DATA_ROOT = ROOT / "data" / "old"
DRIFT_ROOT = ROOT / "data" / "drift"
OUTPUT_DIR = ROOT / "results" / "remanence"
FS = 200.0
SEQUENCE = (("N", 1), ("F", 1), ("F", 2), ("N", 2),
            ("N", 3), ("F", 3), ("N", 4), ("F", 4))
COLORS = {"N": "#D55E00", "F": "#0072B2"}
POSITION_NAMES = {"N": "Near (6.2 mm)", "F": "Far (+5 mm)"}

# 每个实验明确指定质量块和空杆文件前缀，避免共用空杆时发生误配。
EXPERIMENTS = (
    {"id": "old_max", "label": "质量块 1｜最大面", "short": "Mass 1 · largest",
     "mass": "m1_max_M", "blank": "m1_max_N", "kind": "old"},
    {"id": "old_min", "label": "质量块 1｜最小面", "short": "Mass 1 · smallest",
     "mass": "m1_min_M", "blank": "m1_min_N", "kind": "old"},
    {"id": "old_tip", "label": "质量块 1｜尖端", "short": "Mass 1 · tip",
     "mass": "m1_tip_M", "blank": "m1_tip_N", "kind": "old"},
    {"id": "new_max", "label": "质量块 2｜最大面", "short": "Mass 2 · largest",
     "mass": "m2_max_M", "blank": "m2_blank_N", "kind": "new"},
    {"id": "new_bottom", "label": "质量块 2｜底面", "short": "Mass 2 · bottom",
     "mass": "m2_bottom_M", "blank": "m2_blank_N", "kind": "new"},
    {"id": "new_tip", "label": "质量块 2｜尖端", "short": "Mass 2 · tip",
     "mass": "m2_tip_M", "blank": "m2_blank_N", "kind": "new"},
    {"id": "new_min_C", "label": "质量块 2｜最小面", "short": "Mass 2 · smallest",
     "mass": "m2_min_M", "blank": "m2_blank_N", "kind": "new"},
)


def configure_plot_style():
    plt.rcParams.update({
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "font.size": 10.5,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "axes.linewidth": 0.8,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
    })


def load_values(path):
    """Formatted 文件首行为探头编号，其余每行一个磁场值。"""
    values = np.atleast_1d(np.loadtxt(path, skiprows=1, dtype=float, encoding="utf-8-sig"))
    if len(values) < FS * 10:
        raise ValueError(f"{path.name} 不足 10 s 数据")
    if not np.isfinite(values).all():
        raise ValueError(f"{path.name} 含 NaN 或无穷大")
    return values


def find_segment_file(prefix, position, index, all_files):
    """兼容 tip-MN1_Formatted (1).txt 这类下载重命名。"""
    pattern = re.compile(rf"{re.escape(prefix)}{position}{index}_Formatted(?: \(\d+\))?\s*")
    matches = [p for p in all_files if pattern.fullmatch(p.stem)]
    if len(matches) != 1:
        raise FileNotFoundError(
            f"{prefix}{position}{index} 应有 1 个 Formatted 文件，实际为 {len(matches)}：{matches}"
        )
    return matches[0]


def overlapping_adev(values, fs=FS):
    """重叠式 Allan 偏差；返回 tau 秒和 Allan 偏差 pT。"""
    n = len(values)
    m_list = np.unique(np.round(2.0 ** np.arange(0, np.log2(n // 8), 0.5)).astype(int))
    cumulative = np.concatenate(([0.0], np.cumsum(values)))
    rows = []
    for m in m_list:
        if 2 * m >= n:
            continue
        d = (cumulative[2*m:n+1] - 2.0 * cumulative[m:n+1-m]
             + cumulative[0:n+1-2*m])
        adev = np.sqrt(np.sum(d**2) / (2.0 * m**2 * (n - 2*m + 1)))
        rows.append((m / fs, adev))
    return np.asarray(rows)


def analyze_long_drift(all_files):
    """读取四组长漂数据，给出 Allan 曲线和段均值不确定度插值函数。"""
    curves = {}
    summary = []
    for path in sorted(p for p in all_files if p.parent == DRIFT_ROOT):
        values = load_values(path)
        curve = overlapping_adev(values)
        curves[path.name] = curve
        i_min = int(np.argmin(curve[:, 1]))
        summary.append({
            "文件": path.name,
            "采样点数": len(values),
            "时长_s": len(values) / FS,
            "均值_pT": values.mean(),
            "标准差_pT": values.std(ddof=1),
            "首末点差_pT": values[-1] - values[0],
            "首末点等效漂移率_pT每小时": (values[-1] - values[0]) / (len(values) / FS) * 3600,
            "Allan最小值对应tau_s": curve[i_min, 0],
            "Allan最小偏差_pT": curve[i_min, 1],
        })
    if len(curves) != 4:
        raise ValueError(f"预期 4 组长漂数据，实际为 {len(curves)}")

    def segment_sigma(duration_s):
        """在 log-log 坐标插值；四条长漂曲线取中位数，作为 1σ 段均值误差。"""
        estimates = []
        for curve in curves.values():
            estimates.append(np.exp(np.interp(
                np.log(duration_s), np.log(curve[:, 0]), np.log(curve[:, 1])
            )))
        return float(np.median(estimates)), estimates

    return curves, pd.DataFrame(summary), segment_sigma


def load_group(prefix, all_files, segment_sigma):
    rows = []
    elapsed_s = 0.0
    for order, (position, index) in enumerate(SEQUENCE, start=1):
        path = find_segment_file(prefix, position, index, all_files)
        values = load_values(path)
        duration_s = len(values) / FS
        sigma_allan, all_four = segment_sigma(duration_s)
        rows.append({
            "文件前缀": prefix,
            "顺序": order,
            "位置代码": position,
            "文件序号": index,
            "采样点数": len(values),
            "时长_s": duration_s,
            "段开始_s": elapsed_s,
            "段中心_s": elapsed_s + duration_s / 2,
            "均值_pT": values.mean(),
            "段内标准差_pT": values.std(ddof=1),
            "普通均值SEM_pT": values.std(ddof=1) / np.sqrt(len(values)),
            "Allan段均值sigma_pT": sigma_allan,
            "Allan四组估计_pT": ";".join(f"{v:.6f}" for v in all_four),
            "源文件": path.name,
        })
        elapsed_s += duration_s
    return pd.DataFrame(rows)


def fit_drift_and_position(segments, degree=1, use_allan_floor=True):
    """拟合 B = 漂移多项式 + beta*I_near；主结果 degree=1。"""
    y = segments["均值_pT"].to_numpy()
    center_s = segments["段中心_s"].to_numpy()
    t_mean_s = center_s.mean()
    t_min = (center_s - t_mean_s) / 60.0
    near = (segments["位置代码"].to_numpy() == "N").astype(float)
    design = np.column_stack([t_min**d for d in range(degree + 1)] + [near])
    coefficients, *_ = np.linalg.lstsq(design, y, rcond=None)
    fitted = design @ coefficients
    residuals = y - fitted
    n, p = design.shape
    dof = n - p
    if dof <= 0:
        raise ValueError("拟合自由度不足")
    xtx_inv = np.linalg.inv(design.T @ design)
    residual_variance = np.sum(residuals**2) / dof
    se_residual = np.sqrt(residual_variance * xtx_inv[-1, -1])

    # 在线性估计量 beta = sum(w_i*y_i) 中传播 Allan 段均值误差。
    beta_weights = xtx_inv[-1, :] @ design.T
    sigma_allan = segments["Allan段均值sigma_pT"].to_numpy()
    se_allan = np.sqrt(np.sum(beta_weights**2 * sigma_allan**2))
    beta_se = max(se_residual, se_allan) if use_allan_floor else se_residual
    return {
        "degree": degree,
        "coefficients": coefficients,
        "beta": coefficients[-1],
        "beta_se": beta_se,
        "se_residual": se_residual,
        "se_allan": se_allan,
        "dof": dof,
        "fitted": fitted,
        "residuals": residuals,
        "t_mean_s": t_mean_s,
        "drift_pT_per_min": coefficients[1] if degree >= 1 else 0.0,
        "rms_residual_pT": np.sqrt(np.mean(residuals**2)),
    }


def combine_mass_blank(fit_mass, fit_blank):
    estimate = fit_mass["beta"] - fit_blank["beta"]
    var_mass = fit_mass["beta_se"] ** 2
    var_blank = fit_blank["beta_se"] ** 2
    standard_error = np.sqrt(var_mass + var_blank)
    df_mass, df_blank = fit_mass["dof"], fit_blank["dof"]
    dof = (var_mass + var_blank)**2 / (var_mass**2/df_mass + var_blank**2/df_blank)
    half_width = student_t.ppf(0.975, dof) * standard_error
    return {
        "estimate": estimate,
        "standard_error": standard_error,
        "dof": dof,
        "half_width": half_width,
        "ci_low": estimate - half_width,
        "ci_high": estimate + half_width,
    }


def analyze_experiments(all_files, segment_sigma):
    group_cache = {}
    all_segments = []
    fits = {}
    results = []
    sensitivity = []

    def get_group(prefix):
        if prefix not in group_cache:
            group_cache[prefix] = load_group(prefix, all_files, segment_sigma)
        return group_cache[prefix]

    for exp in EXPERIMENTS:
        segments_mass = get_group(exp["mass"]).copy()
        segments_blank = get_group(exp["blank"]).copy()
        segments_mass.insert(0, "实验", exp["label"])
        segments_blank.insert(0, "实验", exp["label"])
        segments_mass.insert(1, "组别", "质量块")
        segments_blank.insert(1, "组别", "空杆")
        fit_mass = fit_drift_and_position(segments_mass, degree=1)
        fit_blank = fit_drift_and_position(segments_blank, degree=1)
        fits[(exp["id"], "M")] = fit_mass
        fits[(exp["id"], "N")] = fit_blank
        all_segments.extend([segments_mass, segments_blank])
        combined = combine_mass_blank(fit_mass, fit_blank)
        detected = combined["ci_low"] > 0 or combined["ci_high"] < 0
        results.append({
            "实验ID": exp["id"],
            "测量对象与面": exp["label"],
            "剩磁信号_带符号_pT": combined["estimate"],
            "剩磁大小_绝对值_pT": abs(combined["estimate"]),
            "合成标准误_pT": combined["standard_error"],
            "95CI半宽_pT": combined["half_width"],
            "95CI下限_pT": combined["ci_low"],
            "95CI上限_pT": combined["ci_high"],
            "质量块近减远_pT": fit_mass["beta"],
            "质量块系数SE_pT": fit_mass["beta_se"],
            "质量块残差SE_pT": fit_mass["se_residual"],
            "质量块Allan传播SE_pT": fit_mass["se_allan"],
            "空杆近减远_pT": fit_blank["beta"],
            "空杆系数SE_pT": fit_blank["beta_se"],
            "空杆残差SE_pT": fit_blank["se_residual"],
            "空杆Allan传播SE_pT": fit_blank["se_allan"],
            "质量块线性漂移_pT每min": fit_mass["drift_pT_per_min"],
            "空杆线性漂移_pT每min": fit_blank["drift_pT_per_min"],
            "空杆文件前缀": exp["blank"],
            "统计判断": "95% CI 不含 0" if detected else "95% CI 含 0，未明确检出",
        })
        sens_row = {"实验ID": exp["id"], "测量对象与面": exp["label"]}
        for degree, name in ((0, "无漂移"), (1, "线性漂移"), (2, "二次漂移")):
            fm = fit_drift_and_position(segments_mass, degree=degree)
            fb = fit_drift_and_position(segments_blank, degree=degree)
            sens_row[f"{name}_质量块近减远_pT"] = fm["beta"]
            sens_row[f"{name}_空杆近减远_pT"] = fb["beta"]
            sens_row[f"{name}_校正结果_pT"] = fm["beta"] - fb["beta"]
        sensitivity.append(sens_row)

    return (pd.concat(all_segments, ignore_index=True), fits,
            pd.DataFrame(results), pd.DataFrame(sensitivity))


def save_figure(fig, stem):
    fig.savefig(OUTPUT_DIR / f"{stem}.png", dpi=300)
    fig.savefig(OUTPUT_DIR / f"{stem}.pdf")
    plt.close(fig)


def plot_allan(curves, segment_sigma):
    fig, ax = plt.subplots(figsize=(10.5, 6.3), constrained_layout=True)
    palette = ("#4477AA", "#66A61E", "#CC8844", "#8866AA")
    for (name, curve), color in zip(curves.items(), palette):
        label = name.replace("_Formatted.txt", "")
        ax.loglog(curve[:, 0], curve[:, 1], "o-", ms=3.5, lw=1.3, color=color, label=label)
    ax.axvspan(16, 20, color="#DDDDDD", alpha=0.45, label="典型单段 16–20 s")
    median_17, four_17 = segment_sigma(17.0)
    ax.axvline(17, color="#333333", lw=0.9, ls=":")
    ax.text(0.98, 0.97,
            f"17 s 时 Allan 偏差中位数 ≈ {median_17:.2f} pT\n"
            f"四组范围：{min(four_17):.2f}–{max(four_17):.2f} pT\n"
            "段均值误差取 Allan 与残差估计的较大者",
            transform=ax.transAxes, ha="right", va="top", fontsize=10,
            bbox={"boxstyle": "round,pad=0.4", "fc": "white", "ec": "#BBBBBB"})
    ax.set_xlabel(r"平均时间 $\tau$（s）")
    ax.set_ylabel(r"重叠式 Allan 偏差（pT）")
    ax.set_title("磁屏蔽系统长漂：Allan 偏差与测量分段尺度")
    ax.grid(which="both", ls=":", alpha=0.35)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    save_figure(fig, "allan_drift")


def plot_segment_fits(all_segments, fits):
    fig, axes = plt.subplots(len(EXPERIMENTS), 2,
                             figsize=(14, 3.05 * len(EXPERIMENTS)), constrained_layout=True)
    for row, exp in enumerate(EXPERIMENTS):
        for col, (code, group_name) in enumerate((("M", "质量块"), ("N", "空杆"))):
            ax = axes[row, col]
            subset = all_segments[(all_segments["实验"] == exp["label"])
                                  & (all_segments["组别"] == group_name)].sort_values("顺序")
            fit = fits[(exp["id"], code)]
            c = fit["coefficients"]
            t_mean_min = fit["t_mean_s"] / 60.0
            x_max = (subset["段开始_s"] + subset["时长_s"]).max() / 60.0
            xx = np.linspace(0, x_max, 200)
            for position in ("N", "F"):
                chosen = subset[subset["位置代码"] == position]
                ax.errorbar(chosen["段中心_s"] / 60.0, chosen["均值_pT"],
                            yerr=chosen["Allan段均值sigma_pT"], fmt="o", ms=5,
                            capsize=3, color=COLORS[position], ecolor=COLORS[position],
                            label=POSITION_NAMES[position], zorder=3)
                yy = c[0] + c[1] * (xx - t_mean_min) + c[2] * (position == "N")
                ax.plot(xx, yy, color=COLORS[position], lw=1.4)
            ax.set_title(f"{exp['label']}｜{group_name}")
            ax.set_xlabel("组内累计采样时间（min，不含段间停顿）")
            ax.set_ylabel("磁场（pT）")
            ax.grid(alpha=0.2)
            ax.legend(frameon=False, fontsize=8, loc="best")
            ax.text(0.02, 0.02,
                    f"近−远 β = {fit['beta']:+.2f} ± {fit['beta_se']:.2f} pT\n"
                    f"线性漂移 = {fit['drift_pT_per_min']:+.2f} pT/min\n"
                    f"SE：残差 {fit['se_residual']:.2f} / Allan {fit['se_allan']:.2f}",
                    transform=ax.transAxes, va="bottom", fontsize=8.5,
                    bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "#CCCCCC"})
    fig.suptitle("8 段均值与“线性长漂＋近／远位置”拟合；误差棒为 Allan 段均值 1σ", fontsize=16)
    save_figure(fig, "segment_fits")


def plot_results(results):
    labels = results["测量对象与面"].tolist()
    estimates = results["剩磁信号_带符号_pT"].to_numpy()
    half = results["95CI半宽_pT"].to_numpy()
    y = np.arange(len(results))
    colors = [{"old": "#4477AA", "new": "#619E6E", "C": "#CC8844"}[
                  next(e["kind"] for e in EXPERIMENTS if e["id"] == exp_id)]
              for exp_id in results["实验ID"]]
    fig, ax = plt.subplots(figsize=(11.5, 6.8), constrained_layout=True)
    for yi, est, err, color in zip(y, estimates, half, colors):
        ax.errorbar(est, yi, xerr=err, fmt="o", ms=7, color=color, ecolor=color,
                    elinewidth=2, capsize=5, zorder=3)
        ax.annotate(f"{est:+.1f} pT", (est, yi), xytext=(0, 12),
                    textcoords="offset points", ha="center", fontsize=10)
    ax.axvline(0, color="#222222", lw=1)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("空杆校正后的近端附加磁场 ΔB（pT）")
    ax.set_title("质量块剩磁估计（误差棒：95% 置信区间）")
    ax.grid(axis="x", alpha=0.2)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    low = min((estimates - half).min(), 0)
    high = max((estimates + half).max(), 0)
    span = high - low
    ax.set_xlim(low - 0.12*span, high + 0.12*span)
    save_figure(fig, "remanence_overview")


def main():
    configure_plot_style()
    OUTPUT_DIR.mkdir(exist_ok=True)
    all_files = (list(DATA_ROOT.rglob("*.txt")) + list(OLD_DATA_ROOT.rglob("*.txt"))
                 + list(DRIFT_ROOT.rglob("*.txt")))
    curves, allan_summary, segment_sigma = analyze_long_drift(all_files)
    all_segments, fits, results, sensitivity = analyze_experiments(all_files, segment_sigma)

    allan_summary.to_csv(OUTPUT_DIR / "allan_summary.csv", index=False,
                         encoding="utf-8-sig", float_format="%.6f")
    all_segments.to_csv(OUTPUT_DIR / "segment_statistics.csv", index=False,
                        encoding="utf-8-sig", float_format="%.6f")
    results.to_csv(OUTPUT_DIR / "remanence_summary.csv", index=False,
                   encoding="utf-8-sig", float_format="%.6f")
    sensitivity.to_csv(OUTPUT_DIR / "drift_model_sensitivity.csv", index=False,
                       encoding="utf-8-sig", float_format="%.6f")
    plot_allan(curves, segment_sigma)
    plot_segment_fits(all_segments, fits)
    plot_results(results)

    print("\n=== Allan 长漂摘要 ===")
    print(allan_summary.round(4).to_string(index=False))
    print("\n=== 剩磁主结果：线性长漂 + Allan 误差下限 ===")
    for _, row in results.iterrows():
        print(f"{row['测量对象与面']}：{row['剩磁信号_带符号_pT']:+.3f} pT，"
              f"95% CI [{row['95CI下限_pT']:+.3f}, {row['95CI上限_pT']:+.3f}] pT；"
              f"质量块 {row['质量块近减远_pT']:+.3f}，空杆 {row['空杆近减远_pT']:+.3f}；"
              f"{row['统计判断']}")
    print("\n=== 漂移模型敏感性（校正结果，pT） ===")
    print(sensitivity[["测量对象与面", "无漂移_校正结果_pT", "线性漂移_校正结果_pT",
                       "二次漂移_校正结果_pT"]].round(3).to_string(index=False))
    print(f"\n代码、CSV、PNG 和 PDF 结果目录：{OUTPUT_DIR}")


if __name__ == "__main__":
    main()
