# -*- coding: utf-8 -*-
"""
SERF 剩磁长漂数据 #2 分析（604 s, 200 Hz, 单位 pT）
1) 重叠式 Allan Deviation（含尖峰剔除后的对比曲线）
2) 提取三个"下-上"尖峰并单独出图
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
REPO_DIR = PROJECT_DIR.parent
DATA_DIR = REPO_DIR / "remanance" / "data" / "drift"
OUTPUT_DIR = PROJECT_DIR / "pics"
FONT_PATH = SCRIPT_DIR / ".fonts" / "NotoSansCJKsc-Regular.ttf"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

font_manager.fontManager.addfont(str(FONT_PATH))
plt.rcParams['font.sans-serif'] = ['Noto Sans CJK SC', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ---------------- 1. 读取数据 ----------------
file_path = DATA_DIR / "drift2.txt"
data = np.loadtxt(file_path, skiprows=1)
fs = 200.0
tau0 = 1.0 / fs
N = len(data)
T_total = N * tau0
t = np.arange(N) * tau0

print(f"总点数 N = {N}, 总时长 T = {T_total:.1f} s")
print(f"均值 = {np.mean(data):.3f} pT, 标准差 = {np.std(data):.3f} pT")

# ---------------- 2. 尖峰检测（2 s 滑动基线 + 稳健阈值） ----------------
k_base = 400                                        # 2 s
base = np.convolve(data, np.ones(k_base) / k_base, mode='same')
res = data - base
res[:k_base] = 0; res[-k_base:] = 0                 # 去边缘伪影
mad = 1.4826 * np.median(np.abs(res - np.median(res)))   # 稳健 σ
idx = np.where(res < -3.5 * mad)[0]
groups = []
for i in idx:
    if groups and i - groups[-1][-1] <= 1000:
        groups[-1].append(i)
    else:
        groups.append([i])

events = []
for g in groups:
    g = np.array(g)
    gi = g[np.argmin(res[g])]
    depth = -res[gi]
    # 半高宽持续时间（限制在事件群附近，避免误并入其他慢波动）
    lo_i, hi_i = max(0, g[0] - 400), min(N, g[-1] + 400)
    half = np.where(res[lo_i:hi_i] < -depth / 2)[0]
    dur = (half[-1] - half[0]) / fs if len(half) else 0
    events.append(dict(t0=gi / fs, i0=gi, depth=depth, dur=dur,
                       t_start=gi / fs - 5, t_end=gi / fs + 5))
    print(f"检测到下凹事件: t = {gi/fs:.2f} s, 深度 = {depth:.2f} pT, 半高宽 ≈ {dur:.2f} s")

# 按“尖锐度”= 深度/半高宽 排序，取前 3 个最典型的尖峰
events.sort(key=lambda s: s['depth'] / max(s['dur'], 1e-9), reverse=True)
spikes = events[:3]
extra = events[3:]
for e in extra:
    print(f"(另有较宽缓的下凹事件 @ t={e['t0']:.1f} s, 深度 {e['depth']:.2f} pT, "
          f"半高宽 {e['dur']:.1f} s —— 形状偏缓, 未列入尖峰图)")

# ---------------- 3. 重叠式 Allan 偏差 ----------------
def overlapping_adev(x, fs, m_list):
    n = len(x)
    S = np.concatenate(([0.0], np.cumsum(x)))
    taus, adev = [], []
    for m in m_list:
        if 2 * m >= n:
            continue
        d = S[2*m : n+1] - 2.0 * S[m : n+1-m] + S[0 : n+1-2*m]
        adev.append(np.sqrt(np.sum(d**2) / (2.0 * m**2 * (n - 2*m + 1))))
        taus.append(m / fs)
    return np.array(taus), np.array(adev)

m_list = np.unique(np.round(2.0 ** np.arange(0, np.log2(N // 8), 0.5)).astype(int))
taus, adev = overlapping_adev(data, fs, m_list)
slopes = np.gradient(np.log(adev), np.log(taus))

# 剔除尖峰后的对比（尖峰窗口线性插值）
clean = data.copy()
for s in events:
    a, b = max(0, s['i0'] - 2000), min(N, s['i0'] + 2000)
    clean[a:b] = np.linspace(clean[a], clean[b], b - a)
taus_c, adev_c = overlapping_adev(clean, fs, m_list)

i_min = int(np.argmin(adev))
tau_min, adev_min = taus[i_min], adev[i_min]
cand = np.arange(0, max(i_min, 1))
i_white = int(cand[np.argmin(np.abs(slopes[cand] + 0.5))])
S_white = adev[i_white] * np.sqrt(2 * taus[i_white])
i_min_c = int(np.argmin(adev_c))

print("\n[Allan 偏差特征]")
print(f"白噪声区:    tau = {taus[i_white]:.4f} s, adev = {adev[i_white]:.3f} pT, 斜率 = {slopes[i_white]:+.2f}")
print(f"  -> 等效白噪声灵敏度 ≈ {S_white*1000:.1f} fT/√Hz")
print(f"最优平均时间 tau* = {tau_min:.3f} s, 最小 Allan 偏差 = {adev_min:.3f} pT")
print(f"剔除尖峰后: tau* = {taus_c[i_min_c]:.3f} s, 最小 Allan 偏差 = {adev_c[i_min_c]:.3f} pT")

# ---------------- 4. 图 1: 时序 + Allan Deviation ----------------
fig, (ax0, ax) = plt.subplots(2, 1, figsize=(10, 10), height_ratios=[1, 1.6])

ax0.plot(t, data, lw=0.5, color='#1f77b4', label='原始数据')
for s in spikes:
    ax0.axvspan(s['t_start'], s['t_end'], color='red', alpha=0.15)
    ax0.annotate(f"尖峰\nt={s['t0']:.0f} s", xy=(s['t0'], data[s['i0']]),
                 xytext=(s['t0'] - 130, data[s['i0']] + 1.3),
                 arrowprops=dict(arrowstyle='->', color='red'),
                 color='red', fontsize=9)
ax0.set_xlabel('时间 (s)')
ax0.set_ylabel('剩磁 (pT)')
ax0.set_title('SERF 剩磁长漂原始数据 #2（磁屏蔽内, 604 s, 200 Hz）')
ax0.grid(True, ls=':', alpha=0.5)
ax0.legend(loc='upper right', fontsize=9)

ax.loglog(taus, adev, 'o-', color='#1f77b4', lw=1.5, ms=4, label='原始数据（含尖峰）')
ax.loglog(taus_c, adev_c, 's--', color='green', lw=1.5, ms=4, label='剔除尖峰后')
ref = np.array([taus[0], taus[-1]])
ax.loglog(ref, adev[i_white] * np.sqrt(taus[i_white] / ref), '--',
          color='gray', alpha=0.7, label=r'白噪声参考线 $\propto \tau^{-1/2}$')

ax.plot(tau_min, adev_min, 'r*', ms=18, zorder=5)
ax.annotate(f'拐点（最优平均时间）\n$\\tau^*$ = {tau_min:.2f} s,  $\\sigma_A$ = {adev_min:.3f} pT',
            xy=(tau_min, adev_min), xytext=(tau_min*15, adev_min*0.3),
            arrowprops=dict(arrowstyle='->', color='red'), color='red', fontsize=11)

ax.set_xlabel(r'平均时间 $\tau$ (s)', fontsize=13)
ax.set_ylabel(r'Allan 偏差 $\sigma_A(\tau)$ (pT)', fontsize=13)
ax.set_title('Allan Deviation（对数-对数坐标）', fontsize=14)
ax.grid(True, which='both', ls=':', alpha=0.5)
ax.legend(loc='lower left', fontsize=10)

summary = (f"白噪声等效灵敏度 ≈ {S_white*1000:.0f} fT/√Hz\n"
           f"最优平均时间 τ* ≈ {tau_min:.2f} s\n"
           f"最小 Allan 偏差 ≈ {adev_min:.3f} pT\n"
           f"剔除尖峰后 ≈ {adev_c[i_min_c]:.3f} pT")
ax.text(0.97, 0.62, summary, transform=ax.transAxes, ha='right', va='top',
        fontsize=10, bbox=dict(boxstyle='round', fc='lightyellow', ec='gray', alpha=0.9))

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "Allan_Deviation_2.png", dpi=200)
print("\n图 1 已保存: Allan_Deviation_2.png")

# ---------------- 5. 图 2: 三个尖峰放大 ----------------
fig2, axes = plt.subplots(len(spikes), 1, figsize=(9, 8), sharex=False)
if len(spikes) == 1:
    axes = [axes]
for axs, s in zip(axes, spikes):
    a = max(0, int((s['t0'] - 3) * fs))
    b = min(N, int((s['t0'] + 3) * fs))
    tt = t[a:b]
    axs.plot(tt, data[a:b], lw=1.0, color='#1f77b4', label='原始数据')
    axs.plot(tt, base[a:b], lw=1.2, ls='--', color='darkorange', label='2 s 滑动基线')
    axs.plot(s['t0'], data[s['i0']], 'rv', ms=10, color='red', zorder=5)
    axs.annotate(f"深度 {s['depth']:.2f} pT\n半高宽 ≈ {s['dur']:.2f} s",
                 xy=(s['t0'], data[s['i0']]),
                 xytext=(s['t0'] + 0.8, data[s['i0']] + 0.4),
                 arrowprops=dict(arrowstyle='->', color='red'),
                 color='red', fontsize=10)
    axs.set_ylabel('剩磁 (pT)')
    axs.set_title(f"尖峰 @ t ≈ {s['t0']:.1f} s（局部基线已扣除慢波动）", fontsize=11)
    axs.grid(True, ls=':', alpha=0.5)
    axs.legend(loc='lower right', fontsize=9)
axes[-1].set_xlabel('时间 (s)')
fig2.suptitle('三个"下-上"尖峰放大图', fontsize=13)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "Spikes_2.png", dpi=200)
print("图 2 已保存: Spikes_2.png")
