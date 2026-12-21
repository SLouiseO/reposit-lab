# -*- coding: utf-8 -*-
"""
消磁后两组 SERF 剩磁长漂数据（各 600 s, 200 Hz, pT）分析
1) 每组: 时序 + 重叠式 Allan Deviation 图
2) 两组可疑尖峰提取放大图
3) 四组数据（消磁前 #1 #2, 消磁后 #3 #4）Allan 偏差对比图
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

fs = 200.0
tau0 = 1.0 / fs

# ---------------- 工具函数 ----------------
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

def detect_spikes(data, fs, thr_sigma=3.5, k_base=400, gap=1000):
    """2 s 滑动基线 + 稳健 MAD 阈值检测下凹事件"""
    N = len(data)
    base = np.convolve(data, np.ones(k_base) / k_base, mode='same')
    res = data - base
    res[:k_base] = 0; res[-k_base:] = 0
    mad = 1.4826 * np.median(np.abs(res - np.median(res)))
    idx = np.where(res < -thr_sigma * mad)[0]
    groups = []
    for i in idx:
        if groups and i - groups[-1][-1] <= gap:
            groups[-1].append(i)
        else:
            groups.append([i])
    events = []
    for g in groups:
        g = np.array(g)
        gi = g[np.argmin(res[g])]
        depth = -res[gi]
        lo_i, hi_i = max(0, g[0] - 400), min(N, g[-1] + 400)
        half = np.where(res[lo_i:hi_i] < -depth / 2)[0]
        dur = (half[-1] - half[0]) / fs if len(half) else 0
        events.append(dict(t0=gi / fs, i0=gi, depth=depth, dur=dur))
    return events, base, res, mad

def analyze(path):
    data = np.loadtxt(path, skiprows=1)
    N = len(data)
    m_list = np.unique(np.round(2.0 ** np.arange(0, np.log2(N // 8), 0.5)).astype(int))
    taus, adev = overlapping_adev(data, fs, m_list)
    slopes = np.gradient(np.log(adev), np.log(taus))
    i_min = int(np.argmin(adev))
    cand = np.arange(0, max(i_min, 1))
    i_white = int(cand[np.argmin(np.abs(slopes[cand] + 0.5))])
    S_white = adev[i_white] * np.sqrt(2 * taus[i_white])
    events, base, res, mad = detect_spikes(data, fs)
    return dict(data=data, N=N, T=N/fs, t=np.arange(N)*tau0,
                taus=taus, adev=adev, tau_min=taus[i_min], adev_min=adev[i_min],
                S_white=S_white, events=events, base=base,
                mean=data.mean(), std=data.std(), drift=data[-1]-data[0])

# ---------------- 读取四组数据 ----------------
paths = {
    '#1 消磁前': DATA_DIR / 'drift1.txt',
    '#2 消磁前': DATA_DIR / 'drift2.txt',
    '#3 消磁后': DATA_DIR / 'drift3_demag.txt',
    '#4 消磁后': DATA_DIR / 'drift4_demag.txt',
}
R = {k: analyze(v) for k, v in paths.items()}
for k, r in R.items():
    print(f"[{k}] T={r['T']:.0f}s mean={r['mean']:.2f}pT std={r['std']:.2f}pT "
          f"drift={r['drift']:+.1f}pT ({r['drift']/r['T']*3600:+.0f}pT/h)")
    print(f"   灵敏度≈{r['S_white']*1000:.0f}fT/√Hz  τ*={r['tau_min']:.3f}s  "
          f"minADEV={r['adev_min']:.3f}pT  尖峰{len(r['events'])}个: "
          + ", ".join(f"t={e['t0']:.1f}s({e['depth']:.2f}pT)" for e in r['events']))

# ---------------- 图 1-2: 每组时序 + ADEV ----------------
for k in ['#3 消磁后', '#4 消磁后']:
    r = R[k]
    fig, (ax0, ax) = plt.subplots(2, 1, figsize=(10, 10), height_ratios=[1, 1.6])
    ax0.plot(r['t'], r['data'], lw=0.5, color='#1f77b4')
    for e in r['events']:
        ax0.axvspan(e['t0'] - 5, e['t0'] + 5, color='red', alpha=0.15)
        ax0.annotate(f"尖峰\nt={e['t0']:.0f} s", xy=(e['t0'], r['data'][e['i0']]),
                     xytext=(e['t0'] - 140, r['data'][e['i0']] + r['std']*0.8),
                     arrowprops=dict(arrowstyle='->', color='red'),
                     color='red', fontsize=9)
    ax0.set_xlabel('时间 (s)'); ax0.set_ylabel('剩磁 (pT)')
    ax0.set_title(f'SERF 剩磁长漂原始数据 {k[0:2]}（消磁后, {r["T"]:.0f} s, 200 Hz）')
    ax0.grid(True, ls=':', alpha=0.5)
    ax0.text(0.02, 0.05, f"600 s 漂移 {r['drift']:+.1f} pT（约 {r['drift']/r['T']*3600:+.0f} pT/h），标准差 {r['std']:.2f} pT",
             transform=ax0.transAxes, fontsize=10,
             bbox=dict(boxstyle='round', fc='lightyellow', ec='gray', alpha=0.9))

    ax.loglog(r['taus'], r['adev'], 'o-', color='#1f77b4', lw=1.5, ms=4, label='重叠式 Allan 偏差')
    ref = np.array([r['taus'][0], r['taus'][-1]])
    # 锚点: 拐点之前局部斜率最接近 -1/2 的点（白噪声区）
    slopes = np.gradient(np.log(r['adev']), np.log(r['taus']))
    i_min = int(np.argmin(r['adev']))
    cand = np.arange(0, max(i_min, 1))
    iw = int(cand[np.argmin(np.abs(slopes[cand] + 0.5))])
    ax.loglog(ref, r['adev'][iw] * np.sqrt(r['taus'][iw] / ref), '--',
              color='gray', alpha=0.7, label=r'白噪声参考线 $\propto \tau^{-1/2}$')
    ax.plot(r['tau_min'], r['adev_min'], 'r*', ms=18, zorder=5)
    ax.annotate(f'拐点（最优平均时间）\n$\\tau^*$ = {r["tau_min"]:.2f} s,  $\\sigma_A$ = {r["adev_min"]:.3f} pT',
                xy=(r['tau_min'], r['adev_min']), xytext=(r['tau_min']*15, r['adev_min']*0.3),
                arrowprops=dict(arrowstyle='->', color='red'), color='red', fontsize=11)
    ax.set_xlabel(r'平均时间 $\tau$ (s)', fontsize=13)
    ax.set_ylabel(r'Allan 偏差 $\sigma_A(\tau)$ (pT)', fontsize=13)
    ax.set_title('Allan Deviation（对数-对数坐标）', fontsize=14)
    ax.grid(True, which='both', ls=':', alpha=0.5)
    ax.legend(loc='lower left', fontsize=10)
    summary = (f"白噪声等效灵敏度 ≈ {r['S_white']*1000:.0f} fT/√Hz\n"
               f"最优平均时间 τ* ≈ {r['tau_min']:.2f} s\n"
               f"最小 Allan 偏差 ≈ {r['adev_min']:.3f} pT")
    ax.text(0.97, 0.30, summary, transform=ax.transAxes, ha='right', va='top',
            fontsize=10, bbox=dict(boxstyle='round', fc='lightyellow', ec='gray', alpha=0.9))
    plt.tight_layout()
    tag = '3' if '3' in k else '4'
    plt.savefig(OUTPUT_DIR / f"Allan_Deviation_{tag}.png", dpi=200)
    plt.close()
    print(f"图已保存: Allan_Deviation_{tag}.png")

# ---------------- 图 3: 消磁后两组尖峰放大 ----------------
all_spikes = []
for k in ['#3 消磁后', '#4 消磁后']:
    for e in R[k]['events']:
        all_spikes.append((k, e))
fig3, axes = plt.subplots(len(all_spikes), 1, figsize=(9, 3.2*len(all_spikes)))
if len(all_spikes) == 1:
    axes = [axes]
for axs, (k, s) in zip(axes, all_spikes):
    r = R[k]
    a = max(0, int((s['t0'] - 3) * fs))
    b = min(r['N'], int((s['t0'] + 3) * fs))
    axs.plot(r['t'][a:b], r['data'][a:b], lw=1.0, color='#1f77b4', label='原始数据')
    axs.plot(r['t'][a:b], r['base'][a:b], lw=1.2, ls='--', color='darkorange', label='2 s 滑动基线')
    axs.plot(s['t0'], r['data'][s['i0']], 'rv', ms=10, color='red', zorder=5)
    axs.annotate(f"深度 {s['depth']:.2f} pT\n半高宽 ≈ {s['dur']:.2f} s",
                 xy=(s['t0'], r['data'][s['i0']]),
                 xytext=(s['t0'] + 0.8, r['data'][s['i0']] + r['std']*0.6),
                 arrowprops=dict(arrowstyle='->', color='red'),
                 color='red', fontsize=10)
    axs.set_ylabel('剩磁 (pT)')
    axs.set_title(f"{k[0:2]} 尖峰 @ t ≈ {s['t0']:.1f} s", fontsize=11)
    axs.grid(True, ls=':', alpha=0.5)
    axs.legend(loc='lower right', fontsize=9)
axes[-1].set_xlabel('时间 (s)')
fig3.suptitle('消磁后可疑尖峰放大图', fontsize=13)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "Spikes_34.png", dpi=200)
print("图已保存: Spikes_34.png")

# ---------------- 图 4: 四组 Allan 偏差对比 ----------------
fig4, ax = plt.subplots(figsize=(10, 7))
colors = {'#1 消磁前': '#1f77b4', '#2 消磁前': '#2ca02c',
          '#3 消磁后': '#d62728', '#4 消磁后': '#9467bd'}
for k, r in R.items():
    ax.loglog(r['taus'], r['adev'], 'o-', lw=1.4, ms=3.5, color=colors[k], label=k)
ref = np.array([5e-3, 1e2])
# 锚定到四组数据共同的短 tau 白噪声水平 (tau=0.02 s, adev≈0.073 pT)
ax.loglog(ref, 0.073*np.sqrt(0.02/ref), '--', color='gray', alpha=0.6,
          label=r'白噪声参考 $\propto\tau^{-1/2}$')
ax.set_xlabel(r'平均时间 $\tau$ (s)', fontsize=13)
ax.set_ylabel(r'Allan 偏差 $\sigma_A(\tau)$ (pT)', fontsize=13)
ax.set_title('消磁前后 SERF 剩磁长漂 Allan Deviation 对比', fontsize=14)
ax.grid(True, which='both', ls=':', alpha=0.5)
ax.legend(loc='upper left', fontsize=11)

rows = []
for k, r in R.items():
    rows.append(f"{k}:  {r['S_white']*1000:4.0f} fT/√Hz   τ*={r['tau_min']:5.2f}s   "
                f"min={r['adev_min']:5.3f} pT   漂移{r['drift']/r['T']*3600:+5.0f} pT/h   尖峰{len(r['events'])}个")
tbl = "白噪声灵敏度 | 最优τ* | 最小ADEV | 漂移率 | 尖峰数\n" + "\n".join(rows)
ax.text(0.98, 0.28, tbl, transform=ax.transAxes, ha='right', va='top', fontsize=9.5,
        bbox=dict(boxstyle='round', fc='lightyellow', ec='gray', alpha=0.9))
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "Comparison_Allan.png", dpi=200)
print("图已保存: Comparison_Allan.png")
