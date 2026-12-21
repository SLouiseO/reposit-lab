# -*- coding: utf-8 -*-
"""
SERF 剩磁长漂数据 Allan Deviation 分析
数据: 700 s, 200 Hz, 单位 pT, 磁屏蔽内剩磁测量
方法: 重叠式 Allan 偏差 (Overlapping Allan Deviation), 利用累积和快速计算
"""
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
REPO_DIR = PROJECT_DIR.parent
DATA_DIR = REPO_DIR / "remanance" / "data" / "drift"
OUTPUT_DIR = PROJECT_DIR / "pics"
FONT_PATH = SCRIPT_DIR / ".fonts" / "NotoSansCJKsc-Regular.ttf"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------- 1. 读取数据 ----------------
file_path = DATA_DIR / "drift1.txt"
data = np.loadtxt(file_path, skiprows=1)          # 跳过第一行表头
fs = 200.0                                         # 采样率 Hz
tau0 = 1.0 / fs
N = len(data)
T_total = N * tau0
t = np.arange(N) * tau0

print(f"总点数 N = {N}, 总时长 T = {T_total:.1f} s")
print(f"均值 = {np.mean(data):.3f} pT, 标准差 = {np.std(data):.3f} pT")
print(f"漂移量 = {data[-1] - data[0]:.2f} pT ({T_total:.0f} s 内)")

# ---------------- 2. 重叠式 Allan 偏差（累积和法） ----------------
# 原理: sigma_A^2(tau) = 1/(2 m^2 (N-2m+1)) * sum_k (S[k+2m] - 2S[k+m] + S[k])^2
#       其中 tau = m*tau0, S 为数据的累积和
def overlapping_adev(x, fs, m_list):
    N = len(x)
    S = np.concatenate(([0.0], np.cumsum(x)))      # 累积和, 长度 N+1
    taus, adev = [], []
    for m in m_list:
        if 2 * m >= N:
            continue
        # 相邻两个长度为 m 的块均值之差, 用二阶差分表示
        d = S[2*m : N+1] - 2.0 * S[m : N+1-m] + S[0 : N+1-2*m]
        adev.append(np.sqrt(np.sum(d**2) / (2.0 * m**2 * (N - 2*m + 1))))
        taus.append(m / fs)
    return np.array(taus), np.array(adev)

# 平均时间: 0.5 倍频程间隔, 从 tau0 到 T/8 (大 tau 端统计量仍充足)
m_list = np.unique(np.round(2.0 ** np.arange(0, np.log2(N // 8), 0.5)).astype(int))
taus, adev = overlapping_adev(data, fs, m_list)

# 对数坐标下的局部斜率 -> 判断噪声类型
slopes = np.gradient(np.log(adev), np.log(taus))

# ---------------- 3. 关键特征点 ----------------
i_min = int(np.argmin(adev))                        # 拐点: Allan 偏差最小值 = 最佳平均时间
tau_min, adev_min = taus[i_min], adev[i_min]

# 白噪声区: 最小值点之前、斜率最接近 -1/2 的点
cand = np.arange(0, max(i_min, 1))
i_white = int(cand[np.argmin(np.abs(slopes[cand] + 0.5))])
# 随机游走/漂移区: 最小值点之后、斜率最接近 +1/2 的点
cand = np.arange(i_min, len(slopes))
i_rw = int(cand[np.argmin(np.abs(slopes[cand] - 0.5))]) if len(cand) else i_min
# 闪烁噪声区(若存在): 斜率最接近 0 的点
i_flick = int(np.argmin(np.abs(slopes)))

# 白噪声等效灵敏度: 白频率噪声下 sigma_A(tau) = S_y^{1/2} / sqrt(2*tau)
S_white = adev[i_white] * np.sqrt(2 * taus[i_white])   # 单位 pT/sqrt(Hz)

print("\n[关键特征]")
print(f"白噪声区:      tau = {taus[i_white]:.4f} s,  adev = {adev[i_white]:.3f} pT,  斜率 = {slopes[i_white]:+.2f}")
print(f"  -> 等效白噪声灵敏度 ≈ {S_white*1000:.1f} fT/√Hz")
if i_flick != i_white and i_flick != i_rw:
    print(f"闪烁区:        tau = {taus[i_flick]:.4f} s,  adev = {adev[i_flick]:.3f} pT,  斜率 = {slopes[i_flick]:+.2f}")
print(f"随机游走区:    tau = {taus[i_rw]:.4f} s,  adev = {adev[i_rw]:.3f} pT,  斜率 = {slopes[i_rw]:+.2f}")
print(f"最优平均时间 tau* = {tau_min:.3f} s,  最小 Allan 偏差 = {adev_min:.3f} pT")

# ---------------- 4. 绘图 ----------------
from matplotlib import font_manager
font_manager.fontManager.addfont(str(FONT_PATH))
plt.rcParams['font.sans-serif'] = ['Noto Sans CJK SC', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

fig, (ax0, ax) = plt.subplots(2, 1, figsize=(10, 10), height_ratios=[1, 1.6])

# --- 上图: 原始长漂时序 ---
ax0.plot(t, data, lw=0.6, color='#1f77b4')
ax0.set_xlabel('时间 (s)')
ax0.set_ylabel('剩磁 (pT)')
ax0.set_title('SERF 剩磁长漂原始数据（磁屏蔽内, 700 s, 200 Hz）')
ax0.grid(True, ls=':', alpha=0.5)
drift = data[-1] - data[0]
ax0.text(0.02, 0.05, f'700 s 内漂移 {drift:.1f} pT（约 {drift/T_total*3600:.0f} pT/h）',
         transform=ax0.transAxes, fontsize=10,
         bbox=dict(boxstyle='round', fc='lightyellow', ec='gray', alpha=0.9))

# --- 下图: Allan Deviation ---
ax.loglog(taus, adev, 'o-', color='#1f77b4', lw=1.5, ms=4, label='重叠式 Allan 偏差')

# 白噪声 -1/2 参考线
ref = np.array([taus[0], taus[-1]])
ax.loglog(ref, adev[i_white] * np.sqrt(taus[i_white] / ref), '--',
          color='green', alpha=0.7, label=r'白噪声参考线 $\propto \tau^{-1/2}$')
# 随机游走 +1/2 参考线（经过随机游走区参考点）
ax.loglog(ref, adev[i_rw] * np.sqrt(ref / taus[i_rw]), '--',
          color='purple', alpha=0.7, label=r'随机游走参考线 $\propto \tau^{+1/2}$')

# 拐点 1: Allan 最小值 = 最佳平均时间
ax.plot(tau_min, adev_min, 'r*', ms=18, zorder=5)
ax.annotate(f'拐点（最优平均时间）\n$\\tau^*$ = {tau_min:.1f} s,  $\\sigma_A$ = {adev_min:.3f} pT',
            xy=(tau_min, adev_min), xytext=(tau_min*6, adev_min*0.35),
            arrowprops=dict(arrowstyle='->', color='red'), color='red', fontsize=11)

# 拐点 2: 白噪声区
ax.plot(taus[i_white], adev[i_white], 's', ms=9, color='green', zorder=5)
ax.annotate(f'白噪声区（斜率≈-1/2）\n$\\tau$={taus[i_white]:.4f} s, $\\sigma_A$={adev[i_white]:.3f} pT\n'
            f'等效灵敏度 ≈ {S_white*1000:.0f} fT/√Hz',
            xy=(taus[i_white], adev[i_white]), xytext=(taus[i_white]*4, adev[i_white]*6),
            arrowprops=dict(arrowstyle='->', color='green'), color='green', fontsize=9.5)

# 拐点 3: 随机游走/漂移区
ax.plot(taus[i_rw], adev[i_rw], 's', ms=9, color='purple', zorder=5)
ax.annotate(f'随机游走/漂移区（斜率≈+1/2）\n$\\tau$={taus[i_rw]:.1f} s, $\\sigma_A$={adev[i_rw]:.3f} pT',
            xy=(taus[i_rw], adev[i_rw]), xytext=(taus[i_rw]*0.08, adev[i_rw]*3),
            arrowprops=dict(arrowstyle='->', color='purple'), color='purple', fontsize=9.5)

ax.set_xlabel(r'平均时间 $\tau$ (s)', fontsize=13)
ax.set_ylabel(r'Allan 偏差 $\sigma_A(\tau)$ (pT)', fontsize=13)
ax.set_title('Allan Deviation（对数-对数坐标）', fontsize=14)
ax.grid(True, which='both', ls=':', alpha=0.5)
ax.legend(loc='upper left', fontsize=10)

summary = (f"最优平均时间 τ* ≈ {tau_min:.1f} s\n"
           f"最小 Allan 偏差 ≈ {adev_min:.3f} pT\n"
           f"白噪声等效灵敏度 ≈ {S_white*1000:.0f} fT/√Hz")
ax.text(0.97, 0.72, summary, transform=ax.transAxes, ha='right', va='top',
        fontsize=10, bbox=dict(boxstyle='round', fc='lightyellow', ec='gray', alpha=0.9))

plt.tight_layout()
out_png = OUTPUT_DIR / "Allan_Deviation.png"
plt.savefig(out_png, dpi=200)
print(f"\n图已保存: {out_png}")
