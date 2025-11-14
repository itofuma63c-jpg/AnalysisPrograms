# %%
# 逐次処理で「AP → 半ガウシアンEPSP → LIF更新」を行うデモ
# 10秒, 5 ms刻み。CSV内の0/1(複数ROI列OK)をフレームごとに読み出して処理。

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from dataclasses import dataclass
from pathlib import Path
from collections import deque

# =========================
# 基本設定
# =========================
csv_path = Path(r"G:\AnalysisPrograms\neuro_simulation\10sec_APs.csv")

T_sec = 10.0           # 総時間 [s]
dt_sec = 0.005         # サンプリング間隔 [s] = 5 ms
dt_ms  = int(dt_sec*1000)
n_steps = int(T_sec / dt_sec)

# =========================
# パラメータクラス定義
# =========================
@dataclass
class EPSPParameter:
    sigma_sec: float = 0.25 # 半ガウシアンのσ [s] (例: 50 ms)
    amp: float = 10.0         # EPSPスケール（mV等価）
    combine: str = "sum"     # 複数ROIのまとめ方: "sum" or "or"

@dataclass
class LIFParameter:
    t_ref: float = 10.0     # 不応期 [ms]
    t_cm : float = 100.0    # 膜時定数 [ms]
    v_rest: float = -70.0  # 静止膜電位 [mV]
    v_reset: float = -65.0 # リセット電位 [mV]
    v_thr: float = -40.0   # 閾値 [mV]
    v_peak: float = 30.0   # 発火表示用ピーク [mV]

# =========================
# CSV読込（0/1の時系列。複数列=複数ROI想定）
# =========================
try:
    df = pd.read_csv(csv_path)
except FileNotFoundError:
    raise FileNotFoundError(f"CSV file not found: {csv_path}")
except Exception:
    try:
        df = pd.read_csv(csv_path, sep=":")
    except Exception as e:
        raise ValueError(f"Failed to read CSV file: {e}")

arr = df.to_numpy()
if arr.size == 0:
    raise ValueError("CSV file is empty or contains no valid data")
if arr.ndim == 1:
    arr = arr[:, None] #(n_steps, 1)の行列にする
arr = (arr > 0).astype(np.int8)

# シミュレーション長に合わせる（不足は0埋め、超過は切り捨て）
data_num = arr.shape[0]
if data_num < n_steps:
    pad = np.zeros((n_steps-data_num, arr.shape[1]), dtype=np.int8)
    APs_mat = np.vstack([arr, pad])
else:
    APs_mat = arr[:n_steps]

n_roi = APs_mat.shape[1]
APs = APs_mat.sum(axis=1).astype(np.int8) #すべての細胞の発火をまとめる

# =========================
# EPSPパラメータと半ガウシアン（因果）カーネルを用意（オンライン用のFIR）
# =========================
epsp_param = EPSPParameter()

t_kernel = np.arange(0, 5*epsp_param.sigma_sec, dt_sec) #カーネル分の要素数の配列用意
kernel = np.exp(-(t_kernel ** 2 ) / ( 2 * epsp_param.sigma_sec ** 2 ))

kernel_max = kernel.max()
if kernel_max > 0:
    kernel = kernel / kernel_max
kernel = epsp_param.amp * kernel

#v_e = np.convolve(APs, kernel, mode='full')[:n_steps]

class LIF:
    def __init__(self, param: LIFParameter=None):
        self.param = param if param is not None else LIFParameter()
        self.v = np.float32(self.param.v_reset)
        self.v_show = np.float32(self.v)
        self.fire = False
        self.t_last = np.float32(0.0)  # [ms]
        self.t_count = 0               # ステップカウンタ

    def update(self, v_e_scalar: float, dt_ms: float):
        p = self.param
        t_now = dt_ms * self.t_count

        # 不応期中は固定（積分スキップ）
        if t_now < self.t_last + p.t_ref:
            self.fire = False
            self.v_show = self.v
            self.t_count += 1
            return

        # dv/dt = (-(v - v_rest) + v_e) / t_cm
        self.v += dt_ms * ( (-(self.v - p.v_rest) + v_e_scalar) / p.t_cm )

        if self.v >= p.v_thr:
            self.fire = True
            self.v_show = p.v_peak
            self.v = p.v_reset
            self.t_last = t_now
        else:
            self.fire = False
            self.v_show = self.v

        self.t_count += 1

# =========================
# 逐次処理ループ
# =========================
lif = LIF()


time_ms = np.arange(n_steps) * dt_ms
ap_scalar_series = np.zeros(n_steps, dtype=np.int8)  # 可視化用（結合AP）
v_e_series = np.zeros(n_steps, dtype=np.float32)
v_series = np.zeros(n_steps, dtype=np.float32)
L = kernel.size
# オンライン計算用のリングバッファ（最新を左端に積む方式）
# バッファは「最新サンプルが index=0」に来るようにして kernel と内積
ap_buffer = deque([0.0]*L, maxlen=L)

for i in range(n_steps):
    ap_row = APs_mat[i] #iステップにおけるAPの配列
    ap_scalar = int(ap_row.sum())

    ap_buffer.appendleft(ap_scalar)
    v_e_t = float(np.dot(np.fromiter(ap_buffer, dtype=np.float32), kernel)) #現在時刻の入力電位を逐次計算

    lif.update(v_e_t, dt_ms)

    ap_scalar_series[i] = ap_scalar
    v_e_series[i] = v_e_t
    v_series[i] = lif.v_show

plt.figure(figsize=(9, 7))
    
# 1) AP (stem)
ax1 = plt.subplot(3, 1, 1)
markerline, stemlines, baseline = ax1.stem(time_ms, ap_scalar_series)
plt.setp(markerline, marker='o', markersize=3, color='k')
plt.setp(stemlines, linewidth=1.0, color='k')
plt.setp(baseline, visible=False)
ax1.set_ylabel("AP")
ax1.set_ylim(-0.2, max(1.2, ap_scalar_series.max()+0.2))
ax1.set_title("Online: AP → half-Gaussian EPSP → LIF (dt = 5 ms, T = 10 s)")

# 2) EPSP
ax2 = plt.subplot(3, 1, 2, sharex=ax1)
ax2.plot(time_ms, v_e_series, linewidth=1.4)
ax2.set_ylabel("EPSP (mV eq.)")

# 3) Membrane V
ax3 = plt.subplot(3, 1, 3, sharex=ax1)
ax3.plot(time_ms, v_series, linewidth=1.4)
ax3.set_ylabel("V (mV)")
ax3.set_xlabel("Time (ms)")

plt.tight_layout()
plt.show()





# %%
