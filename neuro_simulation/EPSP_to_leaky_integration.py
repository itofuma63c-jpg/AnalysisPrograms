# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from dataclasses import dataclass
from pathlib import Path

# =========================
# 1) AP列 → 半ガウシアン畳み込みで EPSP様 v_e を作る
#    （CSVの0/1スパイク列を使用）
# =========================
# 時間設定（10秒を5 ms刻み = 0.005 s）
T_sec = 10
dt_sec = 0.005
n_steps = int(T_sec / dt_sec)

csv_path = Path(r"G:\AnalysisPrograms\neuro_simulation\10sec_APs.csv")
try:
    df = pd.read_csv(csv_path)
except Exception:
    df = pd.read_csv(csv_path, sep=";")

arr = df.to_numpy()

# 列が複数ある場合はOR（同時発火があれば1）にして1列へ
if arr.ndim == 2 and arr.shape[1] > 1:
    APs = (arr.sum(axis=1) > 0).astype(np.int32)
else:
    APs = arr.squeeze().astype(np.int32)

# 長さをシミュレーション長に合わせる
if APs.shape[0] > n_steps:
    APs = APs[:n_steps]
elif APs.shape[0] < n_steps:
    APs = np.pad(APs, (0, n_steps - APs.shape[0]), mode="constant")

# 半ガウシアンカーネル（因果: t>=0 のみ）
sigma_sec = 0.1  # 例: 20 ms
t_kernel = np.arange(0, 5 * sigma_sec, dt_sec)
kernel = np.exp(-(t_kernel**2) / (2 * sigma_sec**2))

# 面積1に正規化してから振幅を決める
area = kernel.sum() * dt_sec
kernel = kernel / kernel.max()
amp = 50  # EPSPスケール（mV相当としてLIFに加える）
kernel = amp * kernel

# 畳み込み（因果的に先頭 n_steps を使用）
v_e = np.convolve(APs, kernel, mode="full")[:n_steps].astype(np.float32)

# =========================
# 2) LIF（リーク付き積分器）で v_e を入力として10秒シミュレーション
#    単位を ms 系に合わせる（dt = 5 ms）
# =========================
@dataclass
class LIFParameter:
    t_ref: float = 10.0     # 不応期 [ms]
    t_cm : float = 1000.0    # 膜時定数 [ms]
    v_rest: float = -70.0  # 静止膜電位 [mV]
    v_reset: float = -65.0 # リセット電位 [mV]
    v_thr: float = -50.0   # 閾値 [mV]
    v_peak: float = 30.0   # 発火表示用ピーク [mV]

class LIF:
    def __init__(self, N=1, dtype=np.float32, param: LIFParameter=None):
        self.param = param if param is not None else LIFParameter()
        self.N = int(N)
        self.v = np.full(self.N, self.param.v_reset, dtype=dtype)
        self.v_show = self.v.copy()
        self.fire = np.zeros(self.N, dtype=bool)
        self.t_last = np.zeros(self.N, dtype=dtype)  # 最後に発火した時刻[ms]
        self.t_count = 0  # ステップカウンタ

    def update(self, v_e_row, dt_ms: float):
        """
        v_e_row: shape = (N,) の入力（mV相当の加算項）
        dt_ms:   タイムステップ [ms]
        """
        p = self.param
        t_now = dt_ms * self.t_count

        for i in range(self.N):
            # 不応期: 発火直後 t_ref ms は固定
            if t_now < self.t_last[i] + p.t_ref:
                self.fire[i] = False
                self.v_show[i] = self.v[i]
                continue  # 積分をスキップ

            # リーク付き積分: dv/dt = (-(v - v_rest) + v_e) / t_cm
            ve_i = float(v_e_row[i])  # 入力（mV相当）
            self.v[i] += dt_ms * ( (-(self.v[i] - p.v_rest) + ve_i) / p.t_cm )

            # 閾値判定
            if self.v[i] >= p.v_thr:
                self.fire[i] = True
                self.v_show[i] = p.v_peak  # 表示用ピーク
                self.v[i] = p.v_reset      # リセット
                self.t_last[i] = t_now
            else:
                self.fire[i] = False
                self.v_show[i] = self.v[i]

        # ステップカウンタはステップごとに1回だけ進める
        self.t_count += 1

# ===== シミュレーション設定 =====
T_ms = int(T_sec * 1000)  # 10000 ms
dt_ms = int(dt_sec * 1000)  # 5 ms
all_steps = int(T_ms / dt_ms)
N = 1

# 入力を形 (steps, N) に
v_e_mat = np.repeat(v_e[:, None], N, axis=1)

neurons = LIF(N=N, dtype=np.float32)
varr = np.zeros((all_steps, N), dtype=np.float32)
spk = np.zeros((all_steps, N), dtype=bool)

for i in range(all_steps):
    neurons.update(v_e_mat[i, :], dt_ms)
    varr[i, :] = neurons.v_show
    spk[i, :] = neurons.fire

t_ms = np.arange(all_steps, dtype=np.float32) * dt_ms
# =========================
# 3) プロット (AP, EPSP, Membrane V)  ※ stem 版（互換性あり）
# =========================
plt.figure(figsize=(9, 7))

# 1) AP spike train (stem plot)
ax1 = plt.subplot(3, 1, 1)
markerline, stemlines, baseline = ax1.stem(t_ms, APs[:all_steps])  # ← ここでOK
plt.setp(markerline, marker='o', markersize=4, color='k')
plt.setp(stemlines, linewidth=1.2, color='k')
plt.setp(baseline, visible=False)
ax1.set_ylabel("AP")
ax1.set_ylim(-0.2, 1.2)
ax1.set_title("AP → EPSP → LIF Membrane Potential")

# 2) EPSP waveform
ax2 = plt.subplot(3, 1, 2, sharex=ax1)
ax2.plot(t_ms, v_e[:all_steps], color='tab:blue', linewidth=1.5)
ax2.set_ylabel("EPSP\n(mV eq.)")

# 3) Membrane potential
ax3 = plt.subplot(3, 1, 3, sharex=ax1)
ax3.plot(t_ms, varr[:, 0], color='tab:red', linewidth=1.5)
ax3.set_ylabel("V (mV)")
ax3.set_xlabel("Time (ms)")

plt.tight_layout()
plt.show()

