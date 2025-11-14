# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ----------------------------
# パラメータ
# ----------------------------
T = 10.0          # 総時間 [s]
dt = 0.005        # サンプリング間隔 [s]
n_steps = int(T/dt)
sigma = 0.1     # 半ガウシアンの標準偏差 [s]
amp = 1.0         # EPSPの振幅スケール

# ----------------------------
# CSV読み込み（ここを常に使う）
# CSVは「時系列が1列 or 複数列の0/1データ」を想定
# ----------------------------
csv_path = Path(r"G:\AnalysisPrograms\neuro_simulation\10sec_APs.csv")

try:
    df = pd.read_csv(csv_path)
except:
    df = pd.read_csv(csv_path, sep=";")

arr = df.to_numpy()

# もし複数列なら同時発火があったら1にする（OR）
# 必要に応じて sum(axis=1) にして加算型にもできる
if arr.ndim == 2 and arr.shape[1] > 1:
    APs = (arr.sum(axis=1) > 0).astype(int)
else:
    APs = arr.squeeze().astype(int)

# 長さ調整
if APs.shape[0] > n_steps:
    APs = APs[:n_steps]
elif APs.shape[0] < n_steps:
    pad = np.zeros(n_steps - APs.shape[0], dtype=int)
    APs = np.concatenate([APs, pad], axis=0)

# ----------------------------
# 半ガウシアンカーネル（因果カーネル）
# ----------------------------
t_kernel = np.arange(0, 5*sigma, dt)
kernel = np.exp(-(t_kernel**2) / (2*sigma**2))
area = kernel.sum() * dt
kernel /= area
kernel *= amp

# ----------------------------
# 畳み込み
# ----------------------------
epsp_like = np.convolve(APs, kernel, mode="full")[:n_steps]

# ----------------------------
# プロット
# ----------------------------
time = np.arange(n_steps) * dt

fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

ax[0].plot(time, APs, lw=1)
ax[0].set_ylabel("AP (0/1)")
ax[0].set_title("AP train and EPSP-like waveform")

ax[1].plot(time, epsp_like, lw=1.5)
ax[1].set_xlabel("Time [s]")
ax[1].set_ylabel("EPSP-like amplitude")

plt.tight_layout()
plt.show()

# %%
