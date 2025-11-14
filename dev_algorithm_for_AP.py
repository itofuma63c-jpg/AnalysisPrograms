# -*- coding: utf-8 -*-
"""
Created on Thu Feb  6 17:59:56 2025

@author: Shinya-XPS310
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
import tkinter as tk
from tkinter import filedialog
import pandas as pd 
from icecream import ic

"""データの読み込みと前処理"""
root = tk.Tk()
root.withdraw()

file_path = r'E:/FS_ASAP/test_data_for_algorithm_development.csv'

data = pd.read_csv(file_path)
time = data.iloc[:, 0].values
signals = - (data.iloc[:, 1:].values)
smoothed_signals = savgol_filter(signals, window_length=7, polyorder=3, axis=0)
"""平滑化の例"""

plt.figure(figsize=(10, 5))
plt.plot(time, signals, label='Noisy Signal', marker='o', linestyle='--', markersize=4)
plt.plot(time, smoothed_signals, label='Smoothed Signal', linewidth=2)
plt.xlabel('Time')
plt.ylabel('Signal Amplitude')
plt.title('Savitzky–Golay Filtering Example')
plt.legend()
plt.show()


"""活動電位の候補検出"""
signal = smoothed_signals[:, 0]
dt = np.diff(time)
diff_signal =  np.diff(signal) / dt  #1秒間あたりの変化量に変換

# 差分の大きさがある閾値を超えた箇所を候補とする
threshold = np.percentile(diff_signal, 92)  # 例として上位1%を閾値に
candidate_indices = np.where(diff_signal > threshold)[0]

# 重複（同一のスパイクが複数回検出される）の除去（近傍のインデックスを統合）
mean_dt = np.mean(dt)
min_interval = int(0.02 / mean_dt)  # 例: 40ms 間隔（活動電位の最小期間）
spike_peaks = []
last_index = -min_interval
for idx in candidate_indices:
    if idx - last_index >= min_interval:
        spike_peaks.append(idx)
        last_index = idx

plt.figure(figsize=(10, 4))
plt.plot(time, signal, label='Smoothed Signal')
plt.scatter(time[spike_peaks], signal[spike_peaks], color='red', label='Detected Peak Starts')
plt.xlabel('Time (s)')
plt.ylabel('Fluorescence Intensity')
plt.legend()
plt.show()

"""活動電位候補の波形抽出"""
# 切り出しウィンドウの長さ後 50ms、
pre_window = int(0.025 / mean_dt)
post_window = int(0.05 / mean_dt)


waveforms = []
waveform_times = []
for peak in spike_peaks:
    start = max(peak - pre_window, 0)
    end = min(peak + post_window, len(signal))
    waveforms.append(signal[start:end])
    waveform_times.append(time[start:end])
 
    
    
"""特徴量抽出"""
def extract_features(waveform, time_segment):
    # ベースラインとしてイベント開始直前の平均値を使用（十分な前ウィンドウがある場合）
    baseline = np.mean(waveform[:pre_window])  # 例: 最初の数点の平均
    # ピークの検出
    peak_idx = np.argmax(waveform)
    peak_value = waveform[peak_idx]
    amplitude = peak_value - baseline
    time_to_peak = time_segment[peak_idx] - time_segment[0]
    
    # 半減期の推定：ピーク値の半分に近づく時点を探す（ピーク以降）
    half_value = baseline + amplitude / 2
    # 例: ピーク以降で初めて値が half_value 以下になる点を探す
    decay_idx = None
    for i in range(peak_idx, len(waveform)):
        if waveform[i] < half_value:
            decay_idx = i
            break
    if decay_idx is not None:
        decay_time = time_segment[decay_idx] - time_segment[peak_idx]
    else:
        decay_time = np.nan  # 減衰が不明な場合
    return amplitude, time_to_peak, decay_time

features = []
for wf, t_seg in zip(waveforms, waveform_times):
    feat = extract_features(wf, t_seg)
    features.append(feat)


features = np.array(features)
ic(features)
print("Extracted features shape:", features.shape)

