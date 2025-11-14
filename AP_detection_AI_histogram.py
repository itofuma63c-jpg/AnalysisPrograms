# -*- coding: utf-8 -*-
"""
Created on Thu Feb  6 17:45:59 2025

@author: Shinya-XPS310
"""

import pandas as pd 
import tkinter as tk
from tkinter import filedialog
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from icecream import ic


"""データの読み込みと前処理"""
root = tk.Tk()
root.withdraw()
window_size = 500

#file_path = r"E:\FS_ASAP\test_data_for_algorithm_development.csv"
file_path = filedialog.askopenfilename()
data = pd.read_csv(file_path)
time = data.iloc[window_size:, 0].values
signals = - (data.iloc[window_size:, 1:].values)



"""活動電位の候補検出"""
signal = signals[:, 0]
dt = np.diff(time)
diff_signal =  np.diff(signal) / dt  #1秒間あたりの変化量に変換

# 差分の大きさがある閾値を超えた箇所を候補とする
threshold = np.percentile(diff_signal, 99)  # 例として上位5%を閾値に
candidate_indices = np.where(diff_signal > threshold)[0]

# 重複（同一のスパイクが複数回検出される）の除去（近傍のインデックスを統合）
mean_dt = np.mean(dt)
min_interval = int(0.010 / mean_dt)  # 例: 40ms 間隔（活動電位の最小期間）
spike_peak_candidates = []
last_index = -min_interval
for idx in candidate_indices:
    if idx - last_index >= min_interval:
        spike_peak_candidates.append(idx)
        last_index = idx
        

"""活動電位候補の波形抽出(peak index基準)"""
# 切り出しウィンドウの長さ後 50ms、
pre_window = 15
post_window = 20

waveforms = []
waveform_times = []
peak_indices = set()

max_iterations = 10  # 無限ループ防止用

for can in spike_peak_candidates:
    start = max(can - pre_window, 0)
    end = min(can + post_window, len(signal) - 1)
    segment = signal[start:end]
    peak_idx_local = np.argmax(segment)
    peak_idx = start + peak_idx_local

    iteration = 0
    while iteration < max_iterations:
        START = max(peak_idx - pre_window, 0)
        END = min(peak_idx + post_window, len(signal) - 1)
        SEGMENT = signal[START:END]
        updated_peak_idx = START + np.argmax(SEGMENT)

        if peak_idx == updated_peak_idx:  # 収束したら抜ける
            break

        peak_idx = updated_peak_idx
        iteration += 1  # ループカウンタを増やす

    if peak_idx not in peak_indices:
        peak_indices.add(peak_idx)
        waveforms.append(signal[START:END])
        waveform_times.append(time[START:END])
        
  
        
def compute_baseline_from_pre_data(pre_data):
    # pre_dataを昇順にソート
    sorted_data = np.sort(pre_data)
    if len(sorted_data) < 4:
        raise ValueError("baseline算出には4点以上のデータが必要です")
    
    best_var = np.inf
    best_group = None
    
    # ソート済みデータの連続する4点のグループで分散が最小となる組み合わせを探索
    for i in range(len(sorted_data) - 3):
        group = sorted_data[i:i+4]
        variance = np.var(group)
        if variance < best_var:
            best_var = variance
            best_group = group
    
    return np.mean(best_group)

def extract_features(waveform, time_segment):
    # waveformの先頭pre_window分をbaseline計算用データとする
    pre_data = waveform[:pre_window]
    baseline = compute_baseline_from_pre_data(pre_data)
    
    # ピークの検出
    peak_idx = np.argmax(waveform)
    peak_value = waveform[peak_idx]
    amplitude = - (peak_value - baseline) / baseline
    
    # 半値の計算
    half_value = baseline + amplitude / 2
    
    # 上昇区間で初めてhalf_valueに到達する点を検出
    rise_idx = np.searchsorted(waveform[:peak_idx], half_value, side='right')
    time_to_peak = time_segment[peak_idx] - time_segment[rise_idx] if rise_idx < peak_idx else np.nan
    
    # 下降区間でhalf_valueに再び到達する点を検出
    decay_idx = np.searchsorted(waveform[peak_idx:], half_value, side='left') + peak_idx
    decay_time = time_segment[decay_idx] - time_segment[peak_idx] if decay_idx < len(waveform) else np.nan
    
    # 半値幅 (FWHM) の計算
    fwhm = time_segment[decay_idx] - time_segment[rise_idx] if (rise_idx < peak_idx and decay_idx < len(waveform)) else np.nan
    
    return amplitude, time_to_peak, decay_time, fwhm


# ---------------------------
# 特徴量抽出
features = np.array([
    extract_features(wf, t_seg) 
    for wf, t_seg in zip(waveforms, waveform_times)
])
amplitudes = features[:, 0]

# 上位10%の閾値を計算（90パーセンタイル）
upper_limit = 10
threshold = np.percentile(amplitudes, 100-upper_limit)

# ---------------------------
# amplitudeのヒストグラム（上位%を赤く表示）
plt.figure(figsize=(8, 6))
# 下位90%のデータ
plt.hist(amplitudes[amplitudes <= threshold], bins=50, color='skyblue', edgecolor='black', alpha=0.7, label=f'<= {100-upper_limit}th percentile')
# 上位10%のデータ
plt.hist(amplitudes[amplitudes > threshold], bins=50, color='red', edgecolor='black', alpha=0.7, label=f'Top {upper_limit}%')
plt.xlabel('Amplitude')
plt.ylabel('Frequency')
plt.title('Amplitude Histogram')
plt.legend()
plt.show()

# ---------------------------
# 上位10%のamplitudeに該当するwaveformのみをプロットし、平均波形も重ねて表示

# 上位10%のインデックスを抽出
top_indices = np.where(amplitudes > threshold)[0]

# 上位10%に該当するwaveformを格納するリスト
top_waveforms = []

plt.figure(figsize=(5, 8))
for idx in top_indices:
    waveform = waveforms[idx]
    time_segment = waveform_times[idx]
    top_waveforms.append(waveform)
    # 各waveformを赤色でプロット（時間軸は0からの相対時間）
    plt.plot(time_segment - time_segment[0], waveform, alpha=0.7, color='red')

# 上位10%のwaveformが全て同じサンプル数である前提で、平均波形を計算
top_waveforms = np.array(top_waveforms)
avg_waveform = np.mean(top_waveforms, axis=0)

# 共通の時間軸として、最初のwaveformの時間軸を使用（全waveformが同じ長さの場合）
lengths = [len(wf) for wf in waveforms]
max_len = max(lengths)
common_time = np.linspace(0, max_len * mean_dt, max_len)

# 平均波形を黒色で太めのラインでプロット
plt.plot(common_time, avg_waveform, color='black', linewidth=2, label='Average waveform')

plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
plt.title(f"Waveforms with Top {upper_limit}% Amplitude (Time-Aligned)")
plt.legend()
plt.grid(True)
plt.show()

# ---------------------------
ttps = features[:, 0]

# 上位10%の閾値を計算（90パーセンタイル）
upper_limit = 10
threshold = np.percentile(ttps, 100-upper_limit)

# ---------------------------
# amplitudeのヒストグラム（上位%を赤く表示）
plt.figure(figsize=(8, 6))
# 下位90%のデータ
#plt.hist(ttps[ttps <= threshold], bins=50, color='skyblue', edgecolor='black', alpha=0.7, label=f'<= {100-upper_limit}th percentile')
# 上位10%のデータ
plt.hist(ttps[amplitudes > ttps], bins=50, color='red', edgecolor='black', alpha=0.7, label=f'Top {upper_limit}%')
plt.xlabel('Time to Peak')
plt.ylabel('Frequency')
plt.title('Time to Peak Histogram')
plt.legend()
plt.show()

# ---------------------------
# featuresの3要素について任意の2つを軸にした散布図の作成

# 散布図1: Amplitude vs Rise Rate
plt.figure(figsize=(8, 6))
plt.scatter(features[:, 0], features[:, 1], alpha=0.7, color='blue', edgecolor='black')
plt.xlabel("Amplitude")
plt.ylabel("Rise Rate")
plt.title("Scatter Plot: Amplitude vs Rise Rate")
plt.grid(True)
plt.show()

# 散布図2: Amplitude vs Fall Rate
plt.figure(figsize=(8, 6))
plt.scatter(features[:, 0], features[:, 2], alpha=0.7, color='green', edgecolor='black')
plt.xlabel("Amplitude")
plt.ylabel("Fall Rate")
plt.title("Scatter Plot: Amplitude vs Fall Rate")
plt.grid(True)
plt.show()

# 散布図3: Rise Rate vs Fall Rate
plt.figure(figsize=(8, 6))
plt.scatter(features[:, 1], features[:, 2], alpha=0.7, color='purple', edgecolor='black')
plt.xlabel("Rise Rate")
plt.ylabel("Fall Rate")
plt.title("Scatter Plot: Rise Rate vs Fall Rate")
plt.grid(True)
plt.show()
