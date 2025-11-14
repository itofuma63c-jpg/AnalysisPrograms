# -*- coding: utf-8 -*-
"""
Created on Fri Feb 14 15:46:17 2025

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
from sklearn.semi_supervised import LabelSpreading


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
threshold = np.percentile(diff_signal, 90)  # 例として上位5%を閾値に
candidate_indices = np.where(diff_signal > threshold)[0]

# 重複（同一のスパイクが複数回検出される）の除去（近傍のインデックスを統合）
mean_dt = np.mean(dt)
min_interval = 2  # 例: 40ms 間隔（活動電位の最小期間）
spike_peak_candidates = []
last_index = -min_interval
for idx in candidate_indices:
    if idx - last_index >= min_interval:
        spike_peak_candidates.append(idx)
        last_index = idx
        

"""活動電位候補の波形抽出(peak index基準)"""
# 切り出しウィンドウの長さ後 50ms、
pre_window = 30
post_window = 5

waveforms = []
waveform_times = []
peak_indices = set()

max_iterations = 10  # 無限ループ防止用
for can in spike_peak_candidates:
    # もしウィンドウがデータの範囲外になってしまう場合は、その候補をスキップ
    if can - pre_window < 0 or can + post_window >= len(signal):
        continue

    start = can - pre_window
    end = can + post_window
    segment = signal[start:end]
    peak_idx_local = np.argmax(segment)
    peak_idx = start + peak_idx_local

    iteration = 0
    while iteration < max_iterations:
        START = max(peak_idx - pre_window, 0)
        END = min(peak_idx + post_window, len(signal) - 1)
        # もしウィンドウが再計算で範囲外になる場合も、ここで同様のチェックを行うと良いでしょう
        if START < 0 or END >= len(signal):
            break
        
        SEGMENT = signal[START:END]
        updated_peak_idx = START + np.argmax(SEGMENT)

        if peak_idx == updated_peak_idx:
            break

        peak_idx = updated_peak_idx
        iteration += 1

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
    
    rise_rate_list = []
    fall_rate_list = []
    # 上がりの傾きを計算
    for i in range(1, 10):        
        pre_idx = peak_idx - i
        time_to_rise = time_segment[peak_idx] - time_segment[pre_idx]
        rise_width = waveform[peak_idx] - waveform[pre_idx]
        rise_rate_can = rise_width / time_to_rise
        rise_rate_list.append(rise_rate_can)
    rise_rate = max(rise_rate_list)
    
    for j in range(1, 5):
        post_idx = peak_idx + j
        time_to_fall = time_segment[post_idx] - time_segment[peak_idx]
        fall_width = waveform[post_idx] - waveform[peak_idx]
        fall_rate_can = fall_width / time_to_fall
        fall_rate_list.append(fall_rate_can)
    fall_rate = min(fall_rate_list)
    # 下がりの傾きを計算
    
 
    return amplitude, rise_rate, fall_rate

features = np.array([
    extract_features(wf, t_seg) 
    for wf, t_seg in zip(waveforms, waveform_times)
])


# --- 追加機能：特徴量に基づくラベリング ---
# 各波形ごとに (amplitude, rise_rate, fall_rate) を抽出
amplitude_values = features[:, 0]
rise_rate_values = features[:, 1]
fall_rate_values = features[:, 2]  # ここではfall_rateをdecay_rateとして利用

# 各特徴量の閾値を算出
amp_threshold = np.percentile(amplitude_values, 75)      # 上位25%の閾値
rise_threshold = np.percentile(rise_rate_values, 50)       # 上位50% 
decay_threshold = np.percentile(fall_rate_values, 90)      # 下位90%　下がりのスピードはほとんど無視することにした
ic(amp_threshold)
# ラベル配列の初期化（-1: 未ラベル）
labels = -np.ones(len(features), dtype=int)

# APと判定する条件： amplitude と rise_rate が上位10%、かつ fall_rate（decay_rate）が下位10%
for i, (amp, rise, fall) in enumerate(features):
    if amp >= amp_threshold and rise >= rise_threshold and fall <= decay_threshold:
        labels[i] = 1  # APありとラベリング

# 半教師あり学習に向け、対照例として明確な非AP例もラベル付け（例：amplitudeが中央値以下のもの）
median_amp = np.percentile(amplitude_values, 50)
for i, amp in enumerate(amplitude_values):
    if labels[i] == -1 and amp < median_amp:
        labels[i] = 0

# --- 既存の非APラベリング ---
# ラベルが未割当(-1)で、amplitudeが中央値未満のものを非AP(0)とする
median_amp = np.percentile(amplitude_values, 50)
for i, amp in enumerate(amplitude_values):
    if labels[i] == -1 and amp < median_amp:
        labels[i] = 0


# --- 半教師あり学習によるAP判定 ---
# ここでは、labels配列（AP:1、非AP:0、未ラベル: -1）を用いて、
# LabelSpreadingにより未ラベルのwaveformを判定します。

label_model = LabelSpreading(kernel='knn', n_neighbors=20, alpha=0.2)
label_model.fit(features, labels)
predicted_labels = label_model.transduction_

# 予測されたラベルの件数を表示（デバッグ用）
unique, counts = np.unique(predicted_labels, return_counts=True)
print("Predicted label counts:", dict(zip(unique, counts)))

## 例: プロットする時間範囲 (秒)
time_min = 0
time_max = 10

# 全ラベル（-1, 0, 1）を対象とする
unique_labels = sorted(set(labels))
# colormapの用意（ユニークなラベル数に合わせたカラーマップ）
colors = plt.cm.get_cmap('viridis', len(unique_labels))
# 各ラベルに対してインデックスを割り当てる辞書
label_to_index = {lab: idx for idx, lab in enumerate(unique_labels)}

plt.figure(figsize=(12, 6))
# --- 元の信号の描画 ---
# time のうち、[time_min, time_max] に属する部分だけ抽出
mask = (time >= time_min) & (time <= time_max)
plt.plot(time[mask], signal[mask], label="Original Signal", color='gray')

# --- 各イベントのwaveformの描画 ---
for idx, lab in enumerate(labels):
    current_times = waveform_times[idx]
    current_waveform = waveforms[idx]
    
    # 現在のイベントの時間軸に対して、指定範囲内のデータを抽出
    mask_event = (current_times >= time_min) & (current_times <= time_max)
    if np.sum(mask_event) == 0:
        # イベント全体が範囲外ならスキップ
        continue
    
    plt.plot(current_times[mask_event], current_waveform[mask_event],
             color=colors(label_to_index[lab]),
             alpha=0.7,
             label=f"Label {lab}" if f"Label {lab}" not in plt.gca().get_legend_handles_labels()[1] else None)
    
    # --- 各waveformのピーク点の描画 ---
    # イベント全体でのピークを計算
    local_peak_idx = np.argmax(current_waveform)
    peak_time = current_times[local_peak_idx]
    peak_value = current_waveform[local_peak_idx]
    
    # ピークが指定範囲内なら描画
    if time_min <= peak_time <= time_max:
        plt.plot(peak_time, peak_value, marker='o', markersize=8,
                 color=colors(label_to_index[lab]), markeredgecolor='k', linestyle='None')

plt.xlabel("Time (s)")
plt.ylabel("Signal")
plt.title("Original Signal with Overlaid Events and Peak Points")
plt.xlim([time_min, time_max])
plt.legend()
plt.grid(True)
plt.show()


def rasterplot(APs_data, file_name, threshold, window_size, roi_key, recording_minutes=5):
    # Parameters
    fps = 200  # Sampling rate (assumed based on previous information)
    upper_limit = 400 / fps  # pause mode threshold
    lower_limit = 50 / fps   # burst mode threshold
    offset = window_size  # Number of samples to ignore due to noise

    # Use ROI1 for the analysis
 
    APs_column = APs_data[f"roi_key"]
    time_column = APs_data.index
    print(APs_column, time_column)

    # Exclude the first 400 data points (noise)
    APs_column = APs_column.iloc[offset:]
    time_column = time_column[offset:] - time_column[offset]

    # Extract spike timings
    spike_index = time_column[APs_column == 1].to_numpy()
    print(spike_index)
    spike_timing = spike_index

    # Calculate ISI (inter-spike intervals)
    isi = np.diff(spike_timing)

    # Split spike times by minute
    minutes = int(recording_minutes)
    spike_times_per_minute = []
    isi_per_minute = []
    mode_per_minute = []
    
    

    for minute in range(minutes):
        start = minute * 60
        end = (minute + 1) * 60
        spikes_in_minute = spike_timing[(spike_timing >= start) & (spike_timing < end)] - start
        spike_times_per_minute.append(spikes_in_minute)
        
        # ISI and mode for the minute
        if len(spikes_in_minute) > 1:
            isi_in_minute = np.diff(spikes_in_minute)
            isi_per_minute.append(isi_in_minute)
            
            mode_in_minute = []
            for interval in isi_in_minute:
                if interval < lower_limit:
                    mode_in_minute.append("burst")
                elif interval > upper_limit:
                    mode_in_minute.append("pause")
                else:
                    mode_in_minute.append("continuous")

            mode_per_minute.append(mode_in_minute)
         
    # Create a plot
    fig, ax = plt.subplots(figsize=(10, 5))

    # Define vertical offset
    vertical_offset = 1.5  # To better align the center

    # Plot each minute's spikes
    for i, (spikes, isi_in_minute, mode_in_minute) in enumerate(zip(spike_times_per_minute, isi_per_minute, mode_per_minute)):
        # Plot the spikes for each minute with vertical offset and thinner lines
        y_center = (i+1) * vertical_offset
        ax.eventplot(spikes, lineoffsets=y_center, orientation='horizontal', colors='black', linewidths=0.3)
        
        # Apply mode-based background color with proper alignment for each row
        for j in range(len(isi_in_minute)):
            start_time = spikes[j]
            end_time = spikes[j + 1]
            
            # Background color for each mode
            if mode_in_minute[j] == 'burst':
                facecolor = 'lightcoral'
            elif mode_in_minute[j] == 'pause':
                facecolor = 'lightblue'
            else:
                facecolor = 'lightgreen'

            # Use fill_between instead of axvspan
            ax.fill_between([start_time, end_time], y_center - 0.7, y_center + 0.7, facecolor=facecolor, alpha=0.5)

    # Configure the plot
    ax.set_xlabel('Time (seconds)')
    ax.set_ylabel('Minute')

    # Adjust y-ticks and labels to match the new spacing and alignment
    ax.set_yticks([ (i+1) * vertical_offset for i in range(minutes)])
    ax.set_yticklabels([f"Minute {i}" for i in range(minutes)])

    fig.suptitle(f"Raster Plot: {file_name} \n Threshold = {threshold}")

    # Show the plot
    plt.show()