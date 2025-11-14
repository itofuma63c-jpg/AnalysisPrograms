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
threshold = np.percentile(diff_signal, 95)  # 例として上位5%を閾値に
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
post_window = 15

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
    
    #上がりの傾きを計算
    pre_idx = peak_idx - 2
    time_to_rise = time_segment[peak_idx] - time_segment[pre_idx]
    rise_width = waveform[peak_idx] - waveform[pre_idx]
    rise_rate = rise_width / time_to_rise
    
    #下がりの傾きを計算
    post_idx = peak_idx + 1
    time_to_fall = time_segment[post_idx] - time_segment[peak_idx]
    fall_width = waveform[post_idx] - waveform[peak_idx]
    fall_rate = fall_width / time_to_fall
 
    return amplitude, rise_rate, fall_rate

features = np.array([
    extract_features(wf, t_seg) 
    for wf, t_seg in zip(waveforms, waveform_times)
])


"""上位データの描画"""
amplitudes = features[:, 0]

# 上位10%の閾値を計算（90パーセンタイル）
upper_limit = 20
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
# rise rateの結果
rrs = features[:, 1]
ic(rrs)
ic(len(rrs))
# 上位10%の閾値を計算（90パーセンタイル）
upper_limit = 20
threshold = np.percentile(rrs, 100-upper_limit)

# ---------------------------
#　rise rate のヒストグラム（上位%を赤く表示）
plt.figure(figsize=(8, 6))
# 下位90%のデータ
plt.hist(rrs[rrs <= threshold], bins=50, color='skyblue', edgecolor='black', alpha=0.7, label=f'<= {100-upper_limit}th percentile')
# 上位10%のデータ
plt.hist(rrs[rrs > threshold], bins=50, color='red', edgecolor='black', alpha=0.7, label=f'Top {upper_limit}%')
plt.xlabel('Rise Rate')
plt.ylabel('Frequency')
plt.title('Rise Rate Histogram')
plt.legend()
plt.show()

top_indices = np.where(rrs > threshold)[0]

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
plt.ylabel("Rise Rate")
plt.title(f"Waveforms with Top {upper_limit}% Rise Rate (Time-Aligned)")
plt.legend()
plt.grid(True)
plt.show()

# ---------------------------
# fall_rate の結果
frs = features[:, 2]
ic(frs)
ic(len(frs))
# 上位10%の閾値を計算（90パーセンタイル）
upper_limit = 20
threshold = np.percentile(frs, 100 - upper_limit)

# ---------------------------
# fall_rate の結果（下位10%をプロット）
frs = features[:, 2]
ic(frs)
ic(len(frs))
# 下位10%の閾値を計算（10パーセンタイル）
upper_limit = 10
threshold = np.percentile(frs, upper_limit)

# ---------------------------
# fall_rate のヒストグラム（下位10%を赤く表示）
plt.figure(figsize=(8, 6))
# 下位90%のデータ
plt.hist(frs[frs >= threshold], bins=50, color='skyblue', edgecolor='black', alpha=0.7,
         label=f'>= {upper_limit}th percentile')
# 下位10%のデータ
plt.hist(frs[frs < threshold], bins=50, color='red', edgecolor='black', alpha=0.7,
         label=f'Bottom {upper_limit}%')
plt.xlabel('Fall Rate')
plt.ylabel('Frequency')
plt.title('Fall Rate Histogram')
plt.legend()
plt.show()

# ---------------------------
# 下位10%のfall_rateに該当するwaveformをプロット
bottom_indices = np.where(frs < threshold)[0]

bottom_waveforms = []  # 下位10%のwaveformを格納するリスト

plt.figure(figsize=(5, 8))
for idx in bottom_indices:
    waveform = waveforms[idx]
    time_segment = waveform_times[idx]
    bottom_waveforms.append(waveform)
    # 各waveformを赤色でプロット（時間軸は0からの相対時間）
    plt.plot(time_segment - time_segment[0], waveform, alpha=0.7, color='red')

# 下位10%のwaveformがすべて同じサンプル数である前提で平均waveformを計算
bottom_waveforms = np.array(bottom_waveforms)
avg_waveform = np.mean(bottom_waveforms, axis=0)

# 共通の時間軸として、最初のwaveformの時間軸を使用（全waveformが同じ長さの場合）
lengths = [len(wf) for wf in waveforms]
max_len = max(lengths)
common_time = np.linspace(0, max_len * mean_dt, max_len)

# 平均waveformを黒色の太いラインでプロット
plt.plot(common_time, avg_waveform, color='black', linewidth=2, label='Average waveform')

plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
plt.title(f"Waveforms with Bottom {upper_limit}% Fall Rate (Time-Aligned)")
plt.legend()
plt.grid(True)
plt.show()

# ---------------------------
# rise rate の下位10%のwaveformをプロット
rrs = features[:, 1]
# 下位10%の閾値（10パーセンタイル）
lower_threshold_rr = np.percentile(rrs, 10)
bottom_rr_indices = np.where(rrs < lower_threshold_rr)[0]

bottom_rr_waveforms = []  # 下位10%のwaveformを格納するリスト

plt.figure(figsize=(5, 8))
for idx in bottom_rr_indices:
    waveform = waveforms[idx]
    time_segment = waveform_times[idx]
    bottom_rr_waveforms.append(waveform)
    # 各waveformを赤色でプロット（時間軸は0からの相対時間）
    plt.plot(time_segment - time_segment[0], waveform, alpha=0.7, color='blue')

# 下位10%のwaveformがすべて同じサンプル数である前提で平均waveformを計算
bottom_rr_waveforms = np.array(bottom_rr_waveforms)
avg_waveform_rr = np.mean(bottom_rr_waveforms, axis=0)

# 共通の時間軸として、最初のwaveformの時間軸を使用（全waveformが同じ長さの場合）
lengths = [len(wf) for wf in waveforms]
max_len = max(lengths)
common_time = np.linspace(0, max_len * mean_dt, max_len)

# 平均waveformを黒色の太いラインでプロット
plt.plot(common_time, avg_waveform_rr, color='black', linewidth=2, label='Average waveform')
plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
plt.title("Waveforms with Bottom 10% Rise Rate (Time-Aligned)")
plt.legend()
plt.grid(True)
plt.show()


# ---------------------------
# fall rate の上位10%のwaveformをプロット
frs = features[:, 2]
# 上位10%の閾値（90パーセンタイル）
upper_threshold_fr = np.percentile(frs, 90)
top_fr_indices = np.where(frs > upper_threshold_fr)[0]

top_fr_waveforms = []  # 上位10%のwaveformを格納するリスト

plt.figure(figsize=(5, 8))
for idx in top_fr_indices:
    waveform = waveforms[idx]
    time_segment = waveform_times[idx]
    top_fr_waveforms.append(waveform)
    # 各waveformを青色でプロット（時間軸は0からの相対時間）
    plt.plot(time_segment - time_segment[0], waveform, alpha=0.7, color='blue')

# 上位10%のwaveformがすべて同じサンプル数である前提で平均waveformを計算
top_fr_waveforms = np.array(top_fr_waveforms)
avg_waveform_fr = np.mean(top_fr_waveforms, axis=0)

# 共通の時間軸として、最初のwaveformの時間軸を使用（全waveformが同じ長さの場合）
lengths = [len(wf) for wf in waveforms]
max_len = max(lengths)
common_time = np.linspace(0, max_len * mean_dt, max_len)

# 平均waveformを黒色の太いラインでプロット
plt.plot(common_time, avg_waveform_fr, color='black', linewidth=2, label='Average waveform')
plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
plt.title("Waveforms with Top 10% Fall Rate (Time-Aligned)")
plt.legend()
plt.grid(True)
plt.show()



# --- 追加機能：特徴量に基づくラベリング ---
# 既に抽出したfeaturesは、各波形ごとに (amplitude, rise_rate, fall_rate) が格納されているものとする
amplitude_values = features[:, 0]
rise_rate_values = features[:, 1]
fall_rate_values = features[:, 2]  # ここではfall_rateをdecay_rateとして利用

# 各特徴量の閾値を算出
amp_threshold = np.percentile(amplitude_values, 90)      # 上位10%の閾値
rise_threshold = np.percentile(rise_rate_values, 90)       # 上位10%
decay_threshold = np.percentile(fall_rate_values, 10)      # 下位10%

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
        
# --- EPSPのラベリング ---
# EPSP基準： amplitude, rise_rate, decay_rate (fall_rate) の各値が上位10%以上
epsp_amp_threshold = np.percentile(amplitude_values, 85)
epsp_rise_threshold = np.percentile(rise_rate_values, 90)
epsp_decay_threshold = np.percentile(fall_rate_values, 90)

# 既存のlabels配列は初期値 -1 としていると仮定
for i, (amp, rise, decay) in enumerate(features):
    if amp >= epsp_amp_threshold and rise >= epsp_rise_threshold and decay >= epsp_decay_threshold:
        labels[i] = 2  # EPSP としてラベリング

# --- 既存の非APラベリング ---
# ラベルが未割当(-1)で、amplitudeが中央値未満のものを非AP(0)とする
median_amp = np.percentile(amplitude_values, 50)
for i, amp in enumerate(amplitude_values):
    if labels[i] == -1 and amp < median_amp:
        labels[i] = 0


plt.figure(figsize=(5, 8))

# 各グループの波形を格納するリストを初期化
epsp_waveforms = []
epsp_time_aligned = []
ap_waveforms = []
ap_time_aligned = []
non_ap_waveforms = []
non_ap_time_aligned = []

# 各waveformのラベルに応じてプロットし、リストに格納
for wf, t_seg, lab in zip(waveforms, waveform_times, labels):
    rel_time = t_seg - t_seg[0]  # 各waveformの相対時間
    if lab == 2:  # EPSP
        plt.plot(rel_time, wf, color='green', alpha=0.7)
        epsp_waveforms.append(wf)
        epsp_time_aligned.append(rel_time)
    elif lab == 1:  # AP
        plt.plot(rel_time, wf, color='red', alpha=0.7)
        ap_waveforms.append(wf)
        ap_time_aligned.append(rel_time)
    
    elif lab == 0:  # 非AP
        #plt.plot(rel_time, wf, color='blue', alpha=0.7)
        non_ap_waveforms.append(wf)
        non_ap_time_aligned.append(rel_time)
    
# EPSPグループの平均waveformの計算とプロット
if len(epsp_waveforms) > 0:
    min_len_epsp = min(len(wf) for wf in epsp_waveforms)
    epsp_waveforms_trimmed = np.array([wf[:min_len_epsp] for wf in epsp_waveforms])
    avg_epsp_waveform = np.mean(epsp_waveforms_trimmed, axis=0)
    common_time_epsp = epsp_time_aligned[0][:min_len_epsp]
    plt.plot(common_time_epsp, avg_epsp_waveform, color='darkgreen', linewidth=3, label='Average EPSP')

# APグループの平均waveformの計算とプロット
if len(ap_waveforms) > 0:
    min_len_ap = min(len(wf) for wf in ap_waveforms)
    ap_waveforms_trimmed = np.array([wf[:min_len_ap] for wf in ap_waveforms])
    avg_ap_waveform = np.mean(ap_waveforms_trimmed, axis=0)
    common_time_ap = ap_time_aligned[0][:min_len_ap]
    plt.plot(common_time_ap, avg_ap_waveform, color='darkred', linewidth=3, label='Average AP')

# 非APグループの平均waveformの計算とプロット
if len(non_ap_waveforms) > 0:
    min_len_nonap = min(len(wf) for wf in non_ap_waveforms)
    non_ap_waveforms_trimmed = np.array([wf[:min_len_nonap] for wf in non_ap_waveforms])
    avg_nonap_waveform = np.mean(non_ap_waveforms_trimmed, axis=0)
    common_time_nonap = non_ap_time_aligned[0][:min_len_nonap]
    plt.plot(common_time_nonap, avg_nonap_waveform, color='darkblue', linewidth=3, label='Average Non-AP')

plt.xlabel("Time (s)")
plt.ylabel("Signal")
plt.title("Labeled Waveforms with Averages: EPSP (green), AP (red) vs Non-AP (blue)")
plt.legend()
plt.grid(True)
plt.show()

# --- 半教師あり学習によるAP判定 ---
# ここでは、labels配列（AP:1、EPSP:2、非AP:0、未ラベル: -1）を用いて、
# LabelSpreadingにより未ラベルのwaveformを判定します。

label_model = LabelSpreading(kernel='knn', n_neighbors=7, alpha=0.2)
label_model.fit(features, labels)
predicted_labels = label_model.transduction_

# 予測されたラベルの件数を表示（デバッグ用）
unique, counts = np.unique(predicted_labels, return_counts=True)
print("Predicted label counts:", dict(zip(unique, counts)))

# --- 半教師あり学習結果の波形プロット ---
# 予測結果に基づいて、EPSP (緑: label 2)、AP (赤: label 1)、非AP (青: label 0) に色分けして描画

plt.figure(figsize=(10, 6))

for wf, t_seg, lab in zip(waveforms, waveform_times, predicted_labels):
    rel_time = t_seg - t_seg[0]  # 各waveformの相対時間
    if lab == 2:
        plt.plot(rel_time, wf, color='green', alpha=0.7)
    elif lab == 1:
        plt.plot(rel_time, wf, color='red', alpha=0.7)
    #elif lab == 0:
        #plt.plot(rel_time, wf, color='blue', alpha=0.7)

plt.xlabel("Time (s)")
plt.ylabel("Signal")
plt.title("Semi-supervised Learning: Predicted Waveform Labels")
plt.legend(["EPSP (green)", "AP (red)", "Non-AP (blue)"])
plt.grid(True)
plt.show()

# AP (label 1) と EPSP (label 2) のイベントのみを対象とする
unique_labels = sorted(set(lab for lab in labels if lab in [1, 2]))

# colormapの用意（ユニークなラベル数に合わせたカラーマップ）
colors = plt.cm.get_cmap('viridis', len(unique_labels))
# 各ラベルに対してインデックスを割り当てる辞書
label_to_index = {lab: idx for idx, lab in enumerate(unique_labels)}



## 例: プロットする時間範囲 (秒)
time_min = 15
time_max = 20

# 全ラベル（-1, 0, 1, 2）を対象とする
unique_labels = sorted(set(labels))
# colormapの用意（ユニークなラベル数に合わせたカラーマップ）
colors = plt.cm.get_cmap('viridis', len(unique_labels))
# 各ラベルに対してインデックスを割り当てる辞書
label_to_index = {lab: idx for idx, lab in enumerate(unique_labels)}

plt.figure(figsize=(12, 6))
# 元の信号を背景として描画
plt.plot(time, signal, label="Original Signal", color='gray')

# 各イベントのwaveformをオーバーレイし、ピーク点をプロット
for idx, lab in enumerate(labels):
    # waveform_times[idx] と waveforms[idx] をオーバーレイ
    plt.plot(waveform_times[idx], waveforms[idx],
             color=colors(label_to_index[lab]),
             alpha=0.7,
             label=f"Label {lab}" if f"Label {lab}" not in plt.gca().get_legend_handles_labels()[1] else None)
    
    # 各waveformのピーク位置（局所最大値）を取得
    local_peak_idx = np.argmax(waveforms[idx])
    peak_time = waveform_times[idx][local_peak_idx]
    peak_value = waveforms[idx][local_peak_idx]
    
    # ピーク点をマーカーでプロット（分類に応じた色、マーカーの輪郭は黒）
    plt.plot(peak_time, peak_value, marker='o', markersize=8,
             color=colors(label_to_index[lab]), markeredgecolor='k', linestyle='None')

plt.xlabel("Time (s)")
plt.ylabel("Signal")
plt.title("Original Signal with Overlaid Events and Peak Points")
plt.xlim([time_min, time_max])
plt.legend()
plt.grid(True)
plt.show()

# ラベルごとの色の定義（未ラベル -1 も含む）
colors_dict = {-1: 'gray', 0: 'blue', 1: 'red', 2: 'green'}

# 全ラベルを対象とする
unique_labels = sorted(set(labels))

# 散布図1: Amplitude vs Rise Rate
plt.figure(figsize=(8, 6))
for lab in unique_labels:
    idx = labels == lab
    plt.scatter(features[idx, 0], features[idx, 1],
                alpha=0.7, color=colors_dict[lab],
                edgecolor='black', label=f'Label {lab}')
plt.xlabel("Amplitude")
plt.ylabel("Rise Rate")
plt.title("Scatter Plot: Amplitude vs Rise Rate")
plt.legend()
plt.grid(True)
plt.show()

# 散布図2: Amplitude vs Fall Rate
plt.figure(figsize=(8, 6))
for lab in unique_labels:
    idx = labels == lab
    plt.scatter(features[idx, 0], features[idx, 2],
                alpha=0.7, color=colors_dict[lab],
                edgecolor='black', label=f'Label {lab}')
plt.xlabel("Amplitude")
plt.ylabel("Fall Rate")
plt.title("Scatter Plot: Amplitude vs Fall Rate")
plt.legend()
plt.grid(True)
plt.show()

# 散布図3: Rise Rate vs Fall Rate
plt.figure(figsize=(8, 6))
for lab in unique_labels:
    idx = labels == lab
    plt.scatter(features[idx, 1], features[idx, 2],
                alpha=0.7, color=colors_dict[lab],
                edgecolor='black', label=f'Label {lab}')
plt.xlabel("Rise Rate")
plt.ylabel("Fall Rate")
plt.title("Scatter Plot: Rise Rate vs Fall Rate")
plt.legend()
plt.grid(True)
plt.show()
