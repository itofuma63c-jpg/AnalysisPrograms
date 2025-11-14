# -*- coding: utf-8 -*-
"""
Created on Wed Feb 12 15:50:01 2025

@author: Shinya-XPS310
"""


import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
import tkinter as tk
from tkinter import filedialog
import pandas as pd 
from icecream import ic
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans



"""データの読み込みと前処理"""
root = tk.Tk()
root.withdraw()
window_size = 500

#file_path = r"E:\FS_ASAP\test_data_for_algorithm_development.csv"
file_path = filedialog.askopenfilename()
data = pd.read_csv(file_path)
time = data.iloc[window_size:, 0].values
signals = - (data.iloc[window_size:, 1:].values)
smoothed_signals = savgol_filter(signals, window_length=7, polyorder=3, axis=0)


"""活動電位の候補検出"""
signal = smoothed_signals[:, 0]
dt = np.diff(time)
diff_signal =  np.diff(signal) / dt  #1秒間あたりの変化量に変換

# 差分の大きさがある閾値を超えた箇所を候補とする
threshold = np.percentile(diff_signal, 98)  # 例として上位1%を閾値に
candidate_indices = np.where(diff_signal > threshold)[0]

# 重複（同一のスパイクが複数回検出される）の除去（近傍のインデックスを統合）
mean_dt = np.mean(dt)
min_interval = int(0.04 / mean_dt)  # 例: 40ms 間隔（活動電位の最小期間）
spike_peak_candidates = []
last_index = -min_interval
for idx in candidate_indices:
    if idx - last_index >= min_interval:
        spike_peak_candidates.append(idx)
        last_index = idx


"""活動電位候補の波形抽出(peak index基準)"""
# 切り出しウィンドウの長さ後 50ms、
pre_window = int(0.05 / mean_dt)
post_window = int(0.075 / mean_dt)

import numpy as np

waveforms = []
waveform_times = []
peak_indices = set()  # set にして検索を O(1) に高速化

for can in spike_peak_candidates:
    start = max(can - pre_window, 0)
    end = min(can + post_window, len(signal))
    
    segment = signal[start:end]
    peak_idx_local = np.argmax(segment)  # 局所インデックス
    peak_idx = start + peak_idx_local  # グローバルインデックス

    if peak_idx in peak_indices:
        continue  # 重複した peak_idx はスキップ
    
    peak_indices.add(peak_idx)  # set に追加

    START = np.clip(peak_idx - pre_window, 0, len(signal))
    END = np.clip(peak_idx + post_window, 0, len(signal))
    waveforms.append(signal[START:END])
    waveform_times.append(time[START:END])

"""特徴量抽出"""
def extract_features(waveform, time_segment):
    # ベースラインとして最小4点の平均を使用
    pre_data = waveform[:pre_window]
    min_values = np.partition(pre_data, 4)[:4]  # O(N) の計算量で4点を取得
    baseline = np.mean(min_values)
    
    # ピークの検出
    peak_idx = np.argmax(waveform)  # waveform 内のピーク位置
    peak_value = waveform[peak_idx]
    amplitude = peak_value - baseline
    time_to_peak = time_segment[peak_idx] - time_segment[0]
    
    # 半減期の推定
    half_value = baseline + amplitude / 2
    decay_idx = np.searchsorted(waveform[peak_idx:], half_value, side='left') + peak_idx
    decay_time = time_segment[decay_idx] - time_segment[peak_idx] if decay_idx < len(waveform) else np.nan

    return amplitude, time_to_peak, decay_time

# 特徴量抽出
features = np.array([
    extract_features(wf, t_seg) 
    for wf, t_seg in zip(waveforms, waveform_times)
])


plt.figure(figsize=(8, 5))

for waveform, time_segment in zip(waveforms, waveform_times):
    plt.plot(time_segment - time_segment[0], waveform, alpha=0.5, color='b')  # 時間軸を使用

plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
plt.title("Overlaid Waveforms (Time-Aligned)")
plt.grid(True)



"""特徴量正規化と次元削減"""

# 欠損値の処理（例：NaN をゼロ埋め、または除外）
features_clean = np.nan_to_num(features, nan=0.0)

scaler = StandardScaler()
features_scaled = scaler.fit_transform(features_clean)#平均0、標準偏差1に正規化

# PCA による 2 次元可視化
pca = PCA(n_components=2)
features_pca = pca.fit_transform(features_scaled)
print("各主成分の寄与率:", pca.explained_variance_ratio_)
# 累積寄与率も確認できる
print("累積寄与率:", np.cumsum(pca.explained_variance_ratio_))
print("主成分負荷量（各主成分の各特徴量への寄与）:", pca.components_)


# クラスタ数はデータに応じて変更してください（ここでは例として 2 を仮定）
n_clusters = 3
kmeans = KMeans(n_clusters=n_clusters, random_state=0)
labels = kmeans.fit_predict(features_scaled)


# クラスタリング結果の可視化
plt.figure(figsize=(6, 4))
plt.scatter(features_pca[:, 0], features_pca[:, 1], c=labels, cmap='viridis')
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.title('KMeans Clustering Results')
plt.legend()
plt.show()


# n_clusters はクラスタ数、mean_dt はサンプリング間隔（秒）として定義済みとします
fig, axs = plt.subplots(1, n_clusters, figsize=(2 * n_clusters, 4), sharey=True)

# axs がサブプロットの配列の場合、1次元に変換（n_clusters が1の場合の対応）
if n_clusters == 1:
    axs = [axs]

for cluster in range(n_clusters):
    # 現在のクラスタに属するインデックスを取得
    indices = [i for i, l in enumerate(labels) if l == cluster]
    cluster_waveforms = []
    
    # サブプロットの軸を取得
    ax = axs[cluster]
    
    # 各イベントの波形をプロット
    for idx in indices:
        # 各波形の時間軸を、最初の時間点を0とした相対時間（ms）に変換
        time_relative = (waveform_times[idx] - waveform_times[idx][0]) * 1000  
        cluster_waveforms.append(waveforms[idx])
        ax.plot(time_relative, waveforms[idx], color='blue', alpha=0.3)
    
    # クラスタ内の波形の長さをそろえるための処理
    if len(cluster_waveforms) > 0:
        lengths = [len(wf) for wf in cluster_waveforms]
        max_len = max(lengths)
        
        padded_waveforms = []
        for wf in cluster_waveforms:
            if len(wf) < max_len:
                pad_width = max_len - len(wf)
                padded_wf = np.pad(wf, (0, pad_width), mode='constant', constant_values=np.nan)
            else:
                padded_wf = wf
            padded_waveforms.append(padded_wf)
        padded_waveforms = np.array(padded_waveforms)
        # 共通の時間軸を作成（サンプル数 max_len、mean_dt を使用）
        common_time = np.linspace(0, max_len * mean_dt * 1000, max_len)
        
        # NaN を無視して平均波形を計算
        avg_waveform = np.nanmean(padded_waveforms, axis=0)
        ax.plot(common_time, avg_waveform, color='red', linewidth=2, label='Average')
    
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Fluorescence Intensity")
    ax.set_title(f"Cluster {cluster}")
    ax.legend()

plt.tight_layout()
plt.show()

unique_labels = np.unique(labels)
# viridis カラーマップをクラスタ数分の色で用意
colors = plt.cm.get_cmap('viridis', len(unique_labels))
# 例: 指定する時間範囲 (秒)
time_min = 15
time_max = 20

for cluster in unique_labels:
    plt.figure(figsize=(12, 6))
    
    # 元の信号を背景として描画
    plt.plot(time, signal, label="Original Signal", color='gray')
    
    # 現在のクラスタに属するイベントのインデックスを取得
    indices = [i for i, lab in enumerate(labels) if lab == cluster]
    
    # クラスタ内の各波形を描画（各波形の対応する時間軸を使ってオーバーレイ）
    for j, idx in enumerate(indices):
        plt.plot(waveform_times[idx], waveforms[idx],
                 color=colors(cluster), alpha=0.7,
                 label=f"Cluster {cluster}" if j == 0 else None)
    
    plt.xlabel("Time (s)")
    plt.ylabel("Fluorescence Intensity")
    plt.title(f"Extracted Waveforms from Cluster {cluster}")
    plt.legend()
    
    # 指定した時間範囲のみプロットするため x 軸の範囲を設定
    plt.xlim([time_min, time_max])
    
    plt.tight_layout()
    plt.show()
# 各クラスタごとに抽出された波形を元の信号上にオーバーレイする
for cluster in range(n_clusters):
    # このクラスタに属するイベントのインデックスを取得
    indices = [i for i, lab in enumerate(labels) if lab == cluster]
    for j, idx in enumerate(indices):
        # waveform_times[idx] はこの波形に対応する時間軸
        # waveforms[idx] は抽出された波形（蛍光強度の配列）
        # ラベルはクラスタごとに1回だけ表示するため、最初のプロット時のみ設定
        plt.plot(waveform_times[idx], waveforms[idx],
                 color=colors(cluster), alpha=1,
                 label=f"Cluster {cluster}" if j == 0 else None)

plt.xlabel("Time (s)")
plt.ylabel("Fluorescence Intensity")
plt.title("Extracted Waveforms Overlaid on Original Signal")
plt.legend()
plt.show()

# 任意のカラーマップ（クラスタ数分の色を用意）


plt.figure(figsize=(12, 6))
plt.plot(time, signal, label="Original Signal", color='gray')