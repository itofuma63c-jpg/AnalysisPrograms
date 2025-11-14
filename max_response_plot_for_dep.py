#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Dec 10 15:15:29 2024

@author: macuser
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from pathlib import Path

# === データの読み込みと整形 ===
freq = 59
file_path = f'/Volumes/My Passport/FS_GCaMP/仕分け済みデータ/{freq}Hz/200pls/10V/GCaMP_{freq}Hz_10v_200pls.csv'

file_path = Path(file_path)
original_data = pd.read_csv(file_path)
num_trials_per_cell = 8
dep = 'Depression'
dep = ''
# MultiIndexを作成
multi_index = pd.MultiIndex.from_arrays(
    [
        original_data.iloc[0, 1:],  # Cell_ID
        original_data.iloc[1, 1:],  # Trial
    ],
    names=["Cell_ID", "Trial"]
)

# データ部分を抽出してインデックスとMultiIndexを設定
data_values = original_data.iloc[4:, 1:].reset_index(drop=True)
data_values.columns = multi_index
data_values.index = pd.to_numeric(original_data.iloc[4:, 0], errors="coerce")
data_values.index.name = "Time (s)"

# === トライアルごとの統計量を計算 ===

num_cells = data_values.shape[1] // num_trials_per_cell  # 細胞の総数
time_index_63 = data_values.index[62]  # 63番目の時間インデックスを基準

all_trial_max_means = []
all_trial_max_stds = []
all_trial_time_to_peak_means = []
all_trial_time_to_peak_stds = []

for trial_idx in range(num_trials_per_cell):  # トライアルのインデックス
    trial_max_values = []
    trial_time_to_peaks = []

    for cell_idx in range(num_cells):  # 各細胞について処理
        col_idx = cell_idx * num_trials_per_cell + trial_idx
        cell_data = pd.to_numeric(data_values.iloc[:, col_idx], errors='coerce').dropna()
        post_stim_data = cell_data.loc[time_index_63:]  # 刺激後のデータを抽出

        if not post_stim_data.empty:
            max_value = post_stim_data.max()
            time_to_peak = post_stim_data.idxmax()
            trial_max_values.append(max_value)
            trial_time_to_peaks.append(time_to_peak - time_index_63)

    # トライアルごとの統計量を記録
    if trial_max_values and trial_time_to_peaks:
        all_trial_max_means.append(np.mean(trial_max_values))
        all_trial_max_stds.append(np.std(trial_max_values))
        all_trial_time_to_peak_means.append(np.mean(trial_time_to_peaks))
        all_trial_time_to_peak_stds.append(np.std(trial_time_to_peaks))
# 結果をデータフレーム化
stats_df = pd.DataFrame({
    "Max_Mean": all_trial_max_means,
    "Max_Std": all_trial_max_stds,
    "Time_to_Peak_Mean": all_trial_time_to_peak_means,
    "Time_to_Peak_Std": all_trial_time_to_peak_stds
})

# CSV出力
output_file = 'statistic_' + file_path.name 
output_file_path = f'/Volumes/My Passport/FS_GCaMP/仕分け済みデータ/{freq}Hz/200pls/10V/{output_file}' # ファイルパスを指定
stats_df.to_csv(output_file_path, index=False)



# === プロット作成 ===

# プロット 1: 最大応答の平均値 vs ピークまでの時間の平均値
plt.figure(figsize=(10, 6))
colors = cm.viridis(np.linspace(0, 1, len(all_trial_max_means)))

for i in range(len(all_trial_max_means)-1 ):
    plt.annotate('', xy=(all_trial_time_to_peak_means[i + 1], all_trial_max_means[i + 1]),
                 xytext=(all_trial_time_to_peak_means[i], all_trial_max_means[i]),
                 arrowprops=dict(arrowstyle='->', color=colors[i]))

for i in range(len(all_trial_max_means)):
    plt.errorbar(all_trial_time_to_peak_means[i], all_trial_max_means[i],
                 xerr=all_trial_time_to_peak_stds[i], yerr=all_trial_max_stds[i],
                 fmt='o', color=colors[i], ecolor=colors[i], capsize=3)

plt.xlabel('Time to Peak (s)')
plt.ylabel('Max ΔF/F0')
plt.title(f'Max ΔF/F0 vs Time to Peak : {freq}Hz : {dep}')
plt.grid(True)
plt.show()


# プロット 2: 傾き vs トライアル番号（エラーバー付き）

plt.figure(figsize=(10, 6))

# 傾きとエラーバーを計算
slopes = [m / t if t != 0 else 0 for m, t in zip(all_trial_max_means, all_trial_time_to_peak_means)]
slope_errors = [
    np.sqrt((s / t) ** 2 + (m * e / t**2) ** 2) if t != 0 else 0
    for m, s, t, e in zip(all_trial_max_means, all_trial_max_stds, all_trial_time_to_peak_means, all_trial_time_to_peak_stds)
]

# プロット
trial_indices = range(1, num_trials_per_cell+1)
plt.errorbar(trial_indices, slopes, yerr=slope_errors, fmt='o-', color='green', label='Slope (Mean ± SD)', capsize=3)

plt.xlabel('Trial Number')
plt.ylabel('Slope (ΔF/F0 / Time to Peak)')
plt.title(f'Slope between Stimulation Start and Peak : {freq}Hz : {dep}')
plt.grid(True)
plt.legend()
plt.show()
