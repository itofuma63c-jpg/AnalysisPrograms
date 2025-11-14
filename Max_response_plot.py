import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import tkinter as tk
from tkinter import filedialog
import matplotlib.cm as cm
import os
from pathlib import Path


def plot_max_response_vs_time_to_peak(combined_data, pls, voltage, freq, exp_name, stimulation_start=30):
    # 細胞ごとにプロットを作成
    for cell in combined_data.columns.levels[0]:
        df_cell = combined_data.loc[:, (cell, )]

        max_responses = []
        time_to_peaks = []
        slopes = []  # 傾きを保存するリスト

        # 各トライアルの最大値とその時刻を取得
        for trial in df_cell.columns:
            print(trial)
            post_stim_data = df_cell[trial].iloc[62:]
            max_value = post_stim_data.max()
            time_to_peak = post_stim_data.idxmax()

            max_responses.append(max_value)
            time_to_peaks.append(time_to_peak - stimulation_start)  # 刺激後の時間として計算

            # 30秒後のデータ点とその後のピークのデータ点の傾きを計算
            value_at_30s = post_stim_data.iloc[0]  # 30秒後の点（stimulation_start秒から始まるため最初の点）
            slope = (max_value - value_at_30s) / (time_to_peak - stimulation_start)
            slopes.append(slope)

        # プロット作成 (最大応答 vs ピークまでの時間)
        plt.figure(figsize=(8, 6))
        colors = cm.viridis(np.linspace(0, 1, len(max_responses)))  # トライアルごとに異なる色を設定
        
        # 各ポイントを矢印で結ぶ
        for i in range(len(time_to_peaks) - 1):
            plt.annotate('', xy=(time_to_peaks[i + 1], max_responses[i + 1]),
                         xytext=(time_to_peaks[i], max_responses[i]),
                         arrowprops=dict(arrowstyle='->', color=colors[i]))
        
        # 各ポイントにマーカーを追加
        plt.scatter(time_to_peaks, max_responses, color=colors, marker='o')
        
        plt.xlabel('Time to Peak (s)')
        plt.ylabel('Max ΔF/F0')
        plt.title(f'Max ΔF/F0 vs Time to Peak for {exp_name} {cell}\n{freq} {voltage} {pls}')
        plt.grid(True)
        plt.show()

        # 新しいプロット作成 (傾き vs トライアル番号)
        plt.figure(figsize=(8, 6))
        plt.plot(range(1, len(slopes) + 1), slopes, marker='o', linestyle='-', color='b')

        plt.xlabel('Trial Number')
        plt.ylabel('Slope between 30s and Peak')
        plt.title(f'Slope between 30s and Peak for {exp_name} {cell}\n{freq} {voltage} {pls}')
        plt.grid(True)
        plt.show()


def select_file():
    root = tk.Tk()
    root.withdraw()
    path = Path(filedialog.askopenfilename(title='Select a file.', initialdir='/Volumes/My Passport/FS_GCaMP/仕分け済みデータ'))
    
    if not path:
        print("File was not selected")
        root.destroy()
        return None, None, None, None, None
    
    voltage = path.parent.name
    pls = path.parent.parent.name
    freq = path.parent.parent.parent.name
    exp_name = path.stem.replace("combined_data", "")
    
    root.destroy()
    return path, pls, voltage, freq, exp_name

file_path, pls, voltage, freq, exp_name = select_file()
if file_path is None:
    exit()  # エラーが発生したらプログラムを終了

combined_data = pd.read_csv(file_path, header=[0, 1], index_col=0)

# インデックスをソートしてパフォーマンス警告を回避
#combined_data = combined_data.sort_index(axis=1)

plot_max_response_vs_time_to_peak(combined_data, pls, voltage, freq, exp_name)
