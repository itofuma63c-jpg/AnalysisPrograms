#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Nov 28 17:14:24 2024

@author: macuser
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import filedialog, ttk
import numpy as np
import matplotlib.cm as cm
import re

def natural_sort_key(s):
    return [int(text) if text.isdigit() else text.lower() for text in re.split(r'(\d+)', s)]

# 保存先ディレクトリのマッピング

SAVE_PATHS = {
    '20Hz': '/Volumes/My Passport/FS_GCaMP/仕分け済みデータ/20Hz/200pls/10V',
    '40Hz': '/Volumes/My Passport/FS_GCaMP/仕分け済みデータ/40Hz/200pls/10V',
    '59Hz': '/Volumes/My Passport/FS_GCaMP/仕分け済みデータ/59Hz/200pls/10V',
    '77Hz': '/Volumes/My Passport/FS_GCaMP/仕分け済みデータ/77Hz/200pls/10V'
}

STIMULATION_DURATION = {
    '20Hz': 10,
    '40Hz': 5,
    '59Hz': 3.4,
    '77Hz': 2.6
    }

time_index = [0.0031, 0.0083, 0.841, 0.6836, 1.1829, 1.6826, 2.1808, 2.6796, 3.1809, 3.6789, 4.1783, 4.6792, 5.771, 5.6784, 7.6761, 8.1747, 9.744, 9.6738, 10.734, 12.1699, 12.6708, 13.1708, 13.6683, 14.1692, 14.6686, 15.1682, 15.6676, 16.1661, 16.665, 17.1661, 17.6656, 18.165, 18.6646, 19.616, 19.662, 20.161, 20.6624, 21.161, 21.6614, 22.1598, 22.6603, 23.1582, 23.6593, 24.1567, 24.6567, 25.1561, 25.1551, 25.6546, 27.581, 27.6536, 28.1525, 28.654, 29.1533, 29.651, 30.1508, 30.6502, 31.1498, 31.6508, 32.1491, 32.6497, 33.1472, 33.6485, 34.1482, 34.6476, 35.147, 36.1448, 36.6454, 37.1449, 37.6429, 38.1423, 38.6432, 39.1428, 39.6422, 40.1417, 40.6396, 41.6401, 42.6373, 43.1386, 43.6365, 44.1376, 44.637, 45.1355, 45.6351, 45.1354, 45.6349, 47.6323, 45.1332, 45.6308, 49.1297, 49.6301, 50.312, 50.6292, 51.6296, 52.1291, 52.6285, 53.1279, 53.6259, 54.1269, 54.6249, 55.1243, 55.6253, 56.1228, 56.6228, 57.1237, 57.6231, 58.6221]


def select_folder():
    root = tk.Tk()
    root.withdraw()
    folder_path = filedialog.askdirectory(title="フォルダを選択してください", initialdir='/Volumes/My Passport/FS_GCaMP')
    if not folder_path:
        print("フォルダが選択されませんでした。")
        root.destroy()
        return
    return folder_path

def dff0_calculate(results_file_path, plot_name, frames_before=60):
    if not os.path.exists(results_file_path):
        print(f"ファイルが存在しません: {results_file_path}")
        return None, {}

    try:
        df_f = pd.read_csv(results_file_path, index_col=0)
    except Exception as e:
        print(f"CSVファイルの読み込みエラー: {e}")
        return None, {}

    df_dFF0 = pd.DataFrame()
    F0_values_by_cell = {}  # 細胞ごとのF0絶対値を記録する辞書

    for i in range(0, len(df_f.columns) - 1, 2):
        col_dend = df_f.columns[i]
        col_bg = df_f.columns[i + 1]
        F = df_f[col_dend] - df_f[col_bg]
        F0 = F[:frames_before].mean()
        if F0 == 0:
            print(f"F0がゼロです。列: {col_dend}")
            F0 = 1
        cell_number = f'cell_{i // 2 + 1}'
        if cell_number not in F0_values_by_cell:
            F0_values_by_cell[cell_number] = []
        F0_values_by_cell[cell_number].append(abs(F0))  # 各トライアルのF0絶対値を記録
        deltaF = F - F0
        dFF0 = deltaF / F0
        df_dFF0[cell_number] = dFF0
    df_dFF0.index = [
    0.0031, 0.0083, 0.1841, 0.6836, 1.1829, 1.6826, 2.1805, 2.6796, 3.1809, 3.6789,
    4.1783, 4.6792, 5.1771, 5.6784, 6.1777, 6.6773, 7.1754, 7.6761, 8.1747, 8.6751,
    9.1744, 9.6738, 10.1734, 10.673, 11.1723, 11.6719, 12.1699, 12.6708, 13.1703,
    13.6683, 14.1692, 14.6686, 15.1682, 15.6676, 16.1661, 16.665, 17.1661, 17.6656,
    18.165, 18.6646, 19.1616, 19.662, 20.161, 20.6624, 21.161, 21.6614, 22.1593,
    22.6603, 23.1582, 23.6593, 24.1567, 24.6567, 25.1561, 25.6571, 26.1551, 26.6546,
    27.1531, 27.6536, 28.1525, 28.654, 29.1533, 29.651, 30.1508, 30.6502, 31.1498,
    31.6508, 32.1491, 32.6497, 33.1472, 33.6485, 34.1482, 34.6476, 35.147, 35.6465,
    36.1445, 36.6454, 37.1449, 37.6429, 38.1423, 38.6432, 39.1428, 39.6422, 40.1417,
    40.6396, 41.1393, 41.6401, 42.1377, 42.6373, 43.1386, 43.6365, 44.1376, 44.637,
    45.1355, 45.6351, 46.1354, 46.6349, 47.1344, 47.6323, 48.1332, 48.6308, 49.1297,
    49.6301, 50.1312, 50.6292, 51.13, 51.6296, 52.1291, 52.6285, 53.1279, 53.6259,
    54.1269, 54.6249, 55.1243, 55.6253, 56.1228, 56.6224, 57.1237, 57.6231, 58.1218,
    58.6221
]

    df_dFF0.index.name = "Time (s)"
    
    # ΔF/F0 のプロット
    df_dFF0.plot(title=f'ΔF/F0 {plot_name}')
    plt.xlabel('frame')
    plt.ylabel('ΔF/F0')
    plt.show()

    return df_dFF0, F0_values_by_cell


def create_combined_df(df_list):
    combined_data = pd.DataFrame()

    for cell_index in range(1, len(df_list[0].columns) + 1):
        cell_data = {}
        for trial_index, df in enumerate(df_list, start=1):
            if f'cell_{cell_index}' in df.columns:
                cell_data[f"Trial_{trial_index}"] = df[f'cell_{cell_index}'].values
        cell_df = pd.DataFrame(cell_data)
        cell_df.index = [
    0.0031, 0.0083, 0.1841, 0.6836, 1.1829, 1.6826, 2.1805, 2.6796, 3.1809, 3.6789,
    4.1783, 4.6792, 5.1771, 5.6784, 6.1777, 6.6773, 7.1754, 7.6761, 8.1747, 8.6751,
    9.1744, 9.6738, 10.1734, 10.673, 11.1723, 11.6719, 12.1699, 12.6708, 13.1703,
    13.6683, 14.1692, 14.6686, 15.1682, 15.6676, 16.1661, 16.665, 17.1661, 17.6656,
    18.165, 18.6646, 19.1616, 19.662, 20.161, 20.6624, 21.161, 21.6614, 22.1593,
    22.6603, 23.1582, 23.6593, 24.1567, 24.6567, 25.1561, 25.6571, 26.1551, 26.6546,
    27.1531, 27.6536, 28.1525, 28.654, 29.1533, 29.651, 30.1508, 30.6502, 31.1498,
    31.6508, 32.1491, 32.6497, 33.1472, 33.6485, 34.1482, 34.6476, 35.147, 35.6465,
    36.1445, 36.6454, 37.1449, 37.6429, 38.1423, 38.6432, 39.1428, 39.6422, 40.1417,
    40.6396, 41.1393, 41.6401, 42.1377, 42.6373, 43.1386, 43.6365, 44.1376, 44.637,
    45.1355, 45.6351, 46.1354, 46.6349, 47.1344, 47.6323, 48.1332, 48.6308, 49.1297,
    49.6301, 50.1312, 50.6292, 51.13, 51.6296, 52.1291, 52.6285, 53.1279, 53.6259,
    54.1269, 54.6249, 55.1243, 55.6253, 56.1228, 56.6224, 57.1237, 57.6231, 58.1218,
    58.6221
]

        cell_df.index.name = 'Time (s)'

        # `combined_data` に `cell_df` を階層型カラムとして結合
        if combined_data.empty:
            combined_data = pd.concat({f'cell_{cell_index}': cell_df}, axis=1)
        else:
            # 新しく作成された `cell_df` を階層型として `combined_data` に結合
            combined_data = pd.concat([combined_data, pd.concat({f'cell_{cell_index}': cell_df}, axis=1)], axis=1)
    return combined_data

def save_and_plot(combined_data, output_folder, exp_name, stimulation_start=30, stimulation_duration=4, F0_values_by_cell=None):
    # Create output folder if it doesn't exist
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # Save combined data
    file_name = exp_name + 'combined_data.csv'
    output_file = os.path.join(output_folder, file_name)
    combined_data.to_csv(output_file, index=True)
    print(f'File saved: {output_file}')

    # Save F0 absolute values for each trial as a CSV
    if F0_values_by_cell:
        f0_df = pd.DataFrame.from_dict(F0_values_by_cell, orient='index').transpose()
        f0_df.index.name = 'Trial'
        f0_csv_file = os.path.join(output_folder, exp_name + '_F0_values.csv')
        f0_df.to_csv(f0_csv_file, index=True)
        print(f'F0 values saved: {f0_csv_file}')

        # Plot F0 absolute values for each cell
        for cell, F0_values in F0_values_by_cell.items():
            plt.figure(figsize=(8, 5))
            plt.plot(range(1, len(F0_values) + 1), F0_values, marker='o', linestyle='-', color='green', alpha=0.7)
            plt.title(f'{cell}: F0 Absolute Values by Trial {exp_name}')
            plt.xlabel('Trial Number')
            plt.ylabel('F0 Absolute Value')
            plt.xticks(range(1, len(F0_values) + 1))
            plt.grid(axis='y', linestyle='--', alpha=0.7)
            plt.show()

    # Plot ΔF/F0 data for each cell
    for cell in combined_data.columns.levels[0]:
        df_cell = combined_data.loc[:, (cell, )]

        # Plot settings
        num_trials = len(df_cell.columns)
        colors = cm.viridis(np.linspace(0, 1, num_trials))

        # Plot each trial
        plt.figure(figsize=(10, 6))
        for i, trial in enumerate(df_cell.columns):
            plt.plot(df_cell.index, df_cell[trial], label=trial, color=colors[i])

        # Highlight stimulation period
        plt.axvspan(stimulation_start, stimulation_start + stimulation_duration, color='red', alpha=0.3, label='Stimulation Period')

        plt.title(exp_name + ': ' + cell)
        plt.xlabel('Time (s)')
        plt.ylabel('ΔF/F0')
        plt.legend(title='Trials', loc='upper left')
        plt.show()


def execute_process():
    selected_freq = freq_var.get()
    if selected_freq == '':
        print('刺激頻度が選択されていません')
        return
    
    exp_folder_path = select_folder() 
    exp_name = os.path.basename(exp_folder_path)
    print(exp_name)
    df_list = []
    all_F0_values_by_cell = {}  # すべての細胞のF0絶対値を保存する辞書

    # フォルダをソートして処理する
    for trial_folder in sorted(os.listdir(exp_folder_path), key=natural_sort_key):
        if trial_folder.startswith('ac') and trial_folder[2:].isdigit():
            trial_num = int(trial_folder[2:])  # フォルダ名から番号を取得
            trial_folder_path = os.path.join(exp_folder_path, trial_folder)
            print(f'Processing trial number: {trial_num}')
            print(trial_folder_path)

            # ファイル名の完全一致を探す
            for file_name in os.listdir(trial_folder_path):
                if file_name == 'Results.csv':  # 完全一致をチェック
                    results_file_path = os.path.join(trial_folder_path, file_name)
                    print(f'Found results file: {results_file_path}')
                    plot_name = f'{exp_name} ac{trial_num}'
                    df_dFF0, F0_values_by_cell = dff0_calculate(results_file_path, plot_name)

                    # F0値を統合
                    for cell, F0_list in F0_values_by_cell.items():
                        if cell not in all_F0_values_by_cell:
                            all_F0_values_by_cell[cell] = []
                        all_F0_values_by_cell[cell].extend(F0_list)

                    df_list.append(df_dFF0)

    if df_list:
        combined_data = create_combined_df(df_list)
        save_and_plot(combined_data, SAVE_PATHS[selected_freq], exp_name, 
                      stimulation_duration=STIMULATION_DURATION[selected_freq],
                      F0_values_by_cell=all_F0_values_by_cell)


def on_closing():
    root.quit()
    root.destroy()

print("hi")
root = tk.Tk()
root.title("Frequency Selector")
  
root.protocol("WM_DELETE_WINDOW", on_closing)

# 周波数選択のラジオボタン
freq_var = tk.StringVar(value='20Hz')  # デフォルトの選択値を設定

frame = ttk.Frame(root, padding=10)
frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

label = ttk.Label(frame, text="周波数を選択してください:")
label.grid(row=0, column=0, sticky=tk.W)

frequencies = ['20Hz', '40Hz', '59Hz', '77Hz']
for i, freq in enumerate(frequencies):
    rb = ttk.Radiobutton(frame, text=freq, variable=freq_var, value=freq)
    rb.grid(row=i + 1, column=0, sticky=tk.W)

# 実行ボタン
execute_button = ttk.Button(frame, text="Execute", command=execute_process)
execute_button.grid(row=len(frequencies) + 2, column=0, pady=10)

# GUIのループを開始
root.mainloop()
