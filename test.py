#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Nov 25 16:32:08 2024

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
    df_dFF0.index = df_dFF0.index * 0.5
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
        cell_df.index = cell_df.index * 0.5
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

    file_name = exp_name + 'combined_data.csv'
    output_file = os.path.join(output_folder, file_name)
    combined_data.to_csv(output_file, index=True)
    print(f'File saved: {output_file}')

    # 各細胞のF0絶対値をプロット
    if F0_values_by_cell:
        for cell, F0_values in F0_values_by_cell.items():
            plt.figure(figsize=(8, 5))
            plt.plot(range(1, len(F0_values) + 1), F0_values, marker='o', linestyle='-', color='blue', alpha=0.7)
            plt.title(f'{cell}: F0 Absolute Values by Trial {exp_name}')
            plt.xlabel('Trial Number')
            plt.ylabel('F0 Absolute Value')
            plt.xticks(range(1, len(F0_values) + 1))
            plt.grid(axis='y', linestyle='--', alpha=0.7)
            plt.show()

    # 階層型カラムの最上位のインデックス（各細胞のラベル）を取得
    for cell in combined_data.columns.levels[0]:
        df_cell = combined_data.loc[:, (cell, )]

        # プロット用設定
        num_trials = len(df_cell.columns)
        colors = cm.viridis(np.linspace(0, 1, num_trials))

        # 各トライアルのプロット
        plt.figure(figsize=(10, 6))
        for i, trial in enumerate(df_cell.columns):
            plt.plot(df_cell.index, df_cell[trial], label=trial, color=colors[i])

        # 刺激時間帯を染める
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
    df_list = []

    # フォルダをソートして処理する
    trial_num = 1
    for trial_folder in sorted(os.listdir(exp_folder_path), key=natural_sort_key):
        if  f'ac{trial_num}' in trial_folder:
            trial_folder_path = os.path.join(exp_folder_path, trial_folder)
            print(f'Processing trial number: {trial_num}')
            print(trial_folder_path)
            trial_num += 1

            # ファイル名の完全一致を探す
            for file_name in os.listdir(trial_folder_path):
                if file_name == 'Results.csv':  # 完全一致をチェック
                    results_file_path = os.path.join(trial_folder_path, file_name)
                    print(f'Found results file: {results_file_path}')
                    # ファイルを利用した他の処理をここで行う
                    plot_name = f'{exp_name} ac{trial_num}'
                    df_dFF0 = dff0_calculate(results_file_path, plot_name)
                    df_list.append(df_dFF0)
    if df_list:
        print("df_list exist")
        combined_data = create_combined_df(df_list)
        print(combined_data)
        save_and_plot(combined_data, SAVE_PATHS[selected_freq], exp_name, stimulation_duration=STIMULATION_DURATION[selected_freq])
                   

def on_closing():
    root.quit()
    root.destroy()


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
