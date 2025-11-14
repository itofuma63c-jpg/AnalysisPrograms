# -*- coding: utf-8 -*-
"""
Created on Tue Jun 17 19:01:27 2025

@author: Shinya-XPS310
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Apr 19 17:41:50 2025

@author: macuser
"""


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
#import xlsxwriter
from icecream import ic
from pathlib import Path
import tkinter as tk
from tkinter import filedialog
import matplotlib.cm as cm
import numpy as np
cond_end = 75
# Load the data
#file_path = Path("E:\FS_ASAP\20241227\20241227_ASAP_01\20241227_ASAP_01_10V_0Hz_0pls_F_values.csv")
root = tk.Tk()
root.withdraw()
file_path = Path(filedialog.askopenfilename(initialdir='/Volumes/My Passport/FS_ASAP'))
ic(file_path)
data = pd.read_csv(file_path)
file_name = file_path.name
folder_path = file_path.parent

# Rename columns for clarity

# Map new column names to the expected ones
column_mapping_dict = {
    "Cell1_Signal": "ROI1",
    "Cell2_Signal": "ROI2",
    "Cell3_Signal": "ROI3",
    "Cell4_Signal": "ROI4"
}

column_mapping = {k: v for k, v in column_mapping_dict.items() if k in data.columns}
ic(column_mapping)
data = data.rename(columns=column_mapping)
ic(data)

averaged_data_list = {roi: [] for k, roi in column_mapping.items()}
ic(averaged_data_list)

# Parameters
F0_length = 10
interval = 3
num_intervals = int(15 / interval)
experiment_duration = 10
stim_train_interval = 30
probe_stim_darution = 15

# Ensure 'Time' column is numeric
data['Time'] = pd.to_numeric(data['Time'], errors='coerce')
closest_to_zero_idx = (data['Time'] - 0).abs().idxmin()
real_exp_duration = data['Time'].iloc[-1] - data['Time'].iloc[closest_to_zero_idx]
fps = real_exp_duration / (len(data.iloc[closest_to_zero_idx:]))

valid_rois = [col for col in data.columns if col.startswith('ROI') and not data[col].isna().all()]

# Main loop
for stim_num in range(2 * experiment_duration):
    first_stim_timing = stim_train_interval * stim_num
    segmented_data = {roi: [] for roi in ['ROI1', 'ROI2', 'ROI3', 'ROI4']}
    #15秒間のデータを切り出す
    stim_start_idx = (data['Time'] - first_stim_timing).abs().idxmin()
    stim_pre_start_idx = stim_start_idx - F0_length
    stim_end_idx = (data['Time'] - (first_stim_timing + 15)).abs().idxmin()
    filtered_data = data.iloc[stim_pre_start_idx:stim_end_idx + 1].reset_index(drop=True)
    
    offset = 0  # Reset offset for each stimulation train
    
    for interval_num in range(num_intervals):
        # Start and end times for the segment
        start_time = interval_num * interval + first_stim_timing + offset
        end_time = start_time + interval

        # Start and end indices for the segment
        start_idx = (filtered_data['Time'] - start_time).abs().idxmin()
        end_idx = (filtered_data['Time'] - end_time).abs().idxmin()
        # 10データ前を考慮した開始インデックス
        pre_start_idx = max(0, start_idx - F0_length)
        
        # segment の取得
        segment = filtered_data.iloc[pre_start_idx:min(end_idx + 1, len(filtered_data))]

        
        for roi in segmented_data.keys():
            if roi in segment.columns:
                segmented_data[roi].append(segment[roi].reset_index(drop=True))
    
    # 各セグメントの長さを最小値に揃える
    for roi in valid_rois:
        data_list = segmented_data[roi]
        if len(data_list) > 0:  # データが存在する場合のみ処
            min_length = min(len(segment) for segment in data_list if not segment.empty)
            segmented_data[roi] = [segment.iloc[:min_length] for segment in data_list if not segment.empty]
    
    # 平均を計算
    averaged_data = {roi: pd.concat(data_list, axis=1).mean(axis=1)
                     for roi, data_list in segmented_data.items() if len(data_list) > 0}
    
    # 平均データを保存
    for roi in averaged_data.keys():
        averaged_data_list[roi].append(averaged_data[roi])

# **-∆F/F0 計算**
delta_f_over_f_list = {roi: [] for roi in averaged_data_list.keys()}

stim_times = [0,]
stim_pulses_idx = [int(stim_time // fps)  + F0_length for stim_time in stim_times]
pre_time_idx = [fps*i for i in np.arange(-F0_length -1, -1)]


# 計算結果を保存する辞書
pulse_keys = ["first pulse", ]
stim_results = {roi: {key: [] for key in pulse_keys} for roi in averaged_data_list.keys()}

# 計算ループ
# Main Loop: Stim_5を除外
for roi, avg_data_list in averaged_data_list.items():
    for stim_num, avg_data in enumerate(avg_data_list):
        # Stim_5の処理をスキップ
        if stim_num == 4:  # Stim_5に相当するデータを除外
            continue

        avg_data = avg_data.reset_index(drop=True)  # Reset index

        # **F0を刺激0秒になる前の10フレームで計算**
        F0 = np.mean(avg_data[:F0_length])  # 刺激0秒前の10フレームの平均
        
        # **avg_data全体について∆F/F0を計算**
        delta_f_over_f = -(avg_data - F0) / F0
        post_time_idx = [fps*i for i in range(len(delta_f_over_f)-F0_length)]
        time_idx = pre_time_idx + post_time_idx
        
        delta_f_df = pd.DataFrame({'Time': time_idx, '-∆F/F0': delta_f_over_f})     
        delta_f_over_f_list[roi].append(delta_f_df)

        # **stim_pulses_idxを使用して計算**
        for stim_idx, pulse_key in zip(stim_pulses_idx, pulse_keys):
            # 安全にインデックス範囲を確保
            pre_stim_idx = max(0, stim_idx - F0_length)  # 刺激の10データ前
            post_stim_idx = min(len(delta_f_over_f), stim_idx + 20)  # 刺激後20データ

            # 刺激前10データの平均値
            pre_stim_mean = np.mean(delta_f_over_f[pre_stim_idx:stim_idx])

            # 刺激後20データの最大値
            post_stim_max = np.max(delta_f_over_f[stim_idx:post_stim_idx])

            # 結果を保存
            result = post_stim_max - pre_stim_mean
            stim_results[roi][pulse_key].append(result)

    
# **Stimulationごとに個別のプロット**
for roi, delta_f_data in delta_f_over_f_list.items():
    if roi in valid_rois:
        print(roi)
        for stim_num, delta_f in enumerate(delta_f_data):
    
            plt.figure(figsize=(8, 6))
            plt.plot(delta_f['Time'], delta_f['-∆F/F0'], label=f'Stimulation {stim_num - 4}', color='b')
            for i, stim_time in enumerate(stim_times):
                plt.axvline(stim_time, color='magenta', linestyle='--', label=f'{pulse_keys[i]}')
            plt.title(f'-∆F/F0 for {file_name} \n {roi} (Stimulation {stim_num + 1})')
            plt.xlabel('Time Index')
            plt.ylabel('-∆F/F0')
            plt.grid()
            plt.tight_layout()  # プロットを整える
            plt.legend(loc='upper right')
            plt.show()


# ファイルパスと名前
original_file_path = file_path  # CSVファイルのフルパス
folder, original_file_name = os.path.split(original_file_path)
output_file_name = 'analysed_' + original_file_name.replace('.csv', '.xlsx')
output_file_path = os.path.join(folder, output_file_name)

# Excel Writerの設定
with pd.ExcelWriter(output_file_path, engine='xlsxwriter') as writer:
    # **-∆F/F0 データ保存 (ROIごとに異なるシート)**
    for roi, delta_f_data in delta_f_over_f_list.items():
        if roi not in valid_rois:
            continue
        
        # 最小長に揃える
        min_length = min(len(df) for df in delta_f_data)
        processed = [df.iloc[:min_length].reset_index(drop=True) for df in delta_f_data]
        combined_df = pd.concat([df.set_index('Time') for df in processed], axis=1)
        combined_df.columns = [f'Probe_Stim_{i+1}' for i in range(len(processed))]
        combined_df.reset_index(inplace=True)
        
        # Excelに保存
        sheet_name = f'{roi}_DeltaF_F0'
        combined_df.to_excel(writer, sheet_name=sheet_name, index=False)

    # **刺激結果 (stim_results) データ保存 (ROIごとに異なるシート)**
    for roi, pulses in stim_results.items():
        if roi not in valid_rois:
            continue
        
        stim_df = pd.DataFrame(pulses)
        sheet_name = f'{roi}_StimResults'
        stim_df.to_excel(writer, sheet_name=sheet_name, index=True)

    print('Finish saving result excel file')
    # プロットコード
    plt.figure(figsize=(10, 5))
    
    # カラーマップの取得 (e.g., 'viridis', 'plasma', 'cool', 'cividis'など好みで選べる)
    colormap = cm.get_cmap('viridis', len(combined_df.columns[1:]))  # Time列を除外して刺激数分
    
    for stim_idx, stim_column in enumerate(combined_df.columns[1:]):  # Time列を除外
        color = colormap(stim_idx / (len(combined_df.columns[1:]) - 1))  # グラデーションで色を取得
        plt.plot(combined_df['Time'], combined_df[stim_column], label=f'Stim_{stim_idx - 4}', color=color)
    
    plt.title(f'-∆F/F0 for {roi}')
    plt.xlabel('Time')
    plt.ylabel('-∆F/F0')
    plt.legend(loc='upper right')
    plt.grid()
    plt.tight_layout()
    plt.show()
            
    for roi, pulses in stim_results.items():
        if roi in valid_rois:
            # Pulse結果をDataFrameに変換
            stim_results_df = pd.DataFrame(pulses)
            stim_results_df.to_excel(writer, sheet_name=f'{roi}_StimResults', index=True) 
    print('Finish saving result excel file')

# **stim_results のプロット**
for roi, pulses in stim_results.items():
    if roi in valid_rois:
        plt.figure(figsize=(8, 5))
      
        plt.axvspan(0, cond_end, color="red", alpha=0.3, label='Conditioning')
        for pulse_key, results in pulses.items():
            stimulus_idx = np.arange(-4, len(results)-4)
            seconds = []
            for idx in stimulus_idx:               
                if idx < 0:
                    sec = idx * 30
                    
                else:
                    sec = (idx + 1) * 30
                seconds.append(sec+probe_stim_darution/2)
            ic(seconds)
            ic(len(seconds), len(results))
            plt.plot(seconds, results, marker='o')
        plt.title(f'Evoked EPSP amplitude for {file_name} {roi}')
        plt.xlabel('Time(s)')
        plt.ylabel('-∆F/F0')
        plt.xticks([-120, -60, 0, 60, 120, 180, 240, 300, 360, 420, 480])
        plt.legend()
        plt.ylim(bottom=0)
        plt.grid()
        plt.tight_layout()
        plt.show()
        
   
        

# **Stim_4, Stim_5 だけのプロット**
for roi, delta_f_data in delta_f_over_f_list.items():
    if roi in valid_rois:
        plt.figure(figsize=(8, 4))
        colormap = cm.get_cmap('coolwarm', 2)  # 2色のカラーマップ
        
        for stim_num, delta_f in enumerate(delta_f_data):
            color = colormap(stim_num - 3)  # 2色のみを使う
            if stim_num == 3:
                plt.plot(delta_f['Time'], delta_f['-∆F/F0'], label='Before Conditioning', color=color)
                for i, stim_time in enumerate(stim_times):
                    plt.axvline(stim_time, color='magenta', linestyle='--', label=f'{pulse_keys[i]}')
            elif stim_num == 4:
                plt.plot(delta_f['Time'], delta_f['-∆F/F0'], label='After Conditioning', color=color)
                for i, stim_time in enumerate(stim_times):
                    plt.axvline(stim_time, color='magenta', linestyle='--', label=f'{pulse_keys[i]}')
        
        plt.title(f'-∆F/F0 for {file_name} \n {roi} (Right Before Conditioning & Right After Conditioning)')
        plt.xlabel('Time Index')
        plt.ylabel('-∆F/F0')
        plt.grid()
        plt.legend(loc='upper right')
        plt.tight_layout()
        plt.show()
