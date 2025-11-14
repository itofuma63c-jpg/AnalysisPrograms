import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from icecream import ic
from pathlib import Path
import tkinter as tk
from tkinter import filedialog
from openpyxl import load_workbook
import xlwings as xw  # マクロを実行するために追加

# データの読み込み
root = tk.Tk()
root.withdraw()
file_path = Path(filedialog.askopenfilename(initialdir='/Volumes/My Passport/FS_ASAP'))
ic(file_path)
data = pd.read_csv(file_path)
file_name = file_path.name
folder_path = file_path.parent

# カラムのリネーム
data.columns = ['Time', 'ROI1', 'ROI2', 'ROI3', 'ROI4']
averaged_data_list = {roi: [] for roi in ['ROI1', 'ROI2', 'ROI3', 'ROI4']}

# パラメータ設定
F0_length = 10
interval = 3
num_intervals = int(15 / interval)
experiment_duration = 5
stim_train_interval = 30

# 'Time'カラムを数値型に変換
data['Time'] = pd.to_numeric(data['Time'], errors='coerce')
closest_to_zero_idx = (data['Time'] - 0).abs().idxmin()
real_exp_duration = data['Time'].iloc[-1] - data['Time'].iloc[closest_to_zero_idx]
fps = real_exp_duration / (len(data.iloc[closest_to_zero_idx:]))
valid_rois = [col for col in data.columns if col.startswith('ROI') and not data[col].isna().all()]

# メインループ
for stim_num in range(2 * experiment_duration):
    first_stim_timing = stim_train_interval * stim_num
    segmented_data = {roi: [] for roi in ['ROI1', 'ROI2', 'ROI3', 'ROI4']}
    # 15秒間のデータを切り出す
    stim_start_idx = (data['Time'] - first_stim_timing).abs().idxmin()
    stim_pre_start_idx = stim_start_idx - F0_length
    stim_end_idx = (data['Time'] - (first_stim_timing + 15)).abs().idxmin()
    filtered_data = data.iloc[stim_pre_start_idx:stim_end_idx + 1].reset_index(drop=True)
    
    offset = 0  # 刺激トレインごとにオフセットをリセット
    
    for interval_num in range(num_intervals):
        # セグメントの開始時刻と終了時刻
        start_time = interval_num * interval + first_stim_timing + offset
        end_time = start_time + interval

        # セグメントの開始インデックスと終了インデックス
        start_idx = (filtered_data['Time'] - start_time).abs().idxmin()
        end_idx = (filtered_data['Time'] - end_time).abs().idxmin()
        # 10データ前を考慮した開始インデックス
        pre_start_idx = max(0, start_idx - F0_length)
        
        # セグメントの取得
        segment = filtered_data.iloc[pre_start_idx:min(end_idx + 1, len(filtered_data))]

        for roi in segmented_data.keys():
            if roi in segment.columns:
                segmented_data[roi].append(segment[roi].reset_index(drop=True))
    
    # 各セグメントの長さを最小値に揃える
    for roi in valid_rois:
        data_list = segmented_data[roi]
        if len(data_list) > 0:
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
pulse_keys = ["first pulse", ]
stim_pulses_idx = [int(stim_time // fps)  + F0_length for stim_time in stim_times]
pre_time_idx = [fps*i for i in np.arange(-F0_length -1, -1)]

# 計算結果を保存する辞書
stim_results = {roi: {key: [] for key in pulse_keys} for roi in averaged_data_list.keys()}

# 計算ループ
for roi, avg_data_list in averaged_data_list.items():
    for stim_num, avg_data in enumerate(avg_data_list):
        # Stim_5の処理をスキップ
        if stim_num == 4:  # Stim_5に相当するデータを除外
            continue

        avg_data = avg_data.reset_index(drop=True)  # インデックスをリセット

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
        for stim_num, delta_f in enumerate(delta_f_data):

            plt.figure(figsize=(8, 6))
            plt.plot(delta_f['Time'], delta_f['-∆F/F0'], label=f'Stimulation {stim_num + 1}', color='b')
            for i, stim_time in enumerate(stim_times):
                # ラベルが重複しないように最初の刺激のみラベルを表示
                if stim_num == 0:
                    plt.axvline(stim_time, color='magenta', linestyle='--', label=f'{pulse_keys[i]}')
                else:
                    plt.axvline(stim_time, color='magenta', linestyle='--')
            plt.title(f'-∆F/F0 for {file_name} \n {roi} (Stimulation {stim_num + 1})')
            plt.xlabel('Time Index')
            plt.ylabel('-∆F/F0')
            plt.grid()
            plt.tight_layout()  # プロットを整える
            plt.legend(loc='upper right')
            plt.show()


  # **stim_results のプロット**
for roi, pulses in stim_results.items():
    if roi in valid_rois:
        plt.figure(figsize=(8, 5))
        for pulse_key, results in pulses.items():
            stimulus_idx = np.arange(1, len(results)+1)
            plt.plot(stimulus_idx, results, marker='o', label=f'{pulse_key}')
        plt.title(f'Stimulation Results for {file_name} {roi}')
        plt.xlabel('Stimulus Index')
        plt.ylabel('-∆F/F0')
        plt.legend()
        plt.grid()
        plt.tight_layout()
        plt.show()
# ファイルパスと名前の設定
original_file_path = file_path  # CSVファイルのフルパス
folder, original_file_name = os.path.split(original_file_path)
output_file_name = 'analysed_' + original_file_name.replace('.csv', '.xlsm')  # .xlsmに変更
output_file_path = os.path.join(folder, output_file_name)

# テンプレートのパスを指定（スクリプトと同じディレクトリに配置）
template_path = Path(__file__).parent / "template.xlsm"  # スクリプトと同じディレクトリに配置

# パスの存在を確認
if not template_path.exists():
    raise FileNotFoundError(f"テンプレートファイルが見つかりません: {template_path}")

# テンプレートブックを読み込む（マクロ保持）
wb = load_workbook(template_path, keep_vba=True)

# 各ROIに対応するシートにデータを書き込む
for roi, delta_f_data in delta_f_over_f_list.items():
    if roi in valid_rois:
        sheet_name = f'{roi}_DeltaF_F0'
        if sheet_name not in wb.sheetnames:
            wb.create_sheet(title=sheet_name)
        ws = wb[sheet_name]
        
        # データを結合
        min_length = min(len(df) for df in delta_f_data)
        processed_data = []
        
        for df in delta_f_data:
            if not set(['Time', '-∆F/F0']).issubset(df.columns):
                raise ValueError(f"Unexpected columns in delta_f_data: {df.columns}")
            df = df.iloc[:min_length].reset_index(drop=True)
            processed_data.append(df)
        
        combined_df = pd.concat([df.set_index('Time') for df in processed_data], axis=1)
        combined_df.columns = [f'Probe_Stim_{i+1}' for i in range(len(delta_f_data))]
        combined_df.reset_index(inplace=True)
        
        # ヘッダーを書き込む
        headers = combined_df.columns.tolist()
        for c_idx, header in enumerate(headers):
            ws.cell(row=1, column=c_idx+1, value=header)
        
        # データを書き込む（セルA2から）
        for r_idx, row in combined_df.iterrows():
            for c_idx, value in enumerate(row):
                ws.cell(row=r_idx+2, column=c_idx+1, value=value)  # ヘッダーのため+2

# **stim_results を Excel に保存**
for roi, pulses in stim_results.items():
    if roi in valid_rois:
        sheet_name = f'{roi}_StimResults'
        if sheet_name not in wb.sheetnames:
            wb.create_sheet(title=sheet_name)
        ws = wb[sheet_name]
        
        # pulses 辞書を DataFrame に変換
        stim_results_df = pd.DataFrame(pulses)
        
        # ヘッダーを書き込む
        headers = stim_results_df.columns.tolist()
        for c_idx, header in enumerate(headers):
            ws.cell(row=1, column=c_idx+1, value=header)
        
        # データを書き込む（セルA2から）
        for r_idx, row in stim_results_df.iterrows():
            for c_idx, value in enumerate(row):
                ws.cell(row=r_idx+2, column=c_idx+1, value=value)  # ヘッダーのため+2

# ブックを保存（マクロを保持）
wb.save(output_file_path)
print('マクロ有効なExcelファイルの保存が完了しました')

# **stim_results のプロット**
for roi, pulses in stim_results.items():
    if roi in valid_rois:
        plt.figure(figsize=(8, 5))
        for pulse_key, results in pulses.items():
            stimulus_idx = np.arange(1, len(results)+1)
            plt.plot(stimulus_idx, results, marker='o', label=f'{pulse_key}')
        plt.title(f'Stimulation Results for {file_name} {roi}')
        plt.xlabel('Stimulus Index')
        plt.ylabel('-∆F/F0')
        plt.legend()
        plt.grid()
        plt.tight_layout()
        plt.show()

# **オプション: personal.xlsb のマクロを実行**
def run_personal_macro(file_path):
    try:
        # Excelアプリケーションを起動
        app = xw.App(visible=False)
        # .xlsm ファイルを開く
        wb = app.books.open(file_path)
        
        # personal.xlsb のマクロを実行
        # マクロ名を正確に指定（例: "PlotStimuliWithSmoothLineAndMarkers"）
        app.macro('personal.xlsb!PlotStimuliWithSmoothLineAndMarkers')()
        
        # 保存して閉じる
        wb.save()
        wb.close()
    except Exception as e:
        print(f"Error running macro: {e}")
    finally:
        app.quit()

# マクロを実行する（必要に応じてコメントを外す）
run_personal_macro(output_file_path)
