import os
import re
import pandas as pd
import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import filedialog, ttk
import numpy as np
import matplotlib.cm as cm

# 保存先ディレクトリのマッピング
SAVE_PATHS = {
    '20Hz': '/Volumes/My Passport/FS_GCaMP/仕分け済みデータ/20Hz/200pls/10V',
    '40Hz': '/Volumes/My Passport/FS_GCaMP/仕分け済みデータ/40Hz/200pls/10V',
    '59Hz': '/Volumes/My Passport/FS_GCaMP/仕分け済みデータ/59Hz/200pls/10V',
    '77Hz': '/Volumes/My Passport/FS_GCaMP/仕分け済みデータ/77Hz/200pls/10V'
}

def natural_sort_key(s):
    return [int(text) if text.isdigit() else text.lower() for text in re.split(r'(\d+)', s)]

def select_folder():
    root = tk.Tk()
    root.withdraw()
    folder_path = filedialog.askdirectory(title="フォルダを選択してください", initialdir='/Volumes/My Passport/FS_GCaMP')
    if not folder_path:
        print("フォルダが選択されませんでした。")
        exit()
    return folder_path

def dff0_calculate(results_file_path, plot_name, F0):
    if not os.path.exists(results_file_path):
        print(f"ファイルが存在しません: {results_file_path}")
        return None
    
    try:
        df_f = pd.read_csv(results_file_path, index_col=0)
        print(df_f)
    except Exception as e:
        print(f"CSVファイルの読み込みエラー: {e}")
        return None

    df_dFF0 = pd.DataFrame()

    for i in range(0, len(df_f.columns)-1, 2):
        col_dend = df_f.columns[i]
        col_bg = df_f.columns[i + 1]
        
        # デンドライト信号と背景信号の差を求める
        F = df_f[col_dend] - df_f[col_bg]
        
        # `F0`が`NaN`ではないか確認
        if pd.isna(F0.iloc[i // 2]):
            print(f"F0が`NaN`です。列: {col_dend}")
            continue
        
        # `ΔF/F0`を計算
        deltaF = F - F0.iloc[i // 2]
        dFF0 = deltaF / F0.iloc[i // 2]
        
        df_dFF0[f'cell_{i//2 + 1}'] = dFF0

    df_dFF0.index = df_dFF0.index * 0.5  # 時間軸を秒に変更
    df_dFF0.index.name = "Time (s)"
    
    # `NaN`のチェック
    if df_dFF0.isna().all().all():
        print("すべての値が`NaN`です。`F0`の計算に問題があるかもしれません。")
    else:
        print(df_dFF0)
    
    df_dFF0.plot(title=f'ΔF/F0 {plot_name}')
    plt.xlabel('frame')
    plt.ylabel('ΔF/F0')
    plt.show()

    output_path = os.path.join(os.path.dirname(results_file_path), "dFF0_output.csv")
    df_dFF0.to_csv(output_path, index=False)
    print(f"結果を保存しました: {output_path}")

    return df_dFF0

def create_combined_df(df_list):
    combined_data = pd.DataFrame()

    for cell_index in range(1, len(df_list[0].columns) + 1):
        cell_data = {}
        for trial_index, df in enumerate(df_list, start=1):
            if f'cell_{cell_index}' in df.columns:
                cell_data[f"Trial_{trial_index}"] = df[f'cell_{cell_index}'].values
        cell_df = pd.DataFrame(cell_data)
        cell_df.index.name = 'Time (s)'

        # `combined_data` に `cell_df` を階層型カラムとして結合
        if combined_data.empty:
            combined_data = pd.concat({f'cell_{cell_index}': cell_df}, axis=1)
        else:
            # 新しく作成された `cell_df` を階層型として `combined_data` に結合
            combined_data = pd.concat([combined_data, pd.concat({f'cell_{cell_index}': cell_df}, axis=1)], axis=1)

    return combined_data

def save_and_plot(combined_data, output_folder, exp_name):
    file_name = exp_name + 'combined_data.csv'
    output_file = os.path.join(output_folder, file_name)
    combined_data.to_csv(output_file, index=True)
    print(f'File saved: {output_file}')

    # 階層型カラムの最上位のインデックス（各細胞のラベル）を取得
    for cell in combined_data.columns.levels[0]:
        df_cell = combined_data.xs(cell, axis=1, level=0)  # 修正点：`loc`から`xs`へ変更

        # プロット用設定
        num_trials = len(df_cell.columns)
        colors = cm.viridis(np.linspace(0, 1, num_trials))

        # 各トライアルのプロット
        plt.figure(figsize=(10, 6))
        for i, trial in enumerate(df_cell.columns):
            plt.plot(df_cell.index, df_cell[trial], label=trial, color=colors[i])

        plt.title(exp_name + ': ' + cell)
        plt.xlabel('Time (s)')
        plt.ylabel('ΔF/F0')
        plt.legend(title='Trials', loc='upper right')
        plt.show()

def execute_process():
    selected_freq = freq_var.get()
    if selected_freq == '':
        print('刺激頻度が選択されていません')
        return
    
    exp_folder_path = select_folder() 
    exp_name = os.path.basename(exp_folder_path)
    df_list = []

    F0 = None  # 最初の60フレームのF0を格納する変数

    # フォルダを自然順にソートして処理する
    for trial_folder in sorted(os.listdir(exp_folder_path), key=natural_sort_key):
        if trial_folder.startswith('ac') and trial_folder[2:].isdigit():
            trial_num = int(trial_folder[2:])  # フォルダ名から番号を取得
            trial_folder_path = os.path.join(exp_folder_path, trial_folder)
            print(f'Processing trial number: {trial_num}')
            print(trial_folder)
            
            # ファイル名の完全一致を探す
            for file_name in os.listdir(trial_folder_path):
                if file_name == 'Results.csv':  # 完全一致をチェック
                    results_file_path = os.path.join(trial_folder_path, file_name)
                    print(f'Found results file: {results_file_path}')
                    
                    # F0をac1の最初の60フレームから計算
                    if trial_num == 1:
                        try:
                            df_f = pd.read_csv(results_file_path, index_col=0)
                            # F0の計算を明示的に列名を指定して行う
                            dendrite_columns = df_f.columns[0::2]  # デンドライトの列名を取得（奇数列）
                            background_columns = df_f.columns[1::2]  # 背景の列名を取得（偶数列）
                            dendrite_values = df_f[dendrite_columns].iloc[:60].to_numpy()
                            background_values = df_f[background_columns].iloc[:60].to_numpy()

                            # デンドライトと背景の引き算（対応する要素ごとの引き算）
                            F0_values = dendrite_values.mean(axis=0) - background_values.mean(axis=0)
                            cell_indices = [f'cell_{i+1}' for i in range(len(F0_values))]
                            F0 = pd.Series(F0_values, index=cell_indices)
                            print(F0)
                            df = dff0_calculate(results_file_path, trial_folder, F0)  # dff0計算を追加
                            if df is not None:
                                df_list.append(df)
                            print(f'Calculated F0 from trial ac1: {F0}')
                        except Exception as e:
                            print(f"CSVファイルの読み込みエラー: {e}")
                            return None
                    # ac1以外のトライアルでdFF0を計算
                    else:
                        df = dff0_calculate(results_file_path, trial_folder, F0)  # dff0計算を追加
                        if df is not None:
                            df_list.append(df)

    # すべてのトライアルデータを結合し、保存する処理を追加
    if df_list:
        combined_data = create_combined_df(df_list)
        save_and_plot(combined_data, SAVE_PATHS[selected_freq], exp_name)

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
