import os
import pandas as pd
import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import filedialog, ttk

# 保存先ディレクトリのマッピング
SAVE_PATHS = {
    '20Hz': '/Volumes/My Passport/FS_GCaMP/仕分け済みデータ/20Hz/200pls/10V',
    '40Hz': '/Volumes/My Passport/FS_GCaMP/仕分け済みデータ/40Hz/200pls/10V',
    '59Hz': '/Volumes/My Passport/FS_GCaMP/仕分け済みデータ/59Hz/200pls/10V',
    '77Hz': '/Volumes/My Passport/FS_GCaMP/仕分け済みデータ/77Hz/200pls/10V'
}

def select_folder():
    root = tk.Tk()
    root.withdraw()
    folder_path = filedialog.askdirectory(title="フォルダを選択してください", initialdir='/Volumes/My Passport/FS_GCaMP')
    if not folder_path:
        print("フォルダが選択されませんでした。")
        exit()
    return folder_path

def dff0_calculate(results_file_path, plot_name, frames_before=60):
    if not os.path.exists(results_file_path):
        print(f"ファイルが存在しません: {results_file_path}")
        return None
    
    try:
        df_f = pd.read_csv(results_file_path, index_col=0)
    except Exception as e:
        print(f"CSVファイルの読み込みエラー: {e}")
        return None

    df_dFF0 = pd.DataFrame()

    for i in range(0, len(df_f.columns)-1, 2):
        col_dend = df_f.columns[i]
        col_bg = df_f.columns[i + 1]
        F = df_f[col_dend] - df_f[col_bg]
        F0 = F[:frames_before].mean()
        if F0 == 0:
            print(f"F0がゼロです。列: {col_dend}")
            F0 = 1
        deltaF = F - F0
        dFF0 = deltaF / F0
        df_dFF0[f'cell_{i//2 + 1}'] = dFF0

    # インデックスを時間（秒）に変換
    df_dFF0.index = df_dFF0.index * 0.5
    df_dFF0.index.name = 'Time (s)'

    df_dFF0.plot(title=f'ΔF/F0 {plot_name}')
    plt.xlabel('Time (s)')
    plt.ylabel('ΔF/F0')
    plt.show()

    return df_dFF0

def create_combined_dataframe(df_list):
    combined_data = None

    for cell_index in range(1, len(df_list[0].columns) + 1):
        cell_data = {}
        for trial_index, df in enumerate(df_list, start=1):
            if f'cell_{cell_index}' in df.columns:
                cell_data[f'Trial {trial_index}'] = df[f'cell_{cell_index}'].values
        combined_df = pd.DataFrame(cell_data)
        combined_df.index.name = 'Time (s)'
        
        # 最初のデータフレームの場合は combined_data に直接代入
        if combined_data is None:
            combined_data = pd.concat({f'cell_{cell_index}': combined_df}, axis=1)
        else:
            combined_data = pd.concat([combined_data, pd.concat({f'cell_{cell_index}': combined_df}, axis=1)], axis=1)

    return combined_data

def save_and_plot_combined_data(combined_data, output_folder):
    # 全体のデータを保存
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    output_file = os.path.join(output_folder, f'combined_data.csv')
    combined_data.to_csv(output_file, index=True)
    print(f"保存しました: {output_file}")

    # 細胞ごとのデータをプロット
    for cell in combined_data.columns.levels[0]:
        if cell in combined_data.columns.levels[0]:  # 実際に存在するカラムを確認
            df_cell = combined_data[cell]
            df_cell.plot(title=cell)
            plt.xlabel('Time (s)')
            plt.ylabel('ΔF/F0')
            plt.legend(title='Trials')
            plt.show()

def execute_process():
    # 選択された周波数を取得
    selected_freq = freq_var.get()
    if selected_freq == '':
        print("周波数が選択されていません。")
        return

    if selected_freq not in SAVE_PATHS:
        print("無効な周波数が選択されました。")
        return

    exp_folder_path = select_folder() 
    exp_name = os.path.basename(exp_folder_path)
    df_list = []
    trial_num = 1

    for trial_folder in os.listdir(exp_folder_path):
        if f'ac{trial_num}' in trial_folder:
            trial_folder_path = os.path.join(exp_folder_path, trial_folder)
            trial_num += 1
            for file_name in os.listdir(trial_folder_path):
                if 'Results.csv' == file_name:
                    results_file_path = os.path.join(trial_folder_path, file_name)
                    plot_name = f'{exp_name} ac{trial_num}'
                    df_dFF0 = dff0_calculate(results_file_path, plot_name)
                    if df_dFF0 is not None:
                        df_list.append(df_dFF0)

    # データフレームを細胞ごとに結合し、トライアルをカラムとして設定
    if df_list:
        combined_data = create_combined_dataframe(df_list)
        if combined_data is not None:
            save_and_plot_combined_data(combined_data, SAVE_PATHS[selected_freq])

# GUIの設定
root = tk.Tk()
root.title("Frequency Selector")

def on_closing():
    root.quit()
    root.destroy()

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
