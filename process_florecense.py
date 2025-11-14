import pandas as pd
import numpy as np
import os
import tkinter as tk
from tkinter import filedialog
import matplotlib.pyplot as plt
from icecream import ic

window_size = 500
delay = 200*window_size
conditioning_time = 120

def calculate_and_plot_signal_with_time():
    # GUIで処理対象のCSVファイルを選択
    root = tk.Tk()
    root.withdraw()
    file_path = filedialog.askopenfilename(
        filetypes=[("CSV files", "*.csv")],
        title="Select a CSV file with fluorescence data"
    )

    if not file_path:
        print("処理対象のファイルが選択されていません。終了します。")
        return

    # 処理対象ファイルのフォルダと名前を取得
    folder_path = os.path.dirname(file_path)
    base_file_name = os.path.basename(file_path)
    parent_path = os.path.dirname(folder_path)  # folder_path の親ディレクトリ
    
    # "_F_values.csv" を含むファイルを探す
    f_values_files = [f for f in os.listdir(folder_path) if "_F_values.csv" in f]
    if not f_values_files:
        print("時間情報が含まれるファイル('_F_values.csv')が見つかりません。")
        return
    
    # 時間情報が記載されたCSVを読み込む
    f_values_file_path = os.path.join(folder_path, f_values_files[0])
    time_data = pd.read_csv(f_values_file_path)
    if time_data.empty or time_data.shape[1] < 1:
        print(f"時間情報が不正です。ファイル: {f_values_file_path}")
        return
    time_index = time_data.iloc[:, 0]  # 一列目を時間データとして取得

    try:
        # 処理対象データを読み込む
        data = pd.read_csv(file_path)
        data = data.drop(columns=[' '], errors='ignore')  # 不要な列を削除
        
        # 列数の確認（蛍光分子とバックグラウンドが対になっていることを想定）
        num_columns = data.shape[1]
        if num_columns % 2 != 0:
            print("データ列数が不正です。2n列形式を確認してください。")
            return

        num_cells = num_columns // 2  # 細胞数
        results = {"Time": time_index}  # 結果に時間データを含める

        # 各細胞に対して処理を実行
        for cell in range(1, num_cells + 1):
            # 列データを取得
            print(cell)
            fluorescence = data.iloc[:, 2 * (cell - 1)]
            background = data.iloc[:, 2 * (cell - 1) + 1]

            # バックグラウンド平均を500行ごとに計算
            background_mean = background.groupby(np.arange(len(background)) // 500).transform('mean')

            # 実際の蛍光シグナルを計算
            signal = fluorescence - background_mean

            # 細胞ごとの結果DataFrameを作成
            cell_results_df = pd.DataFrame({
                "Time": time_index,
                f"Cell{cell}_Signal": signal
            })

            # 出力フォルダを親ディレクトリに作成
            output_folder = os.path.join(parent_path, f"signal_{os.path.basename(folder_path)}")
            os.makedirs(output_folder, exist_ok=True)

            # 出力ファイル名を細胞ごとに生成
            f_values_base_name = os.path.splitext(f_values_files[0])[0]
            output_file_name = f"Cell{cell}_{f_values_base_name}_processed_signal.csv"
            output_path = os.path.join(output_folder, output_file_name)

            # 結果をCSVに保存
            cell_results_df.to_csv(output_path, index=False)
            print(f"Cell {cell} の処理が完了しました。結果は以下に保存されました:\n{output_path}")

            # シグナルデータをプロット
            data_name = os.path.basename(folder_path)
            plt.figure(figsize=(15, 6))
            plt.plot(cell_results_df["Time"] - conditioning_time, cell_results_df[f"Cell{cell}_Signal"], label=f"{data_name}: Cell {cell} Signal")
            plt.xlabel("Time")
            plt.ylabel("Signal")
            plt.title(f"{os.path.basename(f_values_base_name)}:Cell {cell} Signal over Time")
            plt.legend()
            plt.grid()
            plt.show()

    except Exception as e:
        print(f"エラーが発生しました: {e}")

if __name__ == "__main__":
    calculate_and_plot_signal_with_time()