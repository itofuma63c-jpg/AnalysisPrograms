import tkinter as tk
from tkinter import filedialog
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import make_interp_spline
import os

def load_csv():
    # ファイル選択ダイアログを開く
    filepath = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv")])
    if not filepath:
        return None, None
    # CSVファイルを読み込む、インデックスとヘッダーが考慮される
    df = pd.read_csv(filepath, index_col=0)
    return df, filepath

def process_data(df, bin_size):
    # bin_sizeごとにデータを区切る
    num_bins = len(df) // bin_size
    results = []
    max_values = []
    mode_values = []
    
    for i in range(num_bins):
        # 各binを切り出す
        bin_data = df.iloc[i * bin_size:(i + 1) * bin_size]
        # 最頻値を求める
        mode_value = bin_data.mode().iloc[0, 0] if not bin_data.mode().empty else None
        # 最大値を求める
        max_value = bin_data.max().iloc[0]
        
        # 最大値と最頻値の差を計算
        if mode_value is not None:
            max_mode_diff = max_value - mode_value
            results.append(max_mode_diff)
        else:
            results.append(None)  # 最頻値が定義できない場合
        max_values.append(max_value)
        mode_values.append(mode_value)

    return results, max_values, mode_values

def save_results(results, max_values, mode_values, filepath):
    # ファイルパスを構築
    dirname = os.path.dirname(filepath)
    output_path = os.path.join(dirname, 'output.csv')
    # 結果をCSVファイルに保存
    result_df = pd.DataFrame({
        'Max-Mode Difference': results,
        'Maximum Value': max_values,
        'Mode Value': mode_values
    })
    result_df.to_csv(output_path, index=False)

def plot_results(x, y, title, xlabel, ylabel):
    # 散布図を表示し、平滑線を描画
    plt.scatter(x, y, color='blue', label='Data Points')
    # 平滑線のためのスプライン補間
    x_new = np.linspace(min(x), max(x), 300)
    spl = make_interp_spline(x, y, k=3)  # 3次のスプライン補間
    y_smooth = spl(x_new)
    plt.plot(x_new, y_smooth, color='red', label='Smooth Line')
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend()
    plt.show()

def main():
    root = tk.Tk()
    root.withdraw()  # GUIのルートウィンドウを非表示にする
    df, filepath = load_csv()
    if df is not None:
        bin_size = 50  # ここでbinのサイズを設定
        results, max_values, mode_values = process_data(df, bin_size)
        save_results(results, max_values, mode_values, filepath)
        plot_results(range(len(results)), results, 'Difference between Max and Mode across Bins', 'Bin Index', 'Max - Mode Difference')
        plot_results(range(len(max_values)), max_values, 'Maximum Values across Bins', 'Bin Index', 'Maximum Value')
        plot_results(range(len(mode_values)), mode_values, 'Mode Values across Bins', 'Bin Index', 'Mode Value')

if __name__ == "__main__":
    main()
