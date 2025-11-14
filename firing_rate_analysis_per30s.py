# -*- coding: utf-8 -*-
"""
Created on Fri Aug 23 10:35:55 2024

@author: Shinya-XPS310
"""
import tkinter as tk
from tkinter import filedialog
import pandas as pd
import matplotlib.pyplot as plt
import os

# ファイル選択のためのGUIを作成
root = tk.Tk()
root.withdraw()  # ルートウィンドウを隠す

# ファイルダイアログを開き、CSVファイルを選択
file_path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv")])

if file_path:
    
    file_name_with_extension = os.path.basename(file_path)
    file_name, _ = os.path.splitext(file_name_with_extension)
    dir_name = os.path.dirname(file_name)
    # CSVファイルを読み込み、1列目をインデックスとして設定
    df = pd.read_csv(file_path, index_col=0)

    # 401行目から200行ごとに1の数をカウントする
    one_counts = []
    start_row = 400  # Pythonのインデックスは0から始まるので、401行目はインデックス400

    while start_row < len(df):
      
        window_size = 6000
        sub_df = df.iloc[start_row:start_row + window_size]
    
        one_count = (sub_df == 1).sum().sum()
        one_counts.append(one_count)

        start_row += window_size

    # 結果を表示
    print(one_counts)
    
    x_values = [30 + i*30 for i in range(len(one_counts))]

    # 折れ線グラフを作成して表示
    plt.plot(x_values, one_counts, marker='o')
    plt.title(f"Firing per 30 second (Data: {file_name}")
    plt.xlabel("second")
    plt.ylabel("Firing frequency")
    plt.grid(True)
    
    save_path = os.path.join(dir_name, f"{file_name}_firing_per30s")
    plt.savefig(save_path)
    
    plt.show()
    
    

else:
    print("CSVファイルが選択されませんでした。")

