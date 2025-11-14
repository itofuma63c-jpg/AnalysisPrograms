#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Aug 23 15:13:36 2024

@author: macuser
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
file_name_with_extension = os.path.basename(file_path)
file_name, _ = os.path.splitext(file_name_with_extension)
dir_name = os.path.dirname(file_name)


if file_path:
    # CSVファイルを読み込み、1列目をインデックスとして設定
    df = pd.read_csv(file_path, index_col=0)

    # 401行目から200行ごとに1の数をカウントする
    one_counts = []
    start_row = 400  # Pythonのインデックスは0から始まるので、401行目はインデックス400

    while start_row < len(df):
        # 200行ごとのデータを抽出
        sub_df = df.iloc[start_row:start_row + 200]
        
        # 1の数をカウントしてリストに追加
        one_count = (sub_df == 1).sum().sum()
        one_counts.append(one_count)
        
        # 次の200行に移動
        start_row += 200

    # 結果を表示
    print(one_counts)

    # 折れ線グラフを作成して表示
    x_values = [1 + i for i in range(len(one_counts))]
    plt.figure(figsize=(10, 4))
    plt.plot(x_values, one_counts, marker='o')
    plt.title(f"Firing Rate: {file_name}")
    plt.xlabel("Second")
    plt.ylabel("Firing Rate")
    plt.grid(True)
    plt.show()

else:
    print("CSVファイルが選択されませんでした。")
