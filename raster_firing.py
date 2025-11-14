# -*- coding: utf-8 -*-
"""
Created on Mon Aug 26 14:59:24 2024

@author: Shinya-XPS310
"""

import tkinter as tk
from tkinter import filedialog
import pandas as pd
import matplotlib.pyplot as plt
import os

root = tk.Tk()
root.withdraw()
# CSVファイルのパスを指定
file_path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv")])
file_name_with_extension = os.path.basename(file_path)
file_name, _ = os.path.splitext(file_name_with_extension)
dir_name = os.path.dirname(file_name)

# CSVファイルを読み込む
data = pd.read_csv(file_path)

# 特定のROI列を選択（例: ROI1）
data_name = 'ROI1'
roi_data = data[data_name][400:]

# roi_dataを12000データごとに区切って新しいDataFrameに変換
chunk_size = 12000
chunks = [roi_data[i:i + chunk_size].values for i in range(0, len(roi_data), chunk_size)]
new_df = pd.DataFrame(chunks)
# new_dfの行を反転させる
new_df_inverted = new_df.iloc[::-1].reset_index(drop=True)


for i in range(new_df.shape[0]):
    one_counts = []
    firing_df = new_df.iloc[i]
    start_row = 0
  
    while start_row < len(firing_df):
        sub_df = firing_df.iloc[start_row:start_row + 200]
        
        # 1の数をカウントしてリストに追加
        one_count = (sub_df == 1).sum().sum()
        one_counts.append(one_count)
        
        # 次の200行に移動
        start_row += 200
        
    x_values = [1 + i for i in range(len(one_counts))]
    plt.figure(figsize=(10, 4))
    plt.plot(x_values, one_counts, marker='o')
    plt.title(f"Firing Rate: {data_name} {i}min")
    plt.xlabel("Second")
    plt.ylabel("Firing Rate")
    plt.grid(True)
    plt.show()
    

time_index = new_df.columns / 200.0
# ラスタープロットの作成
plt.figure(figsize=(10, 4), dpi=300)
plt.imshow(new_df_inverted, aspect='auto', cmap='binary', interpolation='none', extent=[time_index.min(), time_index.max(), 0, len(new_df)])

# ラベルとタイトルの設定
plt.xlabel('Time Index')
plt.ylabel('Chunk Index')
plt.title(f'Raster Plot: {data_name}')


# y軸を反転して上が0になるようにする
plt.gca().invert_yaxis()

# プロットの表示
plt.show()

