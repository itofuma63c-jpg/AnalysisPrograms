#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Aug 23 15:16:42 2024

@author: macuser
"""
import tkinter as tk
from tkinter import filedialog
import pandas as pd
import matplotlib.pyplot as plt

root = tk.Tk()
root.withdraw()
# CSVファイルのパスを指定
file_path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv")])

# CSVファイルを読み込む
data = pd.read_csv(file_path)

# 特定のROI列を選択（例: ROI1）
cell_data = data['ROI1'][400:]


# 時間スケールの設定 (200行が1秒に相当)
time_index = (cell_data.index - 400) / 200.0  # 秒に変換

# ラスタープロットの作成
plt.figure(figsize=(40, 10), dpi=200)
plt.imshow(cell_data.T, aspect='auto', cmap='binary', interpolation='none', extent=[time_index.min(), time_index.max(), 0, cell_data.shape[1]])

# ラベルとタイトルの設定
plt.xlabel('Time (seconds)')
plt.ylabel('Cells')
plt.title('Raster Plot of Multiple Cells Data before No Stimuli')

# プロットの表示
plt.show()