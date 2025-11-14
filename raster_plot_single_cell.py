#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Aug 24 14:00:09 2024

@author: macuser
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
data_name = '0822_06'
roi_data = data[data_name]

time_index = (roi_data.index - 400) / 200.0
# ラスタープロットの作成
plt.figure(figsize=(10, 4), dpi=300)
plt.imshow([roi_data], aspect='auto', cmap='binary', interpolation='none', extent=[time_index.min(), time_index.max(), 0, 1])

# ラベルとタイトルの設定
plt.xlabel('Time Index')
plt.title(f'Raster Plot: {file_name} ')

# プロットの表示
plt.show()
