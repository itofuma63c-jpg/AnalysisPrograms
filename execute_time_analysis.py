#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Aug 20 19:51:37 2024

@author: macuser
"""

import pandas as pd
import matplotlib.pyplot as plt
from tkinter import Tk
from tkinter import filedialog

# GUIでファイル選択ダイアログを表示
root = Tk()
root.withdraw()  # Tkinterのメインウィンドウを非表示にする

file_path = filedialog.askopenfilename(
    title="CSVファイルを選択してください",
    filetypes=[("CSV files", "*.csv")],
    defaultextension=".csv"
)

if file_path:
    # CSVファイルを読み込んでデータフレームを作成
    df = pd.read_csv(file_path, index_col=0)  # 1列目をインデックスとして読み込む

    # DataFrameのindexを抽出してSeriesに変換
    index_series = pd.Series(df.index)

    # n+1番目の値からn番目の値を引いた新しいSeriesを作成
    diff_series = index_series.diff().shift(-1)
    print(diff_series.mean())
    # diff_seriesを折れ線グラフとして出力
    plt.figure(figsize=(8, 6))
    plt.plot(diff_series, marker='o', linestyle='-', color='b')
    plt.title("Difference Between Indexes (n+1 - n)")
    plt.xlabel("Index")
    plt.ylabel("Difference")
    plt.grid(True)
    plt.show()

    # diff_seriesをCSVファイルに出力
    output_file_path = 'diff_series_output2.csv'  # 保存先のパスを指定
    diff_series.to_csv(output_file_path, index=False)

    print(f"CSVファイルが {output_file_path} に保存されました。")
else:
    print("CSVファイルが選択されませんでした。")
