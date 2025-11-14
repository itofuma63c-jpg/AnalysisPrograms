#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Nov 19 17:37:32 2024

ToolBox.py
"""

import os
import tkinter as tk
from tkinter import filedialog
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def select_folder():
    root = tk.Tk()
    root.withdraw()
    folder_path = filedialog.askdirectory(title="フォルダを選択してください", initialdir="/Volumes/My Passport/FS_GCaMP")
    return folder_path

def find_entry(part_of_name, folder_path):
    for entry in os.listdir(folder_path):  # 修正: os.path.listdir → os.listdir
        if part_of_name in entry:
            entry_path = os.path.join(folder_path, entry)
            return entry_path
        
def dff0_calculate(result_file_path, frames_before=60):
    if result_file_path:
        # ディレクトリ名とファイルパスの処理
        dir_path = os.path.dirname(result_file_path)
        dir_name = os.path.basename(dir_path)
        exp_dir_path = os.path.dirname(dir_path)
        exp_dir_name = os.path.join(exp_dir_path)
        
        # CSVファイルを読み込む
        df_f = pd.read_csv(result_file_path, index_col=0)
        df_dFF0 = pd.DataFrame()  # 新しいデータフレームを作成

        # 偶数列から奇数列の値を引いて新しいデータフレームを作成
        for i in range(0, len(df_f.columns)-1, 2):
            col_dend = df_f.columns[i]  # 偶数列
            col_bg = df_f.columns[i + 1]  # 奇数列
            F = df_f[col_dend] - df_f[col_bg]  # 背景を引いた値
            F0 = F[:frames_before].mean()  # 最初の frames_before フレームの平均を計算
            deltaF = F - F0  # ΔFを計算
            dFF0 = deltaF / F0  # ΔF/F0を計算
            df_dFF0[f'cell_{i//2 + 1}'] = dFF0  # 計算結果を新しいデータフレームに追加

        # グラフを描画する（オプション）
        df_dFF0.plot(title=f'ΔF/F0 {dir_name}')
        plt.xlabel('frame')
        plt.ylabel('ΔF/F0')
        plt.show()

        # データフレームをCSVとして出力
        output_path = os.path.join(dir_path, f'{dir_name}_dFF0.csv')
        df_dFF0.to_csv(output_path, index=False)
        print(f"CSVファイルとして保存しました: {output_path}")
        return df_dFF0

    else:
        print("ファイルが選択されませんでした。")
