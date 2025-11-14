#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Oct 15 19:01:12 2024

@author: macuser
"""
import tkinter as tk
from tkinter import filedialog
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

    
def dff0_calculate(result_file_path):
    if result_file_path:
        # ディレクトリ名とファイルパスの処理
        dir_path = os.path.dirname(result_file_path)
        dir_name = os.path.basename(dir_path)
        
        # CSVファイルを読み込む
        df_f = pd.read_csv(file_path, index_col=0)
        print(df_f)
        df_dFF0 = pd.DataFrame()  # 新しいデータフレームを作成

        # 偶数列から奇数列の値を引いて新しいデータフレームを作成
        for i in range(0, len(df_f.columns)-1, 2):
            print(i)
            col_dend = df_f.columns[i]  # 偶数列
            col_bg = df_f.columns[i + 1]  # 奇数列
            F = df_f[col_dend] - df_f[col_bg]  # 背景を引いた値
            F0 = F[:30].mean()  # 最初の30フレームの平均を計算
            deltaF = F - F0  # ΔFを計算
            dFF0 = deltaF / F0  # ΔF/F0を計算
            print(dFF0[:30].mean())
            df_dFF0[f'dendrite_{i//2 + 1}'] = dFF0  # 計算結果を新しいデータフレームに追加

        # 新しいデータフレームを表示
        print(df_dFF0)

        # グラフを描画する（オプション）
        df_dFF0.plot(title=f'ΔF/F0 {dir_name}')
        plt.xlabel('frame')
        plt.ylabel('ΔF/F0')
        plt.show()

        # データフレームをCSVとして出力
        output_path = os.path.join(dir_path, f'{dir_name}_dFF0.csv')
        df_dFF0.to_csv(output_path, index=False)
        print(f"CSVファイルとして保存しました: {output_path}")

    else:
        print("ファイルが選択されませんでした。")
    
if __name__ == "__main__":
    
    # ファイルダイアログでCSVファイルのパスを取得
    root = tk.Tk()
    root.withdraw()  # メインウィンドウを非表示にする

    file_path = filedialog.askopenfilename(
        filetypes=[("CSV files", "*.csv")]
        )

    dff0_calculate(file_path)