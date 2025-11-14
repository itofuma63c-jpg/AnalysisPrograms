# -*- coding: utf-8 -*-
"""
Created on Mon Sep  8 11:54:21 2025

@author: sklab
"""

import pandas as pd
import numpy as np
import os
import tkinter as tk
from tkinter import filedialog
import matplotlib.pyplot as plt
from icecream import ic

def calculate_and_plot_signal_with_time(input_file_path, output_file_path):
    # 処理対象ファイルのフォルダと名前を取得
    folder_path = os.path.dirname(input_file_path)

    # "_F_values.csv" を含むファイルを探す
    f_values_files = [f for f in os.listdir(folder_path) if "_F_values.csv" in f]
    if not f_values_files:
        print("時間情報が含まれるファイル('_F_values.csv')が見つかりません。")
        return

    # 時間情報を読み込み
    f_values_file_path = os.path.join(folder_path, f_values_files[0])
    time_data = pd.read_csv(f_values_file_path)
    if time_data.empty or time_data.shape[1] < 1:
        print(f"時間情報が不正です。ファイル: {f_values_file_path}")
        return
    time_index = time_data.iloc[:, 0]  # 一列目を時間データとして取得

    try:
        # 処理対象データを読み込み
        data = pd.read_csv(input_file_path)
        data = data.drop(columns=[' '], errors='ignore')  # 不要な列を削除

        # 列数チェック
        num_columns = data.shape[1]
        if num_columns % 2 != 0:
            print("データ列数が不正です。2n列形式を確認してください。")
            return

        num_cells = num_columns // 2  # 細胞数

        # 出力ファイル名のベース部分を作成
        base, ext = os.path.splitext(output_file_path)

        # 各細胞ごとに処理して個別CSVに保存
        for cell in range(1, num_cells + 1):
            fluorescence = data.iloc[:, 2 * (cell - 1)]
            background = data.iloc[:, 2 * (cell - 1) + 1]

            # バックグラウンド平均を500行ごとに計算
            background_mean = background.groupby(np.arange(len(background)) // 500).transform('mean')

            # 実際の蛍光シグナルを計算
            signal = fluorescence - background_mean

            # 細胞ごとの結果DataFrame
            cell_results_df = pd.DataFrame({
                "Time": time_index,
                f"Cell{cell}_Signal": signal
            })

            # ファイル名にcell番号を追加
            cell_file_path = f"{base}_cell{cell}{ext}"

            # CSV保存
            cell_results_df.to_csv(cell_file_path, index=False, encoding="utf-8-sig")
            print(f"Cell{cell} の結果を保存しました: {cell_file_path}")

    except Exception as e:
        print(f"エラーが発生しました: {e}")



if __name__ == "__main__":
    calculate_and_plot_signal_with_time()