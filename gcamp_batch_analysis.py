# -*- coding: utf-8 -*-
"""
Created on Tue Jul  8 10:42:17 2025

@author: sklab
"""

#!/usr/bin/env python
# gcamp_batch_analysis_to_excel.py
# -----------------------------------------
# ImageJ で出力した *_mean.csv 群を読み込み，
# ・F0（最初の BASELINE_LEN frame の平均）
# ・ΔF/F0
# ・ΔF/F0 の最大値とそのフレーム
# を細胞ごとにまとめ，各 TIFF ごとに 1 sheet として
# **1 つの Excel ファイル** (summary.xlsx) に出力し，
# さらに細胞ごと **＋ 実験 trial ごと** のグラフを描画する
# -----------------------------------------
import os
import tkinter as tk
from tkinter import filedialog, messagebox
import pandas as pd
import re
import matplotlib.pyplot as plt

# -------- ユーザ設定 --------
BASELINE_LEN = 20       # F0 計算に使うフレーム数
ORDER = [               # 解析順を決めるキーワード
    "Before_1x", "Before_2x", "Before_4x", "Before_8x",
    "Conditioning",
    "After_1x", "After_2x", "After_4x", "After_8x"
]
# OUTFILE は後で決定
# ---------------------------

def choose_folder() -> str:
    root = tk.Tk(); root.withdraw()
    folder = filedialog.askdirectory(title="ImageJ の CSV を含むフォルダを選択")
    if not folder:
        messagebox.showinfo("キャンセル", "処理を中止しました")
        quit()
    return folder

def sort_files(files):
    keymap = {k: i for i, k in enumerate(ORDER)}
    def key(fname):
        for k in ORDER:
            if k in fname:
                return keymap[k]
        return len(ORDER)   # マッチしないものは最後
    return sorted(files, key=key)

def analyze_full(csv_path: str):
    df = pd.read_csv(csv_path)
    roi_cols = [c for c in df.columns if c.lower().startswith("mean")]
    if len(roi_cols) % 2:
        raise ValueError("ROI 列が奇数本です")
    n_cells = len(roi_cols) // 2
    frames = min(BASELINE_LEN, len(df))
    dFoF_series = []  # 各細胞のΔF/F0時系列
    F0_list = []
    peak_list = []
    peak_frame_list = []
    for i in range(n_cells):
        cell = df[roi_cols[2 * i]]
        bg   = df[roi_cols[2 * i + 1]]
        F     = cell - bg
        F0    = F.iloc[:frames].mean()
        dFoF  = (F - F0) / F0
        peak_idx = dFoF.idxmax()
        dFoF_series.append(dFoF.reset_index(drop=True))
        F0_list.append(F0)
        peak_list.append(dFoF.max())
        peak_frame_list.append(int(df.loc[peak_idx, "Slice"] if "Slice" in df.columns else peak_idx))
    return dFoF_series, F0_list, peak_list, peak_frame_list, len(df)

def get_outfile_base(folder, csv_files):
    for f in csv_files:
        if "Conditioning" in f:
            m = re.match(r"(Conditioning[^.]*)", f)
            if m:
                base = m.group(1)
                return f"summary_{base}.xlsx"
            else:
                return f"summary_Conditioning.xlsx"
    return "summary.xlsx"

def main():
    folder = choose_folder()
    csv_files = [f for f in os.listdir(folder) if f.lower().endswith(".csv")]
    if not csv_files:
        messagebox.showerror("エラー", "CSV が見つかりません")
        return
    csv_files = sort_files(csv_files)
    OUTFILE_BASE = get_outfile_base(folder, csv_files)

    # --- 各種データ格納用辞書 ------------------------------
    cond_dFoF          = {cond: {} for cond in ORDER}  # 細胞別
    cond_F0            = {cond: {} for cond in ORDER}
    cond_peak          = {cond: {} for cond in ORDER}
    cond_peak_frame    = {cond: {} for cond in ORDER}
    cond_maxlen        = {cond: 0  for cond in ORDER}

    cond_trial_dFoF    = {cond: {} for cond in ORDER}  # ★ trial 別
    cond_trial_maxlen  = {cond: 0  for cond in ORDER}
    # -------------------------------------------------------

    for fname in csv_files:
        matched = None
        for cond in ORDER:
            if cond in fname:
                matched = cond
                break
        if matched is None:
            continue
        try:
            fp = os.path.join(folder, fname)
            dFoF_series, F0_list, peak_list, peak_frame_list, n_frame = analyze_full(fp)

            # ファイル名 (拡張子除く) ＝ trial 名
            trial_name = os.path.splitext(fname)[0]

            # ---------- 細胞ごとの情報保存 ----------
            for i, dFoF in enumerate(dFoF_series):
                col = f"{trial_name}_Cell{i+1}"
                cond_dFoF[matched][col]       = dFoF
                cond_F0[matched][col]         = F0_list[i]
                cond_peak[matched][col]       = peak_list[i]
                cond_peak_frame[matched][col] = peak_frame_list[i]
                if len(dFoF) > cond_maxlen[matched]:
                    cond_maxlen[matched] = len(dFoF)
            # ---------- trial ごとの平均波形 ----------
            max_len = max(len(s) for s in dFoF_series)
            arrs = [s.reindex(range(max_len), fill_value=None) for s in dFoF_series]
            trial_mean = pd.concat(arrs, axis=1).mean(axis=1)
            cond_trial_dFoF[matched][trial_name] = trial_mean
            if len(trial_mean) > cond_trial_maxlen[matched]:
                cond_trial_maxlen[matched] = len(trial_mean)

            print(f"[OK] {fname} -> {matched}")
        except Exception as e:
            print(f"[NG] {fname} : {e}")

    # --------------- Excel 出力 ----------------------------
    outfiles = {
        "deltaF_F0":  os.path.join(folder, f"deltaF_F0_{OUTFILE_BASE}"),
        "F0":         os.path.join(folder, f"F0_{OUTFILE_BASE}"),
        "Peak_dF_F0": os.path.join(folder, f"Peak_dF_F0_{OUTFILE_BASE}"),
        "Peak_frame": os.path.join(folder, f"Peak_frame_{OUTFILE_BASE}")
    }
    # deltaF_F0
    with pd.ExcelWriter(outfiles["deltaF_F0"], engine="openpyxl") as writer:
        for cond in ORDER:
            max_len = cond_maxlen[cond]
            if max_len == 0:
                continue
            seconds = [(i-19)*0.1 for i in range(max_len)]
            dFoF_df = pd.DataFrame({col: cond_dFoF[cond].get(col, pd.Series([None]*max_len))
                                    for col in cond_dFoF[cond]})
            dFoF_df.insert(0, "Time[s]", pd.Series(seconds))
            dFoF_df.to_excel(writer, sheet_name=cond, index=False)
    # F0
    with pd.ExcelWriter(outfiles["F0"], engine="openpyxl") as writer:
        for cond in ORDER:
            if not cond_F0[cond]:
                continue
            F0_df = pd.DataFrame([cond_F0[cond]])
            F0_df.index = ["F0"]
            F0_df.to_excel(writer, sheet_name=cond)
    # Peak_dF_F0
    with pd.ExcelWriter(outfiles["Peak_dF_F0"], engine="openpyxl") as writer:
        for cond in ORDER:
            if not cond_peak[cond]:
                continue
            Peak_df = pd.DataFrame([cond_peak[cond]])
            Peak_df.index = ["Peak_dF/F0"]
            Peak_df.to_excel(writer, sheet_name=cond)
    # Peak_frame
    with pd.ExcelWriter(outfiles["Peak_frame"], engine="openpyxl") as writer:
        for cond in ORDER:
            if not cond_peak_frame[cond]:
                continue
            PeakFrame_df = pd.DataFrame([cond_peak_frame[cond]])
            PeakFrame_df.index = ["Peak_frame"]
            PeakFrame_df.to_excel(writer, sheet_name=cond)
    print("\nすべて完了。4つのExcelファイルに分けて保存しました。")

    # --------------- プロット -------------------------------
    # --- ① 細胞ごと：条件横断平均 ---
    max_cell_num = 0
    for cond in ORDER:
        for col in cond_dFoF[cond].keys():
            m = re.search(r'_Cell(\d+)$', col)
            if m:
                num = int(m.group(1))
                if num > max_cell_num:
                    max_cell_num = num
    cmap_cond = plt.cm.get_cmap('viridis', len(ORDER))
    for cell_idx in range(1, max_cell_num+1):
        plt.figure(figsize=(10,5))
        for idx, cond in enumerate(ORDER):
            cell_datas = []
            max_len = cond_maxlen[cond]
            for col, d in cond_dFoF[cond].items():
                if col.endswith(f'_Cell{cell_idx}'):
                    cell_datas.append(d.reindex(range(max_len), fill_value=None))
            if cell_datas:
                mean_series = pd.concat(cell_datas, axis=1).mean(axis=1)
                seconds = [(i-19)*0.1 for i in range(max_len)]
                plt.plot(seconds, mean_series, label=cond,
                         color=cmap_cond(idx/len(ORDER)))
        plt.title(f"Cell{cell_idx} ΔF/F0 (Mean across trials)")
        plt.xlabel("Time [s]")
        plt.ylabel("ΔF/F0")
        plt.legend()
        plt.tight_layout()
        plt.show()
       
   # --- ② 条件ごと：全細胞トレースを派手な色で凡例付きで可視化（凡例は内部） ---
    for cond in ORDER:
        traces = cond_dFoF[cond]
        if not traces:
            continue
        max_len = cond_maxlen[cond]
        seconds = [(i-19)*0.1 for i in range(max_len)]
    
        cmap     = plt.cm.turbo               # 鮮やかな colormap
        n_traces = len(traces)
    
        plt.figure(figsize=(10,5))
        for idx, (colname, d) in enumerate(traces.items()):
            d = d.reindex(range(max_len), fill_value=None)
            plt.plot(
                seconds,
                d,
                color=cmap(idx / max(1, n_traces-1)),
                linewidth=1.2,
                alpha=0.9,
                label=colname               # ← 凡例用ラベル
            )
    
        plt.title(f"{cond} : ΔF/F0 (All cell traces)")
        plt.xlabel("Time [s]")
        plt.ylabel("ΔF/F0")
        # 凡例をグラフ内部（右上）に配置．たくさんのトレースがある場合は列数を増やすと重なりにくい
        plt.legend(
            loc="upper right",
            fontsize=6,
            ncol=1,           # 必要に応じて 2 や 3 に変更
            framealpha=0.8
        )
        plt.tight_layout()
        plt.show()





if __name__ == "__main__":
    main()
