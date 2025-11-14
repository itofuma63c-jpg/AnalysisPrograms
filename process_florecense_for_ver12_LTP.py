# -*- coding: utf-8 -*-
"""
Simplified pipeline:
- 実験フォルダ選択 → 各サブフォルダの result.csv を処理
- cellNN/signal.csv を直接生成（中間の result_cell*.csv は作らない）
"""

import os
from pathlib import Path
import tkinter as tk
from tkinter import filedialog
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ---- 実験フォルダ選択 ----
def pick_experiment_dir(title="実験フォルダ（before_4min 等）を選択"):
    root = tk.Tk(); root.withdraw()
    initial_path = '/Volumes/My Passport/FS_ASAP'
    path = filedialog.askdirectory(title=title, initialdir=initial_path)
    return Path(path) if path else None

# ---- サブフォルダ列挙（result.csv を含むもの）----
def list_sessions_with_result(exp_root: Path):
    sessions = [
    p for p in exp_root.iterdir()
    if p.is_dir() and ((p / "result.csv").exists() or (p / "Results.csv").exists())
    ]

    # 必要なら更新日時順に:
    # sessions.sort(key=lambda d: d.stat().st_mtime)
    return sorted(sessions)

# ---- result.csv を処理して cellNN/signal.csv を直接保存 ----
def calculate_and_plot_signal_with_time(input_file_path: str):
    """
    ImageJ 出力の result.csv（蛍光・BGの2n列）と *_F_values.csv（時間列）から、
    背景平均（500行ブロック）を引いた正味シグナルを算出し、各 cellNN/signal.csv を保存。
    """
    folder_path = Path(os.path.dirname(input_file_path))

    # 時間列ファイル（*_F_values.csv）を探索
    f_values_files = [f for f in os.listdir(folder_path) if "_F_values.csv" in f]
    if not f_values_files:
        print(f"[WARN] *_F_values.csv not found in: {folder_path}")
        return
    f_values_file_path = folder_path / f_values_files[0]
    time_data = pd.read_csv(f_values_file_path)
    if time_data.empty or time_data.shape[1] < 1:
        print(f"[WARN] invalid time file: {f_values_file_path}")
        return
    time_index = time_data.iloc[:, 0]

    try:
        # result.csv 読み込み
        data = pd.read_csv(input_file_path)
        data = data.drop(columns=[' '], errors='ignore')  # 余計な空列があれば除去

        # 列数チェック（蛍光/背景のペアで 2n 列）
        num_columns = data.shape[1]
        if num_columns % 2 != 0 or num_columns == 0:
            print(f"[WARN] invalid columns (expect 2n): {input_file_path}")
            return
        num_cells = num_columns // 2

        # 各 cell の正味シグナルを算出し、cellNN/signal.csv に保存
        for cell in range(1, num_cells + 1):
            fluorescence = data.iloc[:, 2 * (cell - 1)]
            background   = data.iloc[:, 2 * (cell - 1) + 1]

            # 500行ごとに BG 平均（ブロック平均）→ 引き算
            background_mean = background.groupby(np.arange(len(background)) // 500).transform('mean')
            signal = fluorescence - background_mean

            cell_results_df = pd.DataFrame({"Time": time_index, "Signal": signal})

            # cellNN/figs を準備して保存
            cell_dir = folder_path / f"cell{cell:02d}"
            (cell_dir / "figs").mkdir(parents=True, exist_ok=True)
            out_path = cell_dir / "signal.csv"
            cell_results_df.to_csv(out_path, index=False, encoding="utf-8-sig")
            print(f"[OK] {folder_path.name} -> {cell_dir.name}/signal.csv")
            
            plot_signal(out_path, save_fig=False)

    except Exception as e:
        print(f"[ERROR] processing failed at {folder_path.name}: {e}")

# ---- サブフォルダ1つ分の処理（result.csv を直接処理）----
def process_session_dir(session_dir: Path):
    result_csv = session_dir / "result.csv"
    if not result_csv.exists():
        print(f"[SKIP] result.csv not found: {session_dir}")
        return
    calculate_and_plot_signal_with_time(str(result_csv))


def plot_signal(signal_csv_path: str, save_fig: bool = False):
    """
    cellNN/signal.csv を読み込み、Time vs Signal をプロットする。
    プロットタイトルに exp_root 内サブフォルダ名（例: after_2min）を使用。
    """
    try:
        df = pd.read_csv(signal_csv_path)
        if df.shape[1] < 2:
            print(f"[WARN] invalid format: {signal_csv_path}")
            return

        # signal.csv の親フォルダ (cell01 等) → さらにその親フォルダ (after_2min 等)
        session_name = Path(signal_csv_path).parent.parent.name
        cell_name = Path(signal_csv_path).parent.name

        plt.figure(figsize=(8, 4))
        plt.plot(df["Time"], df["Signal"], lw=1)
        plt.xlabel("Time")
        plt.ylabel("Signal")
        plt.title(f"{session_name} - {cell_name}")
        plt.tight_layout()

        if save_fig:
            out_path = Path(signal_csv_path).parent / "figs" / "signal_plot.png"
            plt.savefig(out_path, dpi=300)
            print(f"[OK] plot saved: {out_path}")
        else:
            plt.show()

        plt.close()

    except Exception as e:
        print(f"[ERROR] failed to plot {signal_csv_path}: {e}")

# ---- バッチ実行 ----
def main():
    exp_root = pick_experiment_dir()
    print(exp_root)
    if not exp_root:
        print("キャンセルされました。"); return

    sessions = list_sessions_with_result(exp_root)
    if not sessions:
        print("result.csv を含むサブフォルダが見つかりません。"); return

    for s in sessions:
        print(f"[RUN] {s.name}")
        process_session_dir(s)

    print("[DONE] cellNN/signal.csv の生成が完了しました。")

if __name__ == "__main__":
    main()
