# -*- coding: utf-8 -*-
"""
Created on Fri Aug 29 15:39:58 2025

@author: sklab
"""

import tkinter as tk
from tkinter import filedialog
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from icecream import ic
import os

def select_two_csv():
    root = tk.Tk()
    root.withdraw()
    
    file_before = filedialog.askopenfilename(
        title="select before file",
        filetypes=[("CSV files", "*.csv")]
        )
    
    file_after = filedialog.askopenfilename(
        title="select after file",
        filetypes=[("CSV files", "*.csv")]
        )
    
    if not file_before or not file_after:
        raise ValueError("select 2 csv files")
    
    print(file_before)
    print(file_after)    
    df_before = pd.read_csv(file_before, index_col=0)
    df_after = pd.read_csv(file_after, index_col=0)
    
    return file_before, df_before, df_after

def windows_dff_for_df(df:pd.DataFrame,
                            offset: int=500,
                            window_sec: float=15.0,
                            step_sec: float=30.0,
                            start_sec: float=0.0,
                            subset_sec: float=3.0,
                            F0_length: int=10
                            ):
    """
  df: index=時間[s](float), 値=ASAPの平均輝度を解析対象とする。
  各15s窓を30sおきに取り出し、その内部を3s×5のサブセットに分割。
  サブセットごとに「開始直前の F0_length行」をF0として ΔF/F0 を計算。
  5本のΔF/F0トレースを時間整列して平均加算（同じ長さにトリム）し、平均トレースと最大値を返す。

    """
    df = df.sort_index().copy()
    df.index = df.index.astype(float)

    x = df.index.to_numpy()      
    y = df.iloc[:, 0].to_numpy()

    t_max = float(x.max())
    starts = np.arange(start_sec, t_max - window_sec + 1e-9, step_sec)

    
    results = []
    #15secのセット処理
    for s in starts:
        e = s + window_sec
        center = s + window_sec / 2 
        
        sub_starts = [s+k*subset_sec for k in range(int(window_sec//subset_sec))]
        
        #3secサブセット処理
        sub_traces = []
        for sub_s in sub_starts:
            sub_e = sub_s + subset_sec
            
            i_start = np.searchsorted(x, sub_s, side='left')
            i_end   = np.searchsorted(x, sub_e, side='left')
            if i_start >= len(x) or i_end <= i_start:
                continue
        
            i_start_extra = max(0, i_start - F0_length)
            if i_start - i_start_extra < 1:
                continue
            F0 = y[i_start_extra:i_start].mean()
            if not np.isfinite(F0) or F0 == 0:
                continue
        
            y_sub = y[i_start_extra:i_end]
            dff   = -(y_sub - F0) / F0
            t_rel = x[i_start_extra:i_end] - sub_s  # サブセット先頭を 0 に揃える
        
            if len(dff) == 0:
                continue
        
            # numpy配列ではなく Series にして保存
            sub_traces.append(pd.Series(dff, index=t_rel))
        # ★ここで検出
        if len(sub_traces) == 0:
            print(f"[SKIP window] ic={ic} win={s:.2f}-{e:.2f}s (center={center:.2f}s): no valid subsets"),
            # サブセットが1本もなかった場合
            continue  # この15秒窓はスキップ
        # 以降は Series のリストとして扱い、共通グリッドに補間
        dt = float(np.median([np.median(np.diff(st.index)) for st in sub_traces if len(st) > 1]))
        dt = 0.005 if not np.isfinite(dt) or dt <= 0 else dt
        grid = np.arange(0.0, subset_sec + 1e-12, dt)
        
        interp_list = []
        for st in sub_traces:
            v_i = np.interp(grid, st.index.to_numpy(), st.to_numpy(), left=np.nan, right=np.nan)
            interp_list.append(v_i)
        
        stack = np.vstack(interp_list)
        avg_vals = np.nanmean(stack, axis=0)
        avg_trace = pd.Series(avg_vals, index=grid)

        max_dff = float(np.nanmax(avg_vals))
        
        results.append({
            "center": center,
            "avg_trace": avg_trace,
            "max_dff": max_dff,
            "sub_traces": sub_traces
            })
                

    for r in results:
        avg_trace = r["avg_trace"]
        center = r["center"]
        plt.plot(avg_trace.index, avg_trace.values, label=f"center={center:.1f}s", alpha=0.7)
    plt.xlabel("Relative time [s]")
    plt.ylabel("ΔF/F0")
    plt.legend(fontsize=7, ncol=2)  # 凡例が多いときは列数を増やす
    plt.tight_layout()
    plt.show()
            
    if results:  # データがあれば
        # before/after のどちらかは外側の呼び出しで判別するので
        centers = [r["center"] for r in results]
        peaks   = [r["max_dff"] for r in results]

        # 条件刺激開始基準の時刻に変換
        pre_imaging_sec = 120
        cond_sec = 300
        if "before" in df.attrs:  # ← 呼び出し側で印をつけると便利
            aligned_centers = [c - pre_imaging_sec for c in centers]
            label = "before"
            color = "blue"
        else:
            aligned_centers = [c + cond_sec for c in centers]
            label = "after"
            color = "red"


        plt.plot(aligned_centers, peaks, marker="o", color=color, label=label)
        plt.axvline(0, linestyle="--", color="gray")
        plt.axvline(cond_sec, linestyle=":", color="gray")
        plt.xlabel("Time aligned to conditioning start [s]")
        plt.ylabel("Peak ΔF/F0")
        plt.title(f"Debug: peak ΔF/F0 time course ({label})")
        plt.legend()
        plt.show()
        
    return results


def align_centers(results_before, results_after, cond_duration=300, pre_imaging_sec=120, plot=True):
    """
    before/after の center を conditioning 開始=0 に揃え、
    1つのリストにまとめて返す。必要に応じてプロットも行う。

    Parameters
    ----------
    results_before : list[dict]  # windows_dff_for_df の出力（before）
    results_after  : list[dict]  # windows_dff_for_df の出力（after）
    cond_duration  : float       # conditioning 刺激の長さ [s]（例: 300）
    pre_imaging_sec: float       # conditioning 前の撮影長 [s]（例: 120）
    plot           : bool        # True ならプロットも行う

    Returns
    -------
    aligned_results : list[dict]
        各要素に 'center_aligned' と 'phase' を付与して昇順で返す
    """
    aligned_results = []

    # before: center_aligned = center - pre_imaging_sec
    for r in results_before:
        rn = r.copy()
        rn["center_aligned"] = r["center"] - pre_imaging_sec
        rn["phase"] = "before"
        aligned_results.append(rn)

    # after: center_aligned = center + cond_duration
    for r in results_after:
        rn = r.copy()
        rn["center_aligned"] = r["center"] + cond_duration
        rn["phase"] = "after"
        aligned_results.append(rn)

    # 時間順に並べ替え
    aligned_results.sort(key=lambda d: d["center_aligned"])

    if plot and aligned_results:
        # プロット用データを抽出
        xb = [d["center_aligned"] for d in aligned_results if d["phase"] == "before"]
        yb = [d["max_dff"]        for d in aligned_results if d["phase"] == "before"]
        xa = [d["center_aligned"] for d in aligned_results if d["phase"] == "after"]
        ya = [d["max_dff"]        for d in aligned_results if d["phase"] == "after"]

        plt.figure(figsize=(7,4))
        if xb:
            xb_s, yb_s = zip(*sorted(zip(xb, yb)))
            plt.plot(xb_s, yb_s, marker="o", linestyle="-", label="before")
        if xa:
            xa_s, ya_s = zip(*sorted(zip(xa, ya)))
            plt.plot(xa_s, ya_s, marker="o", linestyle="-", label="after")

        # 0s（条件開始）と cond_duration（条件終了）の目印
        plt.axvline(0, linestyle="--", color="gray")
        plt.axvline(cond_duration, linestyle=":", color="gray")

        plt.xlabel("Time aligned to conditioning start [s]")
        plt.ylabel("Peak ΔF/F0")
        plt.title("Peak ΔF/F0 time course (aligned)")
        plt.legend()
        plt.tight_layout()
        plt.show()

    return aligned_results



def export_aligned_to_excel(aligned_results, file_before_path, subset_sec=3.0, grid_dt=None):
    """
    aligned_results: align_centers の返り値（list[dict]）
      - 必須キー: 'avg_trace'(pd.Series), 'max_dff'(float), 'center_aligned'(float)
      - 任意キー: 'phase' ('before'/'after') があれば列名に反映
    file_before_path: before CSV のフルパス。これと同じフォルダに出力し、ファイル名は analysed_{元名}.xlsx とする。
    subset_sec: 3.0（avg_trace の時間範囲）
    grid_dt: None の場合、avg_trace から中央値 dt を推定して使用
    """
    # ---------- 出力ファイルパス ----------
    out_dir = os.path.dirname(file_before_path)
    base = os.path.splitext(os.path.basename(file_before_path))[0]
    out_xlsx = os.path.join(out_dir, f"analysed_{base}.xlsx")

    # ---------- 共通グリッドの作成 ----------
    # grid_dt を未指定なら平均トレースの dt 中央値から推定
    if grid_dt is None:
        dts = []
        for d in aligned_results:
            t = getattr(d["avg_trace"], "index", None)
            if t is not None and len(t) > 1:
                tt = d["avg_trace"].index.to_numpy()
                dts.append(np.median(np.diff(tt)))
        grid_dt = float(np.median(dts)) if dts else 0.005
    if not np.isfinite(grid_dt) or grid_dt <= 0:
        grid_dt = 0.005

    grid = np.arange(0.0, subset_sec + 1e-12, grid_dt)
    traces_df = pd.DataFrame({"time_s": grid})

    # ---------- avg_traces シート用の列を構築 ----------
    cols = []
    vals = []
    for d in aligned_results:
        series = d["avg_trace"]
        t = series.index.to_numpy()
        v = series.to_numpy()
        vi = np.interp(grid, t, v, left=np.nan, right=np.nan)

        phase = d.get("phase", "")
        label = f"{phase}@" if phase else ""
        colname = f"{label}{d['center_aligned']:.1f}s"
        cols.append(colname)
        vals.append(vi)

    if cols:
        mat = np.vstack(vals).T  # [時間点 × 列]
        traces_df = pd.concat([traces_df, pd.DataFrame(mat, columns=cols)], axis=1)

        # 列順: time_s, before→after の順で center_aligned 昇順
        def sort_key(name):
            if name == "time_s":
                return (-1, -np.inf)
            if "@" in name:
                ph, rest = name.split("@", 1)
                t = float(rest[:-1])
                return (0 if ph == "before" else 1, t)
            # phase 無しなら after 扱い
            t = float(name[:-1])
            return (1, t)

        traces_df = traces_df[sorted(traces_df.columns, key=sort_key)]

    # ---------- peaks シート ----------
    peaks_df = pd.DataFrame(
        [{"center_aligned": d["center_aligned"], "max_dff": d["max_dff"]} for d in aligned_results]
    ).sort_values("center_aligned").reset_index(drop=True)

    # ---------- 書き出し ----------
    with pd.ExcelWriter(out_xlsx) as xw:
        traces_df.to_excel(xw, sheet_name="avg_traces", index=False)
        peaks_df.to_excel(xw, sheet_name="peaks", index=False)

    return out_xlsx


if __name__ == "__main__":
    

    #file_before = "G:/FS_ASAP/20250822/signal_20250822_ASAP_B/Cell1_20250822_ASAP_B_3V_1.00Hz_300pls_F_values_processed_signal.csv"
    #file_after = "G:/FS_ASAP/20250822/signal_20250822_ASAP_B2/Cell1_20250822_ASAP_B2_3V_probe_F_values_processed_signal.csv"
   
    file_before, df_before, df_after = select_two_csv()
      
    results_before = windows_dff_for_df(df_before)
    results_after = windows_dff_for_df(df_after)
    
    aligned = align_centers(results_before, results_after,
                        cond_duration=300, pre_imaging_sec=120)
    
    out_xlsx = export_aligned_to_excel(aligned, file_before)
    print(f"解析結果を保存しました: {out_xlsx}")
    
        
   
    