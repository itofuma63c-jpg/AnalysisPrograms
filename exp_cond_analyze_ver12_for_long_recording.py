# -*- coding: utf-8 -*-
"""
Created on Wed Oct 15 17:11:14 2025

@author: sklab
"""

# -*- coding: utf-8 -*-
"""
選択した複数の解析Excel（あなたの既存スクリプトで作られた 'percent' / 'evoked' / 'sponta' シート）
から、条件（時刻）×実験（列）で横持ちに結合し、平均と標準誤差(SEM)も計算して
1つのExcelに6シートで出力するユーティリティ。

出力シート:
  1) 'EPSP amplitude'        : time 行 × 実験 列（percentシートの time_min / percent を使用）
  2) 'evoked'                : time 行 × 実験 列（evokedシートの Time (min) / % of baseline）
  3) 'sponta firing'         : time 行 × 実験 列（spontaシートの Time (min) / % of baseline）
  4) 'avg EPSP amplitude'    : time, mean, sem
  5) 'avg evoked'            : time, mean, sem
  6) 'avg sponta firing'     : time, mean, sem

GUI:
  - 複数ファイル選択（入力）
  - 保存先ファイル名の指定（出力）
"""

import re
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def infer_experiment_label(path: Path) -> str:
    """
    ファイル名から列ラベル（実験ID）を推定。
    例:
      '20251014_ASAP_A_Cell1_EPSP_AP_summary.xlsx' -> '20251014_A_Cell1'
      '20251014_ASAP_A_Cell2_EPSP_AP_summary.xlsx' -> '20251014_A_Cell2'
      '20251015_A_foo.xlsx' -> '20251015_A'
    ルール:
      - 8桁日付(YYYYMMDD)
      - 1文字の実験記号（A/B/C...）: 最初に見つかる「_<英1字>_」や末尾の「_<英1字>」を優先
      - Cell番号があれば '_Cell<番号/記号>' を付与
      - 取得できない場合は stem を返す
    """
    name = path.stem

    # 日付
    m_date = re.search(r'(\d{8})', name)
    date = m_date.group(1) if m_date else None

    # 実験記号（"ASAP_A"のようなケースで A を拾う）
    #   ・区切りがアンダースコアで、1文字アルファベットを抽出
    #   ・"_A_" または 末尾の "_A" を優先
    m_exp = re.search(r'_(?P<grp>[A-Za-z])(?:_|$)', name)
    grp = m_exp.group('grp') if m_exp else None

    # Cell ID（Cell1, Cell02, CellB など）
    m_cell = re.search(r'Cell([A-Za-z0-9]+)', name)
    cell = m_cell.group(1) if m_cell else None

    if date and grp:
        label = f"{date}_{grp}"
    elif date:
        # 代替: 日付 + 次善のトークン（英字連続）を拾う
        m_token = re.search(r'\d{8}\W*([A-Za-z]+)', name)
        label = f"{date}_{m_token.group(1)}" if m_token else date
    else:
        label = name  # フォールバック

    if cell:
        label = f"{label}_Cell{cell}"

    return label



# ======== ヘルパ：1ファイルの3シートを読み取り、Seriesに変換 ========
def read_one_file(path: Path):
    """
    Returns:
      epsp_s : pd.Series (index=time, values=percent) or None
      evok_s : pd.Series (index=time, values=% of baseline) or None
      spon_s : pd.Series (index=time, values=% of baseline) or None
    """
    epsp_s = evok_s = spon_s = None

    try:
        # EPSP amplitude (percentシート)
        df_epsp = pd.read_excel(path, sheet_name="percent")
        # 必須列チェック
        if {"time_min", "percent"} <= set(df_epsp.columns):
            df_epsp = df_epsp[["time_min", "percent"]].dropna()
            # index=time, values=percent に
            epsp_s = pd.Series(df_epsp["percent"].to_numpy(dtype=float),
                               index=df_epsp["time_min"].to_numpy(dtype=float))
    except Exception:
        pass

    try:
        # evoked (% of baseline)
        df_ev = pd.read_excel(path, sheet_name="evoked")
        # 既存の出力は "Time (min)", "% of baseline" の想定
        cols = set(df_ev.columns)
        if {"Time (min)", "% of baseline"} <= cols:
            df_ev = df_ev[["Time (min)", "% of baseline"]].dropna()
            evok_s = pd.Series(df_ev["% of baseline"].to_numpy(dtype=float),
                               index=df_ev["Time (min)"].to_numpy(dtype=float))
        elif {"time_min", "percent"} <= cols:
            # 互換: もし evoked も percent形式で保存されているケースがあれば救済
            df_ev = df_ev[["time_min", "percent"]].dropna()
            evok_s = pd.Series(df_ev["percent"].to_numpy(dtype=float),
                               index=df_ev["time_min"].to_numpy(dtype=float))
    except Exception:
        pass

    try:
        # sponta (% of baseline)
        df_sp = pd.read_excel(path, sheet_name="sponta")
        cols = set(df_sp.columns)
        if {"Time (min)", "% of baseline"} <= cols:
            df_sp = df_sp[["Time (min)", "% of baseline"]].dropna()
            spon_s = pd.Series(df_sp["% of baseline"].to_numpy(dtype=float),
                               index=df_sp["Time (min)"].to_numpy(dtype=float))
        elif {"time_min", "percent"} <= cols:
            df_sp = df_sp[["time_min", "percent"]].dropna()
            spon_s = pd.Series(df_sp["percent"].to_numpy(dtype=float),
                               index=df_sp["time_min"].to_numpy(dtype=float))
    except Exception:
        pass

    return epsp_s, evok_s, spon_s


# ======== ヘルパ：複数Seriesを time で外部結合した横持ちDataFrameへ ========
def concat_wide(series_dict: dict[str, pd.Series]) -> pd.DataFrame:
    """
    dict[label -> Series(index=time, values=value)] を
    time をindexにして横結合（外部結合）し、time昇順に整える。
    """
    if not series_dict:
        return pd.DataFrame(columns=["time"]).set_index("time")

    # 全SeriesをDataFrame化（列=1）→ concat
    cols = []
    for label, s in series_dict.items():
        if s is None or len(s) == 0:
            continue
        # 時刻重複があれば平均（ほぼ無い想定だが安全策）
        s_agg = s.groupby(s.index).mean()
        df1 = s_agg.to_frame(name=label)
        df1.index.name = "time"
        cols.append(df1)

    if not cols:
        return pd.DataFrame(columns=["time"]).set_index("time")

    df = pd.concat(cols, axis=1).sort_index()
    return df


# ======== ヘルパ：平均とSEMを計算 ========
def mean_sem_table(wide_df: pd.DataFrame) -> pd.DataFrame:
    """
    入力: index=time, columns=実験
    出力: columns=['time', 'mean', 'sem']
    """
    if wide_df is None or wide_df.empty:
        return pd.DataFrame(columns=["time", "mean", "sem"])

    # 行方向にNaN無視で計算
    counts = wide_df.count(axis=1)
    means = wide_df.mean(axis=1, skipna=True)
    stds = wide_df.std(axis=1, ddof=1, skipna=True)

    # n<2 の行はSEMをNaNに
    sems = stds / np.sqrt(counts.replace(0, np.nan))
    sems[counts < 2] = np.nan

    out = pd.DataFrame({
        "time": wide_df.index.to_numpy(dtype=float),
        "mean": means.to_numpy(dtype=float),
        "sem":  sems.to_numpy(dtype=float),
    })
    return out.sort_values("time").reset_index(drop=True)

def plot_with_sem(df, label, color):
    if df.empty:
        return
    x = df["time"].to_numpy()
    y = df["mean"].to_numpy()
    sem = df["sem"].to_numpy()
    # 折れ線＋点マーカー
    plt.plot(x, y, label=label, color=color, marker="o", markersize=5, linewidth=2)
    # SEMを塗りつぶしで表示
    plt.fill_between(x, y - sem, y + sem, color=color, alpha=0.2)

        
def pick_files_with_loop(root: tk.Tk) -> list[str]:
    paths = []
    while True:
        fp = filedialog.askopenfilename(
            parent=root,
            title="解析済みExcelファイルを選択（キャンセルで終了）",
            filetypes=[("Excel files", ("*.xlsx", "*.xlsm", "*.xls")), ("All files", "*.*")],
            initialdir="G:\FS_ASAP"
        )
        if not fp:
            break
        paths.append(fp)
        # 追加選択の確認
        if not messagebox.askyesno("追加選択", "さらにファイルを追加しますか？"):
            break
    # 重複除去（順序保持）
    return list(dict.fromkeys(paths))

# ======== メイン：GUI選択→集計→Excel出力 ========
def main():
    root = tk.Tk()
    root.withdraw()
    
    file_paths = pick_files_with_loop(root)
    if not file_paths:
        return
   
    save_path = filedialog.asksaveasfilename(
        title="出力先Excelファイル名を指定",
        defaultextension=".xlsx",
        filetypes=[("Excel files", "*.xlsx")],
        initialfile="summary_aggregated.xlsx",
        initialdir="G:\FS_ASAP_Analysis\Rat_ver12_for_long_recording\result_excel"
        
    )
    if not save_path:
        return

    epsp_dict = {}   # label -> Series(time -> percent)
    evok_dict = {}   # label -> Series(time -> % baseline)
    spon_dict = {}   # label -> Series(time -> % baseline)

    for fp in file_paths:
        p = Path(fp)
        label = infer_experiment_label(p)
        epsp_s, evok_s, spon_s = read_one_file(p)

        if epsp_s is not None and len(epsp_s) > 0:
            epsp_dict[label] = epsp_s
        if evok_s is not None and len(evok_s) > 0:
            evok_dict[label] = evok_s
        if spon_s is not None and len(spon_s) > 0:
            spon_dict[label] = spon_s

    # 横持ち結合
    df_epsp  = concat_wide(epsp_dict)   # %EPSP (before mean=100) を想定
    df_evok  = concat_wide(evok_dict)   # % of baseline
    df_spon  = concat_wide(spon_dict)   # % of baseline

    # 平均 & SEM
    df_epsp_avg = mean_sem_table(df_epsp)
    df_evok_avg = mean_sem_table(df_evok)
    df_spon_avg = mean_sem_table(df_spon)

    # 出力
    with pd.ExcelWriter(save_path, engine="xlsxwriter") as xw:
        # 非avg：行=time, 列=各実験
        # indexを列に出したいので reset_index() して 'time' 列を明示
        if not df_epsp.empty:
            df_epsp.reset_index().to_excel(xw, sheet_name="EPSP amplitude", index=False)
        else:
            pd.DataFrame(columns=["time"]).to_excel(xw, sheet_name="EPSP amplitude", index=False)

        if not df_evok.empty:
            df_evok.reset_index().to_excel(xw, sheet_name="evoked", index=False)
        else:
            pd.DataFrame(columns=["time"]).to_excel(xw, sheet_name="evoked firing", index=False)

        if not df_spon.empty:
            df_spon.reset_index().to_excel(xw, sheet_name="sponta firing", index=False)
        else:
            pd.DataFrame(columns=["time"]).to_excel(xw, sheet_name="sponta firing", index=False)

        # avg：time, mean, sem
        df_epsp_avg.to_excel(xw, sheet_name="avg EPSP amplitude", index=False)
        df_evok_avg.to_excel(xw, sheet_name="avg evoked firing", index=False)
        df_spon_avg.to_excel(xw, sheet_name="avg sponta firing", index=False)

    messagebox.showinfo("完了", f"出力しました:\n{save_path}")
    
    plt.figure(figsize=(7, 5))
    plt.title("Summary of Avg Responses")
    plt.xlabel("Time (min)")
    plt.ylabel("% of baseline (mean ± SEM)")
    
    
    plot_with_sem(df_epsp_avg, "EPSP amplitude", "tab:green")
    plot_with_sem(df_evok_avg, "evoked firing", "tab:orange")
    plot_with_sem(df_spon_avg, "sponta firing", "tab:blue")
    plt.axvline(x=0, color="red", linestyle="--")
    plt.axhline(100, color="gray", linestyle="--", linewidth=1)
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
