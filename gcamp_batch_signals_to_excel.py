# gcamp_batch_dFF_only.py
# ----------------------------------------------------
# 目的（ユーザー要望に合わせた最小出力）：
#  - GUIで複数の Results.csv を（フォルダまたぎで）選択
#  - 各フォルダ内の *time_points*.csv を検出
#  - (cell - bg) から signal を作成し、0秒「より前」で算出した F0 を用いて ΔF/F0 を計算
#  - 出力は「ΔF/F0 のみ」
#      * 1つのExcel（各条件=1シート）
#      * 各フォルダに <条件>_dFF.csv（ΔF/F0 のみ）
#      * 各フォルダに <条件>_dFF_traces.png（ΔF/F0 トレース図のみ）
#  - 出力Excelのデフォルト名は「(最初に選んだフォルダ名)_combined_signals.xlsx」
# ----------------------------------------------------

import os
import re
import glob
import tkinter as tk
from tkinter import filedialog, messagebox
import pandas as pd
import matplotlib.pyplot as plt

# ==== 設定 ====
SHOW_PLOTS = False   # True: 逐次プロット表示（大量処理には不向き）
FIG_DPI    = 150     # 保存画像の解像度

# ===== ユーティリティ =====
# 変更1：read_csv_robust に index_col 引数を追加
def read_csv_robust(path: str, index_col=None) -> pd.DataFrame:
    """エンコ違いに頑健なCSV読み込み（必要に応じて index_col 指定）"""
    for enc in ("utf-8-sig", "utf-8", "cp932"):
        try:
            return pd.read_csv(path, encoding=enc, index_col=index_col)
        except Exception:
            continue
    return pd.read_csv(path, index_col=index_col)


def shrink_sheet_name(name: str) -> str:
    """Excelシート名の制約に合わせて短縮/置換（最大31文字、: \ / ? * [ ] 不可）"""
    name = re.sub(r'[:\\/?*\[\]]', "_", name)
    return (name or "Sheet")[:31]

def condition_from_timepoints_name(tp_path: str) -> str:
    """例: '1.0Hz_0x_3V_time_points.csv' → '1.0Hz_0x_3V'"""
    base = os.path.splitext(os.path.basename(tp_path))[0]
    cond = base.replace("_time_points", "")
    return cond or "Condition"

# ===== ファイル/GUI =====
def pick_results_paths_multi_folder() -> list[str]:
    """
    異なるフォルダにあるResults.csvを、ダイアログを繰り返し表示して複数選択。
    1回目: ファイルを選択。以降「追加しますか？」で Yes の間、選択を続ける。
    """
    paths: list[str] = []
    initialdir = None
    while True:
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        path = filedialog.askopenfilename(
            title="Select a Results.csv (Cancel to finish)",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
            initialdir=initialdir
        )
        root.destroy()

        if not path:
            if not paths:
                raise FileNotFoundError("結果ファイルが選択されていません。")
            break

        paths.append(path)
        initialdir = os.path.dirname(path)

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        more = messagebox.askyesno("Add more?", "他のフォルダ/ファイルも追加しますか？（Yesで続行）")
        root.destroy()
        if not more:
            break

    return paths

def ask_save_excel(default_dir: str, first_results_path: str) -> str:
    """出力Excelの保存先（デフォルト名：<最初のフォルダ名>_combined_signals.xlsx）"""
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)

    first_folder_name = os.path.basename(os.path.dirname(first_results_path)) or "combined"
    default_filename = f"{first_folder_name}_combined_signals.xlsx"
    default_path = os.path.join(default_dir, default_filename)

    out = filedialog.asksaveasfilename(
        title="Save combined Excel (ΔF/F0 only)",
        defaultextension=".xlsx",
        initialfile=default_filename,
        initialdir=os.path.dirname(default_path),
        filetypes=[("Excel file", "*.xlsx")]
    )
    root.destroy()
    if not out:
        raise FileNotFoundError("出力先が選択されていません。")
    return out

def find_time_points_csv(folder: str) -> str | None:
    """同フォルダ内の *time_points*.csv を1つ検出"""
    cands = sorted(glob.glob(os.path.join(folder, "*time_points*.csv")))
    return cands[0] if cands else None

# ===== 計算 =====
def compute_signal_df(results_df: pd.DataFrame) -> pd.DataFrame:
    """
    列の位置で判定して (cell - bg) を算出。
    想定並び: cell1, bg1, cell2, bg2, ...
      0列目=cell1, 1列目=bg1, 2列目=cell2, 3列目=bg2, ...
    """
    # 数値化（非数値は NaN）
    df = results_df.copy()
    print(df)
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    ncols = df.shape[1]
    if ncols < 2:
        raise ValueError("列数が不足しています（少なくとも cell,bg の2列が必要）。")

    # 末尾の余り列は安全側で捨てる
    if ncols % 2 != 0:
        df = df.iloc[:, :-1]
        ncols -= 1

    n_pairs = ncols // 2
    if n_pairs == 0:
        raise ValueError("cell/bg のペアが見つかりません。")

    # 位置でペアリング: (2*i)=cell_i, (2*i+1)=bg_i
    out = {}
    for i in range(n_pairs):
        cell_col = df.columns[2*i]
        bg_col   = df.columns[2*i+1]
        out[f"ROI{i+1}"] = df[cell_col] - df[bg_col]

    return pd.DataFrame(out, index=df.index)  # インデックスは後で time_points に置換


def align_index_by_time(signal_df: pd.DataFrame, time_points: pd.Series) -> pd.DataFrame:
    """長さを短い方に合わせ、index を time_points(秒) に置き換え"""
    n = min(len(signal_df), len(time_points))
    out = signal_df.iloc[:n, :].copy()
    out.index = pd.to_numeric(time_points.iloc[:n].values, errors="coerce")
    out.index.name = "Time (s)"
    return out

def compute_dff_from_signal(signal_df: pd.DataFrame) -> pd.DataFrame:
    """
    ΔF/F0を算出：
      F0 = 時間indexが 0 秒「より前」（t < 0）のフレームの平均（列ごと）
      ΔF/F0 = (F - F0) / F0
    もし t < 0 が存在しない場合は、先頭の max(10, 5%フレーム) をF0計算に用いる。
    """
    if signal_df.index.name is None:
        raise ValueError("signal_df の index に時間（秒）が設定されていません。")

    try:
        baseline_mask = signal_df.index < 0
    except TypeError:
        idx = pd.to_numeric(signal_df.index, errors="coerce")
        baseline_mask = idx < 0

    if not baseline_mask.any():
        n = len(signal_df)
        k = max(10, int(n * 0.05))  # 先頭5% or 10フレーム
        baseline_df = signal_df.iloc[:k, :]
    else:
        baseline_df = signal_df.loc[baseline_mask, :]

    F0 = baseline_df.mean(axis=0)          # 列ごと
    F0_safe = F0.replace(0, 1e-12)         # 0除算回避
    dff = (signal_df - F0_safe) / F0_safe  # ΔF/F0
    dff.index = signal_df.index
    dff.index.name = signal_df.index.name
    return dff

# ===== 可視化（ΔF/F0のみ） =====
def plot_dff_traces(condition: str, dff_df: pd.DataFrame, save_dir: str) -> str:
    """ΔF/F0 の各ROIトレースを1枚に描画・保存"""
    plt.figure()
    for col in dff_df.columns:
        plt.plot(dff_df.index, dff_df[col], label=col, linewidth=1.2)
    plt.xlabel("Time (s)")
    plt.ylabel("ΔF/F0")
    plt.title(f"{condition} : ΔF/F0 Traces")
    plt.legend(loc="upper right", bbox_to_anchor=(1.15, 1.0), fontsize=8)
    plt.tight_layout()
    plt.show()
    out_png = os.path.join(save_dir, f"{condition}_dFF_traces.png")
    plt.savefig(out_png, dpi=FIG_DPI)
    if SHOW_PLOTS:
        plt.show()
    else:
        plt.close()
    return out_png

# ===== メイン処理（ΔF/F0のみ出力） =====
def main():
    # 1) 複数 Results.csv を（フォルダまたぎで）選択
    try:
        results_files = pick_results_paths_multi_folder()
    except FileNotFoundError as e:
        messagebox.showerror("Error", str(e))
        return

    # 共通の保存先候補（選択したファイル群の共通パス）
    try:
        common_dir = os.path.commonpath([os.path.dirname(p) for p in results_files])
    except ValueError:
        common_dir = os.path.dirname(results_files[0])

    # 2) 出力Excelの保存場所（デフォルト名: 最初のフォルダ名_combined_signals.xlsx）
    try:
        excel_out = ask_save_excel(common_dir, results_files[0])
    except FileNotFoundError:
        messagebox.showerror("Error", "出力先が選択されていません。")
        return

    any_written = False

    # 3) 逐次処理してExcelに追記（ΔF/F0のみ）
    with pd.ExcelWriter(excel_out, engine="xlsxwriter") as writer:
        for res_path in results_files:
            folder = os.path.dirname(res_path)

            # time_points 検出
            tp_csv = find_time_points_csv(folder)
            if tp_csv is None:
                print(f"[SKIP] time_points が見つかりません: {folder}")
                continue

            # 読み込みと計算
            try:
                results_df = read_csv_robust(res_path, index_col=0)
                signal_df  = compute_signal_df(results_df)

                tp_df = read_csv_robust(tp_csv)
                if tp_df.shape[1] == 0:
                    print(f"[SKIP] time_points に列がありません: {tp_csv}")
                    continue
                tp_series = pd.to_numeric(tp_df.iloc[:, 0], errors="coerce")

                signal_df = align_index_by_time(signal_df, tp_series)
                dff_df    = compute_dff_from_signal(signal_df)
                print(signal_df)
            except Exception as e:
                print(f"[SKIP] {res_path} の処理でエラー: {e}")
                continue

            # 条件名とシート名（ΔF/F0のみ）
            condition = condition_from_timepoints_name(tp_csv)
            sheet_dff = shrink_sheet_name(condition)

            # Excelへ書き出し（ΔF/F0のみ）
            dff_df.to_excel(writer, sheet_name=sheet_dff)

            # 各フォルダに ΔF/F0 のみ CSV 保存
            try:
                dff_csv_path = os.path.join(folder, f"{condition}_dFF.csv")
                dff_df.to_csv(dff_csv_path, index=True)
            except Exception as e:
                print(f"[WARN] dFF CSVの保存に失敗: {folder} ({e})")

            # ΔF/F0 図の保存
            try:
                plot_dff_traces(condition, dff_df, save_dir=folder)
            except Exception as e:
                print(f"[WARN] 図の保存に失敗: {folder} ({e})")

            any_written = True

    if not any_written:
        messagebox.showwarning("Warning", "有効なデータが見つからず、Excelは空です。")
    else:
        messagebox.showinfo("Done", f"出力完了（ΔF/F0のみ）: {excel_out}")

if __name__ == "__main__":
    main()
