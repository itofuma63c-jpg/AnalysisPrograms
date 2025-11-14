# -*- coding: utf-8 -*-
"""
Created on Sat Nov  1 13:00:17 2025

@author: sklab
"""
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Excelファイルとシート名
file_path = r"G:\FS_ASAP\20250924\20250924_ASAP_D\20250924_ASAP_D_Cell2_EPSP_AP_summary.xlsx"
sheet_name = "AP_times"
bin_width = 15  # 秒

# === ヘルパ ===
def col_to_minute_offset(col: str) -> int:
    """
    列名 → 分オフセット（整数, beforeは負, afterは正, conditioningは0）
    例: before_4min -> -4, after_10min -> 10, conditioning -> 0
    """
    if col == "conditioning" or col == "0min":
        return 0
    m_before = re.fullmatch(r"before_(\d+)min", col)
    m_after = re.fullmatch(r"after_(\d+)min", col)
    if m_before:
        return -int(m_before.group(1))
    if m_after:
        return int(m_after.group(1))
    raise ValueError(f"想定外の列名です: {col}")

# === 読み込み ===
df = pd.read_excel(file_path, sheet_name=sheet_name)

# 対象列のみ（before_*min / after_*min / conditioning）
pattern = re.compile(r"(before_\d+min|after_\d+min|conditioning|0min)$")
cols = [c for c in df.columns if pattern.fullmatch(str(c))]

# === 秒に正規化した「絶対時刻（秒）」へ変換 ===
# ルール: 各列の値 t（秒）に対し、「列の分オフセット×60 + t」
# 例: before_4min の 5 秒 → -4*60 + 5 = -235 秒
abs_seconds_list = []
long_records = []  # 解析後のロング形式（列名・分オフセット・元t・abs_sec）も残す

for c in cols:
    minute_offset = col_to_minute_offset(c)
    base_sec = minute_offset * 60
    # 値を数値化（非数はNaN→drop）
    ts = pd.to_numeric(df[c], errors="coerce").dropna().astype(float)
    abs_sec = base_sec + ts.values
    abs_seconds_list.append(abs_sec)
    # ロング形式で保持
    long_records.extend([{"column": c, "minute_offset": minute_offset, "t_in_col_s": t, "abs_sec": a}
                         for t, a in zip(ts.values, abs_sec)])

# 連結してSeries化
if len(abs_seconds_list) == 0:
    raise RuntimeError("ヒストグラム化できる値が見つかりません。列名やデータを確認してください。")

abs_seconds = pd.Series(np.concatenate(abs_seconds_list), name="abs_sec")

# === 3秒ビンでヒストグラム ===
lo = np.floor(abs_seconds.min() / bin_width) * bin_width
hi = np.ceil(abs_seconds.max() / bin_width) * bin_width
bins = np.arange(lo, hi + bin_width, bin_width)

plt.figure(figsize=(9, 4))
plt.hist(abs_seconds.values, bins=bins, edgecolor="black")
plt.xlabel("Time (s)  [absolute timeline]")
plt.ylabel("Spike count")
plt.title("Spike histogram (3-second bins; merged across periods)")
plt.tight_layout()
plt.show()