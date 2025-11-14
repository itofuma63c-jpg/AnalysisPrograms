# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

path = '/Volumes/My Passport/FS_GCaMP_Analysis/GCaMP_dFF0_peak_Result.xlsx'
sheet = "x100"

df = pd.read_excel(path, sheet_name=sheet)

# 数値列を抽出（完全NaN列は除外）
num_df = df.select_dtypes(include=[np.number]).dropna(axis=1, how="all")

data_list = [num_df[c].dropna().values for c in num_df.columns]
labels = list(num_df.columns)

# もし横長形式で数値列がない場合は、縦長形式（Group×Value）を試す
if len(data_list) == 0:
    group_candidates = ["group", "Group", "condition", "Condition", "label", "Label"]
    value_candidates = ["value", "Value", "val", "Val", "dF/F0", "dFF0", "ΔF/F0", "DeltaF/F0", "peak", "Peak"]
    group_col = next((c for c in group_candidates if c in df.columns), None)
    value_col = next((c for c in value_candidates if c in df.columns), None)
    if group_col and value_col:
        gdf = df[[group_col, value_col]].dropna()
        labels = sorted(gdf[group_col].astype(str).unique())
        data_list = [gdf.loc[gdf[group_col].astype(str)==g, value_col].astype(float).values for g in labels]
        y_label = value_col
    else:
        data_list = []
        labels = []
        y_label = "Value"
else:
    y_label = "ΔF/F0 peak"

outpath = None
if len(data_list) > 0:
    # バイオリン本体
    plt.figure(figsize=(max(6, 0.6*len(labels)+2), 6))
    vp = plt.violinplot(data_list, showmeans=False, showmedians=True, showextrema=True)
    xticks = np.arange(1, len(labels)+1)
    plt.xticks(xticks, labels, rotation=45, ha="right")
    plt.ylabel(y_label)
    
    
    # データ点のプロット（軽い横方向ジッター）
    rng = np.random.default_rng(0)  # 再現性のため固定
    jitter_scale = 0.06 if len(labels) <= 20 else 0.04
    for i, vals in enumerate(data_list, start=1):
        x = rng.normal(loc=i, scale=jitter_scale, size=len(vals))
        plt.plot(x, vals, "o", alpha=0.6, markersize=4)  # 色は指定しない（既定）
    
    plt.tight_layout()
   