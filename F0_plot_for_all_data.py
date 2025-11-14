import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# データの読み込み
freq = 20
file_path = f'/Volumes/My Passport/FS_GCaMP/仕分け済みデータ/{freq}Hz/200pls/10V/F0_GCaMP_{freq}Hz_10v_200pls.csv'

f0_data_new = pd.read_csv(file_path)

dep = 'depression'
dep = 'All'

# 必要な部分を抽出
f0_values_fixed = pd.to_numeric(f0_data_new.iloc[2, 1:], errors='coerce')  # 3行目のF0データ
trials = f0_data_new.iloc[1, 1:]  # 2行目のトライアル情報

# インデックスを揃える
f0_values_fixed.index = trials.index
print(trials)

# トライアルごとの統計量を計算
trial_means = []
trial_stds = []

for trial in trials.unique():  # ユニークなトライアルごとにループ
    print(trial)
    trial_data = f0_values_fixed[trials == trial]
    trial_means.append(trial_data.mean())
    trial_stds.append(trial_data.std())

# 結果を表示
print(trial_means, trial_stds)

# === プロット作成 ===
# トライアル番号
trial_indices = range(1, len(trial_means) + 1)

# エラーバー付きプロット
plt.figure(figsize=(10, 6))
plt.errorbar(trial_indices, trial_means, yerr=trial_stds, fmt='o-', capsize=5, label='F0 Mean ± SD')

# プロットの装飾
plt.xlabel('Trial Number')
plt.ylabel('F0 Mean')
plt.title(f'F0 Mean for Each Trial: {freq}Hz : {dep}')
plt.grid(True)
plt.legend()
plt.show()
