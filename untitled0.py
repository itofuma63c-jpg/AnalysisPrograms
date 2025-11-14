# -*- coding: utf-8 -*-
"""
Created on Tue Jun 10 18:31:47 2025

@author: Shinya-XPS310
"""

# -*- coding: utf-8 -*-
"""
Created on Wed Feb 19 15:53:56 2025

@author: Shinya-XPS310
"""
import pandas as pd 
import tkinter as tk
from tkinter import filedialog
import numpy as np
import matplotlib.pyplot as plt
from icecream import ic
from sklearn.semi_supervised import LabelSpreading
from sklearn.decomposition import PCA  # 追加：PCAのインポート
from pathlib import Path

recording_minutes = 10
conditioning_time_sec = 120

 
window_size = 500
min_interval = 1
diff_threshold = 80  #上位何%の差分を候補として検出するか
pre_window = 30
post_window = 5

#何%を切り捨てるか
amp_threshold = 0.125
rise_percent = 0
decay_percent = 0

## 例: プロットする時間範囲 (秒)
time_min_1 = 0
time_max_1 = 5

time_min_2 =45
time_max_2 =50

time_min_3 = 270
time_max_3 = 275

time_min_4 = 285
time_max_4 = 290

def compute_baseline_from_pre_data(pre_data):
    # pre_dataを昇順にソート
    sorted_data = np.sort(pre_data)
    if len(sorted_data) < 4:
        raise ValueError("baseline算出には4点以上のデータが必要です")
    
    best_var = np.inf
    best_group = None
    
    # ソート済みデータの連続する4点のグループで分散が最小となる組み合わせを探索
    for i in range(len(sorted_data) - 3):
        group = sorted_data[i:i+4]
        variance = np.var(group)
        if variance < best_var:
            best_var = variance
            best_group = group
    
    return np.mean(best_group)
def extract_features(waveform, time_segment):
    # waveformの先頭pre_window分をbaseline計算用データとする
    pre_data = waveform[:pre_window]
    baseline = compute_baseline_from_pre_data(pre_data)
    
    # baselineが0の場合、除算エラーを防ぐためにnan（または適切な値）を設定
    peak_idx = np.argmax(waveform)
    peak_value = waveform[peak_idx]
    if baseline == 0:
        amplitude = np.nan
    else:
        amplitude = - (peak_value - baseline) / baseline
    
    # 上がりの傾きを計算
    rise_rate_list = []
    for i in range(1, 10):
        if peak_idx - i < 0:  # インデックスが負になる場合はスキップ
            continue
        time_to_rise = time_segment[peak_idx] - time_segment[peak_idx - i]
        # 時間差が0の場合は除外
        if time_to_rise == 0:
            continue
        rise_rate_can = (waveform[peak_idx] - waveform[peak_idx - i]) / time_to_rise
        rise_rate_list.append(rise_rate_can)
    if rise_rate_list:
        rise_rate = max(rise_rate_list)
    else:
        rise_rate = np.nan
    
    # 下がりの傾きを計算
    fall_rate_list = []
    for j in range(1, 5):
        if peak_idx + j >= len(time_segment):  # 配列の範囲外の場合はスキップ
            continue
        time_to_fall = time_segment[peak_idx + j] - time_segment[peak_idx]
        if time_to_fall == 0:
            continue
        fall_rate_can = (waveform[peak_idx + j] - waveform[peak_idx]) / time_to_fall
        fall_rate_list.append(fall_rate_can)
    if fall_rate_list:
        fall_rate = min(fall_rate_list)
    else:
        fall_rate = np.nan
    
    return amplitude, rise_rate, fall_rate


def plot_signal_with_events(time_min, time_max, time, signal, predicted_labels, waveform_times, waveforms, colors, label_to_index, file_name):
    """
    指定した時間範囲 [time_min, time_max] 内の元の信号と各イベント（waveform）をプロットする関数

    Parameters:
        time (np.array): 元の信号の時間軸
        signal (np.array): 元の信号データ
        predicted_labels (array-like): 各イベントのラベル（例: 0, 1など）
        waveform_times (list of np.array): 各イベントに対応する時間軸リスト
        waveforms (list of np.array): 各イベントの波形データリスト
        colors (Colormap): matplotlibのカラーマップ（ラベルごとに色を指定）
        label_to_index (dict): 各ラベルに対応するカラーマップのインデックスの辞書
        file_name (str): プロットタイトルに使用するファイル名
        time_min (float): プロットする開始時刻（秒）
        time_max (float): プロットする終了時刻（秒）
    """
    plt.figure(figsize=(12, 6))
    # --- 元の信号の描画 ---
    mask = (time >= time_min) & (time <= time_max)
    plt.plot(time[mask], signal[mask], label="Original Signal", color='gray')

    # --- 各イベントのwaveformの描画 ---
    for idx, lab in enumerate(predicted_labels):
        current_times = waveform_times[idx]
        current_waveform = waveforms[idx]
        
        # 指定した時間範囲内のデータを抽出
        mask_event = (current_times >= time_min) & (current_times <= time_max)
        if np.sum(mask_event) == 0:
            # イベント全体が範囲外の場合はスキップ
            continue
        
        plt.plot(current_times[mask_event], current_waveform[mask_event],
                 color=colors(label_to_index[lab]),
                 alpha=0.7,
                 label=f"Label {lab}" if f"Label {lab}" not in plt.gca().get_legend_handles_labels()[1] else None)
        
        # --- 各waveformのピーク点の描画 ---
        local_peak_idx = np.argmax(current_waveform)
        peak_time = current_times[local_peak_idx]
        peak_value = current_waveform[local_peak_idx]
        
        if time_min <= peak_time <= time_max:
            plt.plot(peak_time, peak_value, marker='o', markersize=8,
                     color=colors(label_to_index[lab]), markeredgecolor='k', linestyle='None')

    plt.xlabel("Time (s)")
    plt.ylabel("Signal")
    plt.title(f"Original Signal with Overlaid Events and Peak Points \n {file_name}")
    #plt.title('After Conditioning')
    plt.xlim([time_min, time_max])
    plt.legend()
    plt.grid(True)
    plt.show()

def calculate_stimulation_timing():  
    # Define parameters
    experiment_duration = 60 * 1000  # Total experiment time in ms (5 minutes)
    stim_interval = 30 * 1000  # Interval between stimulation in ms (30 seconds)
    times_one_loop = [0, 10, 20]  # Sample timings within a single loop in ms
    
    # Calculate stimulus timings
    stim_timings_adjusted = []
    current_time = 0
    
    while current_time < experiment_duration:
        # Skip 2 minutes to 2 minutes 15 seconds
        if not (120000 <= current_time < 135000):
            stim_start = current_time
            for loop in range(5):  # 5 loops within a 15-second set
                for stim_time in times_one_loop:  # Add individual stimulation timings within each loop
                    stim_timings_adjusted.append(stim_start + loop * 3000 + stim_time)
        current_time += stim_interval
    
    # Convert adjusted timings to seconds
    stim_timings_adjusted_seconds = [time / 1000 for time in stim_timings_adjusted]
    return stim_timings_adjusted_seconds

def export_to_excel(file_path, time, signal, waveform_times, waveforms, predicted_labels):
    """
    信号データと検出されたイベント情報をエクセルファイルとして保存する関数。

    Parameters:
        file_path (Path): 元のデータファイルのパス
        time (np.array): 元の信号の時間軸
        signal (np.array): 元の信号データ
        waveform_times (list of np.array): 各イベントの時間軸リスト
        waveforms (list of np.array): 各イベントの波形データリスト
        predicted_labels (array-like): 各イベントのラベル
    """
    excel_path = file_path.parent / f"{file_path.stem}_events.xlsx"

    with pd.ExcelWriter(excel_path, engine='xlsxwriter') as writer:
        # 1. 元の信号データを保存
        df_signal = pd.DataFrame({"Time (s)": time, "Signal": signal})
        df_signal.to_excel(writer, sheet_name="Original Signal", index=False)

        # 2. 各イベントの時間と波形を保存
        max_length = max(len(wt) for wt in waveform_times)  # 最大長のイベントに合わせる
        df_events = pd.DataFrame()

        for i, (wt, wf, lbl) in enumerate(zip(waveform_times, waveforms, predicted_labels)):
            df_events[f"Event_{i}_Time"] = np.pad(wt, (0, max_length - len(wt)), constant_values=np.nan)
            df_events[f"Event_{i}_Waveform"] = np.pad(wf, (0, max_length - len(wf)), constant_values=np.nan)

        df_events.to_excel(writer, sheet_name="Detected Events", index=False)

        # 3. 各イベントのラベル情報を保存
        df_labels = pd.DataFrame({"Event_Index": range(len(predicted_labels)), "Predicted_Label": predicted_labels})
        df_labels.to_excel(writer, sheet_name="Labels", index=False)

    print(f"Excel file saved at: {excel_path}")
    
    
def export_to_excel(file_path, time, signal, waveform_times, waveforms, predicted_labels):
    """
    信号データと検出されたイベント情報をエクセルファイルとして保存する関数。

    Parameters:
        file_path (Path): 元のデータファイルのパス
        time (np.array): 元の信号の時間軸
        signal (np.array): 元の信号データ
        waveform_times (list of np.array): 各イベントの時間軸リスト
        waveforms (list of np.array): 各イベントの波形データリスト
        predicted_labels (array-like): 各イベントのラベル
    """
    excel_path = file_path.parent / f"{file_path.stem}_events.xlsx"

    with pd.ExcelWriter(excel_path, engine='xlsxwriter') as writer:
        # 1. 元の信号データを保存
        df_signal = pd.DataFrame({"Time (s)": time, "Signal": signal})
        df_signal.to_excel(writer, sheet_name="Original Signal", index=False)

        # 2. 各イベントの時間と波形を保存
        max_length = max(len(wt) for wt in waveform_times)  # 最大長のイベントに合わせる
        df_events = pd.DataFrame()

        for i, (wt, wf, lbl) in enumerate(zip(waveform_times, waveforms, predicted_labels)):
            df_events[f"Event_{i}_Time"] = np.pad(wt, (0, max_length - len(wt)), constant_values=np.nan)
            df_events[f"Event_{i}_Waveform"] = np.pad(wf, (0, max_length - len(wf)), constant_values=np.nan)

        df_events.to_excel(writer, sheet_name="Detected Events", index=False)

        # 3. 各イベントのラベル情報を保存
        df_labels = pd.DataFrame({"Event_Index": range(len(predicted_labels)), "Predicted_Label": predicted_labels})
        df_labels.to_excel(writer, sheet_name="Labels", index=False)

    print(f"Excel file saved at: {excel_path}")





def plot_raster(ap_times, file_name, recording_minutes=10, fps=200):
    """
    活動電位(AP)のラスタープロットを描画します。
      - 各分内のデータは0～60秒にリセットして表示
      - 各スパイク間のISIに応じた色分け（burst: lightcoral, pause: lightblue, continuous: lightgreen）
      - 縦軸は上側に Minute 0（記録開始直後）、下側に最後の分となるよう配置し、
        ラベルは「2分経過後が0分」となるように (例: Minute 0 -> -2, Minute 2 -> 0, …)
      - 0分の行（m=2 の行）の場合、0～15秒の区間には刺激タイミング（stim_timing）の縦線を描画しない
      - 横軸の表示範囲は、最小値 -2、最大値 62 に設定
    """
    minutes = int(recording_minutes)
    spike_times_per_minute = []
    isi_per_minute = []
    mode_per_minute = []
    
    upper_limit = 2    # pauseモードの閾値（秒）
    lower_limit = 0.4  # burstモードの閾値（秒）
    
    # 各分ごとにAPのタイミングを抽出し、0～60秒にリセット
    for m in range(minutes):
        start = m * 60
        end = (m + 1) * 60
        print(m)
        spikes_in_minute = ap_times[(ap_times >= start) & (ap_times < end)] - start
        spike_times_per_minute.append(spikes_in_minute)
        
        if len(spikes_in_minute) > 1:
            isi_in_minute = np.diff(spikes_in_minute)
            isi_per_minute.append(isi_in_minute)
            
            mode = []
            for interval in isi_in_minute:
                if interval < lower_limit:
                    mode.append("burst")
                elif interval > upper_limit:
                    mode.append("pause")
                else:
                    mode.append("continuous")
            mode_per_minute.append(mode)
    
    fig, ax = plt.subplots(figsize=(10, 5))
    vertical_offset = 1.5

    # 全体のy軸範囲設定
    y_min = 0
    y_max = (minutes + 1) * vertical_offset

    # 0分の行を決定（ここでは m=2 の行、ラベルは m-2 で0となる）
    zero_row_idx = 2
    zero_row_y = (minutes - zero_row_idx) * vertical_offset
    zero_row_bottom = zero_row_y - 0.5
    zero_row_top = zero_row_y + 0.5

    # 刺激タイミングの描画
    stim_timing = calculate_stimulation_timing()
    for stim_time in stim_timing:
        sec_in_minute = stim_time % 60
        # 0～15秒の区間の場合、0分の行の領域には描画しない
        if 0 <= sec_in_minute < 15:
            ax.vlines(x=sec_in_minute, ymin=y_min, ymax=zero_row_bottom, colors='green', linestyles='--', linewidth=1)
            ax.vlines(x=sec_in_minute, ymin=zero_row_top, ymax=y_max, colors='green', linestyles='--', linewidth=1)
        else:
            ax.vlines(x=sec_in_minute, ymin=y_min, ymax=y_max, colors='green', linestyles='--', linewidth=1)
    
    # 各分のデータをプロット（上側に m=0、下側に最後の分となるように配置）
    for i, (spikes, isi, mode) in enumerate(zip(spike_times_per_minute, isi_per_minute, mode_per_minute)):
        y_center = (minutes - i) * vertical_offset
        ax.eventplot(spikes, lineoffsets=y_center, orientation='horizontal', colors='black', linewidths=0.3)
        for j in range(len(isi)):
            start_time = spikes[j]
            end_time = spikes[j + 1]
            if mode[j] == "burst":
                facecolor = "lightcoral"
            elif mode[j] == "pause":
                facecolor = "lightblue"
            else:
                facecolor = "lightgreen"
            ax.fill_between([start_time, end_time], y_center - 0.5, y_center + 0.5,
                            facecolor=facecolor, alpha=0.5)
    
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Minute (relative to 2 minutes)")
    
    # y軸ラベルの設定: ラベルは m-2 で表示（例: m=0 -> -2, m=1 -> -1, m=2 -> 0, …）
    yticks = [(minutes - m) * vertical_offset for m in range(minutes)]
    yticklabels = [f"{m - 2}" for m in range(minutes)]
    ax.set_yticks(yticks)
    ax.set_yticklabels(yticklabels)
    
    # 横軸の表示範囲を明示的に -2 ～ 62 に設定
    ax.set_xlim(-2, 62)
    ax.set_ylim(y_min, y_max)
    
    plt.title(f"Raster Plot with ISI-based Coloring\n{file_name}")
    plt.show()



root = tk.Tk()
root.withdraw()
file_path = r"E:\FS_ASAP\20250128\signal_20250128_ASAP_06\20250128_ASAP_06_7V_100.0Hz_100pls_F_values_processed_signals.csv"
file_path = filedialog.askopenfilename()
file_path = Path(file_path)
file_name = file_path.name

"""データの読み込みと前処理"""

if file_path:
        data = pd.read_csv(file_path)
        time = data.iloc[window_size:, 0].values
        signals = - (data.iloc[window_size:, 1:].values)

        """活動電位の候補検出"""
        signal = signals[:, 0]
        dt = np.diff(time)
        diff_signal =  np.diff(signal) / dt  #1秒間あたりの変化量に変換

        # 差分の大きさがある閾値を超えた箇所を候補とする
        threshold = np.percentile(diff_signal, 100-diff_threshold)  # 例として上位5%を閾値に
        candidate_indices = np.where(diff_signal > threshold)[0]

        # 重複（同一のスパイクが複数回検出される）の除去（近傍のインデックスを統合）
        mean_dt = np.mean(dt)
          # 例: 40ms 間隔（活動電位の最小期間）
        spike_peak_candidates = []
        last_index = -min_interval
        for idx in candidate_indices:
            if idx - last_index >= min_interval:
                spike_peak_candidates.append(idx)
                last_index = idx
                

        """活動電位候補の波形抽出(peak index基準)"""
        # 切り出しウィンドウの長さ後 50ms、
        # 固定の長さ（pre_window + post_window）にするための定数
        waveforms = []
        waveform_times = []
        peak_indices = set()
        
        max_iterations = 10  # 無限ループ防止用
        for can in spike_peak_candidates:
            # 信号の端に近い候補はスキップ
            if can - pre_window < 0 or can + post_window > len(signal):
                continue
        
            # 初期は候補位置をピークとする
            peak_idx = can
            
            for _ in range(max_iterations):
                new_start = peak_idx - pre_window
                new_end = peak_idx + post_window
        
                # 新たに抽出するウィンドウが信号範囲内かチェック
                if new_start < 0 or new_end > len(signal):
                    peak_idx = None
                    break
        
                segment = signal[new_start:new_end]
                # ウィンドウが空の場合はこの候補をスキップ
                if len(segment) == 0:
                    peak_idx = None
                    break
        
                new_peak_offset = np.argmax(segment)
                new_peak_idx = new_start + new_peak_offset
                if new_peak_idx == peak_idx:
                    break
                peak_idx = new_peak_idx
        
            # もし不正なウィンドウになってしまったら候補をスキップ
            if peak_idx is None:
                continue
        
            new_start = peak_idx - pre_window
            new_end = peak_idx + post_window
            if new_start < 0 or new_end > len(signal):
                continue
        
            final_segment = signal[new_start:new_end]
            final_waveform_time = time[new_start:new_end]
        
            unique_key = (new_start, new_end)
            if unique_key not in peak_indices:
                peak_indices.add(unique_key)
                waveforms.append(final_segment)
                waveform_times.append(final_waveform_time)


        # 既存の特徴量抽出（閾値によるラベリング用に利用）
        features = np.array([
            extract_features(wf, t_seg) 
            for wf, t_seg in zip(waveforms, waveform_times)
        ])

        # --- 追加修正: PCAによる次元削減 ---
        # waveformsを2次元配列に変換し、PCAで次元削減（ここでは3成分に削減）
        waveform_array = np.array(waveforms)
        pca = PCA(n_components=3)
        pca_features = pca.fit_transform(waveform_array)
        print("Explained variance ratio:", pca.explained_variance_ratio_)

        # --- 追加機能：特徴量に基づくラベリング ---
        amplitude_values = features[:, 0]
        rise_rate_values = features[:, 1]
        fall_rate_values = features[:, 2]  # ここではfall_rateをdecay_rateとして利用

        
        #amp_threshold = np.percentile(amplitude_values, amp_percent)    
        
        rise_threshold = np.percentile(rise_rate_values, rise_percent)        
        decay_threshold = np.percentile(fall_rate_values, 100-decay_percent)      
        ic(amp_threshold)
        # ラベル配列の初期化（-1: 未ラベル）
        labels = -np.ones(len(features), dtype=int)

        # APと判定する条件： 
        for i, (amp, rise, fall) in enumerate(features):
            if amp >= amp_threshold and rise >= rise_threshold and fall <= decay_threshold:
                labels[i] = 1  # APありとラベリング

        # 半教師あり学習に向け、対照例として明確な非AP例もラベル付け（例：amplitudeが中央値以下のもの）
        median_amp = np.percentile(amplitude_values, 50)
        # ラベルが未割当(-1)で、amplitudeが中央値未満のものを非AP(0)とする
        median_amp = np.percentile(amplitude_values, 50)
        for i, amp in enumerate(amplitude_values):
            if labels[i] == -1 and amp < median_amp:
                labels[i] = 0

        # --- 半教師あり学習によるAP判定 ---
        # ここでは、labels配列（AP:1、非AP:0、未ラベル: -1）を用いて、
        # PCAで次元削減したpca_featuresを入力としてLabelSpreadingにより未ラベルのwaveformを判定します。
        label_model = LabelSpreading(kernel='knn', n_neighbors=5, alpha=0.2)
        label_model.fit(pca_features, labels)
        predicted_labels = label_model.transduction_

        # 予測されたラベルの件数を表示（デバッグ用）
        unique, counts = np.unique(predicted_labels, return_counts=True)
        print("Predicted label counts:", dict(zip(unique, counts)))
        
        # (既存のコード) ...
        label_model.fit(pca_features, labels)
        predicted_labels = label_model.transduction_

        # 予測されたラベルの件数を表示（デバッグ用）
        unique, counts = np.unique(predicted_labels, return_counts=True)
        print("Predicted label counts:", dict(zip(unique, counts)))

        # (既存のコード) ...
        label_model.fit(pca_features, labels)
        predicted_labels = label_model.transduction_

        # 予測されたラベルの件数を表示（デバッグ用）
        unique, counts = np.unique(predicted_labels, return_counts=True)
        print("Predicted label counts:", dict(zip(unique, counts)))

        # ▼▼▼▼▼ ここから修正・置き換えるコード ▼▼▼▼▼

        # --- Label Spreadingの結果をPCA空間で2Dプロット (第一主成分 vs 第二主成分) ---
        plt.figure(figsize=(10, 8))

        # ラベルごとにプロットの色とマーカーを定義
        plot_info = {
            1: {'color': 'red', 'marker': 'o', 'label': 'AP (Label=1)'},
            0: {'color': 'blue', 'marker': 'x', 'label': 'Non-AP (Label=0)'},
            -1: {'color': 'green', 'marker': '^', 'label': 'Unlabeled (Label=-1)'} # ラベルが-1のまま残ったデータ用
        }

        # 予測されたユニークなラベルを取得
        unique_predicted_labels = np.unique(predicted_labels)

        for label in unique_predicted_labels:
            # 現在のラベルに一致するデータのインデックスを取得
            indices = np.where(predicted_labels == label)[0]
            
            # plot_infoに定義があれば、その設定でプロット
            if label in plot_info:
                info = plot_info[label]
                plt.scatter(
                    pca_features[indices, 0],  # PCA第1主成分 (x軸)
                    pca_features[indices, 1],  # PCA第2主成分 (y軸)
                    color=info['color'],
                    marker=info['marker'],
                    label=f"{info['label']} - Count: {len(indices)}", # 凡例にラベルとデータ数を表示
                    alpha=0.7,
                    edgecolors='k', # 点の輪郭を黒に
                    linewidths=0.5
                )
            else: # plot_infoに定義されていないラベルがあった場合（念のため）
                 plt.scatter(
                    pca_features[indices, 0], 
                    pca_features[indices, 1],
                    label=f"Other (Label={label}) - Count: {len(indices)}",
                    alpha=0.5
                )

        plt.title(f'Label Spreading Results in 2D PCA Space\n{file_name}')
        plt.xlabel('Principal Component 1')
        plt.ylabel('Principal Component 2')
        plt.legend() # 凡例を表示
        plt.grid(True)
        plt.axhline(0, color='grey', linestyle='--', linewidth=0.8) # y=0の補助線
        plt.axvline(0, color='grey', linestyle='--', linewidth=0.8) # x=0の補助線
        plt.show()

        # ▲▲▲▲▲ ここまでが修正・置き換えるコード ▲▲▲▲▲


        # (既存のコード) 全ラベル（-1, 0, 1）を対象とする ...
        unique_labels = sorted(set(labels))
        # ...

        # 予測されたユニークなラベルを取得
        unique_predicted_labels


        # 全ラベル（-1, 0, 1）を対象とする
        unique_labels = sorted(set(labels))
        # colormapの用意（ユニークなラベル数に合わせたカラーマップ）
        colors = plt.cm.get_cmap('viridis', len(unique_labels))
        # 各ラベルに対してインデックスを割り当てる辞書
        label_to_index = {lab: idx for idx, lab in enumerate(unique_labels)}

        # --特定範囲をプロットする--
        plot_signal_with_events(time_min_1, time_max_1, time, signal, predicted_labels,
                        waveform_times, waveforms, colors, label_to_index, file_name)
        plot_signal_with_events(time_min_2, time_max_2, time, signal, predicted_labels,
                        waveform_times, waveforms, colors, label_to_index, file_name)
        plot_signal_with_events(time_min_3, time_max_3, time, signal, predicted_labels,
                        waveform_times, waveforms, colors, label_to_index, file_name)
        plot_signal_with_events(time_min_4, time_max_4, time, signal, predicted_labels,
                        waveform_times, waveforms, colors, label_to_index, file_name)
        
        #export_to_excel(file_path, time, signal, waveform_times, waveforms, predicted_labels)
        
        ap_peak_times = []
        for idx, lab in enumerate(predicted_labels):
            if lab == 1:
                current_times = waveform_times[idx]
                current_waveform = waveforms[idx]
                # 各waveform内で局所的にピーク点を再計算
                local_peak_idx = np.argmax(current_waveform)
                peak_time = current_times[local_peak_idx]
                ap_peak_times.append(peak_time)
        
        # ラスタープロット用に昇順にソート
        
        ap_peak_times = np.sort(np.array(ap_peak_times))
        # APのピーク時刻のCSV出力
        df_ap_peak_times = pd.DataFrame({'AP_Peak_Time (s)': ap_peak_times})
        csv_file_path = file_path.parent / f"AP_peak_times_{file_path.stem}.csv"
        df_ap_peak_times.to_csv(csv_file_path, index=False)
        print(f"CSVファイルが {csv_file_path} に保存されました。")
        
        ap_peak_times_shifted = ap_peak_times - 120
        plot_raster(ap_peak_times, file_name, recording_minutes, fps=1000 / mean_dt)
         
        bin_edges = np.arange(-120, 
                              -120 + recording_minutes*60 + 1, 3)
        ic(bin_edges)
        # 各ビン（1秒間）に含まれる発火数をカウント
        counts, _ = np.histogram(ap_peak_times_shifted, bins=bin_edges)
        
        # ヒストグラムのプロット（棒グラフ）
        plt.figure(figsize=(10, 5))
        plt.bar(bin_edges[:-1], counts, width=3, align='edge', color='skyblue', edgecolor='k')
        for i in range(2*recording_minutes):
            start_sec = i * 30 -120
            end_sec = start_sec + 15
            if not i == 4 :
                plt.axvspan(start_sec, end_sec, color='green', alpha=0.3)
                print(start_sec)
        plt.axvline(x=0, color='red', linestyle='--', linewidth=2, label = 'conditioning stimli')
        plt.xlabel('Time (seconds)')
        plt.ylabel('AP count per second')
        plt.title(f'Firing Frequency per 3 Seconds \n{file_name}')
        plt.legend()
        plt.grid(True)
        plt.show()            
        # ヒストグラムのビンを1秒刻みに設定（最小値から最大値まで）
        firing_freq_bin = 15
        ap_peak_times_shifted = ap_peak_times - 120
        bin_edges = np.arange(- conditioning_time_sec ,
                             60*recording_minutes - conditioning_time_sec + 1, firing_freq_bin)
        ic(bin_edges)
        # 各ビン（1秒間）に含まれる発火数をカウント
        counts, _ = np.histogram(ap_peak_times_shifted, bins=bin_edges)
        
        # ヒストグラムのプロット（棒グラフ）
        plt.figure(figsize=(10, 5))
        plt.bar(bin_edges[:-1], counts, width=3, align='edge', color='skyblue', edgecolor='k')
        for i in range(20):
            start_sec = i * 30 -120
            end_sec = start_sec + 15
            if not i == 4 :
                plt.axvspan(start_sec, end_sec, color='green', alpha=0.3)
                print(start_sec)
        plt.axvline(x=0, color='red', linestyle='--', linewidth=2, label = 'conditioning stimli')
        plt.xlabel('Time (seconds)')
        plt.ylabel('AP count per second')
        plt.title(f'Firing Frequency per 3 Seconds \n{file_name}')
        plt.legend()
        plt.grid(True)
        plt.show()
        
        
        # --- 刺激時間と非刺激時間の ---

        # ビンの中心時刻を計算
        bin_centers = bin_edges[:-1] + np.diff(bin_edges) / 2
      
        # --- 先ほどのヒストグラム描画ループと同じ条件で刺激ウィンドウを定義 ---
        stim_windows = []
        for i in range(recording_minutes*2):
            start_sec = i * 30 -120
            end_sec = start_sec + 15
            
            if  i != 4:
                stim_windows.append((start_sec, end_sec))

        # --- tagの作成
        tag = []
        for bc in bin_centers:
           if any(start <= bc < end for (start, end) in stim_windows):
               tag.append('stim')
           elif 0 <= bc < 30:
               tag.append('conditioning')
           else:
               tag.append('spontaneous')
    
        # --- DataFrame化 &　条件付け刺激の前を基準とした発火頻度の変化（％表記
        df = pd.DataFrame({
            'bin_centers': bin_centers,
            f'firing_freq_per_{firing_freq_bin}sec'     : counts,
            'tag'        : tag})
    
        df_spont = df[df['tag']=='spontaneous'].copy()
        df_stim = df[df['tag']=='stim'].copy()
        
        ic(df_spont[f'firing_freq_per_{firing_freq_bin}sec'])
        ic(df_stim[f'firing_freq_per_{firing_freq_bin}sec'])
        
        baseline_spont = df_spont.loc[df_spont['bin_centers'] < 0, f'firing_freq_per_{firing_freq_bin}sec'].mean()
        baseline_stim  = df_stim .loc[df_stim ['bin_centers'] < 0, f'firing_freq_per_{firing_freq_bin}sec'].mean()

        
        spont_firing_freq_percent = df_spont[f'firing_freq_per_{firing_freq_bin}sec'] / baseline_spont
        stim_firing_freq_percent = df_stim[f'firing_freq_per_{firing_freq_bin}sec'] / baseline_stim
        
        df_spont['firing_freq_percent'] = spont_firing_freq_percent * 100
        df_stim['firing_freq_percent'] = stim_firing_freq_percent * 100
        
        plt.figure(figsize=(10,5))
        
        plt.plot(
            df_spont['bin_centers'],
            df_spont['firing_freq_percent'], 
            marker = 'o', 
            linestyle='-',
            label='Sponteneous'
            )
        plt.plot(
            df_stim['bin_centers'],
            df_stim['firing_freq_percent'], 
            marker = 'o', 
            linestyle='-',
            label='Stimlated'
            )
        plt.axvline(x=0, color='red', linestyle='--', linewidth=1)
        plt.xlabel('Time (s)')
        plt.ylabel('Firing Frequency (% of baseline)')
        plt.title(f'Normalized Firing Frequency (every {firing_freq_bin}s) \n {file_name}')
        plt.legend()
        plt.grid(True)
        plt.show()
 
        
        
        
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
                    