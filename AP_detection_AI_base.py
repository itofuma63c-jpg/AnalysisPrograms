# -*- coding: utf-8 -*-
"""
Created on Fri Feb 14 15:46:17 2025

@author: Shinya-XPS310
"""
import pandas as pd 
import tkinter as tk
from tkinter import filedialog
import numpy as np
import matplotlib.pyplot as plt
from icecream import ic
from sklearn.semi_supervised import LabelSpreading
from pathlib import Path



window_size = 500
min_interval = 1
diff_threshold = 20 #上位何%の差分を候補として検出するか
pre_window = 30
post_window = 5

#何%を切り捨てるか
amp_percent = 75
rise_percent = 0
decay_percent = 0

## 例: プロットする時間範囲 (秒)
time_min_1 = 30
time_max_1 = 32

time_min_2 = 15
time_max_2 = 17

time_min_3 = 150
time_max_3 = 156

time_min_4 = 168
time_max_4 = 174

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
    
    # ピークの検出
    peak_idx = np.argmax(waveform)
    peak_value = waveform[peak_idx]
    amplitude = - (peak_value - baseline) / baseline
    
    rise_rate_list = []
    fall_rate_list = []
    # 上がりの傾きを計算
    for i in range(1, 10):        
        pre_idx = peak_idx - i
        time_to_rise = time_segment[peak_idx] - time_segment[pre_idx]
        rise_width = waveform[peak_idx] - waveform[pre_idx]
        rise_rate_can = rise_width / time_to_rise
        rise_rate_list.append(rise_rate_can)
    rise_rate = max(rise_rate_list)
    
    for j in range(1, 5):
        post_idx = peak_idx + j
        time_to_fall = time_segment[post_idx] - time_segment[peak_idx]
        fall_width = waveform[post_idx] - waveform[peak_idx]
        fall_rate_can = fall_width / time_to_fall
        fall_rate_list.append(fall_rate_can)
    fall_rate = min(fall_rate_list)
    # 下がりの傾きを計算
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
        ic(peak_time)  # デバッグ用出力
        peak_value = current_waveform[local_peak_idx]
        
        if time_min <= peak_time <= time_max:
            plt.plot(peak_time, peak_value, marker='o', markersize=8,
                     color=colors(label_to_index[lab]), markeredgecolor='k', linestyle='None')

    plt.xlabel("Time (s)")
    plt.ylabel("Signal")
    plt.title(f"Original Signal with Overlaid Events and Peak Points \n{file_name}")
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

def plot_raster(ap_times, file_name,  recording_minutes=5, fps=200):
    """
    検出された活動電位(AP)をラスタープロットとして可視化し、ISI によって色分け
    
    Parameters:
    - ap_times: list or array, 各活動電位の発生時間 (秒)
    - recording_minutes: int, 記録時間 (分)
    - fps: int, サンプリングレート
    """
    # 各分ごとにAPの発生時間を分類
    minutes = int(recording_minutes)
    spike_times_per_minute = []
    isi_per_minute = []
    mode_per_minute = []
    
    upper_limit = 2  # pause mode threshold (s)
    lower_limit = 0.4   # burst mode threshold (s)
    
    for minute in range(minutes):
        start = minute * 60
        end = (minute + 1) * 60
        spikes_in_minute = ap_times[(ap_times >= start) & (ap_times < end)] - start
        spike_times_per_minute.append(spikes_in_minute)
        
        # ISIとその分類
        if len(spikes_in_minute) > 1:
            isi_in_minute = np.diff(spikes_in_minute)
            isi_per_minute.append(isi_in_minute)
            
            mode_in_minute = []
            for interval in isi_in_minute:
                if interval < lower_limit:
                    mode_in_minute.append("burst")
                elif interval > upper_limit:
                    mode_in_minute.append("pause")
                else:
                    mode_in_minute.append("continuous")
            
            mode_per_minute.append(mode_in_minute)
    
    
    
    # ラスタープロット描画
    fig, ax = plt.subplots(figsize=(10, 5))
    vertical_offset = 1.5
    
    #刺激の描画
    stim_timing = calculate_stimulation_timing()
    for stim_time in stim_timing:
        ax.axvline(x=stim_time, color='green', linestyle='--', linewidth=1, )
    
    for i, (spikes, isi_in_minute, mode_in_minute) in enumerate(zip(spike_times_per_minute, isi_per_minute, mode_per_minute)):
        y_center = (i+1) * vertical_offset
        ax.eventplot(spikes, lineoffsets=y_center, orientation='horizontal', colors='black', linewidths=0.3)
        
        for j in range(len(isi_in_minute)):
            start_time = spikes[j]
            end_time = spikes[j + 1]
            
            if mode_in_minute[j] == 'burst':
                facecolor = 'lightcoral'
            elif mode_in_minute[j] == 'pause':
                facecolor = 'lightblue'
            else:
                facecolor = 'lightgreen'
            
            ax.fill_between([start_time, end_time], y_center - 0.5, y_center + 0.5, facecolor=facecolor, alpha=0.5)
    
    ax.set_xlabel('Time (seconds)')
    ax.set_ylabel('Minute')
    ax.set_yticks([ (i+1) * vertical_offset for i in range(minutes)])
    ax.set_yticklabels([f"Minute {i}" for i in range(minutes)])
    plt.title(f"Raster Plot \n {file_name}")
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


        waveforms = []
        waveform_times = []
        peak_indices = set()

        max_iterations = 10  # 無限ループ防止用
        for can in spike_peak_candidates:
            # もしウィンドウがデータの範囲外になってしまう場合は、その候補をスキップ
            if can - pre_window < 0 or can + post_window >= len(signal):
                continue

            start = can - pre_window
            end = can + post_window
            segment = signal[start:end]
            peak_idx_local = np.argmax(segment)
            peak_idx = start + peak_idx_local

            iteration = 0
            while iteration < max_iterations:
                START = max(peak_idx - pre_window, 0)
                END = min(peak_idx + post_window, len(signal) - 1)
                # もしウィンドウが再計算で範囲外になる場合も、ここで同様のチェックを行うと良いでしょう
                if START < 0 or END >= len(signal):
                    break
                
                SEGMENT = signal[START:END]
                updated_peak_idx = START + np.argmax(SEGMENT)

                if peak_idx == updated_peak_idx:
                    break

                peak_idx = updated_peak_idx
                iteration += 1

            if peak_idx not in peak_indices:
                peak_indices.add(peak_idx)
                waveforms.append(signal[START:END])
                waveform_times.append(time[START:END])


        features = np.array([
            extract_features(wf, t_seg) 
            for wf, t_seg in zip(waveforms, waveform_times)
        ])


        # --- 追加機能：特徴量に基づくラベリング ---
        # 各波形ごとに (amplitude, rise_rate, fall_rate) を抽出
        amplitude_values = features[:, 0]
        rise_rate_values = features[:, 1]
        fall_rate_values = features[:, 2]  # ここではfall_rateをdecay_rateとして利用

        # 各特徴量の閾値を算出
        amp_threshold = np.percentile(amplitude_values, amp_percent)    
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
        for i, amp in enumerate(amplitude_values):
            if labels[i] == -1 and amp < median_amp:
                labels[i] = 0

        # --- 既存の非APラベリング ---
        # ラベルが未割当(-1)で、amplitudeが中央値未満のものを非AP(0)とする
        median_amp = np.percentile(amplitude_values, 50)
        for i, amp in enumerate(amplitude_values):
            if labels[i] == -1 and amp < median_amp:
                labels[i] = 0


        # --- 半教師あり学習によるAP判定 ---
        # ここでは、labels配列（AP:1、非AP:0、未ラベル: -1）を用いて、
        # LabelSpreadingにより未ラベルのwaveformを判定します。

        label_model = LabelSpreading(kernel='knn', n_neighbors=5, alpha=0.2)
        label_model.fit(features, labels)
        predicted_labels = label_model.transduction_

        # 予測されたラベルの件数を表示（デバッグ用）
        unique, counts = np.unique(predicted_labels, return_counts=True)
        print("Predicted label counts:", dict(zip(unique, counts)))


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
        plot_raster(ap_peak_times, file_name, recording_minutes=5, fps=1000 / mean_dt)
                     
        # ヒストグラムのビンを1秒刻みに設定（最小値から最大値まで）
        bin_edges = np.arange(np.floor(ap_peak_times.min()),
                              np.ceil(ap_peak_times.max()) + 1, 3)
        
        # 各ビン（1秒間）に含まれる発火数をカウント
        counts, _ = np.histogram(ap_peak_times, bins=bin_edges)
        
        # ヒストグラムのプロット（棒グラフ）
        
        plt.figure(figsize=(10, 5))
        plt.bar(bin_edges[:-1], counts, width=3, align='edge', color='skyblue', edgecolor='k')
        plt.axvspan(0, 15, color='green', alpha=0.3, label='probe stimli')
        for i in range(1, 10):
            start_sec = i * 30
            end_sec = start_sec + 15
            if not i == 4 :
                plt.axvspan(start_sec, end_sec, color='green', alpha=0.3)
        plt.axvline(x=120, color='red', linestyle='--', linewidth=2, label = 'conditioning stimli')
        plt.xlabel('Time (seconds)')
        plt.ylabel('AP count per second')
        plt.title(f'Firing Frequency per 3 Seconds \n{file_name}')
        plt.legend()
        plt.grid(True)
        plt.show()
