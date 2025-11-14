#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Aug 17 16:50:10 2025

@author: macuser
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
import re

recording_minutes = 10
conditioning_time_sec = 120

 
window_size = 500
min_interval = 1
diff_threshold = 80  #上位何%の差分を候補として検出するか
pre_window = 30
post_window = 5

#何%を切り捨てるか
amp_threshold = 0.1
rise_percent = 50
decay_percent =50
## 例: プロットする時間範囲 (秒)
time_min_1 = 60
time_max_1 = 63
time_min_2 =75
time_max_2 =78

time_min_3 = 120
time_max_3 = 123

time_min_4 = 470
time_max_4 = 473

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

def plot_raster(ap_times, file_name, recording_minutes=10, fps=200):
    """
    活動電位(AP)のラスタープロットを描画。
      - 各分を 0–60 s に折り返して表示
      - zero_row（m=2）を conditioning の 0 分として扱う
      - conditioning 区間と緑線（刺激タイミング）が重ならないように欠落させて描画
      - zero_row の 0–15 s では縦線を上下で分割（ゼロ行を貫かない）
    """
    import numpy as np
    import matplotlib.pyplot as plt

    minutes = int(recording_minutes)

    # 各分へ折り返し（0–60 s）
    spike_times_per_minute = []
    for m in range(minutes):
        start = m * 60.0
        end = (m + 1) * 60.0
        spikes = ap_times[(ap_times >= start) & (ap_times < end)] - start
        spike_times_per_minute.append(spikes)

    # 図の準備
    fig, ax = plt.subplots(figsize=(10, 5))
    vertical_offset = 1.5
    y_min = 0.0
    y_max = (minutes + 1) * vertical_offset

    # zero_row（短尺でも破綻しないようにクリップ）
    zero_row_idx = min(2, max(0, minutes - 1))
    zero_row_y = (minutes - zero_row_idx) * vertical_offset
    zero_row_bottom = zero_row_y - 0.5
    zero_row_top = zero_row_y + 0.5

    # conditioning 長さ（既存の関数・変数を利用）
    cond_len = extract_conditioning_from_filename(file_name)
    if cond_len is None:
        try:
            cond_len = float(conditioning_time_sec)
        except Exception:
            cond_len = 30.0  # フォールバック

    # conditioning の絶対時刻区間（zero_row を 0 分とみなす）
    cond_abs_start = zero_row_idx * 60.0
    cond_abs_end = cond_abs_start + float(cond_len)

    # 刺激タイミング（0 = conditioning 開始）
    stim_timing = calculate_stimulation_timing()

    # stim_timing が「分内秒（0–60）」か「絶対秒」かを判定
    per_minute_mode = (len(stim_timing) > 0) and (max(stim_timing) < 60.0 + 1e-9)

    if per_minute_mode:
        # 分内秒：列 x を全行に投影し、各行の絶対時刻 m*60 + x が conditioning に入る行は“欠け”にする
        line_xs = sorted({float(x) for x in stim_timing})
        for xv in line_xs:
            seg_bottom = y_min
            for m in range(minutes):
                row_center = (minutes - m) * vertical_offset
                row_bottom = row_center - 0.5
                row_top = row_center + 0.5

                # 行 m におけるこの列の絶対時刻
                t_abs = m * 60.0 + xv

                in_conditioning_here = (cond_abs_start <= t_abs < cond_abs_end)
                zero_row_gap = (m == zero_row_idx) and (0.0 <= xv < 15.0)

                if in_conditioning_here or zero_row_gap:
                    if seg_bottom < row_bottom:
                        ax.vlines(x=xv, ymin=seg_bottom, ymax=row_bottom,
                                  colors='green', linestyles='--', linewidth=1)
                    seg_bottom = row_top
            if seg_bottom < y_max:
                ax.vlines(x=xv, ymin=seg_bottom, ymax=y_max,
                          colors='green', linestyles='--', linewidth=1)
    else:
        # 絶対秒：conditioning に入る時刻は除外し、行に投影して描画
        for t in stim_timing:
            if cond_abs_start <= t < cond_abs_end:
                continue
            minute_idx = int(t // 60.0)
            if minute_idx >= minutes:
                continue
            xv = float(t % 60.0)

            if (minute_idx == zero_row_idx) and (0.0 <= xv < 15.0):
                ax.vlines(x=xv, ymin=y_min, ymax=zero_row_bottom,
                          colors='green', linestyles='--', linewidth=1)
                ax.vlines(x=xv, ymin=zero_row_top, ymax=y_max,
                          colors='green', linestyles='--', linewidth=1)
            else:
                ax.vlines(x=xv, ymin=y_min, ymax=y_max,
                          colors='green', linestyles='--', linewidth=1)

    # ラスタ本体
    for i, spikes in enumerate(spike_times_per_minute):
        y_center = (minutes - i) * vertical_offset
        if len(spikes) > 0:
            ax.eventplot(spikes, lineoffsets=y_center,
                         orientation='horizontal', colors='black', linewidths=0.3)

    # 体裁
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Minute (relative to 2 minutes)")
    yticks = [(minutes - m) * vertical_offset for m in range(minutes)]
    yticklabels = [f"{m - 2}" for m in range(minutes)]
    ax.set_yticks(yticks)
    ax.set_yticklabels(yticklabels)
    ax.set_xlim(-2, 62)
    ax.set_ylim(y_min, y_max)
    plt.title(f"Raster Plot with ISI-based Coloring\n{file_name}")
    plt.show()


def extract_conditioning_from_filename(name: str):
    """ファイル名から 'XHz' と 'Ypls/pulses' を拾って conditioning 長さ[s] を返す（見つからなければ None）"""
    hz = None
    pls = None
    m = re.search(r'([\d.]+)\s*Hz', name, flags=re.IGNORECASE)
    if m:
        hz = float(m.group(1))
    m = re.search(r'(\d+)\s*(?:pls|pulses?)', name, flags=re.IGNORECASE)
    if m:
        pls = int(m.group(1))
    if hz and pls:
        return pls / hz  # [s]
    return None

root = tk.Tk()
root.withdraw()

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
            print(amp)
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
        
                
        # ---- ここから置き換え ----
        cond_len = extract_conditioning_from_filename(file_name)  # 例: 1Hz,300pulses → 300s
        if cond_len is None:
            cond_len = 30.0  # フォールバック（必要なら変更）
        
        conditioning_time_sec = int(cond_len)           # 0秒=conditioning開始、長さ cond_len[s]
        x_start = -120               # 表示開始
        x_end   = recording_minutes * 60 + x_start  # 表示終了（超えない上限）
        
        # 3秒ごとのビン
        bin_edges = np.arange(x_start, x_end + 1, 3)
        counts, _ = np.histogram(ap_peak_times_shifted, bins=bin_edges)
        
        plt.figure(figsize=(10, 5))
        plt.bar(bin_edges[:-1], counts, width=3, align='edge', color='skyblue', edgecolor='k')
        
        # 30秒ごとに、幅15秒のstimウィンドウを生成（範囲外/conditioning重なりは描かない）
        # windowの左端は x_start, x_start+30, ..., として x_end を超えない範囲でループ
        left = x_start
        right = left + 15
        ic(x_end)
        while right < x_end:
            ic(right)
            
            # conditioning区間 [0, cond_len) と重なるウィンドウは除外
            overlaps_conditioning = not (right <= 0 or left >= cond_len)
            # 右端が表示範囲を超えないようにクリップ
            draw_left = max(left, x_start)
            draw_right = min(right, x_end)
            if (draw_right > draw_left) and (not overlaps_conditioning):
                plt.axvspan(draw_left, draw_right, color='green', alpha=0.3)
            left += 30  # 次のウィンドウ
            right = left + 15
        
        plt.axvspan(0, conditioning_time_sec, color='red', alpha=0.3 , label='conditioning FS')
        plt.xlabel('Time (s)')
        plt.ylabel('AP count per 3 s')
        plt.title(f'Firing Frequency per 3 Seconds \n{file_name}')
        plt.legend()
        plt.grid(True)
        plt.show()
     
        
        # ===== ここから置き換え（15 s ビン化＋conditioning と重なる bin を "グラフ/Excel ともに除外"）=====
        
        firing_freq_bin = 15  # 15 s ごとに発火頻度を計算
        # 0 を conditioning 開始に合わせるためのシフト
        
        # 表示範囲

        ic(x_start, x_end)
        
        # 15 s ビンの境界
        bin_edges  = np.arange(x_start, x_end + 1e-9, firing_freq_bin)
        bin_start  = bin_edges[:-1]
        bin_end    = bin_edges[1:]
        bin_center = (bin_start + bin_end) / 2
        
        # ビンごとの発火数（＝15 s あたりの発火頻度）
        counts, _ = np.histogram(ap_peak_times_shifted, bins=bin_edges)
        
        # conditioning 長さ（秒）
        cond_len = extract_conditioning_from_filename(file_name)
        if cond_len is None:
            cond_len = float(conditioning_time_sec)
        
        # --- conditioning と重なる bin を判定（[0, cond_len) と [bin_start, bin_end) の交差）---
        cond_overlap = (bin_end > 0) & (bin_start < cond_len)
        
        # --- 30 s 周期・幅 15 s の「stim ウィンドウ」を構築（conditioning と重なる窓は作らない）---
        stim_windows = []
        left = x_start
        while left < x_end:
            w_start = left
            w_end   = left + 15
            # conditioning と重なる窓は除外
            if (w_end <= 0) or (w_start >= cond_len):
                stim_windows.append((w_start, w_end))
            left += 30
        
        def overlaps_any(s, e, windows):
            for ws, we in windows:
                if (e > ws) and (s < we):
                    return True
            return False
        
        # --- タグ付け（stim / spontaneous / conditioning）---
        is_stim  = np.array([overlaps_any(s, e, stim_windows) for s, e in zip(bin_start, bin_end)])
        is_cond  = cond_overlap
        is_spont = (~is_stim) & (~is_cond)
        
        # DataFrame 化
        df = pd.DataFrame({
            'bin_start': bin_start,
            'bin_end': bin_end,
            'bin_centers': bin_center,  # 相対秒（conditioning開始=0）
            f'firing_freq_per_{firing_freq_bin}sec': counts,
            'tag': np.where(is_cond, 'conditioning',
                            np.where(is_stim, 'evoked', 'spontaneous'))  # ← evoked に統一
        })
        
        # ---- conditioning に重なる bin は「グラフ・Excelともに完全に除外」----
        df = df[df['tag'] != 'conditioning'].copy()
        
        # 分割
        df_spont  = df[df['tag'] == 'spontaneous'].copy()
        df_evoked = df[df['tag'] == 'evoked'].copy()   # ← evoked に統一
        
        # ベースライン（0 秒より前）で正規化
        base_spont  = df_spont.loc[df_spont['bin_centers'] < 0, f'firing_freq_per_{firing_freq_bin}sec'].mean()
        base_evoked = df_evoked.loc[df_evoked['bin_centers'] < 0, f'firing_freq_per_{firing_freq_bin}sec'].mean()
        if pd.isna(base_spont)  or base_spont  == 0: base_spont  = 1.0
        if pd.isna(base_evoked) or base_evoked == 0: base_evoked = 1.0
        
        df_spont['firing_freq_percent']  = df_spont[f'firing_freq_per_{firing_freq_bin}sec']  / base_spont  * 100
        df_evoked['firing_freq_percent'] = df_evoked[f'firing_freq_per_{firing_freq_bin}sec'] / base_evoked * 100
        
        # ---- プロット ----
        plt.figure(figsize=(10,5))
        if not df_spont.empty:
            plt.plot(df_spont['bin_centers'], df_spont['firing_freq_percent'],
                     marker='o', linestyle='-', label='Spontaneous')
        if not df_evoked.empty:
            plt.plot(df_evoked['bin_centers'], df_evoked['firing_freq_percent'],
                     marker='o', linestyle='-', label='Evoked')  # ← evoked に統一
        
        plt.axvspan(0, conditioning_time_sec, color='red', alpha=0.3, label='conditioning FS')
        plt.xlabel('Time (s)')
        plt.ylabel('Firing Frequency (% of baseline)')
        plt.title(f'Normalized Firing Frequency (every {firing_freq_bin}s)\n{file_name}')
        plt.legend()
        plt.grid(True)
        
        # 60秒刻みの目盛り
        ax = plt.gca()
        ax.set_xlim(x_start, x_end)
        ticks = np.arange(np.floor(x_start/60)*60, np.ceil(x_end/60)*60 + 1, 60)
        plt.xticks(ticks)
        
        plt.tight_layout()
        plt.show()
        
        # ---- Excel 出力（conditioning 除外済み）----
        excel_path = file_path.parent / f"freq_percent_{file_path.stem}.xlsx"
        with pd.ExcelWriter(excel_path, engine='xlsxwriter') as writer:
            cols = ['bin_start', 'bin_end', 'bin_centers',
                    f'firing_freq_per_{firing_freq_bin}sec', 'firing_freq_percent']
            if not df_spont.empty:
                df_spont[cols].to_excel(writer, sheet_name='Spontaneous', index=False)
            if not df_evoked.empty:
                df_evoked[cols].to_excel(writer, sheet_name='Evoked',  index=False)  # ← evoked に統一
        
        print(f"Excelファイルを保存しました: {excel_path}")

        
        
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
                    