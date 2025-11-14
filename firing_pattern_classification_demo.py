import os
import pandas as pd
import numpy as np
import tkinter as tk
from tkinter import filedialog
import matplotlib.pyplot as plt

# Parameters
fps = 200  # Sampling rate (assumed based on previous information)
recording_minutes = 2  # Data duration in minutes based on the time span (approx 303 seconds)
upper_limit = 100 / fps  # pause mode threshold
lower_limit = 10 / fps   # burst mode threshold
offset = 400  # Number of samples to ignore due to noise

# Use ROI1 for the analysis
APs_file_path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv")])
APs_file_name = os.path.basename(APs_file_path)
APs_data = pd.read_csv(APs_file_path)
APs_column = APs_data['ROI1']
time_column = APs_data['Unnamed: 0']

# Exclude the first 400 data points (noise)
APs_column = APs_column[offset:]
time_column = time_column[offset:] - time_column[offset]

# Extract spike timings
spike_index = time_column[APs_column == 1].to_numpy()
spike_timing = spike_index

# Calculate ISI (inter-spike intervals)
isi = np.diff(spike_timing)


# Split spike times by minute
minutes = int(recording_minutes)
spike_times_per_minute = []
isi_per_minute = []
mode_per_minute = []

for minute in range(minutes):
    start = minute * 60
    end = (minute + 1) * 60
    spikes_in_minute = spike_timing[(spike_timing >= start) & (spike_timing < end)] - start
    spike_times_per_minute.append(spikes_in_minute)
    
    # ISI and mode for the minute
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
     
# Create a plot
fig, ax = plt.subplots(figsize=(10, 5))

# Define vertical offset
vertical_offset = 1.5  # To better align the center

# Plot each minute's spikes
for i, (spikes, isi_in_minute, mode_in_minute) in enumerate(
    zip(spike_times_per_minute, isi_per_minute, mode_per_minute)
):
    # スパイク列の中心位置
    y_center = (i + 1) * vertical_offset

    # スパイク列の描画
    ax.eventplot(
        spikes,
        lineoffsets=y_center,
        linelengths=1.0,  # スパイクの長さ（必要に応じて調整）
        orientation='horizontal',
        colors='black',
        linewidths=0.3
    )

    # 背景の長方形の描画
    for j in range(len(isi_in_minute)):
        start_time = spikes[j]
        end_time = spikes[j + 1]

        # 長方形の縦方向の範囲をデータ座標系で指定
        ymin = y_center - 0.5  # 長方形の下端
        ymax = y_center + 0.5  # 長方形の上端

        if mode_in_minute[j] == 'burst':
            facecolor = 'lightcoral'
        elif mode_in_minute[j] == 'pause':
            facecolor = 'lightblue'
        else:
            facecolor = 'lightgreen'

        ax.axvspan(
            start_time,
            end_time,
            ymin=ymin,
            ymax=ymax,
            facecolor=facecolor,
            alpha=0.5,
            transform=ax.transData  # データ座標系で指定
        )

# Configure the plot
ax.set_xlabel('Time (seconds)')
ax.set_ylabel('Minute')

# Y軸の目盛りとラベルの設定
ax.set_yticks([(i + 1) * vertical_offset for i in range(minutes)])
ax.set_yticklabels([f"Minute {i + 1}" for i in range(minutes)])

# Y軸の範囲を調整
ax.set_ylim((0.5) * vertical_offset, (minutes + 1.5) * vertical_offset)

# Show the plot
plt.show()
