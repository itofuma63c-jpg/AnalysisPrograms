import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load the data
file_path = '/Volumes/My Passport/FS_ASAP/20241207/signal_20241207_ASAP_06_Tg/signal_20241207_ASAP_06_Tg_10V_0Hz_0pls_F_values.csv'
data = pd.read_csv(file_path)

# Rename columns for clarity
data.columns = ['Time', 'ROI1', 'ROI2', 'ROI3', 'ROI4']
averaged_data_list = {roi: [] for roi in ['ROI1', 'ROI2', 'ROI3', 'ROI4']}

# Parameters
interval = 3
num_intervals = int(15 / interval)
experiment_duration = 5
stim_train_interval = 30
F0_length = 10

# Ensure 'Time' column is numeric
data['Time'] = pd.to_numeric(data['Time'], errors='coerce')

# Main loop
for stim_num in range(2 * experiment_duration):
    if stim_num == 4:  # Skip Stim_5
        continue

    first_stim_timing = stim_train_interval * stim_num
    segmented_data = {roi: [] for roi in ['ROI1', 'ROI2', 'ROI3', 'ROI4']}
    
    filtered_data = data[(data['Time'] >= first_stim_timing) &
                         (data['Time'] < first_stim_timing + 15)].reset_index(drop=True)
    
    offset = 0  # Reset offset for each stimulation train
    
    for interval_num in range(num_intervals):
        # 3秒間のデータを厳密に切り出す
        start_time = interval_num * interval + first_stim_timing + offset
        end_time = start_time + interval
        
        # 範囲よりも10データ前のデータを追加で取得
        pre_start_time = max(0, start_time - (F0_length / len(filtered_data) * 
                                              (filtered_data['Time'].iloc[-1] - filtered_data['Time'].iloc[0])))
        segment = filtered_data[(filtered_data['Time'] >= pre_start_time) & 
                                (filtered_data['Time'] < end_time)]
        
        offset += 0.03  # Increment the offset
        
        for roi in segmented_data.keys():
            if roi in segment.columns:
                segmented_data[roi].append(segment[roi].reset_index(drop=True))
    
    # 各セグメントの長さを最小値に揃える
    for roi in segmented_data.keys():
        data_list = segmented_data[roi]
        if len(data_list) > 0:  # データが存在する場合のみ処理
            min_length = min(len(segment) for segment in data_list if not segment.empty)
            segmented_data[roi] = [segment.iloc[:min_length] for segment in data_list if not segment.empty]
    
    # 平均を計算
    averaged_data = {roi: pd.concat(data_list, axis=1).mean(axis=1)
                     for roi, data_list in segmented_data.items() if len(data_list) > 0}
    
    # 平均データを保存
    for roi in averaged_data.keys():
        averaged_data_list[roi].append(averaged_data[roi])
# **-∆F/F0 計算**
delta_f_over_f_list = {roi: [] for roi in averaged_data_list.keys()}
stim_times = [0, 0.25, 0.51]

for roi, avg_data_list in averaged_data_list.items():
    for avg_data in avg_data_list:
        avg_data = avg_data.reset_index(drop=True)  # Reset index
        
        # **F0を刺激0秒になる前の10フレームで計算**
        F0 = np.mean(avg_data[:F0_length])  # 刺激0秒前の10フレームの平均
        
        # **avg_data全体について∆F/F0を計算**
        delta_f_over_f = -(avg_data - F0) / F0
        delta_f_over_f_list[roi].append(delta_f_over_f)


    
# **Stimulationごとに個別のプロット**
for roi, delta_f_data in delta_f_over_f_list.items():
    for stim_num, delta_f in enumerate(delta_f_data):
        plt.figure(figsize=(8, 5))
        plt.plot(delta_f, label=f'Stimulation {stim_num + 1}', color='b')
        plt.title(f'-∆F/F0 for {roi} (Stimulation {stim_num + 1})')
        plt.xlabel('Time Index')
        plt.ylabel('-∆F/F0')
        plt.grid()
        plt.tight_layout()  # プロットを整える
        plt.legend(loc='upper right')
        plt.show()


# **プロット：-∆F/F0 最大値の推移**
max_values_per_stim = {roi: [] for roi in delta_f_over_f_list.keys()}

for roi, delta_f_data in delta_f_over_f_list.items():
    for delta_f in delta_f_data:
        for stim_values in delta_f:
            max_values_per_stim[roi].append(stim_values.max())

for roi, max_values in max_values_per_stim.items():
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(max_values) + 1), max_values, marker='o')
    plt.title(f'Maximum -∆F/F0 Post-Stimulation for {roi}')
    plt.xlabel('Stimulus Number')
    plt.ylabel('Max -∆F/F0')
    plt.grid()
    plt.tight_layout()
    plt.show()
