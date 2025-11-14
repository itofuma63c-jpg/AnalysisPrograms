# -*- coding: utf-8 -*-
"""
Created on Wed Jan 29 16:37:05 2025

@author: Shinya-XPS310
"""



import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import chardet
import tkinter as tk
from tkinter import filedialog
import firing_pattern_classification
import data_quality_analysis_ver2 
from icecream import ic
from pathlib import Path



# ShowPlotAppクラス
class ShowPlotApp(tk.Frame):
    def __init__(self, master=None):
        super().__init__(master)
        self.gui_color = 'black'
        self.stim_timing = tk.BooleanVar(value=False)  
        self.setup_main_window()
        self.master.protocol("WM_DELETE_WINDOW", self.on_close)
        self.data_loader = DataLoader(offset=self.offset, roi_key=self.roi_key)
        
        
    def on_close(self):
        self.master.quit()  # メインループを終了
        self.master.destroy()  # ウィンドウを破棄

    def setup_main_window(self):
        self.master.title("Show F Plot")
        self.master.geometry("600x200")
        self.configure(bg='black')
        self.setup_gui_elements()

    def setup_gui_elements(self):
        self.create_entry_frame()
        self.create_buttons()
        self.create_radio_buttons()

    def create_entry_frame(self):
        entry_frame = tk.Frame(self.master, bg=self.gui_color)
        entry_frame.pack(side=tk.TOP, pady=5)
        self.start_time_min = tk.StringVar(value='0')
        self.start_time_sec = tk.StringVar(value='0')
        self.duration_time_min = tk.StringVar(value='0')
        self.duration_time_sec = tk.StringVar(value='15')
        self.threshold_entry = tk.StringVar(value='2.5')
        self.window_size_entry = tk.StringVar(value='500')
        self.cell_entry = tk.StringVar(value='1')

        # Create entries with start and end times on separate rows
        self.create_label_entry(entry_frame, 'START MIN', self.start_time_min, row=0, column=0)
        self.create_label_entry(entry_frame, 'START SEC', self.start_time_sec, row=0, column=1)    
        self.create_label_entry(entry_frame, 'DURATION MIN', self.duration_time_min, row=1, column=0)
        self.create_label_entry(entry_frame, 'DURATION SEC', self.duration_time_sec, row=1, column=1)
        self.create_label_entry(entry_frame, 'threshold', self.threshold_entry, row=2, column=0)
        self.create_label_entry(entry_frame, 'window size', self.window_size_entry, row=2, column=1)
        self.create_label_entry(entry_frame, 'cell Number', self.roi_entry, row=3, column=0)

    def create_label_entry(self, parent, label_text, var, row, column):
        label = tk.Label(parent, text=label_text, bg=self.gui_color, fg='snow')
        entry = tk.Entry(parent, textvariable=var, width=10)
        label.grid(row=row, column=column*2, padx=5)
        entry.grid(row=row, column=column*2 + 1, padx=5)       

    def create_buttons(self):
        button_frame = tk.Frame(self.master, bg=self.gui_color)
        button_frame.pack(pady=5)
        load_button = tk.Button(button_frame, text='Load', command=self.load_F_data, font=('Arial', 10, 'bold'))
        show_plot_button = tk.Button(button_frame, text='SHOW PLOT', command=self.show_plot, font=('Arial', 10, 'bold'))
        with_AP_button = tk.Button(button_frame, text='With AP', command=self.show_plot_with_AP, font=('Arial', 10, 'bold'))
        with_UN_button = tk.Button(button_frame, text='With UN', command=self.show_plot_with_UN, font=('Arial', 10, 'bold'))
        rasterplot_button = tk.Button(button_frame, text='Raster Plot', command=self.show_raster_plot, font=('Arial', 10, 'bold'))
        data_quality_button = tk.Button(button_frame, text="Data Quality", command=self.plot_data_quality, font=('Arial', 10, 'bold'))
        for i, button in enumerate([load_button, show_plot_button, with_AP_button, with_UN_button, rasterplot_button, data_quality_button]):
            button.grid(row=0, column=i, padx=5)
            
    def create_radio_buttons(self):
        # Add a frame for radio buttons
        radio_frame = tk.Frame(self.master, bg=self.gui_color)
        radio_frame.pack(pady=5)

        # Radio buttons for stim_timing
        stim_on_button = tk.Radiobutton(
            radio_frame, text="Stim Timing ON", variable=self.stim_timing,
            value=True, bg=self.gui_color, fg='snow', selectcolor='gray'
        )
        stim_off_button = tk.Radiobutton(
            radio_frame, text="Stim Timing OFF", variable=self.stim_timing,
            value=False, bg=self.gui_color, fg='snow', selectcolor='gray'
        )

        stim_on_button.pack(side=tk.LEFT, padx=10)
        stim_off_button.pack(side=tk.LEFT, padx=10)
        
    def load_F_data(self):
        file_path = Path(filedialog.askopenfilename(initialdir='/Volumes/My Passport/FS_ASAP'))
        if not file_path:
            print("処理対象のファイルが選択されていません。終了します。")
            return
    
        self.threshold = float(self.threshold_entry.get())
        self.window_size = int(self.window_size_entry.get())
        self.cell_num = int(self.roi_entry.get())
        
        self.data = pd.read_csv(file_path)
        dqa = data_quality_analysis_ver2.DataQualityAnalysis(self.threshold, self.data, self.window_size)
        self.APs_data, self.UNs_data, self.F_means_data, self.F_sigmas_data = dqa.calculate_UN_and_AP()
        print('Loading data completed.')

    
            

    def show_plot_with_AP(self):
        self.show_plot(AP=True)

    def show_plot_with_UN(self):
        self.show_plot(UN=True)
        
    def calculate_stimulation_timing(self):
       
        # Define parameters
        experiment_duration = 300000  # Total experiment time in ms (5 minutes)
        stim_interval = 30000  # Interval between stimulation in ms (30 seconds)
        times_one_loop = [0, 10]  # Sample timings within a single loop in ms
        
        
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
        
        # Plot the adjusted stimulation timing with x-axis in seconds
        plt.figure(figsize=(12, 6))
        plt.eventplot(stim_timings_adjusted_seconds, orientation='horizontal', colors='b')
        plt.xlabel("Time (s)")
        plt.yticks([])  # Remove y-axis labels
        plt.title("Stimulation Timing Over the 5-Minute Experiment (with 5 Loops per Set)")
        plt.grid(axis='x')
        plt.show()

    def show_plot(self, cell_num=1 , AP=False, UN=False):
        start_time_min = int(self.start_time_min.get())
        start_time_sec = int(self.start_time_sec.get())
        duration_time_min = int(self.duration_time_min.get())
        duration_time_sec = int(self.duration_time_sec.get())
    
        start_time_seconds = start_time_min * 60 + start_time_sec
        end_time_seconds = (duration_time_min * 60 + duration_time_sec) + start_time_seconds
    
        # 修正: インデックスを整数型の位置インデックスに変換
        try:
            start_idx = np.abs(self.F_df.index.to_numpy() - start_time_seconds).argmin()
            end_idx = np.abs(self.F_df.index.to_numpy() - end_time_seconds).argmin()


        except KeyError:
            print("Specified time range is out of bounds.")
            return
    
        # スライス境界チェック
        if start_idx >= len(self.F_df) or end_idx > len(self.F_df):
            print("Start or end index out of bounds.")
            return
        
        F_value = self.data.iloc[start_idx:end_idx, cell_num]
        time_index = self.data.iloc[start_idx:end_idx, 0]#1
        APs = self.APs_data.iloc[start_idx:end_idx]       
        UNs = self.UNs_data.iloc[start_idx:end_idx] 
        F_means = self.F_means_data.iloc[start_idx:end_idx]
        F_sigmas = self.F_sigmas_data.iloc[start_idx:end_idx]
        threshold = self.threshold
        ic(F_means - threshold*F_sigmas)
        plt.figure(figsize=(10, 5))
        plt.plot(F_value.index, F_value, label="F value", color="blue")
    
        # 刺激タイミングのプロット
        if self.stim_timing.get():
            stim_timings_adjusted_seconds = self.calculate_stimulation_timing()
            filtered_stim_times = [t for t in stim_timings_adjusted_seconds if start_time_seconds <= t <= end_time_seconds]
    
            if not filtered_stim_times:
                print("No stimulation timings found in the specified time range.")
            else:
                for stim_time in filtered_stim_times:
                    plt.axvline(stim_time, color='magenta', linestyle='--', 
                                label='Stimulus' if stim_time == filtered_stim_times[0] else "")
    
        if AP:
            plt.plot(time_index, F_means, 'g--', label='Mean')
            plt.plot(time_index, F_means - threshold*F_sigmas, 'r--', label=f'Mean - {threshold}$\sigma$')
            for i in range(len(APs)):
                if APs.iloc[i] == 1:
                    plt.axvline(APs.index[i], color='red', linewidth=0.5)
    
        if UN:
            plt.plot(time_index, F_means, 'g--', label='Mean')
            plt.plot(time_index, F_means + threshold*F_sigmas, 'r--', label=f'Mean + {threshold}$\sigma$')
            for i in range(len(UNs)):
                if UNs.iloc[i] == 1:
                    plt.axvline(UNs.index[i], color='green', linewidth=0.5)
    
        plt.xlabel("Time (s)")
        plt.ylabel("F value")
        plt.title(self.folder_name)
        plt.legend()
        plt.show()
    
        total_AP = APs.sum()
        total_UN = UNs.sum()
        print(f"Total AP: {total_AP}")
        print(f"Total UN: {total_UN}")
        data_quality = total_AP - total_UN if total_UN != 0 else float('inf')
        print(f"Data Quality: {data_quality}")
        ic(start_idx, end_idx)


            
    def plot_data_quality(self):
        if self.APs_df is None or self.UNs_df is None:
            print("Please load the data first.")
            return
        
        num_data = len(self.APs_df)
        num_points = 3000
        num_segments = num_data // num_points
        
        data_quality_values = np.zeros(num_data)
        for i in range(num_segments):
            start_idx = i * num_points
            end_idx = (i + 1) * num_points
            APs_segment = self.APs_df.iloc[start_idx:end_idx]
            UNs_segment = self.UNs_df.iloc[start_idx:end_idx]
            total_AP = APs_segment.sum()
            total_UN = UNs_segment.sum()
            data_quality = total_AP - total_UN if total_UN != 0 else float('inf')
            data_quality_values[start_idx:end_idx] = data_quality
            time_index = self.APs_df.index
        
        plt.figure(figsize=(10, 5))
        plt.plot(time_index, data_quality_values, label="Data Quality", color="purple")
        plt.xlabel("Segment Index (1000 data points per segment)")
        plt.ylabel("AP Count / UN Count")
        plt.title("Data Quality per minutes")
        plt.legend()
        plt.show()

    def show_raster_plot(self):
        firing_pattern_classification.rasterplot(self.base_APs_df,  self.folder_name, window_size=self.window_size, 
                                                 threshold=self.threshold, roi_key=self.roi_key)
class DataQualityAnalysis():
    def __init__(self, threshold, data, window_size):
        self.threshold = threshold
        self.data = data
        self.NUMBER_OF_IMAGES = len(data)
        self.initialize_parameters()
        self.window_size = window_size

    def initialize_parameters(self):
        self.UNs = []
        self.APs = []
        self.F_values = []
        self.F_buffer = [0] * self.window_size  # Buffer for storing F values
        self.F_mean = 1.0
        self.F_sigma = 1.0
        self.F_means = np.zeros(self.NUMBER_OF_IMAGES)  # To store the mean of each window
        self.F_sigmas = np.zeros(self.NUMBER_OF_IMAGES)  # To store the sigma of each window
        self.buffer_counter = 0
        

    def detect_UN_and_AP(self, F):
        # Update F buffer with new value
        self.F_buffer[self.buffer_counter] = F

        # Detect upper noise based on threshold
        if F > self.F_mean + self.F_sigma * self.threshold:
            self.UNs.append(1)  # Detected noise
            self.APs.append(0)

        elif F <  self.F_mean - self.F_sigma * self.threshold:
            self.UNs.append(0)
            self.APs.append(1)
        
        else:
            self.UNs.append(0)
            self.APs.append(0)

        self.buffer_counter += 1

    def update_window(self):
        if self.buffer_counter == self.window_size:
            # Update the means and sigmas for the current window
            self.F_means[self.window_index:self.window_index_end] = self.F_mean
            self.F_sigmas[self.window_index:self.window_index_end] = self.F_sigma
           

            # Update mean and sigma with current buffer values
            self.F_mean = np.mean(self.F_buffer)
            self.F_sigma = np.std(self.F_buffer)

            # Reset buffer counter
            self.buffer_counter = 0

            # Move to the next window
            self.window_index += self.window_size
            self.window_index_end = min(self.window_index + self.window_size, self.NUMBER_OF_IMAGES)

    def handle_remaining_data_after_loop_ends(self):
        # Handle any remaining data in the buffer after the main loop
        if self.buffer_counter > 0:
            remaining_size = self.window_index_end - self.window_index
            self.F_means[self.window_index:self.window_index_end] = [self.F_mean] * remaining_size
            self.F_sigmas[self.window_index:self.window_index_end] = [self.F_sigma] * remaining_size

    def calculate_UN_and_AP(self):
        # 全ROI列をループで処理し、すべての結果を保持
        UNs_dict = {}
        APs_dict = {}
        F_means_dict = {}
        F_sigmas_dict = {}
        
        for col in self.base_F_df.columns:
            UNs = []
            APs = []
            F_buffer = [0] * self.window_size
            F_mean = 1.0
            F_sigma = 1.0
            buffer_counter = 0
            local_F_means = np.zeros(self.NUMBER_OF_IMAGES)
            local_F_sigmas = np.zeros(self.NUMBER_OF_IMAGES)
            window_index = 0
            window_index_end = self.window_size
    
            for i in range(len(self.base_F_df)):
                F = self.base_F_df[col].iloc[i]
                F_buffer[buffer_counter] = F
    
                # UNとAPの検出
                if F > F_mean + F_sigma * self.threshold:
                    UNs.append(1)
                    APs.append(0)
                elif F < F_mean - F_sigma * self.threshold:
                    UNs.append(0)
                    APs.append(1)
                else:
                    UNs.append(0)
                    APs.append(0)
    
                buffer_counter += 1
    
                # ウィンドウ更新処理
                if buffer_counter == self.window_size:
    
                    # ローカルなF_meansとF_sigmasを更新
                    local_F_means[window_index:window_index_end] = F_mean
                    local_F_sigmas[window_index:window_index_end] = F_sigma
                    
                    F_mean = np.mean(F_buffer)
                    F_sigma = np.std(F_buffer)
                    buffer_counter = 0
                    
                    # 次のウィンドウへ
                    window_index += self.window_size
                    window_index_end = min(window_index + self.window_size, self.NUMBER_OF_IMAGES)
    
            # 残りのデータを処理
            if buffer_counter > 0:
                local_F_means[window_index:window_index_end] = F_mean
                local_F_sigmas[window_index:window_index_end] = F_sigma
    
            # 結果を辞書に格納
            F_means_dict[col] = local_F_means
            F_sigmas_dict[col] = local_F_sigmas
            UNs_dict[col] = UNs
            APs_dict[col] = APs
    
        # データフレーム化
        self.base_UNs_df = pd.DataFrame(base_UNs_dict, index=self.base_F_df.index)
        self.base_APs_df = pd.DataFrame(base_APs_dict, index=self.base_F_df.index)
        self.F_means_df = pd.DataFrame(F_means_dict, index=self.base_F_df.index)
        self.F_sigmas_df = pd.DataFrame(F_sigmas_dict, index=self.base_F_df.index)
       
        print("Calculating data completed.")
        return self.base_UNs_df, self.base_APs_df, self.F_means_df, self.F_sigmas_df

if __name__ == '__main__':
    root = tk.Tk()
    root.configure(bg='black')
    app = ShowPlotApp(master=root)
    root.mainloop()
    