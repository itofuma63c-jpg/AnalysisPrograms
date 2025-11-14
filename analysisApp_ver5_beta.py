#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Dec 14 16:51:28 2024

@author: macuser
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Dec 11 11:03:52 2024

@author: macuser
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Nov  8 11:12:55 2024

ROIの番号だけ文字列になってないからエラーが出たっぽい


@author: macuser
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import chardet
import tkinter as tk
from tkinter import filedialog
import firing_pattern_classification
import data_quality_analysis
#from icecream import ic

# DataLoaderクラス
class DataLoader:
    def __init__(self, offset, roi_key):
        self.offset = offset
        self.roi_key = roi_key

    def detect_encoding(self, file_path):
        with open(file_path, 'rb') as f:
            result = chardet.detect(f.read())
            return result["encoding"]

    
    def file_to_df(self, folder_path, file):
        file_path = os.path.join(folder_path, file)
        encoding = self.detect_encoding(file_path)
        try:
            base_df = pd.read_csv(file_path, index_col=0)
            print(base_df)
            print(f"File read successfully with encoding: {encoding}")
            df = self.process_df(base_df)
            return df, base_df
        except Exception as e:
            print(f"Error reading file: {e}")  # エラー原因を詳細に表示
            return None, None

    """
    def process_df(self, base_df):
        # 列名を文字列に変換し、余計なスペースを削除
        base_df.columns = base_df.columns.map(str).str.strip()
        
        # キーが存在しない場合のエラー処理
        if f"{self.roi_key}" not in base_df.columns:
            raise KeyError(f"Column '{self.roi_key}' does not exist. Available columns: {base_df.columns}")
        
        # 時間インデックスを調整
        time_index = base_df.index.to_numpy()
        processed_time_index = time_index[self.offset:]
        
        # データフレームをスライス
        df = base_df[f"{self.roi_key}"].iloc[self.offset:]
        df.index = processed_time_index
        return df
    """
   
    def process_df(self, base_df):
        # デバッグ: base_dfのインデックスを表示
        print("Base DataFrame Index:", base_df.index)
    
        time_index = base_df.index.to_numpy()
        processed_time_index = time_index[self.offset:]
    
        # デバッグ: インデックス処理結果を表示
        print("Processed Time Index (before unique):", processed_time_index)
    
        unique_processed_time_index, unique_indices = np.unique(processed_time_index, return_index=True)
        print("Unique Processed Time Index:", unique_processed_time_index)
    
        df = base_df[f"{self.roi_key}"].iloc[self.offset:][unique_indices]
        df.index = pd.Index(unique_processed_time_index)
    
        # デバッグ: 最終的なデータフレームのインデックスを表示
        print("Final DataFrame Index:", df.index)
        return df



# ShowPlotAppクラス
class ShowPlotApp(tk.Frame):
    def __init__(self, master=None):
        super().__init__(master)
        self.gui_color = 'black'
        self.stim_timing = tk.BooleanVar(value=False)  
        self.setup_main_window()
        self.window_size = 500
        self.roi_num = 1
        self.roi_key = str(f'ROI{self.roi_num}')
        self.offset = self.window_size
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
        self.roi_entry = tk.StringVar(value='1')

        # Create entries with start and end times on separate rows
        self.create_label_entry(entry_frame, 'START MIN', self.start_time_min, row=0, column=0)
        self.create_label_entry(entry_frame, 'START SEC', self.start_time_sec, row=0, column=1)    
        self.create_label_entry(entry_frame, 'DURATION MIN', self.duration_time_min, row=1, column=0)
        self.create_label_entry(entry_frame, 'DURATION SEC', self.duration_time_sec, row=1, column=1)
        self.create_label_entry(entry_frame, 'threshold', self.threshold_entry, row=2, column=0)
        self.create_label_entry(entry_frame, 'window size', self.window_size_entry, row=2, column=1)
        self.create_label_entry(entry_frame, 'ROI Number', self.roi_entry, row=3, column=0)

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
        F_value_existence = False
        folder_path = filedialog.askdirectory(initialdir='/Volumes/My Passport/FS_ASAP')
        self.folder_name = os.path.basename(folder_path)
        self.threshold = float(self.threshold_entry.get())
        self.window_size = int(self.window_size_entry.get())
        self.offset = self.window_size
        self.roi_num = int(self.roi_entry.get())
        self.roi_key = f'ROI{self.roi_num}'  # ROI番号を更新
        
        if folder_path:
            for file in os.listdir(folder_path):
                if "F_values.csv" in file and not F_value_existence:
                    self.F_df, self.base_F_df = self.data_loader.file_to_df(folder_path, file)
                    if self.F_df is None or self.base_F_df is None:
                        print("Failed to load F_values.csv. Exiting load_F_data.")
                        return  # データが正しく読み込まれていない場合は終了
                        
                    F_value_existence = True
                    print("F_values.csv loaded")
                    print("Loaded DataFrame:", self.F_df)
                    
                    # デバッグ用の出力
                    print("Available columns in the DataFrame:", self.base_F_df.columns)
                    print("Expected ROI key:", self.roi_key)
    
                    # 列名の正規化
                    self.base_F_df.columns = self.base_F_df.columns.str.strip().str.upper()
                    self.roi_key = self.roi_key.upper()
                    
                    # 列名が存在するか確認
                    if self.roi_key not in self.base_F_df.columns:
                        raise KeyError(f"Column '{self.roi_key}' does not exist in the loaded data.")
                        
            self.dq_analysis = data_quality_analysis.DataQualityAnalysis(self.threshold, self.base_F_df, self.roi_key)
            self.base_UNs_df, self.base_APs_df, self.base_F_means, self.base_F_sigmas = self.dq_analysis.calculate_UN_and_AP()
            self.APs_df = self.data_loader.process_df(self.base_APs_df) 
            print(self.APs_df)
            self.UNs_df = self.data_loader.process_df(self.base_UNs_df)
            self.F_means = np.array(self.base_F_means[self.offset:])
            self.F_sigmas = np.array(self.base_F_sigmas[self.offset:])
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

    def show_plot(self, AP=False, UN=False):
        """
        start_time_min = int(self.start_time_min.get())
        start_time_sec = int(self.start_time_sec.get())
        duration_time_min = int(self.duration_time_min.get())
        duration_time_sec = int(self.duration_time_sec.get())
    
        start_time_seconds = start_time_min * 60 + start_time_sec
        end_time_seconds = (duration_time_min * 60 + duration_time_sec) + start_time_seconds
    
        # 修正: インデックスを整数型の位置インデックスに変換
        try:
            start_idx = self.F_df.index.get_indexer([start_time_seconds], method='nearest')[0]
            end_idx = self.F_df.index.get_indexer([end_time_seconds], method='nearest')[0]

        except KeyError:
            print("Specified time range is out of bounds.")
            return
    
        # スライス境界チェック
        if start_idx >= len(self.F_df) or end_idx > len(self.F_df):
            print("Start or end index out of bounds.")
            return
        """
       
        start_time_min = int(self.start_time_min.get())
        start_time_sec = int(self.start_time_sec.get())
        duration_time_min = int(self.duration_time_min.get())
        duration_time_sec = int(self.duration_time_sec.get())
    
        start_time_seconds = start_time_min * 60 + start_time_sec
        end_time_seconds = (duration_time_min * 60 + duration_time_sec) + start_time_seconds
    
        # デバッグ出力: 指定された時間範囲
        print(f"Start time (seconds): {start_time_seconds}")
        print(f"End time (seconds): {end_time_seconds}")
        
        # デバッグ出力: インデックスの確認
        print(f"F_df.index (type: {type(self.F_df.index)}):")
        print(self.F_df.index)
        
        
        # インデックスのユニーク性を確認
        if not self.F_df.index.is_unique:
            print("F_df index is not unique. Fix the index before proceeding.")
            # 重複したインデックスを取得
            duplicate_indices = self.F_df.index[self.F_df.index.duplicated()]
            ic(f"Duplicate indices: {duplicate_indices}")

            return
    
        try:
            # デバッグ: get_indexer適用結果を確認
            start_idx = self.F_df.index.get_indexer([start_time_seconds], method='nearest')[0]
            end_idx = self.F_df.index.get_indexer([end_time_seconds], method='nearest')[0]
            print(f"Start index: {start_idx}, End index: {end_idx}")
        except KeyError as e:
            print(f"Specified time range is invalid: {e}")
            return

        # スライス境界チェック
        if start_idx >= len(self.F_df) or end_idx > len(self.F_df):
            print("Start or end index out of bounds.")
            return
    
        # (以下のプロットコードはそのまま)

        APs = self.APs_df.iloc[start_idx:end_idx] 
        F_value = self.F_df.iloc[start_idx:end_idx]
        UNs = self.UNs_df.iloc[start_idx:end_idx] 
        F_means = self.F_means[start_idx:end_idx]
        F_sigmas = self.F_sigmas[start_idx:end_idx]
        threshold = self.threshold
    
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
            plt.plot(F_value.index, F_means, 'g--', label='Mean')
            plt.plot(F_value.index, F_means - threshold*F_sigmas, 'r--', label=f'Mean - {threshold}$\sigma$')
            for i in range(len(APs)):
                if APs.iloc[i] == 1:
                    plt.axvline(APs.index[i], color='red', linewidth=0.5)
    
        if UN:
            plt.plot(F_value.index, F_means, 'g--', label='Mean')
            plt.plot(F_value.index, F_means + threshold*F_sigmas, 'r--', label=f'Mean + {threshold}$\sigma$')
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
        data_quality = total_AP / total_UN if total_UN != 0 else float('inf')
        print(f"Data Quality: {data_quality}")
        print(start_idx, end_idx)


            
    def plot_data_quality(self):
        if self.APs_df is None or self.UNs_df is None:
            print("Please load the data first.")
            return
        
        num_data = len(self.APs_df)
        num_points = 12000
        num_segments = num_data // num_points
        
        data_quality_values = np.zeros(num_data)
        for i in range(num_segments):
            start_idx = i * num_points
            end_idx = (i + 1) * num_points
            APs_segment = self.APs_df.iloc[start_idx:end_idx]
            UNs_segment = self.UNs_df.iloc[start_idx:end_idx]
            total_AP = APs_segment.sum()
            total_UN = UNs_segment.sum()
            data_quality = total_AP / total_UN if total_UN != 0 else float('inf')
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

if __name__ == '__main__':
    root = tk.Tk()
    root.configure(bg='black')
    app = ShowPlotApp(master=root)
    root.mainloop()
    