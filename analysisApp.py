import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import chardet
import tkinter as tk
from tkinter import filedialog
import firing_pattern_classification
import data_quality_analysis

# DataLoaderクラス
class DataLoader:
    def __init__(self, offset=400):
        self.offset = offset

    def detect_encoding(self, file_path):
        with open(file_path, 'rb') as f:
            result = chardet.detect(f.read())
            return result["encoding"]

    def file_to_df(self, folder_path, file):
        file_path = os.path.join(folder_path, file)
        encoding = self.detect_encoding(file_path)
        try:
            base_df = pd.read_csv(file_path, index_col=0, encoding=encoding)
            print(f"File read successfully with encoding: {encoding}")
            df = self.process_df(base_df)
            return df, base_df
        except Exception as e:
            print(f"Error reading file: {e}")
            return None, None
    
    def process_df(self, base_df):
        time_index = base_df.index.to_numpy()
        processed_time_index = time_index[self.offset:] - time_index[self.offset]
        df = base_df["ROI1"].iloc[self.offset:]
        df.index = processed_time_index
        return df

# ShowPlotAppクラス
class ShowPlotApp(tk.Frame):
    def __init__(self, master=None):
        super().__init__(master)
        self.gui_color = 'black'
        self.setup_main_window()
        self.offset = 400
        self.master.protocol("WM_DELETE_WINDOW", self.on_close)
        self.data_loader = DataLoader(offset=self.offset)
        
    def on_close(self):
        self.master.quit()  # メインループを終了
        self.master.destroy()  # ウィンドウを破棄

    def setup_main_window(self):
        self.master.title("Show F Plot")
        self.master.geometry("600x130")
        self.configure(bg='black')
        self.setup_gui_elements()

    def setup_gui_elements(self):
        self.create_entry_frame()
        self.create_buttons()

    def create_entry_frame(self):
        entry_frame = tk.Frame(self.master, bg=self.gui_color)
        entry_frame.pack(side=tk.TOP, pady=5)
        self.start_time_min = tk.StringVar(value='0')
        self.start_time_sec = tk.StringVar(value='0')
        self.end_time_min = tk.StringVar(value='1')
        self.end_time_sec = tk.StringVar(value='0')
        self.threshold_entry = tk.StringVar(value='2.5')

        # Create entries with start and end times on separate rows
        self.create_label_entry(entry_frame, 'START MIN', self.start_time_min, row=0, column=0)
        self.create_label_entry(entry_frame, 'START SEC', self.start_time_sec, row=0, column=1)    
        self.create_label_entry(entry_frame, 'END MIN', self.end_time_min, row=1, column=0)
        self.create_label_entry(entry_frame, 'END SEC', self.end_time_sec, row=1, column=1)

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

    def load_F_data(self):
        AP_existence = False
        F_value_existence = False
        UN_existence = False
        folder_path = filedialog.askdirectory(initialdir='/Volumes/My Passport/FS_ASAP')
        self.folder_name = os.path.basename(folder_path)
        if folder_path:
            for file in os.listdir(folder_path):
                if "F_values.csv" in file and not F_value_existence:
                    self.F_df, self.base_F_df = self.data_loader.file_to_df(folder_path, file)
                    F_value_existence = True
                    print("F_values.csv loaded")
                elif "APs.csv" in file and not AP_existence:
                    self.APs_file_path = os.path.join(folder_path, file)
                    self.APs_df, self.base_APs_df = self.data_loader.file_to_df(folder_path, file)
                    AP_existence = True
                    print("APs.csv loaded")
                # UNデータの読み込みのロジック
                elif "UNs.csv" in file and not UN_existence:
                    self.UNs_df, _ = self.data_loader.file_to_df(folder_path, file)
                    UN_existence = True
                elif not UN_existence:
                    dq_analysis = data_quality_analysis.DataQualityAnalysis(self.threshold, self.base_F_df)
                    self.base_UNs_df = dq_analysis.calculate_upper_noise()
                    UN_existence = True
                    self.base_UNs_df.to_csv(os.path.join(folder_path, 'UNs.csv'))
                    self.UNs_df = self.data_loader.process_df(self.base_UNs_df)

    def show_plot_with_AP(self):
        self.show_plot(AP=True)

    def show_plot_with_UN(self):
        self.show_plot(UN=True)

    def show_plot(self, AP=False, UN=False):
        fps = 200
        start_time_min = int(self.start_time_min.get())
        start_time_sec = int(self.start_time_sec.get())
        end_time_min = int(self.end_time_min.get())
        end_time_sec = int(self.end_time_sec.get())

        start_time_seconds = start_time_min * 60 + start_time_sec
        end_time_seconds = end_time_min * 60 + end_time_sec

        start_idx = start_time_seconds * fps
        end_idx = end_time_seconds * fps

        APs = self.APs_df.iloc[start_idx:end_idx] 
        F_value = self.F_df.iloc[start_idx:end_idx]
        UNs = self.UNs_df.iloc[start_idx:end_idx] 
        
        plt.figure(figsize=(10, 5))
        plt.plot(F_value.index, F_value, label="F value", color="blue")
        if AP:
            for i in range(len(APs)):
                if APs.iloc[i] == 1:
                    plt.axvline(APs.index[i], color='red', linewidth=0.5)
        if UN:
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
        firing_pattern_classification.rasterplot(self.APs_file_path)

if __name__ == '__main__':
    root = tk.Tk()
    root.configure(bg='black')
    app = ShowPlotApp(master=root)
    root.mainloop()
    