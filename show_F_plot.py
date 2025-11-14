import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import chardet
import tkinter as tk
from tkinter import filedialog
import firing_pattern_classification 
import data_quality_analysis

class ShowPlotApp(tk.Frame):
    def __init__(self, master=None):
        super().__init__(master)
        self.gui_color = 'black'
        self.setup_main_window()
        self.offset = 400
        self.threshold = 2.5
        self.master.protocol("WM_DELETE_WINDOW", self.master.destroy)
        
        
        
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
        load_button = tk.Button(button_frame, text='LOAD', command=self.load_F_data, font=('Arial', 10, 'bold'))
        show_plot_button = tk.Button(button_frame, text='SHOW PLOT', command=self.show_plot, font=('Arial', 10, 'bold'))
        with_AP_button = tk.Button(button_frame, text='With AP', command=self.show_plot_with_AP, font=('Arial', 10, 'bold'))
        rasterplot_button = tk.Button(button_frame, text='RASTER PLOT', command=self.show_raster_plot, font=('Arial', 10, 'bold'))
        for i, button in enumerate([load_button, show_plot_button, with_AP_button, rasterplot_button]):
            button.grid(row=0, column=i, padx=5)
    
    def detect_encoding(self,file_path):
        with open(file_path, 'rb') as f:
            result = chardet.detect(f.read())
            return result["encoding"]
            
    def file_to_df(self, folder_path, file, F_value_existence):
        file_path = os.path.join(folder_path, file)
        print(file_path)
        encoding = self.detect_encoding(file_path)
        try:
            base_df = pd.read_csv(file_path, index_col=0, encoding=encoding)
            print(f"File read successfully with encoding: {encoding}")
            self.time_index = base_df.index.to_numpy()
            processed_time_index = self.time_index[self.offset:] - self.time_index[self.offset]
            df = base_df["ROI1"].iloc[self.offset:]
            df.index = processed_time_index
            if not F_value_existence:
                return df, base_df
            else:
                return df
        except Exception as e:
            print(f"Error reading file: {e}")
            return None
    
    def calculate_upper_noise(self):
        pass
        
            
    def load_F_data(self):
        AP_existence = False
        F_value_existence = False
        UN_existance = False
        folder_path = filedialog.askdirectory(initialdir='/Volumes/My Passport/FS_ASAP')
        self.folder_name = os.path.basename(folder_path)
        if folder_path:
            for file in os.listdir(folder_path):
                
                if "F_values.csv" in file and not F_value_existence:
                    self.F_df, self.base_F_df = self.file_to_df(folder_path, file, F_value_existence)
                    F_value_existence = True  # 修正
                    print("F_values.csv loaded")
                    
                elif "APs.csv" in file and not AP_existence:
                    self.APs_file_path = os.path.join(folder_path, file)
                    self.APs_df, self.base_APs_df = self.file_to_df(folder_path, file, F_value_existence)
                    AP_existence = True  # 修正
                    print("APs.csv loaded")
                    """
                    
                elif "UNs.csv" in file and not UN_existance:
                    self.UN_df = self.file_to_df(folder_path, file, F_value_existence)
                    UN_existance = True
                    
                elif not UN_existance:
                    dq_analysis = data_quality_analysis.DataQualityAnalysis(self.threshold, self.base_F_df)
                    self.calculate_upper_noise()
                    UN_existance = True
                    self.base_UNs_df = dq_analysis.calculate_upper_noise()
                    #self.base_UNs_dfをself.UN_dfに変換
                    #cavファイルとして出力する
                    """
                
        

    def show_plot_with_AP(self):
        self.show_plot(AP=True)
                    
    def show_plot(self, AP=False):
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
        
        plt.figure(figsize=(10,5))
        plt.plot(F_value.index, F_value, label="F value", color="blue")
        if AP:
            for i in range(len(APs)):
                if APs.iloc[i] == 1:
                    plt.axvline(APs.index[i], color='red', linewidth=1)
        plt.xlabel("Time (s)")
        plt.ylabel("F value")
        plt.title(self.folder_name)
        plt.show()
        
    def show_raster_plot(self):
        firing_pattern_classification.rasterplot(self.APs_file_path)
        
        
if __name__ == '__main__':
    root = tk.Tk()
    root.configure(bg='black')
    app = ShowPlotApp(master=root)
    root.mainloop()

    
