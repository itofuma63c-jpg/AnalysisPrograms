import numpy as np 
import pandas as pd
import tkinter as tk
from tkinter import filedialog
import matplotlib.pyplot as plt
import os

def load_data():
    root = tk.Tk()
    root.withdraw()
    file_path = filedialog.askopenfilename(
        filetypes=[("CSV files", "*.csv")],
        initialdir="E:\\FS_ASAP"
    )
    if file_path:
        data = pd.read_csv(file_path, usecols=['ROI1'])
        return data, file_path
    else:
        return None, None
 
from scipy.stats import mode

def calculate_deltaF_over_F(data, window_size, threshold=2.5):
    length = len(data)
    current_data = data.iloc[:window_size]
    F0 = current_data.mean()
    delta_F_over_F0 = np.zeros(length)
    APs = []
    means = np.zeros(length)
    sigmas = np.zeros(length)
    modes = np.zeros(length)  # 最頻値を格納する配列

    dFF0_sigma = 1
    dFF0_mode = current_data.mode()[0]  # 初期ウィンドウの最頻値

    index = 0

    for start in range(0, length, window_size):
        end = min(start + window_size, length)
        current_data = data.iloc[start:end]
        delta_F = current_data - F0
        delta_F_over_F0_batch = (delta_F / F0).squeeze()

        batch_size = end - start
        delta_F_over_F0[index:index + batch_size] = delta_F_over_F0_batch
        
        current_mode = mode(current_data).mode[0] if len(mode(current_data).mode) > 0 else np.nan  # 現在のウィンドウの最頻値
        modes[index:index + batch_size] = current_mode
        
        dFF0_sigma = np.std(delta_F_over_F0_batch)
        dFF0_mode = current_mode
        
        AP_batch = (dFF0_mode - threshold * dFF0_sigma) > delta_F_over_F0_batch  # 更新されたAP検出条件
        APs.extend(AP_batch.astype(int).tolist())
        
        F0 = current_data.mean()

        index += batch_size

    return np.array(delta_F_over_F0), np.array(APs), np.array(modes), np.array(sigmas)


    
def save_results(delta_F_over_F0, APs, file_path):
    dir_path = os.path.dirname(file_path)
    output_path = os.path.join(dir_path, 'dFF0.xlsx')
    output_AP_path = os.path.join(dir_path, 'APs.xlsx')
    dFF0 = pd.DataFrame(delta_F_over_F0)
    APs_df = pd.DataFrame(APs)
    dFF0.to_excel(output_path)
    APs_df.to_excel(output_AP_path)
    
def main():
    data, file_path = load_data()
    if data is not None:
        window_size = 400
        threshold = 2.5
        delta_F_over_F0, APs, modes, sigmas = calculate_deltaF_over_F(data, window_size)
        plot_data(delta_F_over_F0, APs, window_size, sigmas, modes, threshold)
        save_results(delta_F_over_F0, APs, file_path)

if __name__ == '__main__':
    main()
