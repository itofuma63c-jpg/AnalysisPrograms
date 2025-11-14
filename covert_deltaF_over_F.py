# -*- coding: utf-8 -*-
"""
Created on Wed May  8 18:52:27 2024

@author: Shinya-XPS310
"""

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
        initialdir = "E:\FS_ASAP"
        )
    if file_path:
        data = pd.read_csv(file_path, usecols=['ROI1'])
        return data, file_path
    else:
        return None



def calculate_deltaF_over_F(data, window_size=100, threshold=3):
    #今はROI1だけのことしか考えていない
    current_data = data.iloc[:window_size]
    F0 = current_data.mean()
    delta_F_over_F0 = []
    APs = []
    
    #最初の100data以降、100データごとのループを回す
    for start in range(window_size, len(data), window_size):
        end = start + window_size
        if end > len(data):
            end = len(data)
            
        current_data = data.iloc[start:end]
        
        #dFF0の計算
        delta_F = current_data - F0
        delta_F_over_F0_batch = (delta_F / F0).squeeze()  # ここでsqueezeを使ってSeriesに変換
       
        if isinstance(delta_F_over_F0_batch, pd.Series):
            delta_F_over_F0.extend(delta_F_over_F0_batch.tolist())  # Seriesの場合、tolist()を呼び出す
        else:
            delta_F_over_F0.append(delta_F_over_F0_batch)  # 単一の数値の場合は、そのまま追加  

            
        dFF0_sigma = np.std(delta_F_over_F0_batch)
        dFF0_mean = delta_F_over_F0_batch.mean()
            
        #APの検出
        if start >= 2*window_size:
            dFF0_dif = delta_F_over_F0_batch - dFF0_mean
            AP_batch = np.where(dFF0_dif > threshold*dFF0_sigma, 1, 0)
            APs.extend(AP_batch.tolist())
            
            
            
            
        
        
    return np.array(delta_F_over_F0), np.array(APs)
        
    
    

def plot_data(delta_F_over_F0):
    plt.figure(figsize=(10, 5))
    plt.plot(delta_F_over_F0, label=r'$\Delta F / F_0$', color='blue')
    plt.title(r'$\Delta F / F_0$ Time Series')
    plt.xlabel('Frames')
    plt.ylabel(r'$\Delta F / F_0$')
    plt.grid(True)
    plt.legend()
    plt.show()
    
def save_results(delta_F_over_F0, file_path):
    dir_path = os.path.dirname(file_path)
    output_path = os.path.join(dir_path, 'dFF0.xlsx')
    dFF0 = pd.DataFrame(delta_F_over_F0)
    dFF0.to_excel(output_path)
 
    
def main():
    data, file_path = load_data()
    if data is not None:
        delta_F_over_F0 = calculate_deltaF_over_F(data)
        plot_data(delta_F_over_F0)
        save_results(delta_F_over_F0, file_path)
        
        
if __name__ == '__main__':
    main()
    
    
        
        
           
        
    
    
    


