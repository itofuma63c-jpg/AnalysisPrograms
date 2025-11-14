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
        data = data.squeeze().tolist()
        return data, file_path
    else:
        return None, None

      
    
def shooting(data, window_size, NUMBER_OF_IMAGES, threshold):
       
    MBs = []
    
    F_buffer = np.zeros(window_size)
    dFF0_buffer = np.zeros(window_size)
    dFF0_means = np.zeros(NUMBER_OF_IMAGES)
    dFF0_sigmas = np.zeros(NUMBER_OF_IMAGES)   
    dFF0s = []
    APs = []   
    F0 = 1
    dFF0_mean = 0
    dFF0_sigma = 0
    buffer_counter = 0
    window_index = 0
    window_index_end = window_size
  
    for F in data:#撮影ループをシミュレーション
        MBs.append(F)
        F_buffer[buffer_counter] = F  # F_bufferを更新
        
    #dFF0を計算
        dF = F - F0
        dFF0 = dF / F0  
        dFF0_buffer[buffer_counter] = dFF0
        dFF0s.append(dFF0)
        
        #APの検知
        if dFF0 < dFF0_mean - dFF0_sigma * threshold:
            APs.append(1)
        else:
            APs.append(0)
            
        buffer_counter += 1
                     
        if buffer_counter == window_size:
            
            dFF0_means[window_index:window_index_end] = dFF0_mean
            dFF0_sigmas[window_index:window_index_end] = dFF0_sigma
            F0 = F_buffer.mean()
            dFF0_mean = dFF0_buffer.mean()
            dFF0_sigma = np.std(dFF0_buffer)
            buffer_counter = 0     
            window_index += window_size
            window_index_end = min(window_index + window_size, NUMBER_OF_IMAGES )
            
         # ループの終了後に残ったデータに対する処理
    if buffer_counter > 0:
        F0 = np.mean(F_buffer[:buffer_counter])
        dFF0_mean = dFF0_buffer[:buffer_counter].mean()
        dFF0_sigma = np.std(dFF0_buffer[:buffer_counter])
        dFF0_means[window_index:window_index + buffer_counter] = dFF0_mean
        dFF0_sigmas[window_index:window_index + buffer_counter] = dFF0_sigma
        

            
    num_AP = APs[2*window_size:].count(1)
    print(num_AP)
     
    return np.array(dFF0s), np.array(APs), np.array(dFF0_means), np.array(dFF0_sigmas)


 
def plot_data(dFF0s, APs, window_size, dFF0_means, dFF0_sigmas, threshold):
    plt.figure(figsize=(10, 5))
    offset = 2 * window_size  # オフセットを window_size の2倍とする
    # オフセット後のデータでプロット
    plt.plot(dFF0s[offset:], label=r'$\Delta F / F_0$', color='blue')
    plt.title(fr'$\Delta F / F_0$, Mean, and {threshold}$\sigma$ Range from offset')
    plt.xlabel(f'Frames from {offset}')
    plt.ylabel(r'$\Delta F / F_0$', color='blue')
    
    plt.plot(dFF0_means[offset:], 'g--', label='Mean')
    plt.plot(dFF0_means[offset:] - threshold * dFF0_sigmas[offset:], 'r--', label='Mean - 2.5$\sigma$')
    
    # アクションポテンシャルの位置をプロット
 
    for i in range(offset, len(APs)):
        if APs[i] == 1 :
            plt.axvline(x=i - offset, color='red', linewidth=1)
 
    plt.grid(True)
    plt.legend()
    plt.show()

    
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
        
        NUMBER_OF_IMAGES = len(data)
        window_size = 400
        threshold = 2.5
        
        dFF0s, APs, dFF0_means, dFF0_sigmas = shooting(data, window_size, NUMBER_OF_IMAGES, threshold)
        plot_data(dFF0s, APs, window_size, dFF0_means, dFF0_sigmas, threshold)

if __name__ == '__main__':
    main()
