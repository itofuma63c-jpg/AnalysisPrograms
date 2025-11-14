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
    
def calculate_deltaF_over_F(data,window_size, threshold=3):
    length = len(data)
    current_data = data.iloc[:window_size]
    F0 = current_data.mean()
    delta_F_over_F0 = np.zeros(length)  # 全データ長のゼロ配列を初期化
    APs = []
    means = np.zeros(length)  # 平均値の配列
    sigmas = np.zeros(length)  # 標準偏差の配列

    dFF0_sigma = 1
    dFF0_mean = 0
    
    index = 0  # delta_F_over_F0 のインデックス

    for start in range(0, length, window_size):
        end = min(start + window_size, length)

        current_data = data.iloc[start:end]
        delta_F = current_data - F0
        delta_F_over_F0_batch = (delta_F / F0).squeeze()

        batch_size = end - start
        delta_F_over_F0[index:index + batch_size] = delta_F_over_F0_batch
        means[index:index + batch_size] = dFF0_mean
        sigmas[index:index + batch_size] = dFF0_sigma

        if start >= 2 * window_size:
            dFF0_dif = -(delta_F_over_F0_batch - dFF0_mean)
            AP_batch = np.where(dFF0_dif >  threshold * dFF0_sigma, 1, 0)
            APs.extend(AP_batch.tolist())
        
        dFF0_sigma = np.std(delta_F_over_F0_batch)
        dFF0_mean = delta_F_over_F0_batch.mean()
        F0 = current_data.mean()

        index += batch_size
    
    num_AP = APs[800:].count(1)
    print(num_AP)


    return np.array(delta_F_over_F0), np.array(APs), np.array(means), np.array(sigmas)

def plot_data(delta_F_over_F0, APs, window_size, sigmas, means, threshold):
    plt.figure(figsize=(10, 5))
    offset = 2 * window_size  # オフセットを window_size の2倍とする

    # オフセット後のデータでプロット
    plt.plot(delta_F_over_F0[offset:], label=r'$\Delta F / F_0$', color='blue')
    plt.title(r'$\Delta F / F_0$, Mean, and 3$\sigma$ Range from offset')
    plt.xlabel(f'Frames from {offset}')
    plt.ylabel(r'$\Delta F / F_0$', color='blue')
    
    # 平均値と2倍の標準偏差をプロット
    plt.plot(means[offset:], 'g--', label='Mean')
#    plt.plot(means[offset:] + 2 * sigmas[offset:], 'r--', label='Mean + 2$\sigma$')
    plt.plot(means[offset:] - threshold * sigmas[offset:], 'r--', label='Mean - 3$\sigma$')
    
    # アクションポテンシャルの位置をプロット
 
    for i, ap in enumerate(APs):
        if ap == 1:
            plt.axvline(x=i, color='red', linewidth=1)
 
    plt.grid(True)
    plt.legend()
    plt.show()
    

    
def save_results(delta_F_over_F0, APs, file_path, window_size):
    dir_path = os.path.dirname(file_path)
    output_path = os.path.join(dir_path, f'dFF0_window{window_size}.xlsx')
    output_AP_path = os.path.join(dir_path, f'APs_window{window_size}.xlsx')
    dFF0 = pd.DataFrame(delta_F_over_F0)
    APs_df = pd.DataFrame(APs)
    dFF0.to_excel(output_path)
    APs_df.to_excel(output_AP_path)
    
def main(window_size):
    data, file_path = load_data()
    if data is not None:
        threshold = 3
        delta_F_over_F0, APs, means, sigmas = calculate_deltaF_over_F(data, window_size)
        plot_data(delta_F_over_F0, APs, window_size, sigmas, means, threshold)
        save_results(delta_F_over_F0, APs, file_path, window_size)
        
        
if __name__ == '__main__':
    main(200)
    main(400)
