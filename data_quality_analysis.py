# -*- coding: utf-8 -*-
"""
Created on Fri Jan 10 11:45:06 2025

@author: Shinya-XPS310
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import tkinter as tk
from tkinter import filedialog
from icecream import ic

class DataQualityAnalysis():
    def __init__(self, threshold, base_F_df, roi_key):
        self.threshold = threshold
        self.base_F_df = base_F_df
        self.NUMBER_OF_IMAGES = len(base_F_df)
        self.initialize_parameters()
        self.roi_key = roi_key
        print("Base F DataFrame columns before passing to DataQualityAnalysis:", self.base_F_df.columns)
        print("ROI key passed to DataQualityAnalysis:", roi_key)


    def initialize_parameters(self):
        self.window_size = 500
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
        base_UNs_dict = {}
        base_APs_dict = {}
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
            base_UNs_dict[col] = UNs
            base_APs_dict[col] = APs
    
        # データフレーム化
        self.base_UNs_df = pd.DataFrame(base_UNs_dict, index=self.base_F_df.index)
        self.base_APs_df = pd.DataFrame(base_APs_dict, index=self.base_F_df.index)
        self.F_means_df = pd.DataFrame(F_means_dict, index=self.base_F_df.index)
        self.F_sigmas_df = pd.DataFrame(F_sigmas_dict, index=self.base_F_df.index)
       
        print("Calculating data completed.")
        return self.base_UNs_df, self.base_APs_df, self.F_means_df, self.F_sigmas_df


# Example usage
if __name__ == "__main__":
    threshold = 2.5
   
    file_path = r"E:\FS_ASAP\20241227\20241227_ASAP_02\20241227_ASAP_02_7V_0Hz_0pls_F_values.csv"

    base_F_df = pd.read_csv(file_path, index_col=0)

    analysis = DataQualityAnalysis(threshold, base_F_df, 'ROI1')
    
    # 必ず calculate_UN_and_AP を呼び出して処理を実行
    base_UNs_df, base_APs_df, F_means, F_sigmas = analysis.calculate_UN_and_AP()
    
    # データ型の確認
    print("Data type of F_means:", type(F_means))
    print("Data type of F_sigmas:", type(F_sigmas))
   