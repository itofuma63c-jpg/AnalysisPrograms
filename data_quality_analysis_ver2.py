# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
from icecream import ic

class DataQualityAnalysis:
    def __init__(self, threshold, data, window_size):
        self.threshold = threshold
        self.data = data.set_index("Time")  # Time列をインデックスに設定
        self.NUMBER_OF_IMAGES = len(data)
        self.window_size = window_size
        self.initialize_parameters()

    def initialize_parameters(self):
        self.UNs = []
        self.APs = []
        self.F_buffer = [0] * self.window_size
        self.F_mean = 1.0
        self.F_sigma = 1.0
        self.buffer_counter = 0
        self.window_index = 0
        self.window_index_end = min(self.window_index + self.window_size, self.NUMBER_OF_IMAGES)

    def detect_UN_and_AP(self, F):
        self.F_buffer[self.buffer_counter] = F
        if F > self.F_mean + self.F_sigma * self.threshold:
            self.UNs.append(1)
            self.APs.append(0)
        elif F < self.F_mean - self.F_sigma * self.threshold:
            self.UNs.append(0)
            self.APs.append(1)
        else:
            self.UNs.append(0)
            self.APs.append(0)

        self.buffer_counter += 1
        self.update_window()

    def update_window(self):
        if self.buffer_counter == self.window_size:
            self.F_mean = np.mean(self.F_buffer)
            self.F_sigma = np.std(self.F_buffer)
            self.buffer_counter = 0
            self.window_index += self.window_size
            self.window_index_end = min(self.window_index + self.window_size, self.NUMBER_OF_IMAGES)

    def calculate_UN_and_AP(self):
        UNs_dict = {}
        APs_dict = {}
        F_means_dict = {}
        F_sigmas_dict = {}

        for col in self.data.columns:
            cell_data = self.data[col].values  # pandas Series から NumPy 配列へ変換
            UNs = []
            APs = []
            F_buffer = np.zeros(self.window_size)
            F_mean = 1.0
            F_sigma = 1.0
            buffer_counter = 0
            local_F_means = np.zeros(self.NUMBER_OF_IMAGES)
            local_F_sigmas = np.zeros(self.NUMBER_OF_IMAGES)

            for i in range(self.NUMBER_OF_IMAGES):
                F = cell_data[i]
                F_buffer[buffer_counter] = F

                # UNとAPの判定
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

                if buffer_counter == self.window_size:
                    F_mean = np.mean(F_buffer)
                    F_sigma = np.std(F_buffer)
                    buffer_counter = 0

            # 残りデータの処理
            local_F_means[:] = F_mean
            local_F_sigmas[:] = F_sigma

            UNs_dict[col] = UNs
            APs_dict[col] = APs
            F_means_dict[col] = local_F_means
            F_sigmas_dict[col] = local_F_sigmas

        return (
            pd.DataFrame(APs_dict, index=self.data.index),
            pd.DataFrame(UNs_dict, index=self.data.index),
            pd.DataFrame(F_means_dict, index=self.data.index),
            pd.DataFrame(F_sigmas_dict, index=self.data.index),
        )

if __name__ == "__main__":
    threshold = 2.5
    window_size = 500
    file_path = r"E:\FS_ASAP\20250127\signal_20250127_ASAP_01\20250127_ASAP_01_7V_100.0Hz_50pls_F_values_processed_signals.csv"
    data = pd.read_csv(file_path)

    analysis = DataQualityAnalysis(threshold, data, window_size)
    APs_data, UNs_data, F_means_data, F_sigmas_data = analysis.calculate_UN_and_AP()
    ic(APs_data, UNs_data, F_means_data, F_sigmas_data)
