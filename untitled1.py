# -*- coding: utf-8 -*-
"""
Created on Thu Feb  6 17:59:56 2025

@author: Shinya-XPS310
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
import tkinter as tk
from tkinter import filedialog
import pandas as pd 
from icecream import ic

root = tk.Tk()
root.withdraw()

file_path = r'E:/FS_ASAP/test_data_for_algorithm_development.csv'

data = pd.read_csv(file_path)
ic(data)
time = data.iloc[:, 0].values
signals = data.iloc[:, 1:].values
smoothed_signal = savgol_filter(signals, window_length=11, polyorder=3, axis=0)

plt.figure(figsize=(10, 5))
plt.plot(time, signals, label='Noisy Signal', marker='o', linestyle='--', markersize=4)
plt.plot(time, smoothed_signal, label='Smoothed Signal', linewidth=2)
plt.xlabel('Time')
plt.ylabel('Signal Amplitude')
plt.title('Savitzky–Golay Filtering Example')
plt.legend()
plt.show()