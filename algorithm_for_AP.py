# -*- coding: utf-8 -*-
"""
Created on Thu Feb  6 17:45:59 2025

@author: Shinya-XPS310
"""

import pandas as pd 
import tkinter as tk
from tkinter import filedialog
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

root = tk.Tk()
root.withdraw()

file_path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv")],
                           title="Select a CSV file with fluorescence data")
data = pd.read_csv(file_path)
time = data.iloc[:, 0].values
signals = data.iloc[:, 1:].values
