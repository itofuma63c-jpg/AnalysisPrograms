#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Sep 15 12:32:00 2024

@author: macuser
"""

import tkinter as tk
from tkinter import filedialog
import pandas as pd
import matplotlib.pyplot as plt
import os


def select_folder(): 
    root = tk.Tk()
    root.withdraw()
    folder_path = filedialog.askdirectory()
    
    return folder_path

def load_csv_files(folder_path):   
    
    folder_name = os.path.basename(folder_path)
    APs_file_name = folder_name + '_APs.csv'
    Fs_file_name = folder_name + '_F_values.csv'
    
    APs_file = os.path.join(folder_path, APs_file_name)
    Fs_file = os.path.join(folder_path, Fs_file_name)
    print(APs_file)
    
    APs_data = pd.read_csv(APs_file)
    Fs_data = pd.read_csv(Fs_file)

    APs_df = pd.DataFrame(APs_data) if APs_file else None
    Fs_df = pd.DataFrame(Fs_data) if Fs_file else None
    
    return APs_df, Fs_df, folder_name



def extract_roi1(df):
    if df is not None:
        return df['ROI1']
    
    

def plot_data(start_time, end_time, APs_colmun, Fs_column, folder_name):
    frames_per_second = 200
    start_frame = start_time * frames_per_second
    end_frame = end_time * frames_per_second
    
    plt.figure(figsize=(10, 5))
    plt.plot(Fs_column[start_frame:end_frame], label=r'$F$', color='blue')
    
    for i in range(start_frame, end_frame):
        if APs_colmun[i] == 1:
            plt.axvline(x=i, color='red', linewidth=0.5)
            
    plt.title(fr'{folder_name}: {start_time}s to {end_time}s')
    plt.xlabel(f'Frames')
    plt.ylabel( 'Average intensity (F) ', color='blue')
    plt.grid(True)
    plt.legend()
    plt.show()
    


if __name__ == '__main__':
    
    start_time = 592
    end_time = 602
    
    folder_path = select_folder()
    APs_df, Fs_df, folder_name = load_csv_files(folder_path)
    APs_colmun = extract_roi1(APs_df)
    Fs_column = extract_roi1(Fs_df)
    plot_data(start_time, end_time, APs_colmun, Fs_column, folder_name)