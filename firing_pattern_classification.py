
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Oct 23 17:20:36 2024

@author: macuser
"""
import pygame
import os
import pandas as pd
import numpy as np
import tkinter as tk
from tkinter import filedialog
import matplotlib.pyplot as plt

def rasterplot(APs_data, file_name, threshold, window_size, roi_key, recording_minutes=5):
    # Parameters
    fps = 200  # Sampling rate (assumed based on previous information)
    upper_limit = 400 / fps  # pause mode threshold
    lower_limit = 50 / fps   # burst mode threshold
    offset = window_size  # Number of samples to ignore due to noise

    # Use ROI1 for the analysis
 
    APs_column = APs_data[f"roi_key"]
    time_column = APs_data.index
    print(APs_column, time_column)

    # Exclude the first 400 data points (noise)
    APs_column = APs_column.iloc[offset:]
    time_column = time_column[offset:] - time_column[offset]

    # Extract spike timings
    spike_index = time_column[APs_column == 1].to_numpy()
    print(spike_index)
    spike_timing = spike_index

    # Calculate ISI (inter-spike intervals)
    isi = np.diff(spike_timing)

    # Split spike times by minute
    minutes = int(recording_minutes)
    spike_times_per_minute = []
    isi_per_minute = []
    mode_per_minute = []
    
    

    for minute in range(minutes):
        start = minute * 60
        end = (minute + 1) * 60
        spikes_in_minute = spike_timing[(spike_timing >= start) & (spike_timing < end)] - start
        spike_times_per_minute.append(spikes_in_minute)
        
        # ISI and mode for the minute
        if len(spikes_in_minute) > 1:
            isi_in_minute = np.diff(spikes_in_minute)
            isi_per_minute.append(isi_in_minute)
            
            mode_in_minute = []
            for interval in isi_in_minute:
                if interval < lower_limit:
                    mode_in_minute.append("burst")
                elif interval > upper_limit:
                    mode_in_minute.append("pause")
                else:
                    mode_in_minute.append("continuous")

            mode_per_minute.append(mode_in_minute)
         
    # Create a plot
    fig, ax = plt.subplots(figsize=(10, 5))

    # Define vertical offset
    vertical_offset = 1.5  # To better align the center

    # Plot each minute's spikes
    for i, (spikes, isi_in_minute, mode_in_minute) in enumerate(zip(spike_times_per_minute, isi_per_minute, mode_per_minute)):
        # Plot the spikes for each minute with vertical offset and thinner lines
        y_center = (i+1) * vertical_offset
        ax.eventplot(spikes, lineoffsets=y_center, orientation='horizontal', colors='black', linewidths=0.3)
        
        # Apply mode-based background color with proper alignment for each row
        for j in range(len(isi_in_minute)):
            start_time = spikes[j]
            end_time = spikes[j + 1]
            
            # Background color for each mode
            if mode_in_minute[j] == 'burst':
                facecolor = 'lightcoral'
            elif mode_in_minute[j] == 'pause':
                facecolor = 'lightblue'
            else:
                facecolor = 'lightgreen'

            # Use fill_between instead of axvspan
            ax.fill_between([start_time, end_time], y_center - 0.7, y_center + 0.7, facecolor=facecolor, alpha=0.5)

    # Configure the plot
    ax.set_xlabel('Time (seconds)')
    ax.set_ylabel('Minute')

    # Adjust y-ticks and labels to match the new spacing and alignment
    ax.set_yticks([ (i+1) * vertical_offset for i in range(minutes)])
    ax.set_yticklabels([f"Minute {i}" for i in range(minutes)])

    fig.suptitle(f"Raster Plot: {file_name} \n Threshold = {threshold}")

    # Show the plot
    plt.show()
    

if __name__ == '__main__':
    file_path = "/Volumes/My Passport/FS_ASAP/20240822/20240822_ASAP_06_after_NoStimuli/20240822_ASAP_06_after_NoStimuli_APs.csv"
    APs_data = pd.read_csv(file_path, index_col=0)
    file_name = os.path.basename(file_path)
    rasterplot(APs_data, file_name, threshold=3 )
    
