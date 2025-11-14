#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Nov 19 10:21:43 2024

@author: macuser
"""

import os
import tkinter as tk
from tkinter import filedialog

def select_folder():
    root = tk.Tk()
    root.withdraw()
    folder_path = filedialog.askdirectory(title="フォルダを選択してください", initialdir="'/Volumes/My Passport/FS_GCaMP'")
    return folder_path

def delete_results_csv(folder_path):
    if not folder_path:
        print("Folder is not selected!")
        return
    
    for file_name in os.listdir(folder_path):
        if "Results" in file_name:
            file_path = os.path.join(folder_path, file_name)
            if os.path.isfile(file_path):
                os.remove(file_path)
                print("File deleted.")
                
            
    
def list_sub_folders(folder_path):
    for entry in os.listdir(folder_path):
        entry_path = os.path.join(folder_path, entry)
        if os.path.isdir(entry_path):
            delete_results_csv(entry_path)
        
if __name__ == "__main__":
    folder_path = select_folder()
    list_sub_folders(folder_path)
    
        