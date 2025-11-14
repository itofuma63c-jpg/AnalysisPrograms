# -*- coding: utf-8 -*-
"""
Created on Tue Feb  6 11:02:20 2024

@author: Shinya-XPS310
"""

import tkinter as tk
import os
import tifffile
import datetime
import time
import numpy as np
import pandas as pd

from thorlabs_tsi_sdk.tl_camera import TLCameraSDK
from thorlabs_tsi_sdk.tl_mono_to_color_processor import MonoToColorProcessorSDK
from thorlabs_tsi_sdk.tl_camera_enums import SENSOR_TYPE

class ImagingGUI(tk.Frame):
    def __init__ (self, master):
       
        
       
        super().__init__(master)       
        self.master.title("Imaging Application")
        self.master.geometry("400x280")
        self.configure(bg="black")
        
        #''''''''''''''''''''''''''''''''''
        #    entry frameの作成   
        #''''''''''''''''''''''''''''''''''
        now = datetime.datetime.now()
        today = now.strftime('%Y%m%d')
        
        entry_frame = tk.Frame(self.master)
        entry_frame.pack(fill=tk.X)
        
        self.directory_name = tk.StringVar(value=f'{today}')
        self.file_name = tk.StringVar(value=f'{today}_ASAP_')
       
        #保存先のディレクトリ
        label_directory = tk.Label(entry_frame, text = "DIRECTORY",)
        entry_directory = tk.Entry(entry_frame, textvariable = self.directory_name, width=50)
        #ファイル名の指定
        label_file = tk.Label(entry_frame, text = 'FILE NAME', )
        entry_file = tk.Entry(entry_frame, textvariable = self.file_name, width=50)
       
        #配置
        label_directory.grid(row=0, column=0)
        entry_directory.grid(row=0, column=2)
        label_file.grid(row=1, column=0)
        entry_file.grid(row=1, column=2)
               
       
        
         
        #''''''''''''''''''''''''''''''''''
        #       ROI frame
        #''''''''''''''''''''''''''''''''''
        self.x_origins = []
        self.y_origins = []
        self.x_ends = []
        self.y_ends = []
        
        
        rois_frame = tk.Frame(self.master, height=300,)
        rois_frame.pack(pady=10)
        #binningの用意
        self.bin = tk.IntVar(value=4)
        label_bin = tk.Label(rois_frame, text='Binning')
        entry_bin = tk.Entry(rois_frame, textvariable=self.bin, width=3)
        #ROIの入力ウィジェット
        for i in range(1,5):
            roi_frame = tk.Frame(rois_frame, relief=tk.GROOVE, bd=2)
            #define widget variable
            x_origin = tk.IntVar(value=0)
            y_origin = tk.IntVar(value=0)
            width = tk.IntVar(value=0)
            height = tk.IntVar(value=0)
            
            #ウィジェット変数をリストへ格納
            self.x_origins.append(x_origin.get())
            self.y_origins.append(y_origin.get())
            self.x_ends.append(x_origin.get() + width.get())
            self.y_ends.append(y_origin.get() +height.get())
            
            #label
            label_roi = tk.Label(roi_frame, text=f"ROI {i}")
            label_x_origin = tk.Label(roi_frame, text="X - Origin ")
            label_y_origin = tk.Label(roi_frame, text="Y - Origin ")
            label_width = tk.Label(roi_frame, text="Width")
            label_height = tk.Label(roi_frame, text="Height")
            # roi
            entry_x_origin = tk.Entry(roi_frame, textvariable=x_origin, width=3)
            entry_y_origin = tk.Entry(roi_frame, textvariable=y_origin, width=3)
            entry_width = tk.Entry(roi_frame, textvariable=width, width=3)
            entry_height = tk.Entry(roi_frame, textvariable=height, width=3)
            
            #place widgets
            label_roi.grid(row=0,column=0)
            label_x_origin.grid(row=1, column=0)
            label_y_origin.grid(row=2, column=0)
            label_width.grid(row=3, column=0)
            label_height.grid(row=4, column=0)
            
            entry_x_origin.grid(row=1, column=1)
            entry_y_origin.grid(row=2, column=1)
            entry_width.grid(row=3, column=1)
            entry_height.grid(row=4, column=1)
            
            roi_frame.grid(row=0, column=i)
          
        label_bin.grid(row=1, column=2)
        entry_bin.grid(row=1, column=3)
        
        #''''''''''''''''''''''''''''''''''
        #       operation button frame
        #''''''''''''''''''''''''''''''''''
        
        ope_frame = tk.Frame(self.master, pady=5)        
        ope_frame.pack()
        
        exe_btn = tk.Button(ope_frame, text='EXECUTE', bg='dark cyan', fg='white', command=ImagingProtocol())
        stp_btn = tk.Button(ope_frame, text='STOP', bg='deep pink', fg='white') 
        create_btn = tk.Button(ope_frame, text='CREATE', bg='black', fg='white', command=self.CreateFolders)
        
        exe_btn.pack(side=tk.LEFT, padx=20)
        stp_btn.pack(side=tk.LEFT, padx=20)
        create_btn.pack(side=tk.LEFT, padx=20)
        
        #''''''''''''''''''''''''''''''''''
        #       status frame
        #''''''''''''''''''''''''''''''''''
        #frameの用意
        status_frame = tk.Frame(self.master, relief=tk.SUNKEN, bd=2)
        status_frame.pack(expand=True, side=tk.BOTTOM, fill=tk.BOTH, pady=5)
        #status barの用意
        self.status_val = tk.StringVar()
        self.status_val.set("Stationary state")
        status_bar = tk.Label(status_frame, textvariable=self.status_val)
        status_bar.pack()
        
        
    def CreateFolders(self):
        
        #''''''''''''''''''''''''''''''''''
        #    実験日フォルダの作成   
        #''''''''''''''''''''''''''''''''''
        OUTPUT_DIRECTORY = os.path.abspath(r'C:\Users\shiny\Desktop\Windy Horse') 
        DAY_DIRECTORY = (OUTPUT_DIRECTORY + os.sep + self.directory_name.get())
        
        if not os.path.exists(DAY_DIRECTORY):
            os.makedirs(DAY_DIRECTORY)
            
        
        #''''''''''''''''''''''''''''''''''
        #    実験フォルダの作成  
        #''''''''''''''''''''''''''''''''''
        EXPERIENT_DIRECTORY = (DAY_DIRECTORY + os.sep + self.file_name.get())
        os.makedirs(EXPERIENT_DIRECTORY)
             
        
class Imaging:
    
    def __init__(self):        
        self.image_buffer = []
        self.MBs = [[], [], [], []]
        self.TAG_BITDEPTH = 32768
        self.TAG_EXPOSURE = 32769
        OUTPUT_DIRECTORY = os.path.abspath(r'C:\Users\shiny\Desktop\Windy Horse')  # Directory the TIFFs will be saved to
        FILENAME = self.file_name.get()
        
    def shooting(self, NUMBER_OF_IMAGES, trial):
        
        with TLCameraSDK() as sdk:
            cameras = sdk.discover_available_cameras()#カメラがあるかどうか確認するよ
            if len(cameras) == 0:
                print("Error: no cameras detected!")
                
              #''''''''''''''''''''''''''''''''''
              #       Camera settings
              #''''''''''''''''''''''''''''''''''
            with sdk.open_camera(cameras[0]) as camera:   # camera = TLCamera(key=object(), sdk=cdll.LoadLibrary(), camera=c_void_p()        
             
                camera.frames_per_trigger_zero_for_unlimited = 0#1 triggerに対して何フレーム生成するか。0なら無制限にframe生成する
                camera.exposure_time_us = 1000  #Exposure time を設定。　μs単位
                camera.image_poll_timeout_ms = 2000  # 2 second timeout
                camera.arm(2)
                frame_rate_us = 20000    
                bit_depth=8       
                exposure = camera.exposure_time_us

                # need to save the image width and height for color processing
                image_width = camera.image_width_pixels
                image_height = camera.image_height_pixels
        
                camera.issue_software_trigger()#Iwase says this is to avoid an error.
                frames_counted = 0
                #''''''''''''''''''''''''''''''''''
                #       Begin acquisition
                #''''''''''''''''''''''''''''''''''
                
                while frames_counted < NUMBER_OF_IMAGES:#NUMBER_OF_IMAGESで撮影したい枚数を規定
                   
                    frame = camera.get_pending_frame_or_null()#おそらくここで撮影
                    if frame is None:
                        raise TimeoutError("Timeout was reached while polling for a frame, program will now exit")
                   
                    frames_counted += 1
                    image_data = frame.image_buffer#image_dataに撮った画像を
                    array = np.array(image_data)
                    self.image_buffer.append(array)
                    
                    for i in range(4):
                        roi = array[self.x_origns[i]:self.x_ends[i],
                                    self.y_origins[i]:self.y_ends[i]]
                        mean_brightness = np.mean(roi)
                        self.MBs[i].append(mean_brightness)
                         
          #''''''''''''''''''''''''''''''''''
          #      save as tiff
          #''''''''''''''''''''''''''''''''''               
 
                for i in range(NUMBER_OF_IMAGES):                        
                    with tifffile.TiffWriter(gui.OUTPUT_DIRECTORY + os.sep + gui.FILENAME + os.sep + trial, append=True) as tiff:         
                        tiff.save(data=self.image_buffer[i],  # np.ushort image data array from the camera
                                  extratags=[(self.TAG_BITDEPTH, 'I', 1, bit_depth, False),  # custom TIFF tag for bit depth
                                             (self.TAG_EXPOSURE, 'I', 1, exposure, False)]  # custom TIFF tag for exposure
                                 )
           
         #''''''''''''''''''''''''''''''''''
         #      save  mean brightness
         #''''''''''''''''''''''''''''''''''
                roi_df = pd.DataFrame(self.Mbs, index=["ROI1", "ROI2", "ROI3", "ROI4"])
                roi_df=roi_df.T
                    
class ImagingProtocol:
    
    def __call__(self):
        
        t = 5#何分前からさつえいしたいか
        #''''''''''''''''''''''''''''''''''
        #     Before stimulus
        #''''''''''''''''''''''''''''''''''    
        img = Imaging()
        for i in range(t):
            k = t-i
            img.shooting(2000, f'before_{k}min')
            time.sleep(50)
            
        #''''''''''''''''''''''''''''''''''
        #   !!!!   Stimulus !!!!!
        #''''''''''''''''''''''''''''''''''  
        
        
        #''''''''''''''''''''''''''''''''''
        #     After stimulus
        #''''''''''''''''''''''''''''''''''  
        img.shooting(10000, 'after_stimulus')
            
        
                            
                            
                    
       

if __name__ == "__main__":
    root = tk.Tk()
    gui = ImagingGUI(master = root)
    gui.mainloop()
       
        
        
        