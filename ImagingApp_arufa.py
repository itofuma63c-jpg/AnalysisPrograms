# -*- coding: utf-8 -*-
"""
Created on Thu Feb 29 17:25:08 2024

@author: Shinya-XPS310
"""
import tkinter as tk
import os
import sys
import tifffile
import datetime
import time
import numpy as np
import pandas as pd
import timeit
import subprocess


try:
    # if on Windows, use the provided setup script to add the DLLs folder to the PATH
    from windows_setup import 
    _path
    configure_path()
except ImportError:
    configure_path = None


from thorlabs_tsi_sdk.tl_camera import TLCameraSDK


class ImagingApp(tk.Frame):
    
    def ImagingProtocol(self):
 
        t = 5#何分前からさつえいしたいか
        #''''''''''''''''''''''''''''''''''
        #     Before stimulus
        #'''''''''''''''''''''''''''''''''' 
        self.CreateFolders()
        self.Preprocessing()      
       
 
        for i in range(t):
            k = t-i
            status = f'before_{k}min'
            self.status_val.set(status)
            print(status)
            self.shooting(10, status)
            time.sleep(1)
     
        #''''''''''''''''''''''''''''''''''
        #   !!!!   Stimulus !!!!!
        #''''''''''''''''''''''''''''''''''  
    
        
        #''''''''''''''''''''''''''''''''''
        #     After stimulus
        #''''''''''''''''''''''''''''''''''  
        status = 'after_stimulus'
        print(status)
        self.status_val.set(status)
        self.shooting(10000, status)
        
  
    def __init__(self, master=None):
        super().__init__(master)       
        self.master.title("Imaging Application")
        self.master.geometry("400x280")
        self.configure(bg="black")
        self.path = r'C:/Users/MomoR/Desktop/Windy Horse'
        self.roi_df = pd.DataFrame(index=["ROI1", "ROI2", "ROI3", "ROI4"])
        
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
        self.x_origins_var = []
        self.y_origins_var = []
        self.widths_var = []
        self.heights_var = []
        
        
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
            self.x_origins_var.append(x_origin)
            self.y_origins_var.append(y_origin)
            self.widths_var.append(width)
            self.heights_var.append(height)
            
            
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
        
        exe_btn = tk.Button(ope_frame, text='EXECUTE', bg='dark cyan', fg='white', command=self.ImagingProtocol)
        stp_btn = tk.Button(ope_frame, text='STOP', bg='deep pink', fg='white', command=self.Exit) 
        create_btn = tk.Button(ope_frame, text='OPEN', bg='black', fg='white', command=self.OpenFolder)
        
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
   
    def Exit(self):
        sys.exit()
    
    def OpenFolder(self):

        subprocess.Popen(['explorer', self.path], shell=True)
        
        
    def CreateFolders(self):
        #''''''''''''''''''''''''''''''''''
        #    フォルダのパスに関する処理
        #''''''''''''''''''''''''''''''''''
        self.OUTPUT_DIRECTORY = os.path.abspath(self.path) 
        self.DAY_DIRECTORY = (self.OUTPUT_DIRECTORY + os.sep + self.directory_name.get())
        self.EXPERIENT_DIRECTORY = (self.DAY_DIRECTORY + os.sep + self.file_name.get())
        
        #''''''''''''''''''''''''''''''''''
        #    実験日フォルダの作成   
        #''''''''''''''''''''''''''''''''''
      
        if not os.path.exists(self.DAY_DIRECTORY):
            os.makedirs(self.DAY_DIRECTORY)
                 
        #''''''''''''''''''''''''''''''''''
        #    実験フォルダの作成  
        #''''''''''''''''''''''''''''''''''
      
        os.makedirs(self.EXPERIENT_DIRECTORY)
        print(f'{self.EXPERIENT_DIRECTORY}を作成しました')
             
        


    def shooting(self, NUMBER_OF_IMAGES, trial_name):
       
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
               
                start_time = time.perf_counter()
                
                while frames_counted < NUMBER_OF_IMAGES:#NUMBER_OF_IMAGESで撮影したい枚数を規定
                   
                    frame = camera.get_pending_frame_or_null()#おそらくここで撮影
                    if frame is None:
                        raise TimeoutError("Timeout was reached while polling for a frame, program will now exit")
                   
                    frames_counted += 1
                    image_data = frame.image_buffer#image_dataに撮った画像を
                    array = np.array(image_data)
                    self.image_buffer.append(array)
                    for i in range(4):
                        roi = array[self.x_origins[i]: self.x_ends[i],
                                    self.y_origins[i]: self.y_ends[i]]
 
                        mean_brightness = np.mean(roi)
                        mean_brightness = np.float16(mean_brightness)
                        self.MBs[i].append(mean_brightness)
      
               
                end_time = time.perf_counter()
                execution_time = end_time - start_time
                one_roop_time = (end_time - start_time)*1000/NUMBER_OF_IMAGES
                
                print("合計実行時間", execution_time, 's')
                print("1ループの実行時間:", one_roop_time, "ms")
                
                #''''''''''''''''''''''''''''''''''
                #      save  mean brightness
                #''''''''''''''''''''''''''''''''''
                roi_df = pd.DataFrame(self.MBs, index=["ROI1", "ROI2", "ROI3", "ROI4"]).T
                roi_df = roi_df.tail(NUMBER_OF_IMAGES).reset_index(drop=True)

                roi_df.to_csv(self.EXPERIENT_DIRECTORY + os.sep + trial_name + 'MeanBrightness.csv')
                
               
                                
                #''''''''''''''''''''''''''''''''''
                #      save as tiff
                #''''''''''''''''''''''''''''''''''               

        tifffile.imwrite(self.EXPERIENT_DIRECTORY + os.sep + trial_name+ '.tiff', self.image_buffer, photometric='minisblack')                
        self.image_buffer = []
           
       
    def Preprocessing(self):
        #''''''''''''''''''''''''''''''''''
        #     ROIとパスの前処理
        #'''''''''''''''''''''''''''''''''' 
        
        self.OUTPUT_DIRECTORY = os.path.abspath(self.path) 
        self.DAY_DIRECTORY = (self.OUTPUT_DIRECTORY + os.sep + self.directory_name.get())
        self.EXPERIENT_DIRECTORY = (self.DAY_DIRECTORY + os.sep + self.file_name.get())
        
        self.x_origins = []
        self.y_origins = []
        self.x_ends = []
        self.y_ends = []
        
        self.image_buffer = []
        self.MBs = [[], [], [], []]
        self.TAG_BITDEPTH = 32768
        self.TAG_EXPOSURE = 32769
        
        for i in range(4):           
            x_ori = self.x_origins_var[i].get()
            y_ori = self.y_origins_var[i].get()
            wid = self.widths_var[i].get()
            hei = self.heights_var[i].get()
            
            self.x_origins.append(x_ori)
            self.y_origins.append(y_ori)
            self.x_ends.append(x_ori+wid)
            self.y_ends.append(y_ori+hei)
                   
    def TestImaging(self):
    
        self.Preprocessing()           
        self.shooting(1, 'test')
                    
      
                            
                            
                    
       

if __name__ == "__main__":
    root = tk.Tk()
    app = ImagingApp(master=root)
    app.mainloop()
       
        
        
        