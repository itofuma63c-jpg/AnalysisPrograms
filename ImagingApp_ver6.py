import tkinter as tk
import os
import datetime
import numpy as np
import pandas as pd
import time
import tifffile
import matplotlib.pyplot as plt
import serial

try:
    from windows_setup import configure_path
    configure_path()
except ImportError:
    configure_path = None
from thorlabs_tsi_sdk.tl_camera import TLCameraSDK
from thorlabs_tsi_sdk.tl_camera_enums import OPERATION_MODE, TRIGGER_POLARITY


class ImagingApp(tk.Frame):
    def __init__(self, gui_color, master=None):
        super().__init__(master)
        self.gui_color = gui_color
        self.setup_main_window()
        self.setup_gui_elements()
        self.initialize_parameters()
        
        self.ser = self.initialize_serial_connection()

        # ウィンドウを閉じるイベントにクリーンアップ処理を追加
        self.master.protocol("WM_DELETE_WINDOW", self.cleanup)

    def initialize_serial_connection(self):
        for _ in range(2):  # 最大2回まで再試行
            try:
                ser = serial.Serial(port='COM3', baudrate=9600, timeout=1)
                return ser
            except serial.SerialException as e:
                print(f"Could not open port: {e}")
                time.sleep(2)  # 2秒待機して再試行
        return None
    
    def cleanup(self):
        if self.ser and self.ser.is_open:
            self.ser.close()
            print("Serial port closed")
        self.master.destroy()

    def setup_main_window(self):
        self.master.title("Imaging Application")
        self.master.geometry("550x350")
        self.configure(bg="black")
        self.path = r'C:/Data/FUMA'

    def setup_gui_elements(self):
        self.setup_entry_frame()
        self.setup_roi_frame()
        self.setup_operation_buttons()
        self.setup_status_frame()

    def setup_entry_frame(self):
        entry_frame = tk.Frame(self.master, bg=self.gui_color)
        entry_frame.pack(side=tk.TOP, pady=4)
        today = datetime.datetime.now().strftime('%Y%m%d')
        self.directory_name = tk.StringVar(value=today)
        self.file_name = tk.StringVar(value=f'{today}_ASAP_')
        self.NUMBER_OF_IMAGES_var = tk.StringVar(value=4000)
        self.create_label_entry(entry_frame, "DIRECTORY", self.directory_name, row=0)
        self.create_label_entry(entry_frame, "FILE NAME", self.file_name, row=1)
        self.create_label_entry(entry_frame, "NUMBER OF IMAGES", self.NUMBER_OF_IMAGES_var, row=2)

    def create_label_entry(self, parent, label_text, var, row):
        label = tk.Label(parent, text=label_text, bg=self.gui_color, fg='snow')
        entry = tk.Entry(parent, textvariable=var, width=50)
        label.grid(row=row, column=0)
        entry.grid(row=row, column=2)

    def setup_roi_frame(self):
        roi_master_frame = tk.Frame(self.master, height=300)
        roi_master_frame.pack(pady=10)
        self.roi_entries = {}

        labels = ['X-Origin', 'Y-Origin', 'Width', 'Height', 'Threshold']
        for roi_number in range(1, 5):
            roi_frame = tk.Frame(roi_master_frame, bd=2, relief=tk.GROOVE, bg=self.gui_color)
            roi_frame.grid(row=0, column=roi_number)
            tk.Label(roi_frame, text=f"ROI {roi_number}", font=('Arial', 14, 'bold'), bg=self.gui_color, fg='snow').grid(row=0, column=0, columnspan=2, pady=5)

            self.roi_entries[f'ROI{roi_number}'] = {}
            for i, label in enumerate(labels):
                initial_value = tk.StringVar(value=2.5 if label == 'Threshold' else 0)
                tk.Label(roi_frame, text=f"{label}:", bg=self.gui_color, fg='snow').grid(row=i + 1, column=0, padx=5, pady=2)
                tk.Entry(roi_frame, textvariable=initial_value, width=6).grid(row=i + 1, column=1, padx=5, pady=2)
                self.roi_entries[f'ROI{roi_number}'][label] = initial_value

    def setup_operation_buttons(self):
        button_frame = tk.Frame(self.master, bg=self.gui_color)
        button_frame.pack(pady=5, side=tk.TOP)

        execute_button = tk.Button(button_frame, text='Execute', command=self.run_imaging_protocol, font=('Arial', 10, 'bold'))
        stop_button = tk.Button(button_frame, text='Stop', font=('Arial', 10, 'bold'))
        test_button = tk.Button(button_frame, text='Test', command=self.test_imaging, font=('Arial', 10, 'bold'))
        whole_pixel_button = tk.Button(button_frame, text='Whole Pixel Mode', command=self.run_whole_pixel_mode, font=('Arial', 10, 'bold'))

        for i, button in enumerate([execute_button, stop_button, test_button, whole_pixel_button]):
            button.grid(row=0, column=i, padx=5)

    def setup_status_frame(self):
        status_frame = tk.Frame(self.master, bg='snow', relief=tk.SUNKEN, bd=1)
        status_frame.pack(padx=10, pady=10, fill=tk.BOTH)
        self.status_var = tk.StringVar(value='Ready...')
        tk.Label(status_frame, textvariable=self.status_var, font=('Arial', 10, 'bold')).pack(fill=tk.X, padx=5, pady=5)

    def create_directories(self):
        day_dir = os.path.join(self.path, self.directory_name.get())
        self.exp_dir = os.path.join(day_dir, self.file_name.get())
        os.makedirs(self.exp_dir, exist_ok=True)
        print(f'{self.exp_dir}を作成しました')

    def initialize_parameters(self):
        self.window_size = 400
        self.TEST_NUMBER_OF_IMAGES = 2000
        self.APs = {}
        self.F_values = {}
        self.F_buffer = {}
        self.F_mean = {}
        self.F_sigma = {}
        self.F_means = {}
        self.F_sigmas = {}
        self.thresholds = {}
        self.image_stack = []
        self.buffer_counter = {}
        self.window_index = {}
        self.window_index_end = {}  # ここで辞書として初期化
        self.F_values = {}  # フレームの平均輝度値を保存するリスト
        self.elapsed_time = []

    def initialize_roi_buffers(self, roi_settings, test=False):
        num_images = self.TEST_NUMBER_OF_IMAGES if test else self.NUMBER_OF_IMAGES
        for roi_name in roi_settings.keys():
            self.F_values[roi_name] = []
            self.F_mean[roi_name] = 1
            self.F_sigma[roi_name] = 1
            self.APs[roi_name] = []
            self.F_means[roi_name] = np.zeros(num_images)
            self.F_sigmas[roi_name] = np.zeros(num_images)
            self.F_buffer[roi_name] = np.zeros(self.window_size)
            self.thresholds[roi_name] = float(self.roi_entries[roi_name]['Threshold'].get())
            self.buffer_counter[roi_name] = 0  # Initialize buffer counter for each ROI
            self.window_index[roi_name] = 0
            self.window_index_end[roi_name] = self.window_size  # 各ROIのwindow_index_endを初期化

    def camera_operation(self, num_images, roi_settings):
        with TLCameraSDK() as sdk:
            cameras = sdk.discover_available_cameras()
            if not cameras:
                print("Error: no cameras detected!")
                return

            with sdk.open_camera(cameras[0]) as camera:
                # Set the camera to hardware-triggered mode
                camera.exposure_time_us = 4000
                camera.operation_mode = OPERATION_MODE.HARDWARE_TRIGGERED
                camera.frames_per_trigger_zero_for_unlimited = 1  # One frame per trigger
                camera.trigger_polarity = TRIGGER_POLARITY.ACTIVE_HIGH
        
                # Arm the camera to start accepting triggers
                camera.arm(2)

                

                frame_shape = None  # フレームの形状を保存する変数
                first_frame_saved = False  # 最初のフレームが保存されたかどうかを追跡
                
                self.ser.write(b'1')  # トリガー開始コマンドを送信
                print("Trigger started")
                time.sleep(1)
                
                self.start_time = time.perf_counter()
                for _ in range(num_images):
                    print(_)
                    frame = camera.get_pending_frame_or_null()
                    if frame is None:
                        raise TimeoutError("Timeout was reached while polling for a frame, program will now exit")
                    frame = np.array(frame.image_buffer)
                    self.capture_time = time.perf_counter() - self.start_time
                    self.elapsed_time.append(self.capture_time)

                    # 初回のフレームの形状を保存
                    if frame_shape is None:
                        frame_shape = frame.shape
                    # フレームの形状が一致するか確認
                    elif frame.shape != frame_shape:
                        print("Error: Inconsistent frame shape detected.")
                        return

                    if not first_frame_saved:
                        self.image_stack.append(frame)  # 最初のフレームだけを保存
                        first_frame_saved = True
                    self.process_single_image(frame, roi_settings)
                self.handle_remaining_data_after_loop_ends()
                self.ser.write(b'0')  # トリガー停止コマンドを送信
                print("Trigger stopped")
                self.end_time = time.perf_counter()

    def process_single_image(self, frame, roi_settings):
        processed_frame = self.apply_roi(frame, roi_settings)
        for roi_name, F in processed_frame.items():
            self.detect_ap(F, roi_name)
        self.update_window(processed_frame)

    def apply_roi(self, frame, roi_settings):#各ROIの平均値をを辞書型で返す
        return {roi_name: np.mean(frame[y:y+h, x:x+w]) for roi_name, (x, y, w, h) in roi_settings.items()}

    def detect_ap(self, F, roi_name):
        buffer_counter = self.buffer_counter[roi_name]
        self.F_buffer[roi_name][buffer_counter] = F
        self.F_values[roi_name].append(F)
       
        threshold = self.thresholds[roi_name]
        if F < self.F_mean[roi_name] - self.F_sigma[roi_name] * threshold:
            self.APs[roi_name].append(1)      
        else:
            self.APs[roi_name].append(0)

        self.buffer_counter[roi_name] += 1
            
    def update_window(self, processed_frame):
        for roi_name in processed_frame.keys():
            #F_means, F_sigmasにこれまでのmeanとsigmaを格納する
            if self.buffer_counter[roi_name] == self.window_size:
                self.F_means[roi_name][self.window_index[roi_name]:self.window_index_end[roi_name]] = self.F_mean[roi_name]
                self.F_sigmas[roi_name][self.window_index[roi_name]:self.window_index_end[roi_name]] = self.F_sigma[roi_name]
                #　mean, sigmaの更新
                self.F_mean[roi_name] = np.mean(self.F_buffer[roi_name])
                self.F_sigma[roi_name] = np.std(self.F_buffer[roi_name])
                self.buffer_counter[roi_name] = 0  # Reset the buffer counter for the ROI
    
                self.window_index[roi_name] += self.window_size
                self.window_index_end[roi_name] = min(self.window_index[roi_name] + self.window_size, self.NUMBER_OF_IMAGES)  # Fixed the range
    
    def handle_remaining_data_after_loop_ends(self):
        for roi_name in self.F_values.keys():
            if self.buffer_counter[roi_name] > 0:
                self.F_means[roi_name][self.window_index[roi_name]:self.window_index_end[roi_name]] = self.F_mean[roi_name]
                self.F_sigmas[roi_name][self.window_index[roi_name]:self.window_index_end[roi_name]] = self.F_sigma[roi_name]
                
    def imaging(self, status):     
        file_name = self.file_name.get + status
        roi_settings = self.get_roi_settings()
        self.initialize_roi_buffers(roi_settings, test=False)
        self.camera_operation(self.NUMBER_OF_IMAGES, roi_settings)
        self.save_image_stack(file_name)
        self.save_Fs_and_APs(file_name)
        elapsed_time = self.end_time - self.start_time
        fps = self.NUMBER_OF_IMAGES / elapsed_time
        print(f"{file_name}Imaging completed in {elapsed_time:.2f} seconds")
        print(f"Frame per second: {fps:.2f}")
        self.status_var.set(f"{file_name} finished")  # Update status bar
        self.plot_data()  # Plot data after capturing images
    
    def run_imaging_protocol(self):
        self.create_directories()
        self.NUMBER_OF_IMAGES = int(self.NUMBER_OF_IMAGES_var.get())
        roi_settings = self.get_roi_settings()
        self.initialize_roi_buffers(roi_settings, test=False)
        self.camera_operation(self.NUMBER_OF_IMAGES, roi_settings)
        self.save_image_stack()
        self.save_Fs_and_APs()
        elapsed_time = self.end_time - self.start_time
        fps = self.NUMBER_OF_IMAGES / elapsed_time
        print(f"{self.file_name.get()}Imaging completed in {elapsed_time:.2f} seconds")
        print(f"Frame per second: {fps:.2f}")
        self.status_var.set(f"{self.file_name.get()} finished")  # Update status bar
        self.plot_data()  # Plot data after capturing images
     
  

    def test_imaging(self):
        roi_settings = self.get_roi_settings()
        self.NUMBER_OF_IMAGES = int(self.NUMBER_OF_IMAGES_var.get())
        self.initialize_roi_buffers(roi_settings, test=True)
        self.camera_operation(self.TEST_NUMBER_OF_IMAGES, roi_settings)
        elapsed_time = self.end_time - self.start_time
        fps = self.TEST_NUMBER_OF_IMAGES / elapsed_time
        print(f"Test Imaging completed in {elapsed_time:.2f} seconds")
        print(f"Frame per second: {fps:.2f}")
        self.status_var.set('Test finished')  # Update status bar
        self.plot_data(exp=False)

    def run_whole_pixel_mode(self):
        self.status_var.set('Whole pixel mode')  # Update status bar
        self.create_directories()

        # Capture one frame to get the full frame size
        frame_size = self.get_full_frame_size()
        if frame_size is None:
            self.status_var.set('No frame captured, cannot determine frame size.')
            return

        roi_settings = {'ROI1': (0, 0, frame_size[1], frame_size[0])}  # (x, y, width, height)
        
        self.initialize_roi_buffers(roi_settings, test=False)
        print('start shooting')
        self.camera_operation(self.NUMBER_OF_IMAGES, roi_settings)
        print('Finish shooting')
        self.save_image_stack()
        self.save_Fs_and_APs()
        print('Finish saving')
        elapsed_time = self.end_time - self.start_time
        fps = self.NUMBER_OF_IMAGES / elapsed_time
        print(f"Whole Pixel Mode Imaging completed in {elapsed_time:.2f} seconds")
        print(f"Frame per second: {fps:.2f}")
        self.status_var.set(f"Whole Pixel Mode {self.file_name.get()} finished")  # Update status bar
        self.plot_data()  # Plot data after capturing images
        self.plot_F_values()  # フレームの平均輝度値をプロット

    def get_full_frame_size(self):
        with TLCameraSDK() as sdk:
            cameras = sdk.discover_available_cameras()
            if not cameras:
                print("Error: no cameras detected!")
                return (512, 512)  # Return a default value if no cameras are detected

            with sdk.open_camera(cameras[0]) as camera:
                camera.frames_per_trigger_zero_for_unlimited = 0
                camera.exposure_time_us = 4000
                camera.image_poll_timeout_ms = 2000
                camera.arm(2)
                camera.issue_software_trigger()

                frame = camera.get_pending_frame_or_null()
                if frame is None:
                    raise TimeoutError("Timeout was reached while polling for a frame, program will now exit")
                frame = np.array(frame.image_buffer)
                return frame.shape

    def get_roi_settings(self):
        return {f'ROI{roi_number}': (int(self.roi_entries[f'ROI{roi_number}']['X-Origin'].get()), 
                                     int(self.roi_entries[f'ROI{roi_number}']['Y-Origin'].get()), 
                                     int(self.roi_entries[f'ROI{roi_number}']['Width'].get()), 
                                     int(self.roi_entries[f'ROI{roi_number}']['Height'].get())) 
                for roi_number in range(1, 5)}

    def save_image_stack(self):
        if self.image_stack:
            file_path = os.path.join(self.exp_dir, f"{self.file_name.get()}_image_stack.tiff")
            tifffile.imwrite(file_path, np.array(self.image_stack), photometric='minisblack')
            print(f"Image stack saved as {self.file_name.get()}_image_stack.tiff")

    def save_Fs_and_APs(self):
        APs_df = pd.DataFrame.from_dict(self.APs, orient='index').transpose()
        F_df = pd.DataFrame.from_dict(self.F_values, orient='index').transpose()
    
        # 経過時間をインデックスとして設定
        APs_df.index = self.elapsed_time[:len(APs_df)]
        F_df.index = self.elapsed_time[:len(F_df)]
    
        # csvとして保存
        APs_file_path = os.path.join(self.exp_dir, f"{self.file_name.get()}_APs.csv")
        F_file_path = os.path.join(self.exp_dir, f"{self.file_name.get()}_F_values.csv")
        
        APs_df.to_csv(APs_file_path, index=True)
        F_df.to_csv(F_file_path, index=True)
    
        print(f"APs saved as {APs_file_path}")
        print(f"F values saved as {F_file_path}")
    

    def plot_data(self, exp=True):
        offset = self.window_size  # Offset is the window size
        
        for roi_name in self.F_values.keys():
            plt.figure(figsize=(10, 5))
            F_value = self.F_values[roi_name]
            APs = self.APs[roi_name]
            F_mean = self.F_means[roi_name]
            F_sigma = self.F_sigmas[roi_name]
            threshold = self.thresholds[roi_name]  # Fixed threshold for plotting

            plt.plot(F_value[offset:], label=r'$F$', color='blue')
            plt.title(fr'{roi_name} Average intensity (F) with Threshold {threshold} over Time')
            plt.xlabel(f'Frames from {offset}')
            plt.ylabel( 'Average intensity (F) ', color='blue')
            plt.plot(F_mean[offset:], 'g--', label='Mean')
            plt.plot(F_mean[offset:] - threshold * F_sigma[offset:], 'r--', label=f'Mean - {threshold}$\sigma$')

            for i in range(offset, len(APs)):
                if APs[i] == 1:
                    plt.axvline(x=i - offset, color='red', linewidth=1)

            plt.grid(True)
            plt.legend()
            if exp:
                file_path = os.path.join(self.exp_dir, f'{self.file_name.get()}_{roi_name}_graph.png')
                plt.savefig(file_path)
            plt.show()
          

    def save_data(self):
        self.save_image_stack()
        self.save_Fs_and_APs()

if __name__ == "__main__":
    root = tk.Tk()
    gui_color = 'black'
    root.configure(bg=gui_color)
    app = ImagingApp(gui_color, master=root)
    app.mainloop()
