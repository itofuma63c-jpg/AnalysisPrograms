
""""

@author: 伊藤風馬
COM3:arduino_for_Stimulator_single_pulse_probe
COM4:arduino_for_cam_and_led
"""
#%%

import tkinter as tk
from tkinter import ttk
import os
import datetime
import numpy as np
import pandas as pd
import time
import matplotlib.pyplot as plt
import tifffile
import serial
import logging #ロギングの設定
from ASAP_imaging_config import Config
from dataclasses import dataclass
from collections import deque
from numba import jit

try:
    from windows_setup import configure_path
    configure_path()
except ImportError:
    configure_path = None

from thorlabs_tsi_sdk.tl_camera import TLCameraSDK
from thorlabs_tsi_sdk.tl_camera_enums import OPERATION_MODE, TRIGGER_POLARITY

from tkinter import Tk

# =========================
# LIF Neuron Module
# =========================
@dataclass
class EPSPParameter:
    sigma_sec: float = 0.25  # 半ガウシアンのσ [s]
    amp: float = 10.0        # EPSPスケール（mV等価）

@dataclass
class LIFParameter:
    t_ref: float = 10.0      # 不応期 [ms]
    t_cm: float = 100.0      # 膜時定数 [ms]
    v_rest: float = -70.0    # 静止膜電位 [mV]
    v_reset: float = -65.0   # リセット電位 [mV]
    v_thr: float = -40.0     # 閾値 [mV]
    v_peak: float = 30.0     # 発火表示用ピーク [mV]

class LIF:
    def __init__(self, param: LIFParameter = None):
        self.param = param if param is not None else LIFParameter()
        self.v = np.float32(self.param.v_reset)
        self.v_show = np.float32(self.v)
        self.fire = False
        self.t_last = np.float32(0.0)  # [ms]
        self.t_count = 0               # ステップカウンタ

    def update(self, v_e_scalar: float, dt_ms: float):
        p = self.param
        t_now = dt_ms * self.t_count

        # 不応期中は固定（積分スキップ）
        if t_now < self.t_last + p.t_ref:
            self.fire = False
            self.v_show = self.v
            self.t_count += 1
            return

        # dv/dt = (-(v - v_rest) + v_e) / t_cm
        self.v += dt_ms * ((-(self.v - p.v_rest) + v_e_scalar) / p.t_cm)

        if self.v >= p.v_thr:
            self.fire = True
            self.v_show = p.v_peak
            self.v = p.v_reset
            self.t_last = t_now
        else:
            self.fire = False
            self.v_show = self.v

        self.t_count += 1

    def reset(self):
        """LIF状態をリセット"""
        self.v = np.float32(self.param.v_reset)
        self.v_show = np.float32(self.v)
        self.fire = False
        self.t_last = np.float32(0.0)
        self.t_count = 0


# =========================
# 高速化関数（Numba JIT）
# =========================
@jit(nopython=True, cache=True)
def compute_epsp_fast(buffer, buffer_idx, kernel):
    """
    リングバッファから巡回畳み込みを高速計算（メモリコピーなし）

    Parameters
    ----------
    buffer : ndarray
        リングバッファ（NumPy配列）
    buffer_idx : int
        現在の書き込み位置（次に書き込む場所）
    kernel : ndarray
        EPSPカーネル

    Returns
    -------
    float
        畳み込み結果（EPSP値）
    """
    L = len(kernel)
    result = 0.0

    # バッファの現在位置から逆順にカーネルを適用
    # buffer_idx-1が最新、buffer_idx-Lが最古
    for i in range(L):
        buf_pos = (buffer_idx - i - 1) % L
        result += buffer[buf_pos] * kernel[i]

    return result


class ImagingApp(tk.Frame):
    def __init__(self,  master: Tk):
        super().__init__(master)
        self.master: Tk = master

        #設定の読み込み
        self.config = Config()

        #初期化
        self.setup_logging()
        self.initialize_parameters()
        self.setup_main_window()
        self.setup_gui_elements()

        #シリアル通信の初期化
        self.ser_cam, self.ser_stim = self.initialize_serial_connection()

        # ウィンドウを閉じるイベントにクリーンアップ処理を追加
        self.master.protocol("WM_DELETE_WINDOW", self.cleanup)

        self.logger.info("ImagingApp Initialization Completed")

    def setup_logging(self):
        """ロギング機能の設定"""
        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(logging.INFO)

        for handler in self.logger.handlers[:]:#既存のハンドラーをクリア
            self.logger.removeHandler(handler)

        #出力形式を設定
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')

        #コンソールハンドラー
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        console_handler.setFormatter(formatter)
        self.logger.addHandler(console_handler)

        self.logger.info("Logging Setup Completed")


    def initialize_serial_connection(self):
        """シリアル接続の初期化とエラーハンドリング"""
        try:
            ser_cam = serial.Serial(
                port=self.config.get('serial.camera_port'),
                baudrate=self.config.get('serial.baudrate'),
                timeout=self.config.get('serial.timeout')
            )
            ser_stim = serial.Serial(
                port=self.config.get('serial.stimulator_port'),
                baudrate=self.config.get('serial.baudrate'),
                timeout=self.config.get('serial.timeout')
            )
            self.logger.info("Serial Connection Completed")
            return ser_cam, ser_stim
        except serial.SerialException as e:
            self.logger.error(f"Failed to connect to serial port: {e}")
            return None, None
        except Exception as e:
            self.logger.error(f"Unexpected error: {e}")
            return None, None

    def cleanup(self):
        if self.ser_cam and self.ser_cam.is_open:
            self.ser_cam.close()
        if self.ser_stim and self.ser_stim.is_open:
            self.ser_stim.close()
            print("Serial port closed")
        self.master.destroy()

    def setup_main_window(self):
        """メインウィンドウの設定"""
        self.master.title("Imaging App for ASAP ver12 - RF LIF Neuron")
        self.master.geometry(self.config.get('gui.window_size'))
        self.configure(bg=self.config.get('gui.gui_color'))
        self.path = self.config.get('paths.base_path')


    def setup_gui_elements(self):
        self.setup_entry_frame()
        self.setup_roi_frame()
        self.setup_operation_buttons()
        self.setup_status_frame()

    def setup_entry_frame(self):
        entry_frame = tk.Frame(self.master, bg=self.config.get('gui.gui_color'))
        entry_frame.pack(side=tk.TOP, pady=4)
        today = datetime.datetime.now().strftime('%Y%m%d')
        self.directory_name = tk.StringVar(value=today)
        self.file_name_var = tk.StringVar(value=f'{today}_ASAP_')
        self.NUMBER_OF_IMAGES_var = tk.StringVar(value='36000')

        # LIFタイプ選択
        self.lif_type_var = tk.StringVar(value='Integrator')

        self.create_label_entry(entry_frame, "DIRECTORY", self.directory_name, row=0)
        self.create_label_entry(entry_frame, "FILE NAME", self.file_name_var, row=1)
        self.create_label_entry(entry_frame, "NUMBER OF IMAGES", self.NUMBER_OF_IMAGES_var, row=2)

        # LIFタイプ選択のドロップダウン
        lif_label = tk.Label(entry_frame, text="LIF Type (First Session)",
                            bg=self.config.get('gui.gui_color'), fg='snow')
        lif_dropdown = ttk.Combobox(entry_frame, textvariable=self.lif_type_var,
                                    values=['Integrator', 'Differentiator'],
                                    state='readonly', width=47)
        lif_label.grid(row=3, column=0)
        lif_dropdown.grid(row=3, column=2)

    def create_label_entry(self, parent, label_text, var, row):
        label = tk.Label(parent, text=label_text, bg=self.config.get('gui.gui_color'), fg='snow')
        entry = tk.Entry(parent, textvariable=var, width=50)
        label.grid(row=row, column=0)
        entry.grid(row=row, column=2)

    def setup_roi_frame(self):
        roi_master_frame = tk.Frame(self.master, height=300)
        roi_master_frame.pack(pady=10)
        self.roi_entries = {}

        labels = ['X-Origin', 'Y-Origin', 'Width', 'Height', 'Threshold']
        for roi_number in range(1, 5):
            roi_frame = tk.Frame(roi_master_frame, bd=2, relief=tk.GROOVE, bg=self.config.get('gui.gui_color'))
            roi_frame.grid(row=0, column=roi_number)
            tk.Label(roi_frame, text=f"ROI {roi_number}", font=('Arial', 14, 'bold'), bg=self.config.get('gui.gui_color'), fg='snow').grid(row=0, column=0, columnspan=2, pady=5)

            self.roi_entries[f'ROI{roi_number}'] = {}
            for i, label in enumerate(labels):
                initial_value = tk.StringVar(value="2.5" if label == 'Threshold' else "0")
                tk.Label(roi_frame, text=f"{label}:", bg=self.config.get('gui.gui_color'), fg='snow').grid(row=i + 1, column=0, padx=5, pady=2)
                tk.Entry(roi_frame, textvariable=initial_value, width=6).grid(row=i + 1, column=1, padx=5, pady=2)
                self.roi_entries[f'ROI{roi_number}'][label] = initial_value

    def setup_operation_buttons(self):
        button_frame = tk.Frame(self.master, bg=self.config.get('gui.gui_color'))
        button_frame.pack(pady=5, side=tk.TOP)

        execute_button = tk.Button(button_frame, text='Execute', command=self.run_imaging_protocol, font=('Arial', 10, 'bold'))
        test_button = tk.Button(button_frame, text='Test', command=self.test_imaging, font=('Arial', 10, 'bold'))
        take_a_picture_button = tk.Button(button_frame, text='Take a picture', command=self.take_a_picture, font=('Arial', 10, 'bold'))

        for i, button in enumerate([execute_button, test_button, take_a_picture_button]):
            button.grid(row=0, column=i, padx=5)

    def setup_status_frame(self):
        status_frame = tk.Frame(self.master, bg='snow', relief=tk.SUNKEN, bd=1)
        status_frame.pack(padx=10, pady=10, fill=tk.BOTH)
        self.status_var = tk.StringVar(value='Ready...')
        tk.Label(status_frame, textvariable=self.status_var, font=('Arial', 10, 'bold')).pack(fill=tk.X, padx=5, pady=5)

    def create_directories(self):
        day_dir = os.path.join(self.path, self.directory_name.get())
        self.exp_dir = os.path.join(day_dir, self.file_name_var.get())
        os.makedirs(self.exp_dir, exist_ok=True)

        #ログファイルの設定
        log_file = os.path.join(self.exp_dir, f"{self.file_name_var.get()}.log")
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(logging.INFO)
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        file_handler.setFormatter(formatter)
        self.logger.addHandler(file_handler)

        self.logger.info(f'Created directory: {self.exp_dir}')

    def initialize_parameters(self):
        self.window_size = self.config.get('analysis.window_size')
        self.TEST_NUMBER_OF_IMAGES = 1000 + self.window_size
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
        self.window_index_end = {}
        self.roi_settings = None
        self.is_running = False

        # AP検出用の前後フレーム保持（極小値判定用）
        self.F_prev = {}
        self.F_prev2 = {}

        # LIF関連の初期化
        self.lif_data = []  # LIF状態記録用: [time_ms, v_e, v, fired]
        self.lif = None
        self.epsp_filter = None
        self.dt_ms = 5.0  # 200Hz = 5ms/frame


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
            self.buffer_counter[roi_name] = 0
            self.window_index[roi_name] = 0
            self.window_index_end[roi_name] = self.window_size
            # 極小値判定用の前フレーム値初期化
            self.F_prev[roi_name] = None
            self.F_prev2[roi_name] = None
            self.elapsed_time = []
            self.image_stack = []

    def initialize_lif_system(self, lif_type: str):
        """LIFニューロンとEPSPフィルタの初期化"""
        # LIFパラメータの設定
        if lif_type == 'Integrator':
            lif_param = LIFParameter(
                t_ref=10.0,
                t_cm=1000.0,
                v_rest=-70.0,
                v_reset=-65.0,
                v_thr=-20.0,
                v_peak=30.0
            )
            epsp_param = EPSPParameter(sigma_sec=1.0, amp=10.0)
        else:  # Differentiator
            lif_param = LIFParameter(
                t_ref=10.0,
                t_cm=100.0,
                v_rest=-70.0,
                v_reset=-65.0,
                v_thr=-40.0,
                v_peak=30.0
            )
            epsp_param = EPSPParameter(sigma_sec=0.25, amp=10.0)

        # LIF初期化
        self.lif = LIF(lif_param)

        # EPSPパラメータを保存用に記録
        self.epsp_kernel_sigma = epsp_param.sigma_sec
        self.epsp_kernel_amp = epsp_param.amp

        # EPSPカーネル生成
        dt_sec = self.dt_ms / 1000.0
        t_kernel = np.arange(0, 5 * epsp_param.sigma_sec, dt_sec)
        kernel = np.exp(-(t_kernel ** 2) / (2 * epsp_param.sigma_sec ** 2))
        kernel_max = kernel.max()
        if kernel_max > 0:
            kernel = kernel / kernel_max
        kernel = epsp_param.amp * kernel

        # EPSPフィルタ（dequeバッファ）
        self.epsp_kernel = kernel
        self.ap_buffer = deque([0.0] * len(kernel), maxlen=len(kernel))

        # LIF記録用リスト初期化
        self.lif_data = []

        self.logger.info(f"LIF system initialized: {lif_type}")

    def prepare_stimulation(self):
        """testモード専用の刺激設定"""
        keys = [
            ('test probe 0s', 0, 'single'),
            ('test probe 1s', 1, 'single')
        ]

        stimulation_dict = {
            key: {'trigger': False, 'stim time': time, 'command': command}
            for key, time, command in keys
        }
        print(stimulation_dict)
        return stimulation_dict

    def check_triggers(self, stimulation_dict):
        for key, value in stimulation_dict.items():
            if not value['trigger'] and  self.capture_time >= value['stim time']:
                self.send_stimulation_signal(key, value['command'])
                value['trigger'] = True
        return

    def check_lif_trigger(self, time_sec: float, trigger_start: float, trigger_end: float):
        """
        LIF発火をチェックし、タイミング範囲内ならトリガー送信
        """
        if self.lif.fire and (trigger_start <= time_sec < trigger_end):
            self.send_stimulation_signal("LIF_trigger", "single")
            self.logger.info(f"LIF fired at {time_sec:.3f}s -> 'single' command sent")

    def setup_camera(self, camera, mode='imaging'):
        """カメラ設定を統一するメソッド"""
        try:
            if mode == 'imaging':
                camera.exposure_time_us = self.config.get('camera.exposure_time_us')
            elif mode == 'picture':
                camera.exposure_time_us = self.config.get('camera.picture_exposure_time_us')

            camera.operation_mode = OPERATION_MODE.HARDWARE_TRIGGERED
            camera.frames_per_trigger_zero_for_unlimited = 1
            camera.trigger_polarity = TRIGGER_POLARITY.ACTIVE_HIGH
            camera.image_poll_timeout_ms = self.config.get('camera.image_poll_timeout_ms')
            camera.arm(2)
            self.logger.info(f'Camera setup completed: {mode} mode')
        except Exception as e:
            self.logger.error(f'Camera setup failed: {e}')

    def start_camera(self):
        if self.ser_cam is not None:
            try:
                self.ser_cam.write(b"1\n")
                self.logger.info("Trigger signal sent")

                time.sleep(0.1)
                if self.ser_cam.in_waiting > 0:
                    response = self.ser_cam.readline().decode().strip()
                    self.logger.info(f"Response from Arduino: {response}")
                else:
                    self.logger.warning("No response received from Arduino")
            except Exception as e:
                self.logger.error(f"Camera start error: {e}")
        else:
            self.logger.error("Serial connection is not available")

    def send_stimulation_signal(self, key, command):
        if self.ser_stim is not None:
            try:
                self.ser_stim.write((command + '\n').encode())
                self.logger.info(f"Stimulation signal sent: {key} - {command}")
            except Exception as e:
                self.logger.error(f"Stimulation signal send error: {e}")
        else:
            self.logger.error("Stimulation serial connection is not available")

    def update_elapsed_time(self, frame_num):
        if frame_num < self.window_size:
            self.capture_time = -1
            self.elapsed_time.append(self.capture_time)

        elif frame_num == self.window_size:
            self.start_time = time.perf_counter()
            self.capture_time = round(time.perf_counter() - self.start_time, 4)
            self.elapsed_time.append(self.capture_time)
        elif frame_num > self.window_size:
            self.capture_time = round(time.perf_counter() - self.start_time, 4)
            self.elapsed_time.append(self.capture_time)



    def finalize_capture(self):
        if self.ser_cam:
            self.ser_cam.write(b"0\n")
            print("Trigger stopped")
        self.end_time = time.perf_counter()



    def process_single_image(self, frame, roi_settings):
        processed_frame = self.apply_roi(frame, roi_settings)
        for roi_name, F in processed_frame.items():
            self.detect_ap(F, roi_name)
        self.update_window(processed_frame)

    def apply_roi(self, frame, roi_settings):
        return {roi_name: np.mean(frame[y:y+h, x:x+w]) for roi_name, (x, y, w, h) in roi_settings.items()}

    def detect_ap(self, F, roi_name):
        buffer_counter = self.buffer_counter[roi_name]
        self.F_buffer[roi_name][buffer_counter] = F
        self.F_values[roi_name].append(F)

        threshold = self.thresholds[roi_name]

        # 最初のフレームは前の値がないため、常にAP=0
        if self.F_prev[roi_name] is None:
            self.APs[roi_name].append(0)
            self.F_prev[roi_name] = F
        elif self.F_prev2[roi_name] is None:
            # 2フレーム目も極小値判定できないためAP=0
            self.APs[roi_name].append(0)
            self.F_prev2[roi_name] = self.F_prev[roi_name]
            self.F_prev[roi_name] = F
        else:
            # 前のフレーム(F_prev)について判定を行う（現在のフレームFを使って極小値判定）
            # 条件1: 閾値以下
            below_threshold = self.F_prev[roi_name] < self.F_mean[roi_name] - self.F_sigma[roi_name] * threshold
            # 条件2: 極小値（前後の値より小さい）
            is_local_min = self.F_prev[roi_name] < self.F_prev2[roi_name] and self.F_prev[roi_name] < F

            # 両方の条件を満たす場合にAP=1として記録
            if below_threshold and is_local_min:
                self.APs[roi_name].append(1)
            else:
                self.APs[roi_name].append(0)

            # 前フレーム値を更新
            self.F_prev2[roi_name] = self.F_prev[roi_name]
            self.F_prev[roi_name] = F

        self.buffer_counter[roi_name] += 1

    def update_window(self, processed_frame):
        for roi_name in processed_frame.keys():
            if self.buffer_counter[roi_name] == self.window_size:
                self.F_means[roi_name][self.window_index[roi_name]:self.window_index_end[roi_name]] = self.F_mean[roi_name]
                self.F_sigmas[roi_name][self.window_index[roi_name]:self.window_index_end[roi_name]] = self.F_sigma[roi_name]
                self.F_mean[roi_name] = np.mean(self.F_buffer[roi_name])
                self.F_sigma[roi_name] = np.std(self.F_buffer[roi_name])
                self.buffer_counter[roi_name] = 0

                self.window_index[roi_name] += self.window_size
                self.window_index_end[roi_name] = min(self.window_index[roi_name] + self.window_size, self.NUMBER_OF_IMAGES)

    def handle_remaining_data_after_loop_ends(self):
        for roi_name in self.F_values.keys():
            if self.buffer_counter[roi_name] > 0:
                self.F_means[roi_name][self.window_index[roi_name]:self.window_index_end[roi_name]] = self.F_mean[roi_name]
                self.F_sigmas[roi_name][self.window_index[roi_name]:self.window_index_end[roi_name]] = self.F_sigma[roi_name]

            # 最後のフレームのAP判定（極小値判定はできないが閾値判定のみ行う）
            # APリストとF_valuesの長さを合わせる
            if len(self.APs[roi_name]) < len(self.F_values[roi_name]):
                # 最後のフレームは次のフレームがないため、極小値判定できない→AP=0
                self.APs[roi_name].append(0)

    def camera_operation_session(self, num_images, roi_settings, lif_type: str, test=False):
        """
        最適化版: LIFフィードバックを統合した撮影セッション
        - 0-30s: トリガーOFF
        - 30-150s: LIF発火時にトリガー
        - 150-180s: トリガーOFF
        """
        self.is_running = True

        # LIFシステム初期化
        self.initialize_lif_system(lif_type)
        trigger_start = 30.0  # 30秒
        trigger_end = 150.0   # 150秒

        # 🚀 最適化: 事前確保とバッファ準備
        expected_lif_frames = num_images - self.window_size
        lif_data_array = np.zeros((expected_lif_frames, 4), dtype=np.float32)
        lif_idx = 0

        # 🚀 APバッファをNumPy配列化（EPSPカーネルとの畳み込み用）
        kernel_len = len(self.epsp_kernel)
        ap_buffer_np = np.zeros(kernel_len, dtype=np.float32)
        buffer_idx = 0

        # 🚀 ROI名リストを事前準備
        roi_names = list(roi_settings.keys())

        try:
            with TLCameraSDK() as sdk:
                cameras = sdk.discover_available_cameras()
                if not cameras:
                    raise RuntimeError("カメラが検出されませんでした")

                with sdk.open_camera(cameras[0]) as camera:
                    self.setup_camera(camera, 'imaging')
                    self.start_camera()

                    time.sleep(2)
                    self.start_time = time.perf_counter()
                    self.logger.info('Start session')

                    for frame_num in range(num_images):
                        if not self.is_running:
                            break
                        try:
                            frame = camera.get_pending_frame_or_null()
                            if frame is None:
                                raise TimeoutError("Frame timeout")
                            frame = np.array(frame.image_buffer)

                            # AP検出
                            self.process_single_image(frame, roi_settings)
                            self.update_elapsed_time(frame_num)

                            # 🚀 LIF処理（window_size以降のみ）
                            if frame_num >= self.window_size:
                                # 🚀 最適化: 最新AP値を直接取得
                                ap_sum = sum(self.APs[roi][-1] for roi in roi_names)

                                # 🚀 APバッファ更新（リングバッファ方式）
                                ap_buffer_np[buffer_idx] = ap_sum
                                buffer_idx = (buffer_idx + 1) % kernel_len

                                # ⚡ Numba JIT高速畳み込み（メモリコピーなし）→ EPSP値を計算
                                v_e = compute_epsp_fast(ap_buffer_np, buffer_idx, self.epsp_kernel)

                                # LIF更新
                                self.lif.update(v_e, self.dt_ms)

                                # 🚀 LIF状態記録（NumPy配列に直接書き込み）
                                lif_data_array[lif_idx, 0] = self.capture_time 
                                lif_data_array[lif_idx, 1] = v_e
                                lif_data_array[lif_idx, 2] = self.lif.v_show
                                lif_data_array[lif_idx, 3] = int(self.lif.fire)
                                lif_idx += 1

                                # LIF発火トリガーチェック
                                self.check_lif_trigger(self.capture_time, trigger_start, trigger_end)

                            self.image_stack.append(frame)

                        except Exception as e:
                            self.logger.error(f"Frame processing error: {e}")
                            break

                    # 🚀 NumPy配列からリストに変換（保存用）
                    self.lif_data = lif_data_array[:lif_idx].tolist()

                    self.handle_remaining_data_after_loop_ends()
                    self.finalize_capture()
        except Exception as e:
            self.logger.error(f"Camera operation error: {e}")
            self.status_var.set(f"Error: {e}")
            self.is_running = False
        finally:
            self.is_running = False

    def run_imaging_protocol(self):
        """
        2セッション構成のイメージングプロトコル
        - セッション1: 選択されたLIFタイプで3分撮影（36,000枚）
        - 2分休憩
        - セッション2: もう一方のLIFタイプで3分撮影（36,000枚）
        """
        # GUIから選択されたLIFタイプを取得
        first_lif_type = self.lif_type_var.get()
        second_lif_type = 'Differentiator' if first_lif_type == 'Integrator' else 'Integrator'

        # ベース情報の準備
        base_name = self.file_name_var.get()

        # ディレクトリ作成とログ設定
        self.create_directories()

        # 1セッション = 36000枚（3分 @ 200Hz）
        frames_per_session = 36000
        self.NUMBER_OF_IMAGES = frames_per_session + self.window_size

        # ROI設定
        roi_settings = self.get_roi_settings()

        # セッション設定
        sessions = [
            (first_lif_type.lower() + "_session1", first_lif_type),
            (second_lif_type.lower() + "_session2", second_lif_type)
        ]

        # セッション間隔（3分撮影 + 2分休憩 = 5分）
        session_period_sec = 300.0  # 5分
        t0 = time.perf_counter()

        for idx, (label, lif_type) in enumerate(sessions, start=1):
            # タイミング制御
            scheduled_start = t0 + (idx - 1) * session_period_sec
            now = time.perf_counter()
            if now < scheduled_start:
                wait_time = scheduled_start - now
                self.logger.info(f"Waiting {wait_time:.1f}s until next session...")
                time.sleep(wait_time)

            # セッション用サブフォルダ
            session_dir = os.path.join(self.exp_dir, label)
            os.makedirs(session_dir, exist_ok=True)

            # 保存先を一時切替
            old_exp_dir = self.exp_dir
            old_file_name = getattr(self, "file_name", None)
            self.exp_dir = session_dir
            self.file_name = f"{base_name}_{label}"

            # バッファ初期化
            self.image_stack = []
            self.elapsed_time = []
            self.initialize_roi_buffers(roi_settings, test=False)

            self.logger.info(f"Starting session {idx}: {label} (LIF: {lif_type})")

            # 撮影実行
            self.camera_operation_session(self.NUMBER_OF_IMAGES, roi_settings, lif_type)

            # データ保存
            self.save_image_stack()
            self.save_Fs_and_APs()
            self.save_LIF_states()
            self.save_LIF_parameters()

            # ログ
            execute_time = self.end_time - self.start_time
            fps = frames_per_session / execute_time if execute_time > 0 else float('nan')
            self.logger.info(f"[{label}] Imaging completed in {execute_time:.2f}s, FPS: {fps:.2f}")
            self.status_var.set(f"{self.file_name} finished")

            # プロット
            self.plot_data()

            # 元に戻す
            self.exp_dir = old_exp_dir
            self.file_name = old_file_name

        self.logger.info("All sessions finished.")



    def test_imaging(self):
        try:
            test = True
            roi_settings = self.get_roi_settings()
            self.NUMBER_OF_IMAGES = int(self.NUMBER_OF_IMAGES_var.get())
            self.initialize_roi_buffers(roi_settings, test)
            self.camera_operation(self.TEST_NUMBER_OF_IMAGES, roi_settings)

            execute_time = self.end_time - self.start_time
            fps =( self.TEST_NUMBER_OF_IMAGES - self.window_size) / execute_time

            self.logger.info(f"Test Imaging completed in {execute_time:.2f} seconds")
            self.logger.info(f"Frame per second: {fps:.2f}")
            self.status_var.set('Test finished')
            self.plot_data(exp=False, test_mode=True)
        except Exception as e:
            self.logger.error(f"Test Imaging error: {e}")
            self.status_var.set(f"Error: {e}")


    def camera_operation(self, num_images, roi_settings):
        self.is_running = True
        try:
             with TLCameraSDK() as sdk:
                 cameras = sdk.discover_available_cameras()
                 if not cameras:
                     raise RuntimeError("カメラが検出されませんでした")

                 with sdk.open_camera(cameras[0]) as camera:
                     self.setup_camera(camera, 'imaging')
                     self.start_camera()
                     stimulation_dict = self.prepare_stimulation()
                     time.sleep(2)
                     self.start_time = time.perf_counter()
                     self.logger.info('Start experiment')

                     for frame_num in range(num_images):
                        if not self.is_running:
                            break
                        try:
                            frame = camera.get_pending_frame_or_null()
                            if frame is None:
                                raise TimeoutError("Frame timeout")
                            frame = np.array(frame.image_buffer)
                            self.process_single_image(frame, roi_settings)
                            self.update_elapsed_time(frame_num)
                            self.check_triggers(stimulation_dict)
                            self.image_stack.append(frame)

                        except Exception as e:
                            self.logger.error(f"Frame processing error: {e}")
                            break

                     self.handle_remaining_data_after_loop_ends()
                     self.finalize_capture()
        except Exception as e:
            self.logger.error(f"Camera operation error: {e}")
            self.status_var.set(f"Error: {e}")
            self.is_running = False
        finally:
            self.is_running = False


    def take_a_picture(self):
        try:
            self.file_name = self.file_name_var.get()

            self.status_var.set('Take a picture')
            self.create_directories()
            self.image_stack = []
            self.picture_mode = True

            with TLCameraSDK() as sdk:
                cameras = sdk.discover_available_cameras()
                if not cameras:
                    print("Error: no cameras detected!")
                    return

                with sdk.open_camera(cameras[0]) as camera:
                    self.setup_camera(camera, 'picture')
                    self.ser_cam.write(b"1\n")
                    self.logger.info("Trigger started")

                    start_poll = time.perf_counter()
                    frame = None
                    while time.perf_counter() - start_poll < 1:
                        frame = camera.get_pending_frame_or_null()
                        print(frame)
                        if frame is not None:
                            break
                        time.sleep(0.01)
                    if frame is None:
                        raise TimeoutError("Timeout was reached while polling for a frame, program will now exit")

                    frame = np.array(frame.image_buffer)
                    print(f"Captured frame shape: {frame.shape}")
                    self.image_stack.append(frame)

                    self.ser_cam.write(b"0\n")
                    self.save_image_stack(take_a_picture=True)

            self.logger.info('Finish saving')
            self.status_var.set(f"Took a picture of {self.file_name}")
        except Exception as e:
            self.logger.error(f"Take a picture error: {e}")
            self.status_var.set(f"Error: {e}")
        finally:
            self.is_running = False


    def get_roi_settings(self):

        return {f'ROI{roi_number}': (int(self.roi_entries[f'ROI{roi_number}']['X-Origin'].get()),
                                     int(self.roi_entries[f'ROI{roi_number}']['Y-Origin'].get()),
                                     int(self.roi_entries[f'ROI{roi_number}']['Width'].get()),
                                     int(self.roi_entries[f'ROI{roi_number}']['Height'].get()))
                for roi_number in range(1, 5)}



    def save_image_stack(self, take_a_picture=False):
        if self.image_stack:
            if take_a_picture:
                file_path = os.path.join(self.exp_dir, f"{self.file_name}_picture.tiff")
                tifffile.imwrite(file_path, np.array(self.image_stack), photometric='minisblack')
            else:
                file_path = os.path.join(self.exp_dir, f"{self.file_name}_image_stack.tiff")
                tifffile.imwrite(file_path, np.array(self.image_stack), photometric='minisblack')
                print(f"Image stack saved as {self.file_name}_image_stack.tiff")

    def save_Fs_and_APs(self):

        APs_df = pd.DataFrame.from_dict(self.APs, orient='index').transpose()
        F_df = pd.DataFrame.from_dict(self.F_values, orient='index').transpose()

        # 経過時間をインデックスとして設定
        APs_df.index = self.elapsed_time
        F_df.index = self.elapsed_time

        # csvとして保存
        APs_file_path = os.path.join(self.exp_dir, f"{self.file_name}_APs.csv")
        F_file_path = os.path.join(self.exp_dir, f"{self.file_name}_F_values.csv")

        APs_df.to_csv(APs_file_path, index=True)
        F_df.to_csv(F_file_path, index=True)

        print(f"APs saved as {APs_file_path}")
        print(f"F values saved as {F_file_path}")

    def save_LIF_states(self):
        """LIF状態（v_e, v, fired）をCSV保存"""
        if not self.lif_data:
            self.logger.warning("No LIF data to save")
            return

        lif_df = pd.DataFrame(self.lif_data, columns=['Time(s)', 'v_e', 'v_membrane', 'fired'])
        lif_file_path = os.path.join(self.exp_dir, f"{self.file_name}_LIF_states.csv")
        lif_df.to_csv(lif_file_path, index=False)

        self.logger.info(f"LIF states saved as {lif_file_path}")
        print(f"LIF states saved as {lif_file_path}")

    def save_LIF_parameters(self):
        """LIFニューロンとEPSPのパラメータをCSV保存"""
        if not hasattr(self, 'lif') or self.lif is None:
            self.logger.warning("No LIF parameters to save")
            return

        # LIFパラメータを辞書形式で保存
        lif_params = {
            'Parameter': [
                't_ref_ms',
                't_cm_ms',
                'v_rest_mV',
                'v_reset_mV',
                'v_thr_mV',
                'v_peak_mV',
                'epsp_sigma_sec',
                'epsp_amp',
                'dt_ms'
            ],
            'Value': [
                self.lif.param.t_ref,
                self.lif.param.t_cm,
                self.lif.param.v_rest,
                self.lif.param.v_reset,
                self.lif.param.v_thr,
                self.lif.param.v_peak,
                self.epsp_kernel_sigma if hasattr(self, 'epsp_kernel_sigma') else 'N/A',
                self.epsp_kernel_amp if hasattr(self, 'epsp_kernel_amp') else 'N/A',
                self.dt_ms
            ],
            'Description': [
                'Refractory period',
                'Membrane time constant',
                'Resting membrane potential',
                'Reset potential',
                'Threshold potential',
                'Peak potential (for display)',
                'EPSP Gaussian sigma',
                'EPSP amplitude',
                'Time step per frame'
            ]
        }

        params_df = pd.DataFrame(lif_params)
        params_file_path = os.path.join(self.exp_dir, f"{self.file_name}_LIF_parameters.csv")
        params_df.to_csv(params_file_path, index=False)

        self.logger.info(f"LIF parameters saved as {params_file_path}")
        print(f"LIF parameters saved as {params_file_path}")

    def plot_data(self, exp=True, test_mode=False):
        offset = self.window_size
        time_index = np.array(self.elapsed_time[self.window_size:])

        # ROIごとの蛍光強度プロット
        for roi_name in self.F_values.keys():
            F_value = self.F_values[roi_name]
            APs = self.APs[roi_name]
            F_mean = self.F_means[roi_name]
            F_sigma = self.F_sigmas[roi_name]

            if not int(self.roi_entries[roi_name]['Width'].get()) == 0:
                plt.figure(figsize=(10, 5))

                threshold = self.thresholds[roi_name]

                plt.plot(time_index, F_value[offset:], label=r'$F$', color='blue')
                plt.title(fr'{roi_name} Average intensity (F) with Threshold {threshold}')
                plt.xlabel(f'Time (s)')
                plt.ylabel('Average intensity (F)', color='blue')
                plt.plot(time_index, F_mean[offset:], 'g--', label='Mean')
                plt.plot(time_index, F_mean[offset:] - threshold * F_sigma[offset:], 'r--', label=f'Mean - {threshold}$\\sigma$')

                plt.grid(True)
                plt.legend()
                if exp:
                    file_path = os.path.join(self.exp_dir, f'{self.file_name}_{roi_name}_graph.png')
                    plt.savefig(file_path)
                plt.show()

        # LIF関連のプロット（test_modeでない場合のみ、lif_dataが存在する場合）
        if not test_mode and hasattr(self, 'lif_data') and self.lif_data:
            lif_array = np.array(self.lif_data)
            time_sec = lif_array[:, 0]  # 秒単位
            v_e_series = lif_array[:, 1]
            v_series = lif_array[:, 2]
            fired_series = lif_array[:, 3]

            # 全ROIのAP合計を計算
            roi_names = list(self.F_values.keys())
            ap_scalar_series = np.zeros(len(self.APs[roi_names[0]]))
            for roi_name in roi_names:
                ap_scalar_series += np.array(self.APs[roi_name])

            # offsetより後のデータのみ使用
            ap_scalar_series = ap_scalar_series[offset:]
            time_sec_for_ap = time_index  # 秒単位

            # フィードバック期間の定義（0.5-2.5分 = 30-150秒）
            feedback_start = 30.0
            feedback_end = 150.0

            # 3段プロット作成
            fig = plt.figure(figsize=(12, 8))

            # 1) AP (stem)
            ax1 = plt.subplot(3, 1, 1)
            # フィードバック期間を薄い赤で塗りつぶし
            ax1.axvspan(feedback_start, feedback_end, alpha=0.2, color='red', label='Feedback period')
            markerline, stemlines, baseline = ax1.stem(time_sec_for_ap, ap_scalar_series)
            plt.setp(markerline, marker='o', markersize=3, color='k')
            plt.setp(stemlines, linewidth=1.0, color='k')
            plt.setp(baseline, visible=False)
            ax1.set_ylabel("AP")
            ax1.set_ylim(-0.2, max(1.2, ap_scalar_series.max() + 0.2) if ap_scalar_series.max() > 0 else 1.2)
            ax1.set_title("LIF Neuron Activity: AP → EPSP → Membrane Potential")
            ax1.legend(loc='upper right')
            ax1.grid(True, alpha=0.3)

            # 2) EPSP (v_e)
            ax2 = plt.subplot(3, 1, 2, sharex=ax1)
            # フィードバック期間を薄い赤で塗りつぶし
            ax2.axvspan(feedback_start, feedback_end, alpha=0.2, color='red')
            ax2.plot(time_sec, v_e_series, linewidth=1.4, color='orange')
            ax2.set_ylabel("EPSP (mV eq.)")
            ax2.grid(True, alpha=0.3)

            # 3) Membrane V
            ax3 = plt.subplot(3, 1, 3, sharex=ax1)
            # フィードバック期間を薄い赤で塗りつぶし
            ax3.axvspan(feedback_start, feedback_end, alpha=0.2, color='red')
            ax3.plot(time_sec, v_series, linewidth=1.4, color='blue')
            ax3.axhline(y=self.lif.param.v_thr, color='r', linestyle='--', linewidth=1.0, label='Threshold')
            ax3.set_ylabel("V (mV)")
            ax3.set_xlabel("Time (s)")
            ax3.legend(loc='upper right')
            ax3.grid(True, alpha=0.3)

            plt.tight_layout()

            if exp:
                file_path = os.path.join(self.exp_dir, f'{self.file_name}_LIF_activity.png')
                plt.savefig(file_path)
                self.logger.info(f"LIF activity plot saved as {file_path}")

            plt.show()

    def save_data(self):
        self.save_image_stack()
        self.save_Fs_and_APs()

if __name__ == "__main__":
    root = tk.Tk()
    root.configure(bg='black')
    app = ImagingApp(master=root)
    app.mainloop()

# %%