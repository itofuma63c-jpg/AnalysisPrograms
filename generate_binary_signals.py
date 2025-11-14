#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed May 29 11:37:45 2024

@author: macuser
"""

import serial
import time
import random

# シリアルポートを初期化し、タイムアウトを3秒に設定
ser = serial.Serial(
    port='/dev/tty.usbmodem143301',  # 適切なポートを指定してください
    baudrate=9600,
    timeout=3,
    bytesize=serial.EIGHTBITS,  # バイトサイズを明示的に指定
    parity=serial.PARITY_NONE,
    stopbits=serial.STOPBITS_ONE
)

# Arduinoがリセットされるのを待つために2秒待機
time.sleep(2)

try:
    while True:
        # 0または1の信号をランダムに生成
        signal = str(random.randint(0, 1))
        
        # 信号をバイト列にエンコードしてArduinoに送信
        ser.write(signal.encode())
        print(f"Sent signal: {signal}")
        
        # 1秒ごとに信号を送信
        time.sleep(0.05)

except KeyboardInterrupt:
    # ユーザーがCtrl+Cを押してプログラムを終了する場合
    print("Exiting program...")

finally:
    # シリアルポートを閉じる
    ser.close()
    print("Serial port closed.")
