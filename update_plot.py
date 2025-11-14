#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Feb 29 22:50:01 2024

@author: macuser
"""

import numpy as np
import matplotlib.pyplot as plt
from itertools import islice
import random
import time

# グラフ描画の初期化
plt.ion()
fig, ax = plt.subplots()
x = np.arange(0, 11)
y = np.zeros(11)
line, = ax.plot(x, y)

# データの初期化
data = [random.randint(1, 100)]
for _ in range(10):
    data.append(random.randint(1, 100))

def update_plot(data):
    # データの更新
    y[:] = data
    line.set_ydata(y)
    
    # グラフの描画
    ax.relim()
    ax.autoscale_view()
    fig.canvas.draw()
    fig.canvas.flush_events()

# 初期データでグラフを描画
update_plot(data)

# リアルタイムでデータを生成し、グラフを更新
while True:
    # 新しいデータを生成
    new_data = random.randint(1, 100)
    
    # データを更新
    data.pop(0)
    data.append(new_data)
    
    # グラフを更新
    update_plot(data)
    
    # 少し待つ
    time.sleep(0.5)  # 更新間隔（秒）
