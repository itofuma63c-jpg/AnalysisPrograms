# -*- coding: utf-8 -*-
"""
Created on Thu Apr 24 16:29:29 2025

@author: Shinya-XPS310
"""


import pygame
import sys
import pandas as pd
from tkinter import filedialog
def calculate_stimulation_timing():
    # パラメータ設定
    experiment_duration = 10* 60 * 1000  # 実験全体の時間（ミリ秒）※ここでは60秒としています
    stim_interval = 30 * 1000         # 刺激間隔（ミリ秒）※ここでは30秒ごと
    times_one_loop = [0, 10, 20]        # 1ループ内のサンプルタイミング（ミリ秒）
    
    # 刺激タイミングを計算
    stim_timings_adjusted = []
    current_time = 0
    
    while current_time < experiment_duration:
        # 2分～2分15秒の間はスキップ（ここでは条件として記述）
        if not (120000 <= current_time < 135000):
            stim_start = current_time
            for loop in range(5):  # 15秒セット内で5ループ
                for stim_time in times_one_loop:
                    stim_timings_adjusted.append(stim_start + loop * 3000 + stim_time)
        current_time += stim_interval
    
    # ミリ秒を秒に変換して返す
    stim_timings_adjusted_seconds = [time / 1000 for time in stim_timings_adjusted]
    return stim_timings_adjusted_seconds

# 画面設定
WIDTH, HEIGHT = 512, 512
FPS = 60

# 重力・ジャンプ強度（x,y 共通）
GRAVITY = 0.5
JUMP_STRENGTH = -10

# CSV からジャンプタイミングを読み込む
file_path = filedialog.askopenfilename()
data = pd.read_csv(file_path)
# ── ここで 2 列を読み込み
x_jump_times = data["AP_Peak_Time_X (s)"].tolist()  # x 軸用タイミング
y_jump_times = data["AP_Peak_Time_Y (s)"].tolist()  # y 軸用タイミング

# 刺激タイミングはそのまま使う
stim_timings = calculate_stimulation_timing()

# pygame 初期化
pygame.init()
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Ball moves based on two data inputs!")
clock = pygame.time.Clock()
font = pygame.font.Font(None, 36)

# ボール初期位置・速度（x,y 両方）
ball_x = WIDTH // 2
ball_y = HEIGHT // 2
ball_radius = 10
ball_velocity_x = 0
ball_velocity_y = 0

start_time = pygame.time.get_ticks()
flash_duration = 0.2
flash_end_time = None
FLUORESCENT_BG = (57, 255, 20)
NORMAL_BG = (255, 255, 255)

running = True
while running:
    dt = clock.tick(FPS)
    current_time = (pygame.time.get_ticks() - start_time) / 1000.0

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    # x 軸ジャンプ判定
    if x_jump_times and current_time >= x_jump_times[0]:
        ball_velocity_x = JUMP_STRENGTH
        x_jump_times.pop(0)

    # y 軸ジャンプ判定
    if y_jump_times and current_time >= y_jump_times[0]:
        ball_velocity_y = JUMP_STRENGTH
        y_jump_times.pop(0)

    # 刺激タイミングで背景フラッシュ
    if stim_timings and current_time >= stim_timings[0]:
        flash_end_time = current_time + flash_duration
        stim_timings.pop(0)

    if flash_end_time and current_time < flash_end_time:
        ball_color = FLUORESCENT_BG
    else:
        ball_color = NORMAL_BG

    # 重力を両方向に適用
    ball_velocity_x += GRAVITY
    ball_velocity_y += GRAVITY

    # 位置更新
    ball_x += ball_velocity_x
    ball_y += ball_velocity_y

    # 衝突判定：左右
    if ball_x + ball_radius > WIDTH:
        ball_x = WIDTH - ball_radius
        ball_velocity_x = 0
    if ball_x - ball_radius < 0:
        ball_x = ball_radius
        ball_velocity_x = 0

    # 衝突判定：上下
    if ball_y + ball_radius > HEIGHT:
        ball_y = HEIGHT - ball_radius
        ball_velocity_y = 0
    if ball_y - ball_radius < 0:
        ball_y = ball_radius
        ball_velocity_y = 0

    # 描画
    screen.fill((0, 0, 0))
    pygame.draw.circle(screen, ball_color,
                       (int(ball_x), int(ball_y)), ball_radius)

    time_text = font.render(f"Time: {current_time:.2f}s", True, (255, 255, 255))
    screen.blit(time_text, (10, 10))

    pygame.display.flip()

pygame.quit()
sys.exit()
