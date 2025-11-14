import pygame
import sys
import pandas as pd
from collections import deque
from tkinter import filedialog

def calculate_stimulation_timing():
    # パラメータ設定（元コードと同じ）
    experiment_duration = 10 * 60 * 1000  # 実験全体時間（ミリ秒）
    stim_interval = 30 * 1000             # 刺激間隔（ミリ秒）
    times_one_loop = [0, 10, 20]          # 1ループ内タイミング（ミリ秒）

    stim_timings_adjusted = []
    current_time = 0
    while current_time < experiment_duration:
        if not (120000 <= current_time < 135000):
            stim_start = current_time
            for loop in range(5):
                for stim_time in times_one_loop:
                    stim_timings_adjusted.append(stim_start + loop * 3000 + stim_time)
        current_time += stim_interval

    return [t / 1000 for t in stim_timings_adjusted]  # 秒に変換

# 画面設定
WIDTH, HEIGHT = 512, 512
FPS = 60

# 重力・ジャンプ強度（x,y 共通）
GRAVITY = 0.5
JUMP_STRENGTH = -10

# CSVファイル選択＆読み込み
file_path = filedialog.askopenfilename()
data = pd.read_csv(file_path)
x_jump_times = data["AP_Peak_Time_X (s)"].tolist()  # x軸用タイミング（秒）
y_jump_times = data["AP_Peak_Time_Y (s)"].tolist()  # y軸用タイミング（秒）

# 刺激タイミング
stim_timings = calculate_stimulation_timing()

# pygame 初期化
pygame.init()
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Ball moves based on two data inputs!")
clock = pygame.time.Clock()
font = pygame.font.Font(None, 36)

# ボール初期状態
ball_x = WIDTH // 2
ball_y = HEIGHT // 2
ball_radius = 10
ball_velocity_x = 0
ball_velocity_y = 0

# 時間管理
start_time = pygame.time.get_ticks()
flash_duration = 0.2
flash_end_time = None
FLUORESCENT_BG = (57, 255, 20)
NORMAL_BG = (255, 255, 255)

# 軌跡バッファ（直近 20 フレーム）
trail_length = 20
trail = deque(maxlen=trail_length)

running = True
while running:
    dt = clock.tick(FPS)
    current_time = (pygame.time.get_ticks() - start_time) / 1000.0  # 秒

    # イベント処理
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    # x軸ジャンプ判定
    if x_jump_times and current_time >= x_jump_times[0]:
        ball_velocity_x = JUMP_STRENGTH
        x_jump_times.pop(0)

    # y軸ジャンプ判定
    if y_jump_times and current_time >= y_jump_times[0]:
        ball_velocity_y = JUMP_STRENGTH
        y_jump_times.pop(0)

    # 刺激タイミングで背景フラッシュ
    if stim_timings and current_time >= stim_timings[0]:
        flash_end_time = current_time + flash_duration
        stim_timings.pop(0)

    # ボール色設定
    if flash_end_time and current_time < flash_end_time:
        ball_color = FLUORESCENT_BG
    else:
        ball_color = NORMAL_BG

    # 重力適用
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

    # 軌跡をバッファに追加
    trail.append((ball_x, ball_y))

    # 描画
    screen.fill((0, 0, 0))
    # 軌跡線
    if len(trail) >= 2:
        points = [(int(x), int(y)) for x, y in trail]
        pygame.draw.lines(screen, (200, 200, 200), False, points, 2)
    # 現在のボール
    pygame.draw.circle(screen, ball_color, (int(ball_x), int(ball_y)), ball_radius)

    # 経過時間表示
    time_text = font.render(f"Time: {current_time:.2f}s", True, (255, 255, 255))
    screen.blit(time_text, (10, 10))

    pygame.display.flip()

pygame.quit()
sys.exit()
