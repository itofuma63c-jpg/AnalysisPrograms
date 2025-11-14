 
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

# 画面サイズやフレームレートの設定
WIDTH, HEIGHT = 800, 1000
FPS = 60

# 重力やジャンプの強さのパラメータ
GRAVITY = 0.5
JUMP_STRENGTH = -10

# CSVファイルからジャンプタイミングを読み込む
# CSVの「AP_Peak_time(s)」カラムにジャンプのタイミング（秒）が格納されていると仮定しています
file_path = filedialog.askopenfilename()
data = pd.read_csv(file_path)
jump_times = data["AP_Peak_Time (s)"].tolist()  # 例: [1.5, 3.2, 5.0, ...]（秒単位）

# 刺激タイミングを計算
stim_timings = calculate_stimulation_timing()

# pygameの初期化
pygame.init()
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Ball moves based on Purkinje firing!")
clock = pygame.time.Clock()

# フォントの初期化（経過時間表示用）
font = pygame.font.Font(None, 36)

# ボールの初期設定
ball_x = WIDTH // 2
ball_y = HEIGHT // 2
ball_radius = 10
ball_velocity = 0

# ゲーム開始時刻（ミリ秒）
start_time = pygame.time.get_ticks()

# 背景フラッシュ用の設定
flash_duration = 0.2  # 蛍光色表示の持続時間（秒）
flash_end_time = None
FLUORESCENT_BG = (57, 255, 20)  # 蛍光色（例：明るい緑）
NORMAL_BG = (255,255,255)           # 通常の背景色（黒）

running = True
while running:
    dt = clock.tick(FPS)  # フレームレート制御
    current_time = (pygame.time.get_ticks() - start_time) / 1000.0  # 経過時間（秒）

    # イベント処理（ウィンドウの閉じる操作のみ）
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    # CSVからのジャンプタイミングに基づいてジャンプ処理
    if jump_times and current_time >= jump_times[0]:
        ball_velocity = JUMP_STRENGTH  # ジャンプの効果を反映
        jump_times.pop(0)             # 使用済みタイミングはリストから削除

    # 刺激タイミングに基づいて背景を蛍光色に変更
    if stim_timings and current_time >= stim_timings[0]:
        flash_end_time = current_time + flash_duration
        stim_timings.pop(0)
    
    # 背景色の設定：蛍光色表示期間中なら蛍光色、そうでなければ通常色（黒）
    if flash_end_time is not None and current_time < flash_end_time:
        ball_color = FLUORESCENT_BG
    else:
        ball_color = NORMAL_BG

    # 重力を適用してボールの位置を更新
    ball_velocity += GRAVITY
    ball_y += ball_velocity

    # 地面・天井との衝突判定
    if ball_y + ball_radius > HEIGHT:
        ball_y = HEIGHT - ball_radius
        ball_velocity = 0
    if ball_y - ball_radius < 0:
        ball_y = ball_radius
        ball_velocity = 0

    # 画面描画
    screen.fill((0,0,0))
    pygame.draw.circle(screen, ball_color, (ball_x, int(ball_y)), ball_radius)

    # 経過時間のテキストを描画（左上に表示）
    time_text = font.render(f"Time: {current_time:.2f}s", True, (255, 255, 255))
    screen.blit(time_text, (10, 10))

    pygame.display.flip()

pygame.quit()
sys.exit()
