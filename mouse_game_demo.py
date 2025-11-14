import arcade
import random
import os

# 定数の定義
SCREEN_WIDTH = 800
SCREEN_HEIGHT = 600
SCREEN_TITLE = " Game with Arcade"
GRAVITY = 1
JUMP_SPEED = 20
OBSTACLE_SPEED = 8

# 現在のディレクトリを取得
file_path = os.path.dirname(os.path.abspath(__file__))

# 画像ファイルのパスを定義
mouse_image_path = os.path.join(file_path, "images/mouse.png")
cactus_image_path = os.path.join(file_path, "images/cat.png")

class Mouse(arcade.Sprite):
    def __init__(self):
        super().__init__(mouse_image_path, 0.1)
        self.center_x = 100
        self.center_y = 100#地面の位置
        self.change_y = 0

    def update(self):
        self.change_y -= GRAVITY
        self.center_y += self.change_y

        if self.center_y < 100:#地面に
            self.center_y = 100
            self.change_y = 0

class Obstacle(arcade.Sprite):
    def __init__(self):
        super().__init__(cactus_image_path, 0.1)
        self.center_x = SCREEN_WIDTH
        self.center_y = 100
        self.change_x = -OBSTACLE_SPEED

    def update(self):
        self.center_x += self.change_x
        if self.center_x < 0:
            self.center_x = SCREEN_WIDTH
            self.center_y = 100

class MyGame(arcade.Window):
    def __init__(self):
        super().__init__(SCREEN_WIDTH, SCREEN_HEIGHT, SCREEN_TITLE)
        self.mouse = Mouse()
        self.obstacles = arcade.SpriteList()
        self.obstacles.append(Obstacle())
        self.background_color = arcade.color.WHITE

    def on_draw(self):
        arcade.start_render()
        self.mouse.draw()
        self.obstacles.draw()

    def on_update(self, delta_time):
        self.mouse.update()
        self.obstacles.update()
        
        for obstacle in self.obstacles:
            if arcade.check_for_collision(self.mouse, obstacle):
                print("Game Over")
                arcade.close_window()

    def on_key_press(self, key, modifiers):
        if key == arcade.key.SPACE and self.mouse.center_y == 100:
            self.mouse.change_y = JUMP_SPEED

def main():
    game = MyGame()
    arcade.run()

if __name__ == "__main__":
    main()
