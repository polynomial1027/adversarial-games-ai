from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pygame

from src.games.base_env import BaseAdversarialEnv


@dataclass
class PongConfig:
    width: int = 640
    height: int = 420
    paddle_h: int = 70
    paddle_w: int = 12
    ball_size: int = 12
    paddle_speed: float = 8.0
    ball_speed_x: float = 6.0
    ball_speed_y: float = 4.0
    max_steps: int = 1200
    fps: int = 60


class PongEnv(BaseAdversarialEnv):
    """Simplified Pong duel.

    Actions for each agent:
        0 stay, 1 move up, 2 move down
    """

    def __init__(self, config: PongConfig | None = None, render_mode: bool = False):
        self.config = config or PongConfig()
        self.render_mode = render_mode
        self.screen = None
        self.clock = None
        self.reset()

    def reset(self):
        c = self.config
        self.left_y = c.height / 2
        self.right_y = c.height / 2
        self.ball_x = c.width / 2
        self.ball_y = c.height / 2
        self.ball_vx = c.ball_speed_x
        self.ball_vy = c.ball_speed_y
        self.steps = 0
        return self.get_state_left(), self.get_state_right()

    def _move_paddle(self, y, action):
        if action == 1:
            y -= self.config.paddle_speed
        elif action == 2:
            y += self.config.paddle_speed
        half = self.config.paddle_h / 2
        return max(half, min(self.config.height - half, y))

    def step(self, action_1: int, action_2: int):
        c = self.config
        self.steps += 1
        self.left_y = self._move_paddle(self.left_y, action_1)
        self.right_y = self._move_paddle(self.right_y, action_2)
        self.ball_x += self.ball_vx
        self.ball_y += self.ball_vy

        reward_left = 0.01
        reward_right = 0.01
        done = False
        info = {"winner": None}

        if self.ball_y <= c.ball_size / 2 or self.ball_y >= c.height - c.ball_size / 2:
            self.ball_vy *= -1

        left_hit_x = 30 + c.paddle_w
        right_hit_x = c.width - 30 - c.paddle_w

        if self.ball_vx < 0 and self.ball_x <= left_hit_x:
            if abs(self.ball_y - self.left_y) <= c.paddle_h / 2:
                self.ball_vx *= -1
                reward_left += 2.0
            elif self.ball_x < 0:
                reward_left -= 10.0
                reward_right += 10.0
                info["winner"] = "right"
                done = True

        if self.ball_vx > 0 and self.ball_x >= right_hit_x:
            if abs(self.ball_y - self.right_y) <= c.paddle_h / 2:
                self.ball_vx *= -1
                reward_right += 2.0
            elif self.ball_x > c.width:
                reward_left += 10.0
                reward_right -= 10.0
                info["winner"] = "left"
                done = True

        if self.steps >= c.max_steps:
            done = True
            info["winner"] = "timeout"

        return self.get_state_left(), self.get_state_right(), reward_left, reward_right, done, info

    def get_state_left(self):
        c = self.config
        return np.array([
            self.ball_x / c.width,
            self.ball_y / c.height,
            self.ball_vx / c.ball_speed_x,
            self.ball_vy / c.ball_speed_y,
            self.left_y / c.height,
            self.right_y / c.height,
        ], dtype=np.float32)

    def get_state_right(self):
        s = self.get_state_left().copy()
        return s

    def render(self):
        if not self.render_mode:
            return
        pygame.init()
        c = self.config
        if self.screen is None:
            self.screen = pygame.display.set_mode((c.width, c.height))
            pygame.display.set_caption("Pong Duel")
            self.clock = pygame.time.Clock()
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.close()
                return
        self.screen.fill((20, 20, 20))
        pygame.draw.rect(self.screen, (240, 240, 240), pygame.Rect(30, self.left_y - c.paddle_h / 2, c.paddle_w, c.paddle_h))
        pygame.draw.rect(self.screen, (240, 240, 240), pygame.Rect(c.width - 30 - c.paddle_w, self.right_y - c.paddle_h / 2, c.paddle_w, c.paddle_h))
        pygame.draw.ellipse(self.screen, (240, 240, 240), pygame.Rect(self.ball_x - c.ball_size / 2, self.ball_y - c.ball_size / 2, c.ball_size, c.ball_size))
        pygame.display.flip()
        self.clock.tick(c.fps)

    def close(self):
        if self.screen is not None:
            pygame.quit()
            self.screen = None
            self.clock = None
