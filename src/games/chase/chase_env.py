from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import pygame

from src.games.base_env import BaseAdversarialEnv


@dataclass
class ChaseConfig:
    grid_size: int = 8
    max_steps: int = 80
    cell_size: int = 60
    fps: int = 8


class ChaseEnv(BaseAdversarialEnv):
    """Predator vs Evader on a square grid.

    Agent 1: predator
    Agent 2: evader

    Actions:
        0 stay, 1 up, 2 down, 3 left, 4 right
    """

    ACTIONS = {
        0: (0, 0),
        1: (0, -1),
        2: (0, 1),
        3: (-1, 0),
        4: (1, 0),
    }

    def __init__(self, config: ChaseConfig | None = None, render_mode: bool = False, mode: str = "train_both"):
        """
        mode:
            - "train_both"   : 默认（原始行为）
            - "train_evader" : 只优化 evader reward（推荐你现在用）
            - "train_predator": 只优化 predator reward
            - "eval"         : 不训练
        """
        self.config = config or ChaseConfig()
        self.render_mode = render_mode
        self.mode = mode

        self.predator = (0, 0)
        self.evader = (0, 0)
        self.steps = 0
        self.screen = None
        self.clock = None

    def reset(self):
        self.steps = 0
        size = self.config.grid_size

        self.predator = (random.randrange(size), random.randrange(size))
        self.evader = (random.randrange(size), random.randrange(size))

        while self.evader == self.predator:
            self.evader = (random.randrange(size), random.randrange(size))

        return self.get_state_predator(), self.get_state_evader()

    def _move(self, pos, action):
        dx, dy = self.ACTIONS.get(action, (0, 0))
        x = max(0, min(self.config.grid_size - 1, pos[0] + dx))
        y = max(0, min(self.config.grid_size - 1, pos[1] + dy))
        return (x, y)

    @staticmethod
    def _manhattan(a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def step(self, action_1: int, action_2: int):
        old_distance = self._manhattan(self.predator, self.evader)

        self.predator = self._move(self.predator, action_1)
        self.evader = self._move(self.evader, action_2)

        self.steps += 1
        new_distance = self._manhattan(self.predator, self.evader)

        caught = self.predator == self.evader
        timeout = self.steps >= self.config.max_steps
        done = caught or timeout

        # =========================
        # 原始 reward 计算
        # =========================
        reward_predator = -0.01
        reward_evader = 0.10

        if new_distance < old_distance:
            reward_predator += 0.20
            reward_evader -= 0.20
        elif new_distance > old_distance:
            reward_predator -= 0.20
            reward_evader += 0.20

        if caught:
            reward_predator += 10.0
            reward_evader -= 10.0

        elif timeout:
            reward_predator -= 5.0
            reward_evader += 10.0

        # =========================
        # mode 控制（关键新增）
        # =========================
        if self.mode == "train_evader":
            reward_predator = reward_predator
            # evader 正常学习

        elif self.mode == "train_predator":
            reward_evader = 0.0  # freeze evader learning signal

        elif self.mode == "eval":
            reward_predator = 0.0
            reward_evader = 0.0

        info = {
            "caught": caught,
            "timeout": timeout,
            "distance": new_distance
        }

        return (
            self.get_state_predator(),
            self.get_state_evader(),
            reward_predator,
            reward_evader,
            done,
            info
        )

    def get_state_predator(self):
        px, py = self.predator
        ex, ey = self.evader
        size = self.config.grid_size - 1

        return np.array([
            px / size, py / size,
            ex / size, ey / size,
            (ex - px) / size,
            (ey - py) / size
        ], dtype=np.float32)

    def get_state_evader(self):
        ex, ey = self.evader
        px, py = self.predator
        size = self.config.grid_size - 1

        return np.array([
            ex / size, ey / size,
            px / size, py / size,
            (ex - px) / size,
            (ey - py) / size
        ], dtype=np.float32)

    def render(self):
        if not self.render_mode:
            return

        pygame.init()
        size_px = self.config.grid_size * self.config.cell_size

        if self.screen is None:
            self.screen = pygame.display.set_mode((size_px, size_px))
            pygame.display.set_caption("Predator vs Prey")
            self.clock = pygame.time.Clock()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.close()
                return

        self.screen.fill((245, 245, 245))

        for i in range(self.config.grid_size + 1):
            p = i * self.config.cell_size
            pygame.draw.line(self.screen, (210, 210, 210), (p, 0), (p, size_px))
            pygame.draw.line(self.screen, (210, 210, 210), (0, p), (size_px, p))

        self._draw_cell(self.predator, (220, 70, 70))
        self._draw_cell(self.evader, (70, 120, 220))

        pygame.display.flip()
        self.clock.tick(self.config.fps)

    def _draw_cell(self, pos, color):
        x, y = pos
        margin = 8

        rect = pygame.Rect(
            x * self.config.cell_size + margin,
            y * self.config.cell_size + margin,
            self.config.cell_size - 2 * margin,
            self.config.cell_size - 2 * margin,
        )

        pygame.draw.ellipse(self.screen, color, rect)

    def close(self):
        if self.screen is not None:
            pygame.quit()
            self.screen = None
            self.clock = None