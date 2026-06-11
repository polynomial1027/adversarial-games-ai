from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import pygame

from src.games.base_env import BaseAdversarialEnv


@dataclass
class TankConfig:
    grid_w: int = 10
    grid_h: int = 10
    cell_size: int = 56
    max_steps: int = 120
    fps: int = 8


class TankEnv(BaseAdversarialEnv):
    """Mini tank battle on a grid.

    Actions:
        0 stay, 1 move forward, 2 turn left, 3 turn right, 4 shoot

    Directions:
        0 up, 1 right, 2 down, 3 left
    """

    DIRS = {
        0: (0, -1),
        1: (1, 0),
        2: (0, 1),
        3: (-1, 0),
    }

    def __init__(self, config: TankConfig | None = None, render_mode: bool = False):
        self.config = config or TankConfig()
        self.render_mode = render_mode
        self.screen = None
        self.clock = None
        self.walls = {(4, 2), (4, 3), (4, 4), (6, 6), (6, 7), (2, 6)}
        self.reset()

    def reset(self):
        self.steps = 0
        self.tank1 = (1, 1)
        self.tank2 = (self.config.grid_w - 2, self.config.grid_h - 2)
        self.dir1 = 1
        self.dir2 = 3
        self.bullet1 = None
        self.bullet2 = None
        return self.get_state_1(), self.get_state_2()

    def _inside(self, pos):
        x, y = pos
        return 0 <= x < self.config.grid_w and 0 <= y < self.config.grid_h

    def _blocked(self, pos):
        return (not self._inside(pos)) or pos in self.walls or pos == self.tank1 or pos == self.tank2

    def _move_forward(self, pos, direction):
        dx, dy = self.DIRS[direction]
        nxt = (pos[0] + dx, pos[1] + dy)
        if self._blocked(nxt):
            return pos, True
        return nxt, False

    def _spawn_bullet(self, pos, direction):
        dx, dy = self.DIRS[direction]
        start = (pos[0] + dx, pos[1] + dy)
        if not self._inside(start) or start in self.walls:
            return None
        return [start[0], start[1], direction]

    def _update_bullet(self, bullet, target):
        if bullet is None:
            return None, False
        dx, dy = self.DIRS[bullet[2]]
        bullet[0] += dx
        bullet[1] += dy
        pos = (bullet[0], bullet[1])
        if pos == target:
            return None, True
        if not self._inside(pos) or pos in self.walls:
            return None, False
        return bullet, False

    def step(self, action_1: int, action_2: int):
        self.steps += 1
        reward1 = -0.01
        reward2 = -0.01
        done = False
        info = {"winner": None}

        if action_1 == 2:
            self.dir1 = (self.dir1 - 1) % 4
        elif action_1 == 3:
            self.dir1 = (self.dir1 + 1) % 4
        elif action_1 == 1:
            self.tank1, hit_wall = self._move_forward(self.tank1, self.dir1)
            if hit_wall:
                reward1 -= 0.5
        elif action_1 == 4 and self.bullet1 is None:
            self.bullet1 = self._spawn_bullet(self.tank1, self.dir1)
            reward1 -= 0.05

        if action_2 == 2:
            self.dir2 = (self.dir2 - 1) % 4
        elif action_2 == 3:
            self.dir2 = (self.dir2 + 1) % 4
        elif action_2 == 1:
            self.tank2, hit_wall = self._move_forward(self.tank2, self.dir2)
            if hit_wall:
                reward2 -= 0.5
        elif action_2 == 4 and self.bullet2 is None:
            self.bullet2 = self._spawn_bullet(self.tank2, self.dir2)
            reward2 -= 0.05

        self.bullet1, hit2 = self._update_bullet(self.bullet1, self.tank2)
        self.bullet2, hit1 = self._update_bullet(self.bullet2, self.tank1)

        if hit2 and hit1:
            reward1 += 5.0
            reward2 += 5.0
            done = True
            info["winner"] = "draw"
        elif hit2:
            reward1 += 20.0
            reward2 -= 20.0
            done = True
            info["winner"] = "tank1"
        elif hit1:
            reward1 -= 20.0
            reward2 += 20.0
            done = True
            info["winner"] = "tank2"

        if self.steps >= self.config.max_steps:
            done = True
            info["winner"] = info["winner"] or "timeout"

        return self.get_state_1(), self.get_state_2(), reward1, reward2, done, info

    def _line_of_sight(self, a, b):
        if a[0] == b[0]:
            y1, y2 = sorted([a[1], b[1]])
            return all((a[0], y) not in self.walls for y in range(y1 + 1, y2))
        if a[1] == b[1]:
            x1, x2 = sorted([a[0], b[0]])
            return all((x, a[1]) not in self.walls for x in range(x1 + 1, x2))
        return False

    def _bullet_features(self, bullet):
        if bullet is None:
            return [-1.0, -1.0, -1.0]
        return [bullet[0] / (self.config.grid_w - 1), bullet[1] / (self.config.grid_h - 1), bullet[2] / 3]

    def _state(self, me, my_dir, enemy, enemy_dir, my_bullet, enemy_bullet):
        gw = self.config.grid_w - 1
        gh = self.config.grid_h - 1
        return np.array([
            me[0] / gw,
            me[1] / gh,
            my_dir / 3,
            enemy[0] / gw,
            enemy[1] / gh,
            enemy_dir / 3,
            (enemy[0] - me[0]) / gw,
            (enemy[1] - me[1]) / gh,
            1.0 if self._line_of_sight(me, enemy) else 0.0,
            *self._bullet_features(my_bullet),
            *self._bullet_features(enemy_bullet),
        ], dtype=np.float32)

    def get_state_1(self):
        return self._state(self.tank1, self.dir1, self.tank2, self.dir2, self.bullet1, self.bullet2)

    def get_state_2(self):
        return self._state(self.tank2, self.dir2, self.tank1, self.dir1, self.bullet2, self.bullet1)

    def render(self):
        if not self.render_mode:
            return
        pygame.init()
        c = self.config
        width = c.grid_w * c.cell_size
        height = c.grid_h * c.cell_size
        if self.screen is None:
            self.screen = pygame.display.set_mode((width, height))
            pygame.display.set_caption("Mini Tank Battle")
            self.clock = pygame.time.Clock()
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.close()
                return
        self.screen.fill((235, 235, 235))
        for x in range(c.grid_w):
            for y in range(c.grid_h):
                rect = pygame.Rect(x * c.cell_size, y * c.cell_size, c.cell_size, c.cell_size)
                pygame.draw.rect(self.screen, (200, 200, 200), rect, 1)
                if (x, y) in self.walls:
                    pygame.draw.rect(self.screen, (90, 90, 90), rect)
        self._draw_tank(self.tank1, self.dir1, (210, 70, 70))
        self._draw_tank(self.tank2, self.dir2, (70, 110, 210))
        self._draw_bullet(self.bullet1)
        self._draw_bullet(self.bullet2)
        pygame.display.flip()
        self.clock.tick(c.fps)

    def _draw_tank(self, pos, direction, color):
        c = self.config
        x, y = pos
        rect = pygame.Rect(x * c.cell_size + 8, y * c.cell_size + 8, c.cell_size - 16, c.cell_size - 16)
        pygame.draw.rect(self.screen, color, rect, border_radius=8)
        cx, cy = rect.center
        dx, dy = self.DIRS[direction]
        pygame.draw.line(self.screen, (20, 20, 20), (cx, cy), (cx + dx * 22, cy + dy * 22), 5)

    def _draw_bullet(self, bullet):
        if bullet is None:
            return
        c = self.config
        x, y, _ = bullet
        pygame.draw.circle(self.screen, (20, 20, 20), (int((x + 0.5) * c.cell_size), int((y + 0.5) * c.cell_size)), 7)

    def close(self):
        if self.screen is not None:
            pygame.quit()
            self.screen = None
            self.clock = None
