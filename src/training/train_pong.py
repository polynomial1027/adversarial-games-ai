"""Placeholder training script for Pong.

Next step: train one DQN paddle against a heuristic or random paddle.
"""

from src.games.pong.pong_env import PongEnv
from src.agents.random_agent import RandomAgent


def main():
    env = PongEnv(render_mode=False)
    left = RandomAgent(action_size=3)
    right = RandomAgent(action_size=3)
    s1, s2 = env.reset()
    done = False
    total_left = 0
    total_right = 0
    while not done:
        s1, s2, r1, r2, done, info = env.step(left.choose_action(s1), right.choose_action(s2))
        total_left += r1
        total_right += r2
    print("Pong smoke test finished:", info, total_left, total_right)


if __name__ == "__main__":
    main()
