"""Placeholder training script for Tank Battle.

Next step: train one DQN tank against a random or heuristic tank.
"""

from src.games.tank.tank_env import TankEnv
from src.agents.random_agent import RandomAgent


def main():
    env = TankEnv(render_mode=False)
    tank1 = RandomAgent(action_size=5)
    tank2 = RandomAgent(action_size=5)
    s1, s2 = env.reset()
    done = False
    total_1 = 0
    total_2 = 0
    while not done:
        s1, s2, r1, r2, done, info = env.step(tank1.choose_action(s1), tank2.choose_action(s2))
        total_1 += r1
        total_2 += r2
    print("Tank smoke test finished:", info, total_1, total_2)


if __name__ == "__main__":
    main()
