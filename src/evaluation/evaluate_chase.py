from __future__ import annotations

import os

from src.agents.dqn_agent import DQNAgent
from src.agents.random_agent import RandomAgent
from src.games.chase.chase_env import ChaseEnv


def evaluate(episodes: int = 100):
    model_path = "checkpoints/chase/predator_final.pth"
    if not os.path.exists(model_path):
        raise FileNotFoundError("Train first: python -m src.training.train_chase")

    env = ChaseEnv(render_mode=False)
    predator = DQNAgent(state_size=6, action_size=5)
    predator.load(model_path)
    evader = RandomAgent(action_size=5)

    caught_count = 0
    total_steps = 0
    total_reward = 0.0

    for _ in range(episodes):
        s1, s2 = env.reset()
        done = False
        info = {}
        while not done:
            a1 = predator.choose_action(s1, training=False)
            a2 = evader.choose_action(s2)
            s1, s2, r1, r2, done, info = env.step(a1, a2)
            total_reward += r1
            total_steps += 1
        caught_count += int(info.get("caught", False))

    print("Evaluation results")
    print(f"Episodes: {episodes}")
    print(f"Caught rate: {caught_count / episodes:.2%}")
    print(f"Average steps: {total_steps / episodes:.2f}")
    print(f"Average reward: {total_reward / episodes:.2f}")


if __name__ == "__main__":
    evaluate()
