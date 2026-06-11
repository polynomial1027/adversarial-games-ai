from __future__ import annotations

import csv
import os

from tqdm import tqdm

from src.agents.dqn_agent import DQNAgent
from src.agents.random_agent import RandomAgent
from src.games.chase.chase_env import ChaseEnv


def train(episodes: int = 1000):
    os.makedirs("runs/chase", exist_ok=True)
    os.makedirs("checkpoints/chase", exist_ok=True)

    env = ChaseEnv(render_mode=False)
    predator = DQNAgent(state_size=6, action_size=5)
    evader = RandomAgent(action_size=5)

    csv_path = "runs/chase/train_chase.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["episode", "reward", "steps", "caught", "epsilon", "loss"])
        writer.writeheader()

        for ep in tqdm(range(1, episodes + 1), desc="Training Chase Predator"):
            state_pred, state_eva = env.reset()
            done = False
            total_reward = 0.0
            last_loss = None
            info = {}
            steps = 0

            while not done:
                action_pred = predator.choose_action(state_pred, training=True)
                action_eva = evader.choose_action(state_eva)
                next_pred, next_eva, reward_pred, reward_eva, done, info = env.step(action_pred, action_eva)
                predator.remember(state_pred, action_pred, reward_pred, next_pred, done)
                loss = predator.train_step()
                if loss is not None:
                    last_loss = loss
                state_pred, state_eva = next_pred, next_eva
                total_reward += reward_pred
                steps += 1

            writer.writerow({
                "episode": ep,
                "reward": round(total_reward, 4),
                "steps": steps,
                "caught": int(info.get("caught", False)),
                "epsilon": round(predator.epsilon, 4),
                "loss": "" if last_loss is None else round(last_loss, 6),
            })

            if ep % 200 == 0:
                predator.save(f"checkpoints/chase/predator_ep_{ep}.pth")

    predator.save("checkpoints/chase/predator_final.pth")
    print(f"Training CSV saved to: {csv_path}")
    print("Final checkpoint saved to: checkpoints/chase/predator_final.pth")


if __name__ == "__main__":
    train()
