from __future__ import annotations

import csv
import os
import time

from tqdm import tqdm

from src.agents.dqn_agent import DQNAgent
from src.agents.random_agent import RandomAgent
from src.games.chase.chase_env import ChaseEnv


def train(episodes: int = 1000):
    os.makedirs("runs/chase", exist_ok=True)
    os.makedirs("checkpoints/chase", exist_ok=True)

    env = ChaseEnv(render_mode=False)
    predator = DQNAgent(state_size=6, action_size=5)
    predator.load("checkpoints/chase/predator_final.pth")

    # 冻结 predator
    predator.freeze()
    evader = DQNAgent(state_size=6, action_size=5)

    csv_path = "runs/chase/train_run.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["episode", "reward", "steps", "caught", "epsilon", "loss"])
        writer.writeheader()

        recent_rewards = []
        recent_steps = []
        recent_catches = []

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
                evader.remember(state_eva, action_eva, reward_eva, next_eva, done)
                loss = evader.train_step()
                if loss is not None:
                    last_loss = loss
                state_pred, state_eva = next_pred, next_eva
                total_reward += reward_eva
                steps += 1

            writer.writerow({
                "episode": ep,
                "reward": round(total_reward, 4),
                "steps": steps,
                "caught": int(info.get("caught", False)),
                "epsilon": round(evader.epsilon, 4),
                "loss": "" if last_loss is None else round(last_loss, 6),
            })

            recent_rewards.append(total_reward)
            recent_steps.append(steps)
            recent_catches.append(int(info.get("caught", False)))

            # ===== 每50轮做一次可视化 =====
            if ep % 50 == 0:
                run_demo(ep, predator, evader)

            if ep % 10 == 0:
                window = min(100, len(recent_rewards))

                avg_reward = sum(recent_rewards[-window:]) / window
                avg_steps = sum(recent_steps[-window:]) / window
                catch_rate = sum(recent_catches[-window:]) / window

                loss_str = "N/A" if last_loss is None else f"{last_loss:.4f}"

                print(
                    f"\nEpisode {ep:4d} | "
                    f"Reward={total_reward:6.2f} | "
                    f"Steps={steps:3d} | "
                    f"Caught={info.get('caught', False)} | "
                    f"AvgReward={avg_reward:7.2f} | "
                    f"AvgSteps={avg_steps:5.1f} | "
                    f"CatchRate={catch_rate*100:5.1f}% | "
                    f"Epsilon={evader.epsilon:.3f} | "
                    f"Loss={loss_str}"
                )

            if ep % 200 == 0:
                evader.save(f"checkpoints/chase/evader_ep_{ep}.pth")

    print("\n========== Training Summary ==========")
    print(f"Total Episodes : {episodes}")
    print(f"Average Reward : {sum(recent_rewards)/len(recent_rewards):.2f}")
    print(f"Average Steps  : {sum(recent_steps)/len(recent_steps):.2f}")
    print(f"Catch Rate     : {100*sum(recent_catches)/len(recent_catches):.2f}%")
    print("======================================")

    evader.save("checkpoints/chase/evader_final.pth")
    print(f"Training CSV saved to: {csv_path}")
    print("Final checkpoint saved to: checkpoints/chase/evader_final.pth")


def run_demo(ep, predator, evader):
    print(f"\n🎮 Rendering Episode {ep}")

    demo_env = ChaseEnv(render_mode=True)
    state_pred, state_eva = demo_env.reset()

    done = False
    while not done:
        action_pred = predator.choose_action(state_pred, training=False)
        action_eva = evader.choose_action(state_eva)

        state_pred, state_eva, _, _, done, info = demo_env.step(
            action_pred, action_eva
        )

        demo_env.render()
        time.sleep(0.1)

    demo_env.close()


if __name__ == "__main__":
    train()
