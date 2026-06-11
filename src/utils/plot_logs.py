from __future__ import annotations

import argparse
import os

import matplotlib.pyplot as plt
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, help="Path to training CSV")
    parser.add_argument("--out", required=True, help="Output image path")
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    plt.figure(figsize=(10, 5))
    plt.plot(df["episode"], df["reward"], label="episode reward")
    if len(df) >= 20:
        plt.plot(df["episode"], df["reward"].rolling(20).mean(), label="20-episode moving average")
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.title("Training Reward")
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.out, dpi=150)
    print(f"Plot saved to: {args.out}")


if __name__ == "__main__":
    main()
