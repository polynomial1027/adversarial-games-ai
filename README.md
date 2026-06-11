# Adversarial Games AI

A multi-agent reinforcement learning project with three adversarial mini-games:

1. **Predator vs Prey** - grid-based chase-and-escape game.
2. **Pong Duel** - two paddle agents compete in a simplified Pong game.
3. **Mini Tank Battle** - two tank agents move, turn, and shoot in a grid arena.

The project is designed for GitHub collaboration. It starts with random and heuristic agents, then gradually adds DQN training and self-play.

---

## Project Goals

- Build three simple adversarial game environments.
- Use a shared environment interface across all games.
- Train agents with DQN.
- Compare random, heuristic, and trained agents.
- Save checkpoints, training logs, plots, and gameplay demos.

---

## Recommended Development Order

```text
1. Chase game
2. Pong game
3. Tank battle
4. DQN training
5. Self-play
6. Evaluation and visualization
```

---

## Project Structure

```text
adversarial-games-ai/
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── agents/
│   │   ├── dqn_agent.py
│   │   ├── heuristic_agent.py
│   │   ├── random_agent.py
│   │   └── replay_buffer.py
│   ├── games/
│   │   ├── base_env.py
│   │   ├── chase/
│   │   ├── pong/
│   │   └── tank/
│   ├── training/
│   ├── evaluation/
│   ├── demo/
│   └── utils/
├── checkpoints/
├── runs/
├── results/
└── docs/
```

---

## Installation

Create a conda environment:

```bash
conda create -n adversarial-games python=3.10 -y
conda activate adversarial-games
pip install -r requirements.txt
```

---

## Quick Start

Run random demos:

```bash
python -m src.demo.play_chase
python -m src.demo.play_pong
python -m src.demo.play_tank
```

Train Chase DQN:

```bash
python -m src.training.train_chase
```

Plot Chase training results:

```bash
python -m src.utils.plot_logs --csv runs/chase/train_chase.csv --out results/chase/train_chase.png
```

Evaluate Chase model:

```bash
python -m src.evaluation.evaluate_chase
```

---

## Collaboration Workflow

Use this branch structure:

```text
main                 stable version
dev                  integration branch
feature/chase-game   chase environment
feature/pong-game    pong environment
feature/tank-game    tank environment
feature/dqn-agent    DQN implementation
feature/demo-render  pygame demos
feature/readme-docs  documentation
```

Typical workflow:

```bash
git checkout dev
git pull

git checkout -b feature/chase-game
# edit code
git add .
git commit -m "add chase environment"
git push --set-upstream origin feature/chase-game
```

Then open a Pull Request on GitHub from `feature/chase-game` into `dev`.

---

## Current Status

- [x] Project scaffold
- [x] Shared environment interface
- [x] Random agents
- [x] Basic Chase environment
- [x] Basic Pong environment
- [x] Basic Tank environment
- [x] DQN agent template
- [x] Chase training script
- [ ] Full Pong training
- [ ] Full Tank training
- [ ] Self-play training
- [ ] GIF/video export

---

## License

MIT License. See `LICENSE`.
