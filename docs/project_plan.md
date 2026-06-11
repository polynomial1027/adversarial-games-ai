# Project Plan

## Phase 1: Foundation

- Create shared `BaseAdversarialEnv` interface.
- Add `RandomAgent`.
- Add basic DQN implementation.
- Create runnable demos for all three games.

## Phase 2: Chase Game

- Finish Chase environment.
- Train DQN predator against random evader.
- Add heuristic evader.
- Compare random, heuristic, and DQN policies.

## Phase 3: Pong Duel

- Finish Pong mechanics.
- Train one paddle against random paddle.
- Add simple ball-following heuristic.
- Train DQN paddle against heuristic paddle.

## Phase 4: Mini Tank Battle

- Finish tank movement, turning, shooting, bullet collision, and walls.
- Train one tank against random tank.
- Add line-of-sight heuristic.
- Experiment with DQN self-play.

## Phase 5: Results

- Save training curves.
- Save checkpoints.
- Add screenshots or GIFs.
- Improve README.
