from src.agents.random_agent import RandomAgent
from src.games.chase.chase_env import ChaseEnv


def main():
    env = ChaseEnv(render_mode=True)
    predator = RandomAgent(action_size=5)
    evader = RandomAgent(action_size=5)

    try:
        while True:
            s1, s2 = env.reset()
            done = False
            while not done:
                a1 = predator.choose_action(s1)
                a2 = evader.choose_action(s2)
                s1, s2, r1, r2, done, info = env.step(a1, a2)
                env.render()
    finally:
        env.close()


if __name__ == "__main__":
    main()
