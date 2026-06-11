from src.agents.random_agent import RandomAgent
from src.games.pong.pong_env import PongEnv


def main():
    env = PongEnv(render_mode=True)
    left = RandomAgent(action_size=3)
    right = RandomAgent(action_size=3)

    try:
        while True:
            s1, s2 = env.reset()
            done = False
            while not done:
                a1 = left.choose_action(s1)
                a2 = right.choose_action(s2)
                s1, s2, r1, r2, done, info = env.step(a1, a2)
                env.render()
    finally:
        env.close()


if __name__ == "__main__":
    main()
