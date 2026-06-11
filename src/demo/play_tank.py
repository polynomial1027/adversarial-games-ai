from src.agents.random_agent import RandomAgent
from src.games.tank.tank_env import TankEnv


def main():
    env = TankEnv(render_mode=True)
    tank1 = RandomAgent(action_size=5)
    tank2 = RandomAgent(action_size=5)

    try:
        while True:
            s1, s2 = env.reset()
            done = False
            while not done:
                a1 = tank1.choose_action(s1)
                a2 = tank2.choose_action(s2)
                s1, s2, r1, r2, done, info = env.step(a1, a2)
                env.render()
    finally:
        env.close()


if __name__ == "__main__":
    main()
