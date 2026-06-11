import random


class RandomAgent:
    def __init__(self, action_size: int):
        self.action_size = action_size

    def choose_action(self, state):
        return random.randrange(self.action_size)
