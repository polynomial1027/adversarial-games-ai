import random


class ChasePredatorHeuristic:
    """Moves toward the evader in the Chase game."""

    def choose_action(self, state):
        predator_x, predator_y, evader_x, evader_y, dx, dy = state
        if abs(dx) > abs(dy):
            return 4 if dx > 0 else 3
        if dy != 0:
            return 2 if dy > 0 else 1
        return 0


class ChaseEvaderHeuristic:
    """Moves away from the predator in the Chase game."""

    def choose_action(self, state):
        evader_x, evader_y, predator_x, predator_y, dx, dy = state
        if abs(dx) > abs(dy):
            return 4 if dx > 0 else 3
        if dy != 0:
            return 2 if dy > 0 else 1
        return random.randrange(5)
