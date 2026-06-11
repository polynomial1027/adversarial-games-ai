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
    """Greedy evader: moves away from predator."""

    ACTIONS = {
        0: (0, 0),
        1: (0, -1),
        2: (0, 1),
        3: (-1, 0),
        4: (1, 0),
    }

    def choose_action(self, state):
        ex, ey, px, py, _, _ = state

        best_action = 0
        best_dist = -1

        for a, (dx, dy) in self.ACTIONS.items():
            nx = ex + dx
            ny = ey + dy

            dist = abs(nx - px) + abs(ny - py)

            if dist > best_dist:
                best_dist = dist
                best_action = a

        return best_action
