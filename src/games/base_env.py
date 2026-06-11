from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Tuple


class BaseAdversarialEnv(ABC):
    """Shared interface for two-agent adversarial environments."""

    @abstractmethod
    def reset(self) -> Tuple[Any, Any]:
        """Return initial states for agent_1 and agent_2."""
        raise NotImplementedError

    @abstractmethod
    def step(self, action_1: int, action_2: int):
        """Run one environment step.

        Returns:
            next_state_1, next_state_2, reward_1, reward_2, done, info
        """
        raise NotImplementedError

    @abstractmethod
    def render(self) -> None:
        """Render current environment state."""
        raise NotImplementedError

    @abstractmethod
    def close(self) -> None:
        """Close render resources if needed."""
        raise NotImplementedError
