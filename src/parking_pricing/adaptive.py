"""Causal two-state switching penalty for hourly pricing."""
from collections import deque


class AdaptiveGamma:
    """One instance per garage replay. Observe once per completed hour."""

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.history: deque[int] = deque(maxlen=24)
        self.gamma = 3.0

    def observe(self, occupied: int) -> float:
        """Return the next hour's penalty from end-of-hour occupied stalls."""
        if not 0 <= occupied <= self.capacity:
            raise ValueError("invalid occupancy")
        self.history.append(occupied)
        if len(self.history) == 24:
            load = sum(self.history) / (24 * self.capacity)
            if load >= .65:
                self.gamma = 8.0
            elif load <= .50:
                self.gamma = 3.0
        return self.gamma
