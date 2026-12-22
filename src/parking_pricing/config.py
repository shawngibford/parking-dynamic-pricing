from dataclasses import dataclass


@dataclass(frozen=True)
class PricingConfig:
    capacity: int = 200
    horizon_hours: int = 24
    cost_walk: float = 0.80
    cost_pre: float = 2.60
    min_price: float = 5.0
    max_price: float = 32.0
    max_step_walk: float = 5.0
    gamma_grid: tuple[float, ...] = (0.0, 1.0, 3.0, 8.0, 20.0, 50.0, 120.0)
    seed: int = 42
    max_step_pre: float = 3.0
    deadband: float = 2.0
    scarcity_start: float = 0.85
    scarcity_walk: float = 2.0
    scarcity_pre: float = 3.0

    def grid(self) -> tuple[float, ...]:
        return tuple(self.min_price + i for i in range(int(self.max_price - self.min_price) + 1))
