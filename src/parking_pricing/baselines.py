from collections.abc import Callable

import numpy as np
import pandas as pd

from parking_pricing.config import PricingConfig

Policy = Callable[[int, int, np.ndarray], tuple[float, float, float, float]]


def replay(data: pd.DataFrame, cfg: PricingConfig, policy: Policy) -> pd.DataFrame:
    """Pre-book priority. Bill fractional hours, release stalls at rounded LOS."""
    los = data["expected_los"].to_numpy(dtype=float)
    lag = np.maximum(1, np.rint(los).astype(int))
    exits = np.zeros(len(data) + lag.max(initial=1) + cfg.horizon_hours, dtype=int)
    base = data[["base_walk", "base_pre"]].to_numpy(dtype=float)
    beta = data[["beta_walk", "beta_pre"]].to_numpy(dtype=float)
    history = np.empty((len(data), 9))
    free = cfg.capacity
    for t, duration in enumerate(los):
        free += int(exits[t])
        walk, pre, pi, displacement = policy(t, free, exits)
        dw, dp = np.rint(base[t] * np.exp(beta[t] * (np.array([walk, pre]) - 10))).astype(int)
        ap = min(dp, free)
        aw = min(dw, free - ap)
        free -= int(ap + aw)
        exits[t + lag[t]] += ap + aw
        net = aw * (walk * duration - cfg.cost_walk) + ap * (pre * duration - cfg.cost_pre)
        history[t] = walk, pre, pi, 1 - free / cfg.capacity, net, dw + dp - aw - ap, aw, ap, displacement
    result = pd.DataFrame(history, columns=[
        "p_walk", "p_pre", "shadow_pi", "occ_ratio", "net_revenue", "turn_aways", "a_walk", "a_pre", "displacement_cost"
    ])
    result.insert(0, "timestamp", data["timestamp"].to_numpy())
    return result


def simulate_static_dual_channel(
    data: pd.DataFrame, cfg: PricingConfig, p_walk_static: float = 12.0, p_pre_static: float = 10.5
) -> pd.DataFrame:
    return replay(data, cfg, lambda *_: (p_walk_static, p_pre_static, 0.0, 0.0))


def tune_static(train: pd.DataFrame, cfg: PricingConfig) -> tuple[float, float]:
    """Vectorized exhaustive training replay using synthetic counterfactuals."""
    grid = np.asarray(cfg.grid())
    walk, pre = grid[:, None], grid[None, :]
    los = train["expected_los"].to_numpy(dtype=float)
    lag = np.maximum(1, np.rint(los).astype(int))
    net = np.zeros((grid.size, grid.size))
    exits = np.zeros((lag.max() + 1, *net.shape))
    free = np.full_like(net, cfg.capacity)

    def demand(channel: str) -> np.ndarray:
        base = train["base_" + channel].to_numpy()[:, None]
        beta = train["beta_" + channel].to_numpy()[:, None]
        return np.rint(base * np.exp(beta * (grid - 10)))

    dw, dp = demand("walk"), demand("pre")
    for t, duration in enumerate(los):
        free += exits[t % len(exits)]
        exits[t % len(exits)].fill(0)
        ap = np.minimum(dp[t], free)
        aw = np.minimum(dw[t, :, None], free - ap)
        free -= ap + aw
        exits[(t + lag[t]) % len(exits)] += ap + aw
        net += aw * (walk * duration - cfg.cost_walk) + ap * (pre * duration - cfg.cost_pre)
    i, j = np.unravel_index(net.argmax(), net.shape)
    return float(grid[i]), float(grid[j])
