from functools import lru_cache
from typing import Literal

import numpy as np
import pandas as pd

from parking_pricing.adaptive import AdaptiveGamma
from parking_pricing.hmm import DemandFilter
from parking_pricing.baselines import replay
from parking_pricing.config import PricingConfig
from parking_pricing.data import generate_dual_channel_data
from parking_pricing.demand import DualChannelDemandModels, fit_demand_models
from parking_pricing.optimizer import solve_lp_shadow_prices
from parking_pricing.plots import plot_pareto_frontier


def switching_cost(delta: np.ndarray, gamma: float, pressure: float) -> np.ndarray:
    """Resist increases in slack periods and decreases under pressure."""
    return gamma * np.abs(delta) * np.where(delta > 0, 1.2 - pressure, 0.5 + pressure)


def prepare(data: pd.DataFrame, models: DualChannelDemandModels, cfg: PricingConfig):
    """Share batched demand curves and exact LP states across the sweep."""
    grid = np.asarray(cfg.grid())
    los = data["expected_los"].to_numpy(dtype=float)
    lag = np.maximum(1, np.rint(los).astype(int))
    dw = models.walk_model.forecast(data, grid)
    dp = models.pre_model.forecast(data, grid)
    mw = los[:, None] * grid - cfg.cost_walk
    mp = los[:, None] * grid - cfg.cost_pre
    rw, rp = dw * mw, dp * mp
    t_idx = np.arange(len(data))
    demand = dw[t_idx, rw.argmax(axis=1)] + dp[t_idx, rp.argmax(axis=1)]
    revenue = (rw.max(axis=1) + rp.max(axis=1)) / np.maximum(demand, 1e-10)

    basis = DemandFilter.forecast_basis(cfg.horizon_hours)

    @lru_cache(maxsize=4096)
    def displacement(t: int, available: tuple[int, ...], state: tuple[float, ...]) -> tuple[float, float]:
        # Future admissions only. The controller prices current admissions directly.
        future = slice(t + 1, t + 1 + len(available))
        if lag[t] == 1 or not available:
            return 0.0, 0.0
        projected = demand[future]
        if state:
            projected = projected * (np.asarray(state) @ basis[:, 1:len(available)+1])
        # Slack even if every forecast arrival enters implies a zero dual.
        overlap = min(lag[t] - 1, len(available))
        if all(projected[:k+1].sum() < available[k] for k in range(overlap)):
            return 0.0, 0.0
        dual = solve_lp_shadow_prices(
            np.asarray(available), projected, revenue[future], lag[future]
        )
        return float(dual[0]), float(dual[:lag[t] - 1].sum())

    def run(gamma: float | Literal["adaptive", "hmm"], *, adjust_demand: bool = False) -> pd.DataFrame:
        if adjust_demand and isinstance(gamma, str):
            raise ValueError("Forecast adjustment requires a fixed numeric gamma")
        controller = AdaptiveGamma(cfg.capacity) if gamma == "adaptive" else None
        hmm = DemandFilter() if gamma == "hmm" or adjust_demand else None
        previous_free = cfg.capacity
        expected = 0.
        occupancy = np.zeros(len(data))
        posterior = np.zeros(len(data))
        multipliers = np.ones(len(data))
        penalties = np.empty(len(data))
        prev_w = float(grid[np.argmin(abs(grid - 12))])
        prev_p = float(grid[np.argmin(abs(grid - 10.5))])

        def policy(t: int, free: int, exits: np.ndarray) -> tuple[float, float, float, float]:
            nonlocal prev_w, prev_p, previous_free, expected
            if hmm is not None:
                if t:
                    closing_free = free - int(exits[t])
                    occupancy[t-1] = 1 - closing_free / cfg.capacity
                    load = float(occupancy[max(0, t-24):t].mean())
                    hmm.observe(previous_free - closing_free, previous_free, expected, load)
                penalty = float(gamma) if adjust_demand else hmm.gamma
                posterior[t] = hmm.posterior[2]
                previous_free = free
            elif controller is None:
                penalty = float(gamma)
            elif t == 0:
                penalty = controller.gamma
            else:
                # Undo this hour's departures to recover the previous closing count.
                penalty = controller.observe(cfg.capacity - free + int(exits[t]))
            penalties[t] = penalty
            end = min(len(data), t + cfg.horizon_hours)
            avail = free + np.cumsum(exits[t + 1:end])
            state = ()
            if adjust_demand and hmm is not None:
                state = tuple(hmm.posterior.tolist())
                multipliers[t] = hmm.posterior @ basis[:, 0]
            scale = multipliers[t]
            pi, cost = displacement(t, tuple(avail.tolist()), state)
            load = 1 + (scale * demand[t] - free) / cfg.capacity
            pressure = min(1.0, max(0.0, (load - cfg.scarcity_start) / (1 - cfg.scarcity_start))) ** 2
            risk = pressure * lag[t]
            iw = np.flatnonzero(abs(grid - prev_w) <= cfg.max_step_walk)
            ip = np.flatnonzero(abs(grid - prev_p) <= cfg.max_step_pre)
            ap = np.minimum(scale * dp[t, ip], free)
            aw = np.minimum(scale * dw[t, iw, None], free - ap)
            score = (
                aw * (mw[t, iw, None] - cost - risk * cfg.scarcity_walk)
                + ap * (mp[t, ip] - cost - risk * cfg.scarcity_pre)
                - switching_cost(grid[iw, None] - prev_w, penalty, pressure)
                - switching_cost(grid[ip] - prev_p, penalty, pressure)
            )
            i, j = np.unravel_index(score.argmax(), score.shape)
            hold = score[np.searchsorted(grid[iw], prev_w), np.searchsorted(grid[ip], prev_p)]
            if score[i, j] > hold + cfg.deadband:
                prev_w, prev_p = float(grid[iw[i]]), float(grid[ip[j]])
            if hmm is not None:
                # The emission mean is the unadjusted forecast at the posted rates.
                expected = float(dw[t, np.searchsorted(grid, prev_w)] + dp[t, np.searchsorted(grid, prev_p)])
            return prev_w, prev_p, pi, cost

        result = replay(data, cfg, policy)
        result["gamma_osc"] = penalties
        if hmm is not None:
            result["high_probability"] = posterior
        if adjust_demand:
            result["demand_multiplier"] = multipliers
        return result

    return run


def simulate_lp_dual_channel(
    data: pd.DataFrame, models: DualChannelDemandModels, cfg: PricingConfig, gamma_osc: float | Literal["adaptive", "hmm"] = 8.0,
    *, adjust_demand: bool = False,
) -> pd.DataFrame:
    return prepare(data, models, cfg)(gamma_osc, adjust_demand=adjust_demand)


def replay_metrics(res: pd.DataFrame) -> dict[str, float]:
    return {
        "total_net_revenue": round(float(res["net_revenue"].to_numpy().sum()), 1),
        "avg_signage_jump": float(np.abs(np.diff(res["p_walk"].to_numpy())).mean()),
        "avg_pre_jump": float(np.abs(np.diff(res["p_pre"].to_numpy())).mean()),
        "turn_aways": int(res["turn_aways"].to_numpy().sum()),
    }


def summarize_sweep(runs: dict[float, pd.DataFrame]) -> pd.DataFrame:
    return pd.DataFrame([{"gamma_osc": g, **replay_metrics(res)} for g, res in runs.items()])


def run_pareto_sweep(cfg: PricingConfig | None = None) -> pd.DataFrame:
    cfg = cfg or PricingConfig()
    df = generate_dual_channel_data(n_days=60, capacity=cfg.capacity, seed=cfg.seed)
    run = prepare(df.iloc[1080:], fit_demand_models(df.iloc[:1080]), cfg)
    return summarize_sweep({g: run(g) for g in cfg.gamma_grid})


if __name__ == "__main__":
    summary = run_pareto_sweep()
    print(summary.to_string(index=False))
    plot_pareto_frontier(summary)
