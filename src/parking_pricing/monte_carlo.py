"""Matched 100-seed validation. Run with python -m parking_pricing.monte_carlo."""

import numpy as np
import pandas as pd

from parking_pricing.baselines import simulate_static_dual_channel, tune_static
from parking_pricing.config import PricingConfig
from parking_pricing.data import generate_dual_channel_data
from parking_pricing.demand import fit_demand_models
from parking_pricing.simulate import prepare, summarize_sweep

SEEDS = range(100, 200)
CAPACITIES = (200, 60)


def evaluate(seed: int, capacity: int) -> pd.DataFrame:
    cfg = PricingConfig(capacity=capacity, seed=seed)
    data = generate_dual_channel_data(n_days=60, capacity=capacity, seed=seed)
    train, test = data.iloc[:1080], data.iloc[1080:]
    rates = tune_static(train, cfg)
    baseline = simulate_static_dual_channel(test, cfg, *rates)
    run = prepare(test, fit_demand_models(train), cfg)
    result = summarize_sweep({g: run(g) for g in cfg.gamma_grid})
    result["seed"] = seed
    result["capacity"] = capacity
    result["static_walk"], result["static_pre"] = rates
    result["static_revenue"] = round(float(baseline["net_revenue"].to_numpy().sum()), 1)
    result["static_turn_aways"] = int(baseline["turn_aways"].to_numpy().sum())
    result["gain"] = result["total_net_revenue"] - result["static_revenue"]
    result["uplift_pct"] = 100 * result["gain"] / result["static_revenue"]
    return result


def aggregate(raw: pd.DataFrame) -> pd.DataFrame:
    from scipy.stats import t

    grid = PricingConfig().gamma_grid
    expected = {(c, s, g) for c in CAPACITIES for s in SEEDS for g in grid}
    keys = list(zip(raw["capacity"], raw["seed"], raw["gamma_osc"]))
    if len(keys) != len(expected) or set(keys) != expected or not np.isfinite(raw.to_numpy()).all():
        raise ValueError("Missing, duplicated or nonfinite trial")
    rows = []
    n = len(SEEDS)
    critical = float(t.ppf(0.975, n - 1))
    for cap in CAPACITIES:
        best = -np.inf
        candidates = []
        for gamma in grid:
            group = raw.loc[(raw.capacity == cap) & (raw.gamma_osc == gamma)]
            wins = int((group.gain > 0).sum())
            p = wins / n
            z = 1.959964
            center = (p + z * z / (2 * n)) / (1 + z * z / n)
            half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
            row = dict(
                capacity=cap,
                gamma=gamma,
                seeds=n,
                win_pct=100 * p,
                win_low=100 * max(0, center - half),
                win_high=100 * min(1, center + half),
            )
            for name in (
                "static_revenue",
                "total_net_revenue",
                "gain",
                "uplift_pct",
                "static_turn_aways",
                "turn_aways",
                "avg_signage_jump",
                "avg_pre_jump",
            ):
                values = group[name].to_numpy(dtype=float)
                mean = float(values.mean())
                margin = critical * values.std(ddof=1) / np.sqrt(n)
                row[name] = mean
                row[name + "_low"] = mean - margin
                row[name + "_high"] = mean + margin
            candidates.append(row)
        for row in sorted(
            candidates, key=lambda r: (r["avg_signage_jump"], -r["total_net_revenue"])
        ):
            row["dynamic_frontier"] = row["total_net_revenue"] > best
            best = max(best, row["total_net_revenue"])
            row["frontier_with_static"] = row["dynamic_frontier"] and row["gain"] > 0
        rows.extend(candidates)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    from parking_pricing.experiments import main

    main(["run", "monte_carlo"])
