"""Evaluate adaptive pricing and fixed baselines on matched held-out seeds."""

import numpy as np
import pandas as pd

from parking_pricing.stress import CAPS, SHIFTS

SEEDS = range(300, 400)
POLICIES = ("fixed3", "fixed8", "adaptive")


def aggregate(raw: pd.DataFrame) -> pd.DataFrame:
    from scipy.stats import t

    expected = {(s, c, label, p) for s in SEEDS for c in CAPS for label in SHIFTS for p in POLICIES}
    keys = list(zip(raw.seed, raw.capacity, raw.scenario, raw.policy))
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError("Missing or duplicate trials")
    if not np.isfinite(raw.drop(columns=["scenario", "policy"]).to_numpy()).all():
        raise ValueError("Nonfinite trial")
    factor = float(t.ppf(0.975, len(SEEDS) - 1)) / np.sqrt(len(SEEDS))
    rows = []
    baseline = [
        "seed",
        "event_days",
        "static_walk",
        "static_pre",
        "static_revenue",
        "static_turn_aways",
    ]
    metrics = [
        "uplift",
        "total_net_revenue",
        "static_revenue",
        "static_turn_aways",
        "turn_aways",
        "avg_signage_jump",
        "avg_pre_jump",
        "pct_gamma8",
        "switches",
    ]
    for capacity in CAPS:
        for label in SHIFTS:
            sample = raw.loc[(raw.capacity == capacity) & (raw.scenario == label)]
            groups = {p: sample.loc[sample.policy == p].sort_values("seed") for p in POLICIES}
            for name, group in groups.items():
                if not np.array_equal(
                    group[baseline].to_numpy(), groups["fixed3"][baseline].to_numpy()
                ):
                    raise ValueError("Policies used different static benchmarks")
                u = group.uplift.to_numpy()
                row = dict(
                    capacity=capacity,
                    scenario=label,
                    policy=name,
                    n=len(u),
                    win_pct=100 * np.mean(u > 0),
                    loss_pct=100 * np.mean(u < 0),
                    p05=np.quantile(u, 0.05),
                    worst5_mean=np.sort(u)[:5].mean(),
                    worst=u.min(),
                    ever_high_pct=100 * np.mean(group.pct_gamma8.to_numpy() > 0),
                )
                columns = {col: group[col].to_numpy(dtype=float) for col in metrics}
                for fixed in ("fixed3", "fixed8"):
                    delta = u - groups[fixed].uplift.to_numpy()
                    columns[f"vs_{fixed}_pp"] = delta
                    row[f"beat_{fixed}_pct"] = 100 * np.mean(delta > 0)
                    row[f"tie_{fixed}_pct"] = 100 * np.mean(delta == 0)
                for col, values in columns.items():
                    margin = factor * values.std(ddof=1)
                    row[col] = values.mean()
                    row[col + "_low"] = values.mean() - margin
                    row[col + "_high"] = values.mean() + margin
                rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    from parking_pricing.experiments import main

    main(["run", "adaptive"])
