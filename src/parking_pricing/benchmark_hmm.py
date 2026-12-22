"""Revenue screen on independent matched synthetic trials."""

import numpy as np
import pandas as pd
from scipy.stats import t

from parking_pricing.config import PricingConfig
from parking_pricing.stress import CAPS, SHIFTS

SEEDS = range(400, 500)
MODES = [str(g) for g in PricingConfig().gamma_grid] + ["adaptive", "hmm"]
LABELS = [*SHIFTS, "Mid-run surge"]


def summarize(raw: pd.DataFrame) -> pd.DataFrame:
    keys = list(zip(raw.seed, raw.capacity, raw.scenario, raw.policy))
    expected = {
        (s, c, label, mode) for s in SEEDS for c in CAPS for label in LABELS for mode in MODES
    }
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError("Incomplete or duplicated paired simulations")
    metrics = [
        "total_net_revenue",
        "uplift",
        "turn_aways",
        "avg_signage_jump",
        "avg_pre_jump",
        "switches",
        "pct_gamma8",
        "static_revenue",
        "static_turn_aways",
    ]
    if not np.isfinite(raw[metrics].to_numpy()).all():
        raise ValueError("Nonfinite outcomes")
    factor = float(t.ppf(0.975, len(SEEDS) - 1)) / np.sqrt(len(SEEDS))
    rows = []
    for cap in CAPS:
        reference = "0.0" if cap == 200 else "1.0"  # Prior control winners, seeds 100–199.
        for label in LABELS:
            sample = raw.loc[(raw.capacity == cap) & (raw.scenario == label)]
            groups = {mode: sample.loc[sample.policy == mode].sort_values("seed") for mode in MODES}
            match = [
                "seed",
                "static_walk",
                "static_pre",
                "static_revenue",
                "static_turn_aways",
                "event_days",
            ]
            for mode, group in groups.items():
                if not np.array_equal(group[match].to_numpy(), groups[reference][match].to_numpy()):
                    raise ValueError("Static baselines differ")
                u = group.uplift.to_numpy()
                row = dict(
                    capacity=cap,
                    scenario=label,
                    policy=mode,
                    n=len(u),
                    reference=reference,
                    win_pct=100 * np.mean(u > 0),
                    p05=np.quantile(u, 0.05),
                    worst5_mean=np.sort(u)[:5].mean(),
                )
                values = {col: group[col].to_numpy(dtype=float) for col in metrics}
                values["gain"] = values["total_net_revenue"] - values["static_revenue"]
                for key, other in [
                    ("prior", reference),
                    ("fixed3", "3.0"),
                    ("fixed8", "8.0"),
                    ("occupancy", "adaptive"),
                ]:
                    diff = values["total_net_revenue"] - groups[other].total_net_revenue.to_numpy()
                    values["vs_" + key] = diff
                    row["beat_" + key] = 100 * np.mean(diff > 0)
                for key, vals in values.items():
                    margin = factor * vals.std(ddof=1)
                    row[key] = vals.mean()
                    row[key + "_low"] = vals.mean() - margin
                    row[key + "_high"] = vals.mean() + margin
                rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    from parking_pricing.experiments import main

    main(["run", "hmm"])
