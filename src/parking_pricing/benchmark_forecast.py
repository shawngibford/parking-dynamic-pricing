"""Final paired forecast experiment. Run from the project root."""

import numpy as np
import pandas as pd
from scipy.stats import t

from parking_pricing.config import PricingConfig
from parking_pricing.stress import CAPS, SHIFTS

SEEDS = range(500, 600)
LABELS = [*SHIFTS, "Mid-run surge"]
GRID = PricingConfig().gamma_grid
METHODS = ("original", "adjusted")


def interval(x: np.ndarray) -> tuple[float, float, float]:
    mean = float(x.mean())
    half = float(t.ppf(0.975, len(x) - 1)) * x.std(ddof=1) / np.sqrt(len(x))
    return mean, mean - half, mean + half


def metrics(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    change = a - b
    mean, lo, hi = interval(change)
    pct = 100 * change / b
    return dict(
        original=b.mean(),
        adjusted=a.mean(),
        delta=mean,
        low=lo,
        high=hi,
        relative_pct=pct.mean(),
        win_pct=100 * np.mean(change > 0),
        loss_pct=100 * np.mean(change < 0),
        worst5_pct=np.sort(pct)[:5].mean(),
    )


def validate(raw: pd.DataFrame) -> None:
    expected = {
        (s, c, label, g, m)
        for s in SEEDS
        for c in CAPS
        for label in LABELS
        for g in GRID
        for m in METHODS
    }
    keys = list(zip(raw.seed, raw.capacity, raw.scenario, raw.gamma, raw.forecast))
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError("Incomplete or duplicate trials")
    if not np.isfinite(raw.drop(columns=["forecast", "scenario"]).to_numpy()).all():
        raise ValueError("Nonfinite trial")
    match = ["static_revenue", "static_turn_aways", "static_walk", "static_pre", "event_days"]
    if (raw.groupby(["seed", "capacity", "scenario"])[match].nunique().to_numpy() != 1).any():
        raise ValueError("Unmatched test cases")


def tables(raw: pd.DataFrame, choices: pd.DataFrame) -> dict[str, pd.DataFrame]:
    validate(raw)
    locked = {(r.capacity, r.scenario): r.gamma for r in choices.itertuples()}
    sensitivity = []
    for cap in CAPS:
        fixed = locked[cap, "Equal mix"]
        sub = raw.loc[(raw.capacity == cap) & (raw.gamma == fixed)]
        for case, labels in [
            ("All", LABELS),
            ("Excluding combined tight", [label for label in LABELS if label != "Combined tight"]),
            ("Control", ["Control"]),
            ("Combined tight", ["Combined tight"]),
            ("Mid-run surge", ["Mid-run surge"]),
        ]:
            sample = sub.loc[sub.scenario.isin(labels)]
            means = sample.groupby(["seed", "forecast"]).total_net_revenue.mean().unstack()
            sensitivity.append(
                dict(
                    capacity=cap,
                    gamma=fixed,
                    case=case,
                    **metrics(means["adjusted"].to_numpy(), means["original"].to_numpy()),
                )
            )

    outcomes, pairs, comparisons = [], [], []
    for cap in CAPS:
        for label in [*LABELS, "Equal mix"]:
            block = raw.loc[raw.capacity == cap]
            if label == "Equal mix":
                # Preserve within-seed dependence between the 12 matched scenarios.
                block = block.groupby(["seed", "gamma", "forecast"], as_index=False).mean(
                    numeric_only=True
                )
            else:
                block = block.loc[block.scenario == label]
            revenue = {}
            for (method, gamma), group in block.groupby(["forecast", "gamma"]):
                group = group.sort_values("seed")
                values = group.total_net_revenue.to_numpy()
                revenue[method, gamma] = values
                uplift = 100 * (values / group.static_revenue.to_numpy() - 1)
                mean, lo, hi = interval(uplift)
                outcomes.append(
                    dict(
                        capacity=cap,
                        scenario=label,
                        forecast=method,
                        gamma=gamma,
                        revenue=values.mean(),
                        static=group.static_revenue.mean(),
                        uplift_pct=mean,
                        uplift_low=lo,
                        uplift_high=hi,
                        win_pct=100 * np.mean(uplift > 0),
                        p05=np.quantile(uplift, 0.05),
                        worst5_pct=np.sort(uplift)[:5].mean(),
                        turn_aways=group.turn_aways.mean(),
                        static_turn_aways=group.static_turn_aways.mean(),
                        walk_jump=group.avg_signage_jump.mean(),
                        pre_jump=group.avg_pre_jump.mean(),
                    )
                )
            for g in GRID:
                pairs.append(
                    dict(
                        capacity=cap,
                        scenario=label,
                        gamma=g,
                        **metrics(revenue["adjusted", g], revenue["original", g]),
                    )
                )
            fixed = locked[cap, label]
            best = {m: max(GRID, key=lambda g: revenue[m, g].mean()) for m in METHODS}
            # Leave one seed out when choosing gamma for each method.
            picks = {}
            for m in METHODS:
                scores = np.stack([revenue[m, g] for g in GRID])
                indices = (scores.sum(axis=1, keepdims=True) - scores).argmax(axis=0)
                picks[m] = scores[indices, np.arange(len(SEEDS))]
            comparisons.append(
                dict(
                    capacity=cap,
                    scenario=label,
                    locked_gamma=fixed,
                    **metrics(revenue["adjusted", fixed], revenue["original", fixed]),
                    original_best_gamma=best["original"],
                    adjusted_best_gamma=best["adjusted"],
                    original_best=revenue["original", best["original"]].mean(),
                    adjusted_best=revenue["adjusted", best["adjusted"]].mean(),
                    loo_delta=(picks["adjusted"] - picks["original"]).mean(),
                )
            )
    return {
        "summary": pd.DataFrame(outcomes),
        "paired": pd.DataFrame(pairs),
        "comparison": pd.DataFrame(comparisons),
        "sensitivity": pd.DataFrame(sensitivity),
    }


if __name__ == "__main__":
    from parking_pricing.experiments import main

    main(["run", "forecast"])
