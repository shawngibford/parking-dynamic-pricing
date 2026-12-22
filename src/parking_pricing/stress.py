"""Matched holdout shifts. Run with python -m parking_pricing.stress."""

import numpy as np
import pandas as pd

from parking_pricing.baselines import simulate_static_dual_channel, tune_static
from parking_pricing.config import PricingConfig
from parking_pricing.data import generate_dual_channel_data
from parking_pricing.demand import fit_demand_models
from parking_pricing.simulate import prepare, replay_metrics, summarize_sweep

SEEDS = range(200, 300)
CAPS = (200, 60)
GAMMAS = (3.0, 8.0)
# Volume at $10, absolute log-demand slope, event days, LOS multiplier.
SHIFTS = {
    "Control": (1, 1, None, 1),
    "Demand -30%": (0.7, 1, None, 1),
    "Demand +30%": (1.3, 1, None, 1),
    "Sensitivity -30%": (1, 0.7, None, 1),
    "Sensitivity +30%": (1, 1.3, None, 1),
    "1 event day": (1, 1, 1, 1),
    "8 event days": (1, 1, 8, 1),
    "LOS -35%": (1, 1, None, 0.65),
    "LOS +35%": (1, 1, None, 1.35),
    "Combined slack": (0.7, 1.3, 1, 0.65),
    "Combined tight": (1.3, 0.7, 8, 1.35),
}


def event_calendar(test: pd.DataFrame, seed: int, count: int) -> pd.DataFrame:
    """Preserve original event days where possible and reuse pre-clipping noise."""
    rng = np.random.default_rng(seed)
    original = rng.choice(60, size=15, replace=False)
    noise = rng.normal(0, 2.5, 1440)[1080:]
    days = list(original[original >= 45])
    days.extend(d for d in rng.permutation(np.arange(45, 60)) if d not in days)
    df = test.copy()
    hour = df["hour"].to_numpy()
    event = np.isin(df["day_id"].to_numpy(), days[:count]) & (hour >= 17) & (hour <= 22)
    commute = np.where(
        df["is_weekend"] == 0,
        32 * np.exp(-0.5 * ((hour - 9) / 2.5) ** 2),
        15 * np.exp(-0.5 * ((hour - 14) / 3.5) ** 2),
    )
    total = np.maximum(2, 6 + commute + 52 * event + noise)
    share = np.where(event, 0.42, 0.25)
    df["is_event"] = event.astype(int)
    df["base_walk"] = total * (1 - share)
    df["base_pre"] = total * share
    df["beta_walk"] = np.where(event, -0.042, -0.095)
    df["beta_pre"] = np.where(event, -0.068, -0.135)
    df["expected_los"] = np.where(event, 3.5, 2.2)
    return df


def evaluate(
    seed: int,
    capacity: int,
    *,
    adaptive: bool = False,
    revenue_test: bool = False,
    forecast_test: bool = False,
) -> pd.DataFrame:
    cfg = PricingConfig(seed=seed, capacity=capacity)
    data = generate_dual_channel_data(60, capacity, seed)
    train, test = data.iloc[:1080], data.iloc[1080:]
    models = fit_demand_models(train)
    rates = tune_static(train, cfg)
    calendars = {None: test, 1: event_calendar(test, seed, 1), 8: event_calendar(test, seed, 8)}
    frames = []
    scenarios = dict(SHIFTS)
    if revenue_test or forecast_test:
        scenarios["Mid-run surge"] = (1, 1, None, 1)
    for label, (volume, slope, events, duration) in scenarios.items():
        shifted = calendars[events].copy()
        for channel in ("walk", "pre"):
            shifted["base_" + channel] *= volume
            shifted["beta_" + channel] *= slope
        shifted["expected_los"] *= duration
        if label == "Mid-run surge":
            for channel in ("walk", "pre"):
                shifted.loc[shifted.index[120:240], "base_" + channel] *= 1.5
        static = simulate_static_dual_channel(shifted, cfg, *rates)
        run = prepare(shifted, models, cfg)
        if forecast_test:
            rows = []
            for adjusted in (False, True):
                for gamma in cfg.gamma_grid:
                    replayed = run(gamma, adjust_demand=adjusted)
                    rows.append(
                        dict(
                            replay_metrics(replayed),
                            gamma=gamma,
                            forecast="adjusted" if adjusted else "original",
                        )
                    )
            res = pd.DataFrame(rows)
        elif revenue_test:
            rows = []
            for mode in (*cfg.gamma_grid, "adaptive", "hmm"):
                replayed = run(mode)
                penalties = replayed["gamma_osc"].to_numpy()
                row = dict(
                    replay_metrics(replayed),
                    policy=str(mode),
                    pct_gamma8=100 * np.mean(penalties == 8),
                    switches=np.count_nonzero(np.diff(penalties)),
                )
                if mode == "hmm" and label == "Mid-run surge":
                    probs = replayed["high_probability"].to_numpy()
                    for section, start in enumerate((0, 120, 240)):
                        row[f"high_{section}"] = np.mean(probs[start : start + 120] >= 0.8)
                rows.append(row)
            res = pd.DataFrame(rows)
        else:
            fixed = {g: run(g) for g in GAMMAS}
            res = summarize_sweep(fixed)
        if adaptive and not (revenue_test or forecast_test):
            dynamic = run("adaptive")
            history = dynamic["gamma_osc"].to_numpy()
            extra = pd.DataFrame([replay_metrics(dynamic)])
            res = pd.concat([res.drop(columns="gamma_osc"), extra], ignore_index=True)
            res["policy"] = ["fixed3", "fixed8", "adaptive"]
            res["pct_gamma8"] = [0.0, 100.0, 100 * np.mean(history == 8)]
            res["switches"] = [0, 0, np.count_nonzero(np.diff(history))]
        res["scenario"] = label
        res["capacity"] = capacity
        res["seed"] = seed
        res["event_days"] = int(shifted["is_event"].to_numpy().sum() // 6)
        res["static_walk"], res["static_pre"] = rates
        res["static_revenue"] = round(float(static["net_revenue"].to_numpy().sum()), 1)
        res["static_turn_aways"] = int(static["turn_aways"].to_numpy().sum())
        res["uplift"] = 100 * (res["total_net_revenue"] / res["static_revenue"] - 1)
        frames.append(res)
    return pd.concat(frames, ignore_index=True)


def aggregate(raw: pd.DataFrame) -> pd.DataFrame:
    from scipy.stats import t

    expected = {
        (seed, c, label, g) for seed in SEEDS for c in CAPS for label in SHIFTS for g in GAMMAS
    }
    keys = list(zip(raw.seed, raw.capacity, raw.scenario, raw.gamma_osc))
    if (
        len(keys) != len(expected)
        or set(keys) != expected
        or not np.isfinite(raw.drop(columns="scenario").to_numpy()).all()
    ):
        raise ValueError("Incomplete or nonfinite paired trials")
    rows = []
    factor = float(t.ppf(0.975, len(SEEDS) - 1)) / np.sqrt(len(SEEDS))
    for cap in CAPS:
        for label in SHIFTS:
            subset = raw.loc[(raw.capacity == cap) & (raw.scenario == label)]
            groups = [subset.loc[subset.gamma_osc == g].sort_values("seed") for g in GAMMAS]
            paired = [
                "seed",
                "event_days",
                "static_walk",
                "static_pre",
                "static_revenue",
                "static_turn_aways",
            ]
            if not np.array_equal(groups[0][paired].to_numpy(), groups[1][paired].to_numpy()):
                raise ValueError("Unmatched static comparator")
            delta = groups[0].uplift.to_numpy() - groups[1].uplift.to_numpy()
            for g, group in zip(GAMMAS, groups):
                u = group.uplift.to_numpy()
                row = dict(
                    capacity=cap,
                    scenario=label,
                    gamma=g,
                    n=len(u),
                    loss_pct=100 * np.mean(u < 0),
                    p05=np.quantile(u, 0.05),
                    worst5_mean=np.sort(u)[:5].mean(),
                    worst=u.min(),
                    gamma3_minus_8_pp=delta.mean(),
                    diff_low=delta.mean() - factor * delta.std(ddof=1),
                    diff_high=delta.mean() + factor * delta.std(ddof=1),
                )
                for col in (
                    "uplift",
                    "static_revenue",
                    "total_net_revenue",
                    "static_turn_aways",
                    "turn_aways",
                    "avg_signage_jump",
                    "avg_pre_jump",
                ):
                    values = group[col].to_numpy(dtype=float)
                    margin = factor * values.std(ddof=1)
                    row[col] = values.mean()
                    row[col + "_low"] = values.mean() - margin
                    row[col + "_high"] = values.mean() + margin
                rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    from parking_pricing.experiments import main

    main(["run", "stress"])
