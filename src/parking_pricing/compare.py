from pathlib import Path
from time import perf_counter
from typing import cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from parking_pricing.baselines import simulate_static_dual_channel, tune_static
from parking_pricing.config import PricingConfig
from parking_pricing.data import generate_dual_channel_data
from parking_pricing.demand import fit_demand_models
from parking_pricing.plots import plot_comparison as plot_comparison
from parking_pricing.simulate import prepare, summarize_sweep


def _series_stat(res: pd.DataFrame, col: str, agg: str) -> float:
    vals = cast(NDArray[np.float64], res[col].to_numpy(dtype=float))
    if agg == "sum":
        return float(vals.sum())
    if agg == "mean":
        return float(vals.mean())
    if agg == "max":
        return float(vals.max())
    raise ValueError(f"Unsupported aggregation: {agg}")


def summarize_run(name: str, res: pd.DataFrame) -> dict[str, float | int | str]:
    p_walk_diff = np.abs(np.diff(cast(NDArray[np.float64], res["p_walk"].to_numpy(dtype=float))))
    p_pre_diff = np.abs(np.diff(cast(NDArray[np.float64], res["p_pre"].to_numpy(dtype=float))))
    return {
        "policy": name,
        "a_walk": int(_series_stat(res, "a_walk", "sum")),
        "a_pre": int(_series_stat(res, "a_pre", "sum")),
        "net_revenue": round(_series_stat(res, "net_revenue", "sum"), 1),
        "turn_aways": int(round(_series_stat(res, "turn_aways", "sum"))),
        "mean_occ": round(_series_stat(res, "occ_ratio", "mean"), 3),
        "max_occ": round(_series_stat(res, "occ_ratio", "max"), 3),
        "avg_walk_jump": round(float(p_walk_diff.mean()), 2),
        "avg_pre_jump": round(float(p_pre_diff.mean()), 2),
        "max_pi": round(_series_stat(res, "shadow_pi", "max"), 2),
    }


def main(capacity: int = 200, gamma_osc: float = 8.0) -> None:
    cfg = PricingConfig(capacity=capacity)
    df = generate_dual_channel_data(n_days=60, capacity=capacity, seed=cfg.seed)
    train, test = df.iloc[:1080], df.iloc[1080:]
    models = fit_demand_models(train)
    rates = tune_static(train, cfg)
    static = simulate_static_dual_channel(test, cfg)
    tuned = simulate_static_dual_channel(test, cfg, *rates)
    start = perf_counter()
    run = prepare(test, models, cfg)
    dynamic = run(gamma_osc)
    elapsed = perf_counter() - start
    runs = {g: dynamic if g == gamma_osc else run(g) for g in cfg.gamma_grid}
    sweep = summarize_sweep(runs)
    print(
        f"{capacity} stalls · dynamic {elapsed:.3f}s · sweep including preparation {perf_counter() - start:.3f}s"
    )
    results = {"static": static, "tuned": tuned, "dynamic": dynamic}
    summary = pd.DataFrame([summarize_run(k, v) for k, v in results.items()])
    print(summary.to_string(index=False))
    print(sweep.to_string(index=False))
    out = Path("runs") / "demo" / str(capacity)
    plot_comparison(
        static, dynamic, sweep, str(out), tuned, f"{capacity} stalls · γ = {gamma_osc:g}"
    )
    summary.to_csv(out / "summary.csv", index=False)
    sweep.to_csv(out / "sweep.csv", index=False)
    for label, result in results.items():
        prices = result[["p_walk", "p_pre"]].to_numpy(dtype=float)
        print(
            label,
            "walk/pre min, Q1, median, Q3, max",
            np.quantile(prices, [0, 0.25, 0.5, 0.75, 1], axis=0).T,
        )
        result.to_csv(out / f"{label}.csv", index=False)


if __name__ == "__main__":
    main()
    main(60)
