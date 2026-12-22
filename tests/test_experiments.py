"""Guard against benchmark drift and accidental reuse of evaluation data."""

from pathlib import Path

import pandas as pd
import pytest

from parking_pricing import benchmark_forecast as final
from parking_pricing.experiments import STUDIES, tables

ROOT = Path(__file__).resolve().parents[1] / "results"


def test_seed_ranges_do_not_overlap():
    seeds = [s for group in STUDIES.values() for s in group]
    assert len(set(seeds)) == len(seeds) == 500


def test_locked_gamma_selected_before_evaluation():
    reference = pd.read_csv(ROOT / "hmm/summary.csv")
    numeric = reference.loc[reference.policy.isin([str(g) for g in final.GRID])]
    for r in pd.read_csv(ROOT / "forecast/locked.csv").itertuples():
        prior = numeric.loc[numeric.capacity == r.capacity]
        if r.scenario != "Equal mix":
            prior = prior.loc[prior.scenario == r.scenario]
        mean = prior.groupby("policy").total_net_revenue.mean()
        assert float(mean.idxmax()) == r.gamma


def test_final_rejects_unmatched_trials():
    raw = pd.read_csv(ROOT / "forecast/trials.csv")
    with pytest.raises(ValueError, match="Incomplete"):
        final.validate(raw.iloc[:-1])
    raw.loc[0, "static_revenue"] += 1
    with pytest.raises(ValueError, match="Unmatched"):
        final.validate(raw)


def test_equal_mix_counts_each_seed_once():
    raw = pd.read_csv(ROOT / "forecast/trials.csv")
    paired = tables("forecast", raw)["paired"]
    for row in paired.loc[paired.scenario == "Equal mix"].itertuples():
        subset = raw.loc[(raw.capacity == row.capacity) & (raw.gamma == row.gamma)]
        means = subset.groupby(["seed", "forecast"]).total_net_revenue.mean().unstack()
        delta = means.adjusted - means.original
        assert len(delta) == 100
        assert row.delta == pytest.approx(delta.mean())
        assert row.high - row.delta == pytest.approx(1.98421695 * delta.sem())
