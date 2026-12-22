import numpy as np

from parking_pricing.config import PricingConfig
from parking_pricing.data import generate_dual_channel_data
from parking_pricing.demand import fit_demand_models
from parking_pricing.hmm import DemandFilter
from parking_pricing.simulate import prepare


def test_no_inventory_yields_no_demand_evidence():
    model = DemandFilter()
    predicted = model.posterior @ model.transition
    model.observe(0, 0, 30., 1.)
    np.testing.assert_allclose(model.posterior, predicted)


def test_sellout_is_censored():
    full, slack = DemandFilter(), DemandFilter()
    full.observe(10, 10, 20., .5)
    slack.observe(10, 20, 20., .5)
    assert full.posterior[2] > slack.posterior[2]
    np.testing.assert_allclose(full.posterior.sum(), 1.)


def test_price_conditioning_and_recovery():
    model = DemandFilter()
    for _ in range(12):
        model.observe(32, 60, 20., .75)
    assert model.gamma == 8.
    for _ in range(12):
        model.observe(32, 60, 32., .75)
    assert model.gamma == 3.


def test_filter_is_causal_and_resets():
    cfg = PricingConfig(capacity=60)
    data = generate_dual_channel_data(capacity=60)
    models = fit_demand_models(data.iloc[:1080])
    test = data.iloc[1080:1152].copy()
    run = prepare(test, models, cfg)
    result = run("hmm")
    assert result.equals(run("hmm"))
    test.loc[test.index[36:], "base_walk"] *= 10
    changed = prepare(test, models, cfg)("hmm")
    assert result.iloc[:36].equals(changed.iloc[:36])
    for col in ("high_probability", "gamma_osc", "p_walk", "p_pre"):
        assert result[col].iloc[36] == changed[col].iloc[36]


def test_horizon_matches_forward_prediction():
    filt = DemandFilter()
    filt.observe(40, 60, 20, .7)
    basis = filt.forecast_basis(24)
    p = filt.posterior.copy()
    for k in range(24):
        p = p @ filt.transition
        np.testing.assert_allclose(filt.posterior @ basis[:, k], p @ filt.scales)


def test_adjustment_keeps_gamma_fixed_and_uses_completed_admissions():
    cfg = PricingConfig(capacity=60)
    data = generate_dual_channel_data(capacity=60)
    train, test = data.iloc[:1080], data.iloc[1080:].copy()
    test["base_walk"] *= 1.5
    test["base_pre"] *= 1.5
    models = fit_demand_models(train)
    run = prepare(test, models, cfg)
    adjusted = run(1., adjust_demand=True)
    original = run(1.)
    assert adjusted.equals(run(1., adjust_demand=True))
    assert (adjusted.gamma_osc == 1).all()
    assert adjusted.demand_multiplier.between(.7, 1.4).all()
    assert not adjusted.displacement_cost.equals(original.displacement_cost)
    test.loc[test.index[36:], "base_walk"] *= 10
    shifted = prepare(test, models, cfg)(1., adjust_demand=True)
    assert adjusted.iloc[:36].equals(shifted.iloc[:36])
    for col in ("p_walk", "p_pre", "displacement_cost", "demand_multiplier"):
        assert shifted[col].iloc[36] == adjusted[col].iloc[36]


def test_neutral_filter_matches_unadjusted(monkeypatch):
    cfg = PricingConfig(capacity=60)
    data = generate_dual_channel_data(capacity=60)
    monkeypatch.setattr(DemandFilter, "scales", np.ones(3))
    run = prepare(data.iloc[1080:1152], fit_demand_models(data.iloc[:1080]), cfg)
    adjusted = run(3., adjust_demand=True)
    original = run(3.)
    for col in ("p_walk", "p_pre", "displacement_cost", "net_revenue"):
        np.testing.assert_allclose(adjusted[col], original[col])
