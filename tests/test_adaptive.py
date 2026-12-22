import numpy as np

from parking_pricing.adaptive import AdaptiveGamma
from parking_pricing.config import PricingConfig
from parking_pricing.data import generate_dual_channel_data
from parking_pricing.demand import fit_demand_models
from parking_pricing.simulate import prepare


def test_switch_boundaries_and_memory():
    controller = AdaptiveGamma(100)
    for _ in range(23):
        assert controller.observe(65) == 3
    assert controller.observe(65) == 8
    for _ in range(23):
        assert controller.observe(50) == 8
    assert controller.observe(50) == 3
    for _ in range(24):
        assert controller.observe(60) == 3


def test_adaptive_uses_only_completed_hours():
    cfg = PricingConfig(capacity=60)
    data = generate_dual_channel_data(capacity=60)
    models = fit_demand_models(data.iloc[:1080])
    test = data.iloc[1080:1176].copy()
    test["base_walk"] = np.repeat([1000., 0.], 48)
    test["base_pre"] = 0.
    run = prepare(test, models, cfg)
    res = run("adaptive")
    assert run("adaptive").equals(res)
    assert np.array_equal(res.gamma_osc.iloc[:24], np.full(24, 3.))
    assert res.gamma_osc.iloc[24] == 8 and res.gamma_osc.iloc[-1] == 3
    check = AdaptiveGamma(cfg.capacity)
    for i in range(1, len(res)):
        occupied = round(res.occ_ratio.iloc[i-1] * cfg.capacity)
        assert res.gamma_osc.iloc[i] == check.observe(occupied)
    test.loc[test.index[30:], "base_walk"] = 0.
    changed = prepare(test, models, cfg)("adaptive")
    assert res.iloc[:30].equals(changed.iloc[:30])
    assert res.gamma_osc.iloc[30] == changed.gamma_osc.iloc[30]
