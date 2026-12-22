from dataclasses import replace

import numpy as np
import pytest

from parking_pricing.baselines import simulate_static_dual_channel, tune_static
from parking_pricing.config import PricingConfig
from parking_pricing.data import generate_dual_channel_data
from parking_pricing.demand import fit_demand_models
from parking_pricing.simulate import prepare, switching_cost


@pytest.mark.parametrize("capacity", [60, 200])
def test_holdout(capacity):
    cfg = PricingConfig(capacity=capacity)
    data = generate_dual_channel_data(capacity=capacity)
    train, test = data.iloc[:1080], data.iloc[1080:]
    models = fit_demand_models(train)
    for model in (models.walk_model, models.pre_model):
        assert (np.diff(model.forecast(test, np.array([22, 28, 32]))) < 0).all()
    run = prepare(test, models, cfg)
    result = run(8)
    run(0)
    assert run(8).equals(result)
    assert result.occ_ratio.between(0, 1).all()
    assert np.abs(np.diff(result.p_walk)).max() <= cfg.max_step_walk
    assert np.abs(np.diff(result.p_pre)).max() <= cfg.max_step_pre
    assert (result.displacement_cost >= result.shadow_pi).all()
    assert (result.shadow_pi.max() > 0) == (capacity == 60)
    for pair in [(12, 10.5), tune_static(train, cfg)]:
        static = simulate_static_dual_channel(test, cfg, *pair)
        assert result.net_revenue.sum() > static.net_revenue.sum()
    held = prepare(test, models, replace(cfg, deadband=1e9))(0)
    fixed = simulate_static_dual_channel(test, cfg, 12, 10)
    for col in ("net_revenue", "turn_aways", "a_pre", "a_walk", "occ_ratio"):
        assert held[col].equals(fixed[col])


def test_directional_inertia():
    delta = np.array([-1, 1])
    slack = switching_cost(delta, 8, 0)
    tight = switching_cost(delta, 8, 1)
    assert slack[0] < slack[1]
    assert tight[0] > tight[1]
