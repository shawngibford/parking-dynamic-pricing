import numpy as np
from parking_pricing.optimizer import solve_lp_shadow_prices


def test_shadow_prices_zero_when_unconstrained():
    avail = np.full(6, 500.0)
    demand = np.full(6, 5.0)
    rev = np.full(6, 20.0)
    los = np.full(6, 2.0)

    pi = solve_lp_shadow_prices(avail, demand, rev, los)
    assert pi.shape == (6,)
    assert np.allclose(pi, 0.0, atol=1e-6)


def test_shadow_prices_positive_under_scarcity():
    avail = np.array([2.0, 2.0, 2.0, 2.0])
    demand = np.array([10.0, 10.0, 10.0, 10.0])
    rev = np.array([25.0, 30.0, 35.0, 20.0])
    los = np.array([2.0, 2.0, 2.0, 2.0])

    pi = solve_lp_shadow_prices(avail, demand, rev, los)
    assert np.all(pi >= 0.0)
    assert pi.max() > 0.0