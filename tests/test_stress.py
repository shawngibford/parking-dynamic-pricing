import numpy as np
import pytest

from parking_pricing.data import generate_dual_channel_data
from parking_pricing.stress import event_calendar


@pytest.mark.parametrize("seed", [200, 213, 273])
def test_event_shift_preserves_matched_noise(seed):
    holdout = generate_dual_channel_data(seed=seed).iloc[1080:]
    count = int(holdout["is_event"].to_numpy().sum() // 6)
    same = event_calendar(holdout, seed, count)
    for col in ("is_event", "base_walk", "base_pre", "beta_walk", "beta_pre", "expected_los"):
        np.testing.assert_array_equal(same[col].to_numpy(), holdout[col].to_numpy())
    low = event_calendar(holdout, seed, 1)["is_event"].to_numpy()
    high = event_calendar(holdout, seed, 8)["is_event"].to_numpy()
    assert low.sum() == 6 and high.sum() == 48
    assert (low <= high).all()
