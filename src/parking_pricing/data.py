import numpy as np
import pandas as pd


def generate_dual_channel_data(
    n_days: int = 60,
    capacity: int = 200,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    hours = n_days * 24
    idx = pd.date_range("2026-01-01", periods=hours, freq="h")
    df = pd.DataFrame({"timestamp": idx})
    df["hour"] = df["timestamp"].dt.hour
    df["dow"] = df["timestamp"].dt.day_of_week
    df["is_weekend"] = (df["dow"] >= 5).astype(int)
    df["day_id"] = np.arange(hours) // 24

    event_days = rng.choice(n_days, size=max(1, int(n_days * 0.25)), replace=False)
    df["is_event"] = (df["day_id"].isin(event_days) & df["hour"].between(17, 22)).astype(int)

    commute_wave = np.where(
        df["is_weekend"] == 0,
        32 * np.exp(-0.5 * ((df["hour"] - 9) / 2.5) ** 2),
        15 * np.exp(-0.5 * ((df["hour"] - 14) / 3.5) ** 2),
    )
    event_wave = 52 * df["is_event"]
    total_base = np.clip(6 + commute_wave + event_wave + rng.normal(0, 2.5, hours), 2, None)

    pre_share = np.where(df["is_event"] == 1, 0.42, 0.25)
    df["base_walk"] = total_base * (1.0 - pre_share)
    df["base_pre"] = total_base * pre_share

    p_walk_hist = (
        8.0
        + 3.5 * ((df["hour"].between(8, 17)) & (df["is_weekend"] == 0))
        + 12.0 * df["is_event"]
    )
    df["p_walk"] = np.clip(np.round(p_walk_hist + rng.normal(0, 2.5, hours)), 4, 34)
    df["p_pre"] = np.clip(np.round(df["p_walk"] - 1.5 + rng.normal(0, 2.0, hours)), 4, 34)

    df["beta_walk"] = np.where(df["is_event"] == 1, -0.042, -0.095)
    df["beta_pre"] = np.where(df["is_event"] == 1, -0.068, -0.135)
    df["expected_los"] = np.where(df["is_event"] == 1, 3.5, 2.2)

    lam_walk = df["base_walk"] * np.exp(df["beta_walk"] * (df["p_walk"] - 10.0))
    lam_pre = df["base_pre"] * np.exp(df["beta_pre"] * (df["p_pre"] - 10.0))
    arr_walk_unc = rng.poisson(np.clip(lam_walk, 0.1, 120))
    arr_pre_unc = rng.poisson(np.clip(lam_pre, 0.1, 80))

    occ = np.zeros(hours)
    arr_walk = np.zeros(hours)
    arr_pre = np.zeros(hours)
    active_exits = np.zeros(hours + 10)

    for t in range(hours):
        cur_occ = max(0.0, (occ[t - 1] if t > 0 else 0.0) - active_exits[t])
        avail = max(0.0, capacity - cur_occ)
        a_pre = min(arr_pre_unc[t], avail)
        a_walk = min(arr_walk_unc[t], avail - a_pre)
        arr_pre[t], arr_walk[t] = a_pre, a_walk
        occ[t] = cur_occ + a_pre + a_walk
        lag = int(np.round(np.clip(rng.normal(df["expected_los"].iloc[t], 0.7), 1, 6)))
        active_exits[t + lag] += a_pre + a_walk

    df["arr_walk"] = arr_walk
    df["arr_pre"] = arr_pre
    df["occupancy"] = occ
    df["occ_ratio"] = occ / capacity
    df["is_full"] = (occ >= capacity * 0.96).astype(int)
    return df