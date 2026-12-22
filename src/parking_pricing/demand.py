from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

FEATURES = ["hour", "dow", "is_weekend", "is_event", "expected_los"]


def _slope(rows: pd.DataFrame, channel: str, fallback: float) -> float:
    """Conditional Poisson score, profiling out each time stratum's intercept."""
    price = rows["p_" + channel].to_numpy(dtype=float)
    count = rows["arr_" + channel].to_numpy(dtype=float)
    if len(price) < 10 or count.sum() == 0:
        return fallback
    group = (rows["hour"] + 24 * rows["is_weekend"]).to_numpy(dtype=int)
    if rows["is_event"].all():
        group = np.zeros_like(group)
    totals = np.bincount(group, weights=count)
    low, high = -0.4, -0.02
    for _ in range(32):
        mid = (low + high) / 2
        weight = np.exp(mid * price)
        expected = totals[group] * weight / np.bincount(group, weights=weight)[group]
        if (count - expected) @ price > 0:
            low = mid
        else:
            high = mid
    return (low + high) / 2


@dataclass
class Channel:
    level: HistGradientBoostingRegressor
    slopes: np.ndarray

    def forecast(self, data: pd.DataFrame, prices: np.ndarray) -> np.ndarray:
        event = data["is_event"].to_numpy(dtype=int)
        level = np.maximum(0, self.level.predict(data[FEATURES]))
        return level[:, None] * np.exp(self.slopes[event, None] * (prices - 10))


@dataclass
class DualChannelDemandModels:
    walk_model: Channel
    pre_model: Channel

    def predict_walk(self, df: pd.DataFrame) -> np.ndarray:
        return self.walk_model.forecast(df, df["p_walk"].to_numpy()[:, None])[:, 0]

    def predict_pre(self, df: pd.DataFrame) -> np.ndarray:
        return self.pre_model.forecast(df, df["p_pre"].to_numpy()[:, None])[:, 0]


def fit_demand_models(train_df: pd.DataFrame) -> DualChannelDemandModels:
    rows = train_df.loc[train_df["is_full"] == 0]
    if rows.empty:
        raise ValueError("No uncensored observations")

    def fit(channel: str) -> Channel:
        ordinary = _slope(rows.loc[rows["is_event"] == 0], channel, -0.1)
        event = _slope(rows.loc[rows["is_event"] == 1], channel, ordinary)
        slopes = np.array([ordinary, event])
        beta = slopes[rows["is_event"].to_numpy(dtype=int)]
        target = rows["arr_" + channel] * np.exp(-beta * (rows["p_" + channel] - 10))
        model = HistGradientBoostingRegressor(
            max_iter=100, max_depth=5, min_samples_leaf=10, learning_rate=0.06, random_state=42
        )
        model.fit(rows[FEATURES], target)
        return Channel(model, slopes)

    return DualChannelDemandModels(fit("walk"), fit("pre"))
