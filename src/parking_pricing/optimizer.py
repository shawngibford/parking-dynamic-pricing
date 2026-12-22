import numpy as np
from scipy.optimize import linprog


def solve_lp_shadow_prices(
    avail_horizon: np.ndarray,
    fcst_demand: np.ndarray,
    fcst_rev_per_arr: np.ndarray,
    fcst_los: np.ndarray,
) -> np.ndarray:
    """Return non-negative stall-hour dual prices pi[tau] for a rolling horizon."""
    horizon = len(avail_horizon)
    if horizon == 0:
        return np.array([], dtype=float)

    objective = -np.asarray(fcst_rev_per_arr, dtype=float)
    incidence = np.zeros((horizon, horizon), dtype=float)

    for k in range(horizon):
        los_k = max(1, round(float(fcst_los[k])))
        end_k = min(horizon, k + los_k)
        incidence[k:end_k, k] = 1.0

    if np.all(incidence @ np.maximum(fcst_demand, 0) <= avail_horizon):
        return np.zeros(horizon)

    bounds = [(0.0, max(0.0, float(fcst_demand[k]))) for k in range(horizon)]
    result = linprog(
        objective,
        A_ub=incidence,
        b_ub=np.maximum(0.0, np.asarray(avail_horizon, dtype=float)),
        bounds=bounds,
        method="highs",
    )

    if result.success and result.ineqlin is not None and result.ineqlin.marginals is not None:
        return np.maximum(0.0, -result.ineqlin.marginals)
    return np.zeros(horizon, dtype=float)