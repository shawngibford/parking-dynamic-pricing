"""Online three-state Poisson filter with price-conditioned arrival forecasts."""
import numpy as np
from scipy.special import gammainc


class DemandFilter:
    # Fixed hypotheses and persistence, specified before the evaluation.
    scales = np.array([0.70, 1.0, 1.40])
    transition = np.array([[.98, .019, .001], [.005, .99, .005], [.001, .019, .98]])

    def __init__(self) -> None:
        self.posterior = np.array([.05, .90, .05])
        self.gamma = 3.

    @classmethod
    def forecast_basis(cls, horizon: int) -> np.ndarray:
        """Columns give expected multipliers 1..horizon steps after an observation."""
        basis = np.empty((len(cls.scales), horizon))
        column = cls.scales
        for k in range(horizon):
            column = cls.transition @ column
            basis[:, k] = column
        return basis

    def observe(self, admitted: int, available: int, forecast: float, load: float) -> float:
        """Closing admissions are right-censored when every available stall sells."""
        prior = self.posterior @ self.transition
        means = max(1e-8, forecast) * self.scales
        if available == 0:
            weights = prior
        elif admitted == available:
            weights = prior * gammainc(admitted, means)
        else:
            loglik = admitted * np.log(means) - means
            weights = prior * np.exp(loglik - loglik.max())
        self.posterior = weights / weights.sum() if weights.sum() else prior
        if self.posterior[2] >= .80 and load >= .50:
            self.gamma = 8.
        elif self.posterior[2] <= .40 or load <= .35:
            self.gamma = 3.
        return self.gamma
