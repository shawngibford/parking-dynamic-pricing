# From a demand estimate to a posted rate

[Overview](../README.md) · [Evidence](../results/README.md) · [Interview brief](interview.md)

The system uses **two-stage forecast-and-optimize**. Stage one predicts demand. Stage two solves a deterministic capacity problem and chooses a pair of rates. Both channels share a garage and the same hourly clock.

```mermaid
flowchart TD
    A[Historical admissions and rates] --> B[Channel demand and price response]
    B --> C[Hourly demand curves]
    H[Optional HMM update] --> C
    C --> D[Rolling capacity LP]
    E[Free stalls and scheduled exits] --> D
    D -->|Future stall values| F[Joint price search]
    C --> F
    F --> G[Drive-up and pre-book rates]
    G --> I[Observed admissions]
    I -->|Completed hour| H
```

## 1. Estimate demand at candidate prices

[Training data](../src/parking_pricing/data.py) include hourly arrivals, posted prices, event flags and stays. Historical arrivals are capacity-limited. At 96% occupancy or above, admissions may substantially understate demand, so [the estimator](../src/parking_pricing/demand.py) excludes those hours.

For channel $c$, candidate rate $p$ and reference rate 10 dollars per hour, the fitted curve is

$$
\widehat D_c(t,p) = f_c(x_t)\exp\left[\beta_{c,e(t)}(p-10)\right].
$$

- Conditional Poisson estimation fits a log-demand slope within hour and weekend strata. Event hours are pooled separately. Slopes are bounded between −0.40 and −0.02 per dollar. Sparse event fits fall back to the ordinary slope.
- Histogram gradient boosting estimates demand normalized to the reference price. Inputs include hour, day of week, weekend, event and expected length of stay.
- A negative slope keeps predicted volume declining beyond historical prices. Extrapolation assumes a constant proportional response per dollar. The training design does not establish a causal effect of price.

### Optional online adjustment

The [three-state filter](../src/parking_pricing/hmm.py) uses volume multipliers of 0.70, 1.00 and 1.40. After each completed hour it compares admissions with the original forecast at the actual posted rates. The likelihood uses a Poisson count if space remained and a Poisson upper tail if arrivals filled all available stalls. With no inventory, only the transition prior updates.

Let $q_{t-1}$ be the previous posterior, $A$ the transition matrix and $m$ the multiplier vector. The expected multiplier for the current decision and each future hour is

$$
s_{t+h} = q_{t-1} A^{h+1} m, \qquad h=0,\ldots,23.
$$

The [controller](../src/parking_pricing/simulate.py) scales both demand curves and future LP volumes. It retains the original price slopes. The unadjusted curve supplies the next likelihood to avoid applying the multiplier twice.

## 2. Estimate the cost of tying up a stall

The [linear program](../src/parking_pricing/optimizer.py) looks at future hours in a rolling window. It uses forecast arrivals at each channel’s unconstrained revenue-maximizing price and a volume-weighted net margin. A column of $B$ identifies the hours a future arrival would occupy. $b$ accounts for current occupants and scheduled departures.

$$
\max_x r^\top x \quad \text{subject to} \quad Bx \le b,\quad 0 \le x \le \widehat D.
$$

The dual value of an hourly capacity constraint estimates the incremental revenue from one more stall in that hour. Suppose a four-hour customer pays 12 dollars per hour by drive-up. After the 80-cent fee the receipt is 47.20 dollars. If the three overlapping future hours have illustrative shadow values of 4, 9 and 6 dollars, the margin after displacement is 28.20 dollars before other pricing penalties.

Current capacity is enforced directly in the joint price search. Future displacement is the sum of overlapping duals, truncated at the end of the horizon. This is an approximation to a sequential inventory problem. It does not optimize an entire stochastic price path.

## 3. Apply operating constraints

| Rule | Implementation |
|---|---|
| Prices | Whole dollars from 5 to 32 per hour |
| Maximum hourly step | 5 dollars drive-up, 3 dollars pre-book |
| Channel fees | 0.80 dollars drive-up, 2.60 dollars pre-book per admission |
| Scarcity | Quadratic above 85% projected load, capped at full load and scaled by rounded stay |
| Switching | γ times the absolute rate change, with direction-dependent weights |
| Hold threshold | A new price pair must improve the penalized score by more than 2 dollars |

Even γ = 0 keeps the step limits and hold threshold. Increasing γ generally reduces price movement. Short-lived increases in demand can then pass before the rate catches up.

![Normal-demand trade-off between revenue and drive-up rate movements](figures/frontier.png)

[Pricing configuration](../src/parking_pricing/config.py) · [Static tuning and shared replay](../src/parking_pricing/baselines.py)

## 4. Score realized revenue

Both policies start empty. Each hour, vehicles depart, the controller sets prices and pre-book demand receives first access to free stalls. The simulator bills fractional expected hours and releases stalls after rounded stays. The full receipt is attributed to the admission hour. Switching penalties, risk premiums and shadow prices affect decisions only.

The synthetic training generator samples arrivals and exit lags. Evaluation uses rounded price-dependent demand and rounded expected stays. Tuned static searches every fixed grid pair on training counterfactuals, using latent simulator parameters unavailable to the dynamic controller. Only the replay and synthetic static tuning use those latent parameters.

## Calling the frozen controller

```python
from parking_pricing.config import PricingConfig
from parking_pricing.data import generate_dual_channel_data
from parking_pricing.demand import fit_demand_models
from parking_pricing.simulate import prepare

cfg = PricingConfig(capacity=60, seed=500)
data = generate_dual_channel_data(60, cfg.capacity, cfg.seed)
train, holdout = data.iloc[:45 * 24], data.iloc[45 * 24:]
run = prepare(holdout, fit_demand_models(train), cfg)
original = run(3.0)
adjusted = run(3.0, adjust_demand=True)
print(adjusted.net_revenue.sum() - original.net_revenue.sum())
```

Each call resets inventory and filtering state. The earlier experiments use `run("adaptive")` for occupancy-based switching and `run("hmm")` for HMM-based switching. Those modes change γ between 3 and 8. Forecast adjustment requires a fixed numeric γ.
