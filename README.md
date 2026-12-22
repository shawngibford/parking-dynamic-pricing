# Dynamic pricing for transient parking

Two customers want the same stall. One will leave in an hour. The other will stay through the evening event. **How should the garage set its rates when a sale now can displace a more valuable one later?**

This Python project prices drive-up and pre-book demand against shared capacity. It pairs a demand forecast with a rolling linear program and measures **net revenue after channel fees**. All data and results are synthetic.

[Interview brief](docs/interview.md) · [Model and assumptions](docs/method.md) · [Experiment index](results/README.md) · [Source](src/parking_pricing/)

## Where forecast adjustment pays off

In the 60-stall garage, adjusting demand with a hidden Markov model (HMM) added **$1,863 per 15-day replay** across an equal mix of 12 scenarios. In normal demand alone, the estimated gain was **$4**, with a 95% interval spanning zero. The distinction matters when deciding whether the added complexity is worthwhile.

![Mean net revenue by switching penalty with and without HMM demand adjustment, at 200 and 60 stalls](docs/figures/revenue.png)

| Capacity | Fixed γ | Tuned static | Original dynamic | HMM-adjusted dynamic | HMM gain over original, 95% CI |
|---|---:|---:|---:|---:|---:|
| 200 stalls | 1 | $148,584 | $161,268 | $161,716 | +$448 [$354, $542] |
| 60 stalls | 3 | $112,585 | $122,860 | $124,723 | +$1,863 [$1,751, $1,975] |

Each row averages 100 matched seeds. The switching penalty γ was selected on earlier seeds, then held fixed for both forecasts. Equal scenario weights describe a stress test. The frequency of these conditions in real garages is unknown.

**Sensitivity check.** Removing the most severe scarcity scenario reduced the estimated gains to $50 and $539 respectively. With demand down 30%, adjustment lost revenue at both capacities. [See all scenarios](docs/figures/scenarios.png) or [inspect the paired estimates](results/forecast/sensitivity.csv).

## How a price is set

1. **Forecast demand.** Estimate how each channel responds to price and use boosted trees to predict demand at a common reference rate. The optional HMM updates the forecast using admissions at the prices actually posted.
2. **Value capacity and set prices.** A 24-hour rolling linear program estimates the value of each future stall-hour. A joint price search weighs expected receipts against channel fees, displaced sales, scarcity and rate changes. Only the current price pair is posted.

For a four-hour stay, the current hour uses available inventory directly. The next three hours contribute their shadow prices to the cost of accepting that customer. [Follow one decision through the code](docs/method.md).

## Run locally

From the repository root, with Python 3.10 or later on macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
export MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q
python -m parking_pricing check
python -m parking_pricing demo
```

The demo creates hourly CSVs and comparison plots in `runs/demo/200/` and `runs/demo/60/`. It uses seed 42, the original forecast and γ = 8 to illustrate the decision process. The headline results use the independent benchmark above.

| Command | Purpose |
|---|---|
| `python -m parking_pricing check` | Recompute published statistics from all 67,600 saved dynamic trials |
| `python -m parking_pricing figures` | Rebuild the three figures in `docs/figures/` from published tables |
| `python -m parking_pricing run forecast --workers 4` | Rerun the final 33,600 dynamic simulations under `runs/forecast/` |
| `python -m parking_pricing run all --workers 4` | Reproduce all five studies, leaving `results/` intact |

## Scope

The 45-day training and 15-day holdout periods model transient customers only. Pre-book customers receive priority on arrival. Reservations made days ahead, cancellations, no-shows and substitution between channels are outside the simulation. Synthetic price responses and hand-set HMM parameters limit generalization. A field pilot would be needed to estimate live revenue impact.
