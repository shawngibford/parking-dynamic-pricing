# Experiment record

[Project overview](../README.md) · [Model details](../docs/method.md) · [Interview brief](../docs/interview.md)

Each study uses 100 different seeds, two capacities (200 and 60 stalls), 45 training days and 15 test days. The five studies contain **67,600 dynamic replays**. Static results are stored on the matching dynamic rows. They are repeated within a seed, capacity and scenario.

## Study sequence

| Study and seeds | Question | Dynamic replays | Data |
|---|---|---:|---|
| `monte_carlo` · 100–199 | How does γ trade revenue for smoother drive-up rates in normal conditions? | 1,400 | [Summary](monte_carlo/summary.csv) · [Trials](monte_carlo/trials.csv) |
| `stress` · 200–299 | How do γ = 3 and 8 respond to 11 demand scenarios? | 4,400 | [Summary](stress/summary.csv) · [Trials](stress/trials.csv) |
| `adaptive` · 300–399 | Does switching γ using trailing occupancy help? | 6,600 | [Summary](adaptive/summary.csv) · [Trials](adaptive/trials.csv) |
| `hmm` · 400–499 | Does a hidden Markov model choose a better switching penalty? | 21,600 | [Summary](hmm/summary.csv) · [Detection](hmm/detection.csv) · [Trials](hmm/trials.csv) |
| `forecast` · 500–599 | Does adjusting demand improve revenue when γ stays fixed? | 33,600 | [Summary](forecast/summary.csv) · [Trials](forecast/trials.csv) |

The fixed grid is 0, 1, 3, 8, 20, 50 and 120. The 11-scenario studies include a control, ±30% demand, ±30% price sensitivity magnitude, 1 or 8 event days, ±35% length of stay, and two combined cases. Combined scarcity uses higher demand, weaker price sensitivity, eight event days and longer stays. Combined slack reverses those shifts with one event day. The final two studies add a 50% demand surge on days 6–10.

## Main comparison

![Net revenue differences for each scenario at fixed gamma with paired 95 percent intervals](../docs/figures/scenarios.png)

### Choosing a comparison

1. [Locked selections](forecast/locked.csv) record the best original γ by mean dollar revenue on seeds 400–499. The two `Equal mix` rows select a single setting per capacity for the main result.
2. [Sensitivity](forecast/sensitivity.csv) keeps that setting fixed across conditions. [Paired differences](forecast/paired.csv) covers all seven γ values. These tables support the headline figure and scenario chart.
3. [Scenario comparisons](forecast/comparison.csv) use a separate prior γ for each known scenario. They also show the best observed grid values in hindsight and leave-one-seed-out differences. The scenario-specific settings can differ from those in the chart.
4. [Policy outcomes](forecast/summary.csv) report each method against tuned static, including the worst five seeds, turn-aways and both channels’ price changes.

## Interpreting the evidence

- **Revenue** is the total collected at admission less channel fees, in US dollars per 15 days. Uplift versus static is the mean of seed-level percentage changes. The main adjustment effect is the mean paired dollar difference versus the original dynamic forecast.
- **Intervals** are pointwise 95% Student t intervals on seed-level means. In the equal mix, each seed first contributes one average across the 12 scenarios. There are 100 independent observations per capacity. No scenario probabilities or multiple-comparison adjustment are assumed.
- **Risk** uses the fraction of seeds losing to the comparator, the fifth percentile or the average of the five lowest outcomes. Ties can leave win and loss rates summing to less than 100%. The five-seed tail is imprecise.
- **Operations** use mean absolute hourly price changes across 359 transitions and counts of requests rejected for lack of space. Turn-aways exclude drivers deterred by price.
- **Detection** in the penalty-switching study reports the fraction of hours with high-demand probability at least 80% before, during and after the surge. Detection is distinct from revenue performance.

## Reproduce or audit

Run commands from the repository root after [installation](../README.md#run-locally). The reference environment used Python 3.14.2, NumPy 2.5.5, pandas 3.1.2, SciPy 1.18.1, scikit-learn 1.10.0 and Matplotlib 3.11.2. Different solver or library versions can change ties or floating-point results.

```bash
python -m parking_pricing check
python -m parking_pricing figures
python -m parking_pricing run monte_carlo --workers 4
```

`check` regenerates tables in memory from saved trials. `run` executes simulations from scratch and writes to `runs/<study>/`. Replace `monte_carlo` with a study identifier above or `all`. The forecast rerun reads the reference selections from `forecast/locked.csv`. The tests verify them against the earlier HMM study. The published CSVs stay unchanged.
