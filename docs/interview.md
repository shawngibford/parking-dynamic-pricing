# Interview brief · pricing a scarce stall

[Project overview](../README.md) · [Technical walkthrough](method.md) · [Experiment record](../results/README.md)

## The 30-second explanation

> I built a simulator for a garage selling the same stalls through drive-up and pre-book channels. The first stage forecasts how many customers will buy at each price. The second estimates the future sales a stay could displace, then chooses both rates together. I measured net revenue against a static pair tuned on training data. The clearest value of detecting demand shifts came during surges at the smaller garage.

## Three decisions to defend

**Why separate price response from the trees?** In the original diagnostic, ordinary drive-up prices topped out at 19 dollars in training. At 22, 28 and 32 dollars the tree predicted identical average demand. An optimizer facing that curve was rewarded for choosing 32. A separate declining price response fixes the flat tail, although the extrapolation assumption still needs field validation.

**Why value time instead of targeting full occupancy?** A driver arriving before an event may occupy a stall through the peak. The LP attaches a value to each overlapping future hour. That converts the cost of tying up inventory into the same units as the admission receipt.

**Why test two uses of an HMM?** Changing the switching penalty influenced how quickly prices moved. It could detect a surge and still miss revenue. Adjusting demand changed how many arrivals the LP expected and how it valued scarce capacity. The final comparison held the penalty fixed, isolating the effect of that adjustment.

## Numbers worth remembering

| Question | Evidence |
|---|---|
| Does dynamic pricing beat tuned static in the normal-demand study? | Across 100 seeds, the highest mean uplifts on the grid were **6.66%** at 200 stalls and **8.96%** at 60 stalls. Those settings were selected on that study. |
| What was the incremental effect of adjusting forecasts? | At 60 stalls and γ = 3, **+$1,863** per 15-day replay across the equally weighted scenarios. The paired 95% interval was **+$1,751 to +$1,975**. |
| Does that generalize to a normal fortnight? | At the same setting, the normal-demand gain was **+$4** with a 95% interval of **−$43 to +$52**. No clear benefit there. |
| How sensitive is that result? | Removing combined scarcity left **+$539** on average. With demand down 30%, the adjustment lost **$643** at 60 stalls. |
| What is the sample size? | The final study used 100 independent seeds and 33,600 dynamic policy replays. Repeated scenarios and policies for a seed are paired observations. |

[Original fixed-grid results](../results/monte_carlo/summary.csv) · [Final sensitivity analysis](../results/forecast/sensitivity.csv) · [All scenario contrasts](../results/forecast/paired.csv)

## Questions to expect

- **Is this two-stage stochastic programming?** The two stages are prediction and optimization. The rolling LP uses deterministic forecasts.
- **How do you handle sellouts?** Near-full hours are excluded from baseline demand training. The online filter interprets a sellout as a lower bound on requests. Neither method recovers all lost demand.
- **What is γ?** It weights a penalty for changing either price. The score also contains a hold threshold and step limits. These are operational preferences, separate from actual fees.
- **What is missing?** Booking lead times, cancellations, channel substitution and causal price response remain unverified. All results are synthetic.
- **What would you measure in a pilot?** Net revenue per available stall-hour, rate volatility and rejected demand. Compare matched garage-days, account for events and carryover stays, and log quotes as well as purchases.
