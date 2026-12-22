"""One entry point for simulation, report regeneration and figure rendering."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import pandas as pd

from parking_pricing import (
    benchmark_adaptive,
    benchmark_forecast,
    benchmark_hmm,
    monte_carlo,
    stress,
)

REFERENCE = Path("results")
OUTPUT = Path("runs")
STUDIES = {
    "monte_carlo": monte_carlo.SEEDS,
    "stress": stress.SEEDS,
    "adaptive": benchmark_adaptive.SEEDS,
    "hmm": benchmark_hmm.SEEDS,
    "forecast": benchmark_forecast.SEEDS,
}


def one_seed(study: str, seed: int) -> pd.DataFrame:
    frames = []
    for capacity in stress.CAPS:
        if study == "monte_carlo":
            frame = monte_carlo.evaluate(seed, capacity)
        else:
            frame = stress.evaluate(
                seed,
                capacity,
                adaptive=study == "adaptive",
                revenue_test=study == "hmm",
                forecast_test=study == "forecast",
            )
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def simulate(study: str, workers: int) -> pd.DataFrame:
    evaluate = partial(one_seed, study)
    if workers == 1:
        return pd.concat(map(evaluate, STUDIES[study]), ignore_index=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return pd.concat(pool.map(evaluate, STUDIES[study]), ignore_index=True)


def tables(study: str, trials: pd.DataFrame) -> dict[str, pd.DataFrame]:
    if study == "forecast":
        return benchmark_forecast.tables(trials, pd.read_csv(REFERENCE / "forecast/locked.csv"))
    if study == "hmm":
        surge = trials.loc[(trials.scenario == "Mid-run surge") & (trials.policy == "hmm")]
        detection = surge.groupby("capacity", as_index=False)[["high_0", "high_1", "high_2"]].mean()
        return {"summary": benchmark_hmm.summarize(trials), "detection": detection}
    aggregate = {
        "monte_carlo": monte_carlo.aggregate,
        "stress": stress.aggregate,
        "adaptive": benchmark_adaptive.aggregate,
    }
    return {"summary": aggregate[study](trials)}


def check(study: str) -> None:
    folder = REFERENCE / study
    trials = pd.read_csv(folder / "trials.csv")
    for name, actual in tables(study, trials).items():
        expected = pd.read_csv(folder / f"{name}.csv", dtype={"reference": str})
        pd.testing.assert_frame_equal(
            actual, expected, check_dtype=False, check_exact=False, rtol=1e-9, atol=1e-8
        )
    print(f"{study}: verified {len(trials):,} trials")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["check", "run", "figures", "demo"])
    parser.add_argument("study", choices=[*STUDIES, "all"], nargs="?", default="all")
    parser.add_argument("--workers", type=int, default=1, help="Parallel seed workers for run")
    args = parser.parse_args(argv)
    if args.workers < 1 or (args.workers != 1 and args.command != "run"):
        parser.error("Use a positive worker count with run")
    if args.command in ("figures", "demo") and args.study != "all":
        parser.error("Specify a study only for check or run")
    if args.command == "figures":
        from parking_pricing.figures import render

        render(REFERENCE, Path("docs/figures"))
        return
    if args.command == "demo":
        from parking_pricing.compare import main as compare

        for cap in stress.CAPS:
            compare(cap)
        return
    for study in STUDIES if args.study == "all" else [args.study]:
        if args.command == "check":
            check(study)
        else:
            print(f"Running {study} on {len(STUDIES[study])} seeds", flush=True)
            trials = simulate(study, args.workers)
            folder = OUTPUT / study
            folder.mkdir(parents=True, exist_ok=True)
            trials.to_csv(folder / "trials.csv", index=False)
            for name, frame in tables(study, trials).items():
                frame.to_csv(folder / f"{name}.csv", index=False)
            print(f"Wrote {folder}")


if __name__ == "__main__":
    main()
