from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes

INK = "#132d43"
MUTE = "#50657a"
GRID = "#d8e1e6"
TEAL = "#007566"
RUST = "#aa4424"


def style_axis(ax: Axes) -> None:
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=MUTE, pad=6)
    ax.grid(axis="y", color=GRID, linewidth=0.9)
    ax.set_axisbelow(True)


def draw_frontier(ax: Axes, sweep: pd.DataFrame) -> None:
    style_axis(ax)
    points = sorted(
        zip(
            sweep["avg_signage_jump"].to_numpy(dtype=float),
            -sweep["total_net_revenue"].to_numpy(dtype=float),
            sweep["gamma_osc"].to_numpy(dtype=float),
        )
    )
    best = float("-inf")
    frontier = []
    offsets = [(-15, 9), (5, -14), (4, -14), (4, 9), (-18, -16), (0, 11), (5, -15)]
    for i, (jump, negative, gamma) in enumerate(points):
        revenue = -negative
        if revenue > best:
            frontier.append((jump, revenue))
            best = revenue
        ax.scatter(jump, revenue, color=TEAL if frontier[-1] == (jump, revenue) else RUST, zorder=3)
        ax.annotate(
            f"γ={gamma:g}",
            (jump, revenue),
            textcoords="offset points",
            xytext=offsets[i % len(offsets)],
            fontsize=8,
        )
    if frontier:
        ax.plot(*zip(*frontier), color=TEAL)
    ax.margins(x=0.12, y=0.18)
    ax.set_title("Revenue and drive-up volatility")
    ax.set_xlabel("Mean absolute hourly drive-up change ($)")
    ax.yaxis.set_major_formatter("${x:,.0f}")


def plot_pareto_frontier(sweep_df: pd.DataFrame, out_path: str = "pareto_frontier.png") -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    draw_frontier(ax, sweep_df)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_comparison(
    static_df: pd.DataFrame,
    dyn_df: pd.DataFrame,
    sweep_df: pd.DataFrame,
    out_dir: str = "runs/demo",
    tuned: pd.DataFrame | None = None,
    title: str = "Transient parking",
) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    fig.subplots_adjust(left=0.09, right=0.97, top=0.81, bottom=0.1, hspace=0.48, wspace=0.25)
    fig.text(0.06, 0.925, title, color=INK, weight="bold", fontsize=21)
    fig.text(
        0.06,
        0.876,
        "Single synthetic replay   /   15 days   /   Original demand forecast",
        color=MUTE,
        fontsize=12,
    )
    earnings, occupancy, prices, frontier = axes.flat
    for ax in (earnings, occupancy, prices):
        style_axis(ax)
        ax.set_xlim(1, 16)
        ax.set_xticks(range(1, 16, 2))
        ax.set_xlabel("Replay day", color=MUTE)
    runs = [
        ("Static", static_df, MUTE, ":"),
        ("Tuned static", tuned, RUST, "--"),
        ("Dynamic", dyn_df, TEAL, "-"),
    ]
    for label, result, color, ls in runs:
        if result is None:
            continue
        time = 1 + np.arange(len(result)) / 24
        earnings.plot(
            time,
            result.net_revenue.to_numpy().cumsum() / 1000,
            ls=ls,
            color=color,
            label=label,
            lw=2,
        )
        occupancy.plot(
            time, 100 * result.occ_ratio.to_numpy(), ls=ls, color=color, alpha=0.85, lw=1.4
        )
    for col, label, color in (("p_walk", "Drive-up", TEAL), ("p_pre", "Pre-book", RUST)):
        prices.step(time, dyn_df[col].to_numpy(), where="post", color=color, label=label, lw=1.7)
    earnings.yaxis.set_major_formatter("${x:.0f}k")
    occupancy.yaxis.set_major_formatter("{x:.0f}%")
    prices.yaxis.set_major_formatter("${x:.0f}")
    prices.margins(y=0.3)
    earnings.legend(loc="upper left", frameon=False)
    prices.legend(loc="upper left", ncol=2, frameon=False)
    draw_frontier(frontier, sweep_df)
    for ax, name in zip(
        axes.flat,
        (
            "Cumulative net revenue",
            "Occupied stalls",
            "Dynamic hourly rates",
            "Revenue and drive-up volatility",
        ),
    ):
        ax.set_title("", loc="center")
        ax.set_title(name, loc="left", color=INK, fontsize=13, weight="bold", pad=12)
    fig.savefig(out / "static_vs_dynamic.png", dpi=160)
    plt.close(fig)
