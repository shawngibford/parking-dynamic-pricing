"""Render the published figures directly from the reference tables."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure

from parking_pricing.plots import INK, MUTE, RUST, TEAL, style_axis

CAPS = (200, 60)
PAPER = "#f5f7f6"


def sheet(number: int, title: str, subtitle: str, height: float) -> Figure:
    fig = plt.figure(figsize=(12, height), facecolor=PAPER)
    fig.text(
        0.048,
        1 - 0.39 / height,
        f"PARKING REVENUE     /     {number:02d}",
        color=TEAL,
        weight="bold",
        fontsize=11,
    )
    fig.text(
        0.952,
        1 - 0.39 / height,
        "SYNTHETIC REPLAY     •     15 DAYS",
        ha="right",
        color=MUTE,
        fontsize=10,
        weight="bold",
    )
    fig.text(0.048, 1 - 0.92 / height, title, color=INK, fontsize=22, weight="bold")
    fig.text(0.048, 1 - 1.27 / height, subtitle, color=MUTE, fontsize=12)
    return fig


def save(fig: Figure, path: Path) -> None:
    fig.savefig(path, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)


def revenue(folder: Path, output: Path) -> None:
    summary = pd.read_csv(folder / "summary.csv")
    effects = pd.read_csv(folder / "sensitivity.csv")
    fig = sheet(
        1,
        "What does demand adjustment add?",
        "Mean net revenue across 12 equally weighted scenarios and 100 matched seeds",
        6.1,
    )
    for i, cap in enumerate(CAPS):
        x = 0.048 + i * 0.478
        sub = summary.loc[(summary.capacity == cap) & (summary.scenario == "Equal mix")]
        pair = effects.loc[(effects.capacity == cap) & (effects.case == "All")].iloc[0]
        fig.text(
            x,
            0.694,
            f"{cap} stalls   /   γ = {pair.gamma:g}",
            color=INK,
            weight="bold",
            fontsize=13,
        )
        fig.text(x, 0.605, f"+${pair.delta:,.0f}", color=TEAL, weight="bold", fontsize=29)
        fig.text(
            x + 0.19,
            0.62,
            f"95% CI   ${pair.low:,.0f} – ${pair.high:,.0f}",
            color=INK,
            fontsize=11,
            parse_math=False,
        )
        ax = fig.add_axes([x + 0.057, 0.205, 0.361, 0.34])
        style_axis(ax)
        ax.set_facecolor(PAPER)
        for method, color, marker, line, label in (
            ("original", MUTE, "s", "--", "Original forecast"),
            ("adjusted", TEAL, "o", "-", "HMM-adjusted forecast"),
        ):
            data = sub.loc[sub.forecast == method].sort_values("gamma")
            values = data.revenue.to_numpy() / 1000
            ax.plot(
                range(len(data)),
                values,
                marker=marker,
                ms=6,
                color=color,
                ls=line,
                lw=2.4,
                label=label,
            )
        ax.set_xticks(range(len(data)), [f"{g:g}" for g in data.gamma])
        ax.yaxis.set_major_formatter("${x:.0f}k")
        ax.set_xlabel("Switching penalty γ", color=MUTE, labelpad=6)
        ax.margins(x=0.035, y=0.13)
    fig.legend(
        *ax.get_legend_handles_labels(),
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        frameon=False,
        fontsize=11,
        labelcolor=INK,
    )
    save(fig, output)


def scenarios(folder: Path, output: Path) -> None:
    pairs = pd.read_csv(folder / "paired.csv")
    effects = pd.read_csv(folder / "sensitivity.csv")
    fig = sheet(
        2,
        "The largest gains occur when capacity is tight",
        "Change in net revenue with HMM adjustment at the same fixed γ   •   100 matched seeds",
        8,
    )
    names = {
        "Control": "Normal demand",
        "Mid-run surge": "Five-day surge",
        "Sensitivity -30%": "Price sensitivity −30%",
        "Sensitivity +30%": "Price sensitivity +30%",
        "LOS -35%": "Stay length −35%",
        "LOS +35%": "Stay length +35%",
        "Combined tight": "Combined scarcity",
        "Combined slack": "Combined slack",
    }
    ax = fig.add_axes([0.045, 0.11, 0.91, 0.68])
    ax.set_xlim(0, 1)
    ax.set_ylim(12.65, -1.4)
    ax.axis("off")

    def cell(x, y, label, color=INK, bold=False, right=False):
        ax.text(
            x,
            y,
            label,
            ha="right" if right else "left",
            va="center",
            color=color,
            weight="bold" if bold else "normal",
            fontsize=11,
            parse_math=False,
        )

    cell(0.012, -0.85, "Holdout scenario", bold=True)
    for i, cap in enumerate(CAPS):
        gamma = effects.loc[effects.capacity == cap, "gamma"].iloc[0]
        sub = pairs.loc[(pairs.capacity == cap) & (pairs.gamma == gamma)]
        x = 0.415 + i * 0.346
        cell(x, -0.85, f"{cap} stalls  ·  γ = {gamma:g}", bold=True, right=True)
        cell(x + 0.022, -0.85, "95% interval", MUTE, True)
        for j, row in enumerate(sub.itertuples()):
            total = row.scenario == "Equal mix"
            if not i:
                if total or j % 2 == 0:
                    ax.axhspan(j - 0.48, j + 0.48, color="#dbeee8" if total else "white", lw=0)
                cell(0.012, j, names.get(row.scenario, row.scenario.replace("-", "−")), bold=total)
            color = TEAL if row.low > 0 else RUST if row.high < 0 else MUTE
            cell(x, j, f"{row.delta:+,.0f}" if abs(row.delta) >= 0.5 else "0", color, True, True)
            cell(x + 0.022, j, f"[{row.low:,.0f}, {row.high:,.0f}]", MUTE)
    fig.text(
        0.055,
        0.055,
        "US dollars, rounded. Teal and rust mark intervals entirely above and below zero, respectively.",
        fontsize=11,
        color=MUTE,
    )
    save(fig, output)


def frontier(folder: Path, output: Path) -> None:
    data = pd.read_csv(folder / "summary.csv")
    fig = sheet(
        3,
        "The price of smoother signage",
        "Net revenue versus mean absolute hourly drive-up price change   •   Normal demand, seeds 100–199",
        5.9,
    )
    offsets = {
        200: {
            0: (5, 7),
            1: (-20, 12),
            3: (-8, -21),
            8: (-15, 8),
            20: (6, -12),
            50: (7, -12),
            120: (7, 5),
        },
        60: {
            0: (7, -15),
            1: (3, 10),
            3: (-25, 10),
            8: (6, -14),
            20: (7, -10),
            50: (6, -5),
            120: (7, 0),
        },
    }
    for i, cap in enumerate(CAPS):
        sub = data.loc[data.capacity == cap].sort_values("avg_signage_jump")
        front = sub.loc[sub.frontier_with_static]
        base = sub.static_revenue.iloc[0] / 1000
        ax = fig.add_axes([0.106 + i * 0.47, 0.21, 0.355, 0.45])
        style_axis(ax)
        ax.set_facecolor(PAPER)
        ax.set_title(f"{cap} stalls", fontsize=14, color=INK, weight="bold", loc="left", pad=12)
        ax.plot(
            [0, *front.avg_signage_jump],
            [base, *(front.total_net_revenue / 1000)],
            color=TEAL,
            lw=2,
        )
        ax.scatter(0, base, color=INK, marker="D", zorder=3)
        ax.annotate("Static", (0, base), xytext=(0, 14), textcoords="offset points", color=INK)
        for r in sub.itertuples():
            x, y = r.avg_signage_jump, r.total_net_revenue / 1000
            color = TEAL if r.frontier_with_static else RUST
            ax.scatter(x, y, color=color, marker="o" if r.frontier_with_static else "x", zorder=4)
            ax.annotate(
                f"{r.gamma:g}",
                (x, y),
                xytext=offsets[cap][r.gamma],
                textcoords="offset points",
                color=color,
                fontsize=10,
                weight="bold",
            )
        ax.margins(x=0.09, y=0.17)
        ax.yaxis.set_major_formatter("${x:.0f}k")
        ax.xaxis.set_major_formatter("${x:.2f}")
        ax.set_xlabel("Hourly price change", color=MUTE, labelpad=6)
    fig.text(
        0.05,
        0.048,
        "Labels show γ. The line joins efficient policies. Crosses mark lower revenue at equal or higher volatility.",
        fontsize=11,
        color=MUTE,
    )
    save(fig, output)


def render(root: Path, output: Path) -> None:
    output.mkdir(exist_ok=True, parents=True)
    revenue(root / "forecast", output / "revenue.png")
    scenarios(root / "forecast", output / "scenarios.png")
    frontier(root / "monte_carlo", output / "frontier.png")
