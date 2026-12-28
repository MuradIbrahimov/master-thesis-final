"""Figures of the daily-quote experiment."""

import sys

import numpy as np
import pandas as pd

from experiment import OUT, PAIRS, ROOT, SERIES

sys.path.insert(0, str(ROOT / "code/figures_and_tables"))
from style import BLUE, GRAY, ORANGE, figure, intervals, plt

LABELS = {"recent": "Recent TOSI", "delayed": "Delayed TOSI"}
COLORS = {"recent": BLUE, "delayed": ORANGE}


def export(fig, name):
    dest = OUT / "figures"
    dest.mkdir(exist_ok=True)
    fig.savefig(dest / f"{name}.png", dpi=300)
    svg = dest / f"{name}.svg"
    fig.savefig(svg, metadata={"Date": None})
    lines = svg.read_text(encoding="utf-8").splitlines()
    svg.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8")
    plt.close(fig)


def relative_mspe(scores):
    fig, axes = figure(1, 2, height=2.7, sharex=True, sharey=True)
    for market, ax in zip(SERIES, axes, strict=True):
        ax.axvline(1, color=GRAY, ls="--", lw=0.7)
        for scenario, offset in (("recent", -0.13), ("delayed", 0.13)):
            part = scores.loc[scores.market.eq(market) & scores.scenario.eq(scenario)]
            ax.scatter(
                part.mspe_ratio,
                np.arange(len(part)) + offset,
                color=COLORS[scenario],
                s=14,
                label=LABELS[scenario],
                zorder=3,
            )
        ax.set_yticks(range(len(part)), part.model)
        ax.set_ylim(len(part) - 0.5, -0.5)
        ax.set_title(market, loc="left")
        ax.set_xlabel("MSPE / last-quote benchmark MSPE")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2)
    export(fig, "01_relative_mspe")


def incremental_effects(tests):
    fig, axes = figure(1, 3, height=2.55, sharey=True)
    for ax, pair in zip(axes, PAIRS, strict=True):
        part = tests.loc[tests.restricted.eq(pair[0]) & tests.extended.eq(pair[1])]
        ax.axvline(0, color=GRAY, ls="--", lw=0.7)
        for scenario, offset in (("recent", -0.14), ("delayed", 0.14)):
            rows = (
                part.loc[part.scenario.eq(scenario)].set_index("market").reindex(SERIES)
            )
            intervals(
                ax,
                rows.mspe_delta,
                rows.ci_low,
                rows.ci_high,
                np.arange(len(rows)) + offset,
                color=COLORS[scenario],
            )
            ax.plot([], [], "o", ms=3, color=COLORS[scenario], label=LABELS[scenario])
        ax.set_yticks(range(len(SERIES)), SERIES)
        ax.set_ylim(len(SERIES) - 0.5, -0.5)
        ax.set_title(f"{pair[1]} vs {pair[0]}", loc="left")
    fig.supxlabel("Paired MSPE difference (USD/bbl)²")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=2)
    export(fig, "02_incremental_effects")


def wti_comparison(comparison):
    chosen = (
        comparison.loc[
            comparison.market.eq("WTI")
            & comparison.scenario.isin(["forward_recent", "recent"])
        ]
        .set_index("comparison")
        .reindex(["M5 vs M4", "E4 vs E2"])
    )
    labels = ["Previous monthly mean anchor", "Latest daily quote anchor"]
    fig, ax = figure(height=1.95)
    ax.axvline(0, color=GRAY, ls="--", lw=0.7)
    intervals(ax, chosen.mspe_delta, chosen.ci_low, chosen.ci_high, np.arange(2))
    for y, row in enumerate(chosen.itertuples()):
        ax.text(0.24, y, f"{100 * row.mspe_improvement:.2f}%", va="center")
    ax.set_yticks(range(2), labels)
    ax.set_ylim(1.5, -0.5)
    ax.set_xlim(chosen.ci_low.min() - 0.5, 1.4)
    ax.set_title("WTI · Increment from recent TOSI", loc="left")
    ax.set_xlabel("Paired MSPE difference (USD/bbl)²")
    export(fig, "03_wti_comparison")


if __name__ == "__main__":
    relative_mspe(pd.read_csv(OUT / "model_comparison.csv"))
    pairs = pd.read_csv(OUT / "paired_comparisons.csv")
    incremental_effects(pairs.loc[pairs.family.isin(["primary", "delayed"])])
    wti_comparison(pd.read_csv(OUT / "sentiment_comparison_to_previous.csv"))
