"""Figures of the monthly sentiment experiment."""

import sys

import numpy as np
import pandas as pd

from monthly_data import MARKETS, OUT, ROOT

sys.path.insert(0, str(ROOT / "code/figures_and_tables"))
from style import BLUE, GRAY, ORANGE, figure, intervals, mdates, plt


def export(fig, name):
    dest = OUT / "figures"
    dest.mkdir(exist_ok=True, parents=True)
    fig.savefig(dest / f"{name}.png", dpi=300)
    svg = dest / f"{name}.svg"
    fig.savefig(svg, metadata={"Date": None})
    lines = svg.read_text(encoding="utf-8").splitlines()
    svg.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8")
    plt.close(fig)


def time_axis(ax):
    ax.xaxis.set_major_locator(mdates.YearLocator(5))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))


def sentiment():
    d = pd.read_csv(OUT / "sentiment_reconstruction.csv", parse_dates=["month"])
    fig, axes = figure(3, 1, height=4.2, sharex=True)
    for ax, col, label, color in zip(
        axes,
        ("bert", "vader", "recursive_tosi"),
        ("BERT", "VADER", "Recursive TOSI"),
        (BLUE, ORANGE, GRAY),
    ):
        ax.plot(d.month, d[col], color=color)
        ax.set_ylabel(label)
        ax.axvline(pd.Timestamp("2001-01-01"), ls="--", color=GRAY, lw=0.6)
    time_axis(axes[-1])
    export(fig, "01_oil_text_sentiment")


def prices():
    d = pd.read_csv(OUT / "monthly_price_and_regime.csv", parse_dates=["month"])
    fig, axes = figure(2, 2, height=3.6, sharex=True)
    for column, market in enumerate(MARKETS):
        part = d.loc[d.market.eq(market)]
        axes[0, column].plot(part.month, part.real_price, color=BLUE)
        axes[0, column].set_title(market, loc="left", fontweight="bold")
        axes[1, column].plot(part.month, part.prior_high, color=ORANGE)
        axes[1, column].set_ylim(0, 1)
        for ax in axes[:, column]:
            ax.axvline(pd.Timestamp("2001-01-01"), ls="--", color=GRAY, lw=0.6)
        time_axis(axes[-1, column])
    axes[0, 0].set_ylabel("Real USD per barrel")
    axes[1, 0].set_ylabel("High-state prior")
    export(fig, "02_real_oil_prices_and_regimes")


def relative():
    d = pd.read_csv(OUT / "model_comparison.csv")
    d = d.loc[d.scenario.eq("primary_real") & d.horizon.eq(1)]
    labels = ["M1", "M2", "M3", "M4", "M5", "M6", "MS_mean", "BVAR", "XGB_M5"]
    pretty = [
        "AR",
        "Controls",
        "+ TOSI",
        "+ Regime",
        "+ Regime & TOSI",
        "+ Interaction",
        "MS mean",
        "BVAR",
        "XGBoost M5",
    ]
    fig, axes = figure(1, 2, height=3.3, sharex=True, sharey=True)
    for market, ax in zip(MARKETS, axes):
        values = (
            d.loc[d.market.eq(market)].set_index("model").reindex(labels).mspe_ratio
        )
        ax.axvline(1, ls="--", color=GRAY, lw=0.65)
        ax.scatter(values, range(len(labels)), color=BLUE, s=12, zorder=3)
        ax.set_yticks(range(len(labels)), pretty)
        ax.set_ylim(len(labels) - 0.5, -0.5)
        ax.set_title(market, loc="left", fontweight="bold")
        ax.set_xlabel("MSPE / random walk MSPE")
    export(fig, "03_relative_mspe")


def incremental():
    d = pd.read_csv(OUT / "primary_comparisons.csv")
    order = [("M2", "M3"), ("M4", "M5"), ("M0", "M5")]
    fig, axes = figure(1, 2, height=2.45, sharex=True, sharey=True)
    for market, ax in zip(MARKETS, axes):
        values = (
            d.loc[d.market.eq(market)]
            .set_index(["restricted", "extended"])
            .reindex(order)
        )
        intervals(ax, values.mspe_delta, values.ci_low, values.ci_high, np.arange(3))
        ax.axvline(0, ls="--", color=GRAY, lw=0.65)
        ax.set_yticks(
            range(3),
            ["TOSI vs controls", "TOSI with regime", "Combined vs random walk"],
        )
        ax.set_ylim(2.5, -0.5)
        ax.set_title(market, loc="left", fontweight="bold")
        ax.set_xlabel("Paired MSPE change (real USD/bbl)²")
    export(fig, "04_incremental_sentiment")


def cumulative():
    d = pd.read_csv(OUT / "forecast_paths.csv.gz", parse_dates=["target"])
    d = d.loc[d.scenario.eq("primary_real") & d.horizon.eq(1)].copy()
    d["loss"] = (d.actual - d.prediction) ** 2
    fig, axes = figure(2, 1, height=3.5, sharex=True)
    for market, ax in zip(MARKETS, axes):
        scores = d.loc[d.market.eq(market)].pivot(
            index="target", columns="model", values="loss"
        )
        for restricted, extended, color in (
            ("M2", "M3", BLUE),
            ("M4", "M5", ORANGE),
            ("M0", "M5", GRAY),
        ):
            ax.plot(
                scores.index,
                (scores[extended] - scores[restricted]).cumsum(),
                color=color,
                label=f"{extended} − {restricted}",
            )
        ax.axhline(0, color=GRAY, ls="--", lw=0.65)
        ax.set_ylabel("Cumulative loss (real USD/bbl)²")
        ax.set_title(market, loc="left", fontweight="bold")
    time_axis(axes[-1])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3)
    export(fig, "05_cumulative_loss_differences")


if __name__ == "__main__":
    sentiment()
    prices()
    relative()
    incremental()
    cumulative()
