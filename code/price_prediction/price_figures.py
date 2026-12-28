"""Figures of the price prediction experiment."""

import sys

import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

from price_design import OUT, ROOT
from panel import MARKETS

sys.path.insert(0, str(ROOT / "code/figures_and_tables"))
from style import BLUE, GRAY, ORANGE, figure, intervals, mdates, plt

PERIODS = ("validation", "later")
LABELS = ("Validation 2020 to 2022", "Later 2023 to 2026")


def export(fig, name):
    dest = OUT / "figures"
    dest.mkdir(exist_ok=True, parents=True)
    fig.savefig(dest / f"{name}.png", dpi=300)
    svg = dest / f"{name}.svg"
    fig.savefig(svg, metadata={"Date": None})
    lines = svg.read_text(encoding="utf-8").splitlines()
    svg.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8")
    plt.close(fig)


def price_paths():
    cols = [
        "market",
        "horizon",
        "sample",
        "model",
        "group",
        "target_date",
        "native_row",
        "actual_price",
        "forecast_price",
    ]
    data = pd.read_csv(
        OUT / "forecast_paths.csv.gz", usecols=cols, parse_dates=["target_date"]
    )
    data = data.loc[data.horizon.eq(5) & data["sample"].eq("matched")]
    fig, axes = figure(2, 1, height=4.5, sharex=True)
    for ax, market in zip(axes, MARKETS):
        selected = data.loc[data.market.eq(market)]
        rw = selected.loc[selected.model.eq("Random walk")].sort_values("target_date")
        gaps = np.flatnonzero(rw.native_row.diff().gt(8))
        segments = np.split(np.arange(len(rw)), gaps)
        for model, color, values, label in [
            ("Actual", "#222222", rw.actual_price, "Actual"),
            ("Random walk", GRAY, rw.forecast_price, "Random walk"),
            ("Ridge", BLUE, None, "Ridge P5"),
        ]:
            if values is None:
                values = (
                    selected.loc[selected.model.eq(model) & selected.group.eq("P5")]
                    .sort_values("target_date")
                    .forecast_price
                )
            for i, segment in enumerate(segments):
                ax.plot(
                    rw.target_date.iloc[segment],
                    values.iloc[segment],
                    label=label if i == 0 else None,
                    color=color,
                    alpha=0.85,
                    lw=0.85 if model == "Actual" else 0.65,
                )
        ax.axvline(pd.Timestamp("2023-01-01"), ls="--", lw=0.6, color=GRAY)
        ax.set_title(market, loc="left", fontweight="bold")
        ax.set_ylabel("USD per barrel")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=3)
    padding = pd.Timedelta(days=20)
    axes[1].set_xlim(data.target_date.min() - padding, data.target_date.max() + padding)
    axes[1].xaxis.set_major_locator(mdates.YearLocator())
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    export(fig, "01_actual_and_forecast_prices")


def relative_scores():
    scores = pd.read_csv(OUT / "model_comparison.csv")
    scores = scores.loc[scores["sample"].eq("matched")]
    series = (
        ("Historical drift", "benchmark", "Drift", "#58636e", "x"),
        ("AR price change", "benchmark", "AR price change", "#337d70", "^"),
        ("MS-GARCH mean", "benchmark", "MS-GARCH mean", "#825b9b", "D"),
        ("Ridge", "P5", "Ridge P5", BLUE, "o"),
        ("XGBoost", "P5", "XGBoost P5", ORANGE, "s"),
    )
    fig, axes = figure(2, 2, height=4.7, sharex=True, sharey=True)
    for row, market in zip(axes, MARKETS):
        for ax, split, label in zip(row, PERIODS, LABELS):
            part = scores.loc[scores.market.eq(market) & scores.split.eq(split)]
            for model, group, title, color, marker in series:
                sub = part.loc[part.model.eq(model) & part.group.eq(group)].set_index(
                    "horizon"
                )
                ax.plot(
                    range(3),
                    sub.reindex([1, 5, 20]).relative_rmse,
                    color=color,
                    marker=marker,
                    markersize=3,
                    label=title,
                )
            ax.axhline(1, color=GRAY, ls="--", lw=0.7)
            ax.set_title(f"{market} · {label}", loc="left", fontweight="bold")
            ax.set_xticks(range(3), ["1", "5", "20"])
        row[0].set_ylabel("RMSE / random walk RMSE")
    for ax in axes[-1]:
        ax.set_xlabel("Forecast horizon (observations)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3)
    export(fig, "02_relative_rmse")


def incremental():
    values = pd.read_csv(OUT / "incremental_features.csv")
    values = values.loc[values.model.eq("Ridge") & values.horizon.eq(5)]
    labels = {
        "P2": "Add regime prior",
        "P3": "Add tone to intensity",
        "P4": "Add tone with regime",
        "P5": "Add tone × regime",
    }
    fig, axes = figure(1, 2, height=2.8, sharey=True, sharex=True)
    for market, ax in zip(MARKETS, axes):
        for split, color, shift in zip(PERIODS, (BLUE, ORANGE), (-0.12, 0.12)):
            part = (
                values.loc[
                    values.market.eq(market)
                    & values.split.eq(split)
                    & values.restricted_group.isin(["P2V", "P3I", "P4I", "P4"])
                ]
                .set_index("group")
                .reindex(labels)
            )
            intervals(
                ax,
                part.mae_delta,
                part.ci_low,
                part.ci_high,
                np.arange(len(labels)) + shift,
                color=color,
            )
        ax.axvline(0, color=GRAY, ls="--", lw=0.65)
        ax.set_title(market, loc="left", fontweight="bold")
        ax.set_yticks(range(len(labels)), labels.values())
        ax.set_ylim(len(labels) - 0.5, -0.5)
        ax.set_xlabel("Paired MAE change (USD per barrel)")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    for label, color in zip(LABELS, (BLUE, ORANGE)):
        axes[0].plot([], [], color=color, marker="o", markersize=3, label=label)
    handles, legend = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend, loc="outside lower center", ncol=2)
    export(fig, "03_incremental_tone_and_regime")


if __name__ == "__main__":
    price_paths()
    relative_scores()
    incremental()
