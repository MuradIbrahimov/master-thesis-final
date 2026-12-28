"""Figures of the conflict-news experiment."""

import sys

import numpy as np
import pandas as pd

from news_data import OUT, ROOT, save

sys.path.insert(0, str(ROOT / "code/figures_and_tables"))
from style import BLUE, GRAY, ORANGE, figure, intervals, mdates, plt

MARKETS = ("Brent", "WTI")
COLORS = (BLUE, ORANGE)
HORIZONS = (1, 5, 20)


def export(fig, name):
    dest = OUT / "figures"
    dest.mkdir(exist_ok=True, parents=True)
    fig.savefig(dest / f"{name}.png", dpi=300)
    svg = dest / f"{name}.svg"
    fig.savefig(svg, metadata={"Date": None})
    lines = svg.read_text(encoding="utf-8").splitlines()
    svg.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8")
    plt.close(fig)


def timeline():
    tone = pd.read_csv(OUT / "sentiment_features.csv", parse_dates=["news_day"])
    panel = pd.read_csv(
        OUT / "forecast_panel.csv",
        usecols=["market", "cutoff_utc", "prior_high"],
        parse_dates=["cutoff_utc"],
    )
    monthly_tone = tone.groupby(tone.news_day.dt.to_period("M")).conflict_tone_mean.agg(
        ["mean", "count"]
    )
    monthly_tone.index = monthly_tone.index.to_timestamp()
    monthly_tone.columns = ["conflict_tone_mean", "complete_tone_days"]
    # Several native targets can share a cutoff. Weight each cutoff once.
    by_origin = panel.drop_duplicates(["market", "cutoff_utc"]).copy()
    by_origin["month"] = by_origin.cutoff_utc.dt.to_period("M").dt.to_timestamp()
    regimes = (
        by_origin.groupby(["month", "market"])
        .prior_high.agg(["mean", "count"])
        .unstack()
    )
    regimes.columns = [
        f"{market}_{'prior_high' if metric == 'mean' else 'cutoff_count'}"
        for metric, market in regimes.columns
    ]
    source = monthly_tone.join(regimes).rename_axis("month").reset_index()
    save(source, "timeline_figure_data")

    fig, axes = figure(2, 1, height=3.45, sharex=True)
    axes[0].plot(source.month, source.conflict_tone_mean, color=GRAY)
    axes[0].set_ylabel("GDELT tone points")
    axes[0].set_title("Mean conflict-news tone", loc="left", fontweight="bold")
    for market, color in zip(MARKETS, COLORS):
        axes[1].plot(
            source.month, source[f"{market}_prior_high"], color=color, label=market
        )
    axes[1].set_ylim(0, 1)
    axes[1].set_ylabel("Probability")
    axes[1].set_title(
        "Prior high-volatility probability", loc="left", fontweight="bold"
    )
    axes[1].legend(loc="upper left", ncol=2)
    for ax in axes:
        for boundary in ("2020-01-01", "2023-01-01"):
            ax.axvline(pd.Timestamp(boundary), color=GRAY, ls="--", lw=0.65)
    axes[1].xaxis.set_major_locator(mdates.YearLocator(2))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    export(fig, "01_tone_and_regimes")


def distributions():
    columns = [
        "market",
        "horizon",
        "split",
        "model",
        "group",
        "forecast_date",
        "prior_high",
    ]
    preds = pd.read_csv(OUT / "forecast_predictions_and_losses.csv.gz", usecols=columns)
    values = preds.loc[
        preds.horizon.eq(5)
        & preds.split.ne("train")
        & preds.model.eq("Ridge")
        & preds.group.eq("S3")
    ]
    tone = pd.read_csv(
        OUT / "forecast_panel.csv",
        usecols=[
            "market",
            "forecast_date",
            "conflict_tone_mean",
        ],
    )
    used = values.merge(tone, on=["market", "forecast_date"], validate="one_to_one")
    used["regime"] = np.where(used.prior_high.ge(0.5), "High prior", "Low prior")
    stats = (
        used.groupby(["market", "regime"]).conflict_tone_mean.describe().reset_index()
    )
    save(stats, "regime_tone_distribution")

    fig, axes = figure(1, 2, height=2.6, sharex=True)
    bins = np.histogram_bin_edges(used.conflict_tone_mean, bins=26)
    for market, ax in zip(MARKETS, axes):
        rows = used.loc[used.market.eq(market)]
        for regime, color in zip(("Low prior", "High prior"), COLORS):
            scores = rows.loc[rows.regime.eq(regime), "conflict_tone_mean"]
            ax.hist(
                scores,
                color=color,
                bins=bins,
                histtype="step",
                lw=1.3,
                density=True,
                label=f"{regime} (n={len(scores):,})",
            )
        ax.set_title(market, loc="left", fontweight="bold")
        ax.set_xlabel("GDELT tone points")
        ax.legend(loc="upper left")
    axes[0].set_ylabel("Density")
    export(fig, "02_tone_by_regime")


def incremental():
    values = pd.read_csv(OUT / "incremental_sentiment.csv")
    values = values.loc[values.model.eq("Ridge")]
    fig, axes = figure(1, 2, height=2.7, sharex=True, sharey=True)
    for market, ax in zip(MARKETS, axes):
        sample = values.loc[values.market.eq(market)]
        for split, color, shift in zip(("validation", "later"), COLORS, (0.13, -0.13)):
            part = (
                sample.loc[sample.split.eq(split)]
                .set_index("horizon")
                .reindex(HORIZONS)
            )
            intervals(
                ax,
                part.qlike_delta,
                part.ci_low,
                part.ci_high,
                np.arange(len(HORIZONS)) + shift,
                color=color,
            )
        ax.axvline(0, color=GRAY, ls="--", lw=0.65)
        ax.set_title(market, loc="left", fontweight="bold")
        ax.set_yticks(range(len(HORIZONS)), [f"{h} obs." for h in HORIZONS])
        ax.set_ylim(len(HORIZONS) - 0.5, -0.5)
        ax.set_xlabel("QLIKE difference (S3 − S2)")
    for name, color in zip(("Validation 2020 to 2022", "Later 2023 to 2026"), COLORS):
        axes[1].plot([], [], color=color, marker="o", markersize=3, label=name)
    fig.legend(*axes[1].get_legend_handles_labels(), ncol=2, loc="outside upper center")
    export(fig, "03_incremental_tone_forecasts")


if __name__ == "__main__":
    timeline()
    distributions()
    incremental()
