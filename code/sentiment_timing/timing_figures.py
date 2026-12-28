import sys

import numpy as np
import pandas as pd

from timing import OUT, ROOT

sys.path.insert(0, str(ROOT / "code/figures_and_tables"))
from style import BLUE, GRAY, ORANGE, figure, intervals, plt

MARKETS = ["Brent", "WTI"]
ARMS = ("forward_delayed", "forward_recent")


def export(fig, name):
    dest = OUT / "figures"
    dest.mkdir(exist_ok=True)
    fig.savefig(dest / f"{name}.png", dpi=300)
    svg = dest / f"{name}.svg"
    fig.savefig(svg, metadata={"Date": None})
    svg.write_text(
        "\n".join(
            line.rstrip() for line in svg.read_text(encoding="utf-8").splitlines()
        )
        + "\n",
        encoding="utf-8",
    )
    plt.close(fig)


def timeline_plot():
    fig, axes = figure(2, 1, height=3.65, sharex=True)
    for ax, name, shift in zip(
        axes, ["Original H1 · April nowcast", "Forward · April forecast"], [0, -1]
    ):
        ax.axvspan(4, 5, color=BLUE, alpha=0.12)
        stamp = 4 + shift + 19 / 30
        ax.axvline(stamp, color=GRAY, ls="--")
        ax.text(
            stamp - 0.03,
            4.4,
            "20 Apr" if not shift else "20 Mar",
            ha="right",
            color=GRAY,
        )
        for j, (label, month, day) in enumerate(
            [
                ("Fundamentals", 1, 3),
                ("Delayed text", 2, 2),
                ("Recent text", 3, 1),
                ("Price", 3, 1 + 19 / 30),
            ]
        ):
            start = month + shift
            ax.barh(j, 1, left=start, height=0.43, color=BLUE)
            ax.plot([start + 1, start + day], [j, j], color=GRAY)
            ax.scatter(start + day, j, color=ORANGE, zorder=4, s=14)
        ax.set_yticks(
            range(4), ["Fundamentals", "Delayed text", "Recent text", "Price"]
        )
        ax.set_ylim(-0.6, 4.8)
        ax.set_title(name, loc="left", weight="bold")
        ax.set_xlim(0, 5)
        ax.set_xticks(
            np.arange(5) + 0.5, ["Dec 2019", "Jan 2020", "Feb", "Mar", "Apr target"]
        )
    export(fig, "01_information_timeline")


def performance():
    d = pd.read_csv(OUT / "model_comparison.csv")
    fig, axes = figure(1, 2, height=3.3, sharex=True, sharey=True)
    for market, ax in zip(MARKETS, axes):
        for case, shift, col in zip(ARMS, [-0.12, 0.12], [BLUE, ORANGE]):
            v = d.loc[d.market.eq(market) & d.scenario.eq(case)].set_index("model")
            names = ["M0", "M1", "M1S", "M2", "M3", "M4", "M5", "EOM"]
            ax.scatter(
                v.loc[names].mspe_ratio,
                np.arange(8) + shift,
                s=12,
                color=col,
                label=case.split("_")[1].title(),
            )
        ax.set_yticks(range(8), names)
        ax.set_ylim(7.6, -0.6)
        ax.axvline(1, color=GRAY, ls="--")
        ax.set_title(market, loc="left", weight="bold")
        ax.set_xlabel("MSPE / monthly random walk MSPE")
    axes[0].legend(loc="upper left")
    export(fig, "02_relative_mspe")


def differences(direct):
    source = pd.read_csv(
        OUT / ("direct_timing.csv" if direct else "incremental_sentiment.csv")
    )
    fig, axes = figure(1, 2, height=2.7, sharex=True, sharey=True)
    for ax, market in zip(axes, MARKETS):
        d = source.loc[source.market.eq(market)]
        for idx, case in enumerate(["direct"] if direct else ARMS):
            subset = d.loc[d.family.eq(case) if direct else d.scenario.eq(case)]
            subset = subset.set_index("scenario" if direct else "extended").loc[
                ["M1S", "M3", "M5"]
            ]
            offset = 0 if direct else (idx - 0.5) * 0.24
            color = [BLUE, ORANGE][idx]
            intervals(
                ax,
                subset.mspe_delta,
                subset.ci_low,
                subset.ci_high,
                np.arange(3) + offset,
                color=color,
            )
            if not direct:
                ax.plot(
                    [],
                    [],
                    marker="o",
                    ms=3,
                    color=color,
                    label=case.split("_")[1].title(),
                )
        labels = ["M1S", "M3", "M5"] if direct else ["M1S − M1", "M3 − M2", "M5 − M4"]
        ax.set_yticks(range(3), labels)
        ax.set_ylim(2.5, -0.5)
        ax.set_title(market, loc="left", weight="bold")
        ax.axvline(0, color=GRAY, ls="--")
        ax.set_xlabel(
            ("Recent − delayed" if direct else "Incremental") + " MSPE (USD²/bbl²)"
        )
    if not direct:
        fig.legend(
            *axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2
        )
    export(fig, "04_direct_timing" if direct else "03_incremental_tosi")


if __name__ == "__main__":
    timeline_plot()
    performance()
    differences(False)
    differences(True)
