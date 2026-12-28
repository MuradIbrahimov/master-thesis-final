"""High-state probabilities, first version against revised version (MG0, Student-t)."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "figures_and_tables"))
from fit_ms_garch import MARKETS, design, sample
from model import evaluate
from revised_fit import OUT
from style import BLUE, ORANGE, figure, labels, plt, years


def main():
    stored = json.loads((OUT / "estimates.json").read_text())
    fig, axes = figure(4, 1, height=5.4, sharex=True, sharey=True)
    rows = [
        (market, version, name, color)
        for market in MARKETS
        for version, name, color in (
            ("free", "first version", BLUE),
            ("level", "revised", ORANGE),
        )
    ]
    for ax, (market, version, name, color) in zip(axes, rows):
        _, train, scale = sample(market, "primary")
        y = train[f"{market.lower()}_return_pct"].to_numpy()
        theta = np.array(stored[f"{market}|primary|MG0|T|{version}"])
        path = evaluate(y, design(train, scale, "MG0"), theta, True, keep=True)[2]
        ax.fill_between(train.date, path[:, 1], color=color, lw=0.3)
        ax.set(ylim=(0, 1.35), yticks=(0, 0.5, 1))
        labels(ax, f"{market}, {name}")
        years(ax, boundaries=False)
    axes[-1].set_xlim(train.date.min(), train.date.max())
    fig.supylabel("Filtered probability of the high state", fontsize=8)
    fig.savefig(OUT / "states_first_and_revised.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
