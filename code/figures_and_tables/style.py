from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/figures_and_tables"
BLUE, ORANGE, GRAY = "#24649a", "#c25820", "#58636e"
VALIDATION, TEST = "Validation 2016–19", "Test 2020–26"
MARKETS = ("Brent", "WTI")
COLORS = (BLUE, ORANGE, "#337d70", "#825b9b", "#9d8031", GRAY)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "axes.grid": True, "grid.color": "#e0e5e9", "grid.linewidth": 0.45,
    "savefig.dpi": 300, "svg.fonttype": "none", "svg.hashsalt": "oil-thesis",
    "legend.frameon": False, "lines.linewidth": 0.85,
})


def csv(path, dates=()):
    return pd.read_csv(ROOT / f"{path}.csv", parse_dates=list(dates), float_precision="round_trip")


def result(path, dates=()):
    return csv(f"results/{path}", dates)


def panel(market, complete=False):
    source = "01_wti_robustness" if market == "WTI" else (
        "01_brent_complete_case" if complete else "01_brent_max"
    )
    return csv(f"data/processed/{source}", ["date"])


def figure(rows=1, cols=1, height=2.6, **kwargs):
    return plt.subplots(rows, cols, figsize=(6.6, height), layout="constrained", **kwargs)


def export(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=300)
    svg = OUT / f"{name}.svg"
    fig.savefig(svg, metadata={"Date": None})
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text(encoding="utf-8").splitlines()) + "\n",
                   encoding="utf-8", newline="\n")
    plt.close(fig)


def years(ax, boundaries=True):
    ax.xaxis.set_major_locator(mdates.YearLocator(4))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    if boundaries:
        for year in ("2016", "2020"):
            ax.axvline(pd.Timestamp(year), color=GRAY, ls="--", lw=0.65)


def family_color(model):
    return ORANGE if model.lower().endswith("-t") else BLUE


def labels(ax, label):
    ax.text(0.01, 0.96, label, transform=ax.transAxes, ha="left", va="top",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.88, "pad": 1})


def intervals(ax, values, low, high, y, color=BLUE):
    values, low, high, y = map(np.asarray, (values, low, high, y))
    valid = np.isfinite(low) & np.isfinite(high)
    ax.hlines(y[valid], low[valid], high[valid], color=color, lw=0.9)
    ax.scatter(values[valid], y[valid], color=color, s=12, zorder=3)
    ax.scatter(values[~valid], y[~valid], color=color, marker="x", s=15, zorder=3)
