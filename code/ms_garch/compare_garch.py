"""Exploratory comparison of selected MS-GARCH models with GARCH on the test dates."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT / "results/ms_garch"
DRAWS = 4000
SEED = 22017
PAIRS = (
    ("WTI", "MG5-T", "B1", "qlike"),
    ("WTI", "MG5-T", "B1-t", "qlike"),
    ("Brent", "MG5-G", "B1-t", "qlike"),
    ("Brent", "MG0-T", "B1-t", "negative_log_score"),
    ("WTI", "MG0-T", "B1-t", "negative_log_score"),
)


def basic_interval(diff, block):
    n = len(diff)
    starts = np.random.default_rng(SEED).integers(
        0, n - block + 1, (DRAWS, -(-n // block))
    )
    total = np.r_[0, np.cumsum(diff)]
    whole, rest = divmod(n, block)
    draws = (total[starts[:, :whole] + block] - total[starts[:, :whole]]).sum(axis=1)
    if rest:
        draws += total[starts[:, -1] + rest] - total[starts[:, -1]]
    low, high = np.quantile(draws / n, [0.025, 0.975])
    return 2 * diff.mean() - high, 2 * diff.mean() - low


def run():
    single = pd.read_csv(TABLES / "benchmark_forecast_paths.csv")
    switching = pd.read_csv(TABLES / "forecast_paths.csv")
    rows = []
    for market, left, right, loss in PAIRS:
        a, b = (
            frame.loc[
                frame.period.eq("test")
                & frame.market.eq(market)
                & frame.model.eq(model)
            ].set_index("date")[loss]
            for frame, model in ((switching, left), (single, right))
        )
        assert a.index.is_unique and a.index.equals(b.index)
        diff = (a - b).to_numpy()
        for block in (5, 10, 20):
            low, high = basic_interval(diff, block)
            rows.append(
                (
                    market,
                    left,
                    right,
                    loss,
                    len(diff),
                    diff.mean(),
                    low,
                    high,
                    block,
                    DRAWS,
                )
            )
    out = pd.DataFrame(
        rows,
        columns="market left right metric n left_minus_right "
        "basic95_low basic95_high block draws".split(),
    )
    out.to_csv(
        TABLES / "test_garch_comparison.csv",
        index=False,
        float_format="%.12g",
        lineterminator="\n",
    )
    return out


if __name__ == "__main__":
    print(run().round(4).to_string(index=False))
