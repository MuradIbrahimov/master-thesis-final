"""Losses, block bootstrap and output shared by all common-period experiments."""

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/common_period"
sys.path.insert(0, str(ROOT / "code"))

DRAWS = 9999
DAILY_BLOCK = 20
REPORT_BLOCK = 6
LARGE_GAP = 8


def qlike(actual, forecast):
    forecast = np.asarray(forecast, float)
    if not (np.isfinite(forecast).all() and (forecast > 0).all()):
        raise ValueError("Volatility forecasts must be positive")
    return np.log(forecast) + np.asarray(actual, float) / forecast


def squared(actual, forecast):
    return (np.asarray(actual, float) - np.asarray(forecast, float)) ** 2


def bootstrap(delta, position, block, key):
    """Recentred moving-block bootstrap that never joins rows across a long gap."""
    delta, position = np.asarray(delta, float), np.asarray(position)
    if not (np.diff(position) > 0).all():
        raise ValueError("Loss differences must be in time order")
    segments = np.split(delta, np.flatnonzero(np.diff(position) > LARGE_GAP) + 1)
    effective = sum(len(s) for s in segments if len(s) > block) / block
    if effective < 4:
        return dict(low95=np.nan, high95=np.nan, raw_p=np.nan)
    seed = int.from_bytes(hashlib.sha256("|".join(map(str, key)).encode()).digest()[:4], "little")
    rng = np.random.default_rng(seed)
    sums = np.zeros(DRAWS)
    for segment in segments:
        if len(segment) <= block:
            sums += segment.sum()
            continue
        full, tail = divmod(len(segment), block)
        starts = rng.integers(0, len(segment) - block + 1, (DRAWS, full + bool(tail)))
        total = np.r_[0, np.cumsum(segment)]
        whole = starts[:, :full]
        sums += (total[whole + block] - total[whole]).sum(axis=1)
        if tail:
            last = starts[:, -1]
            sums += total[last + tail] - total[last]
    centered = sums / len(delta)
    centered -= centered.mean()
    estimate = delta.mean()
    low, high = estimate - np.quantile(centered, [0.975, 0.025])
    p = (1 + (np.abs(centered) >= abs(estimate)).sum()) / (DRAWS + 1)
    return dict(low95=low, high95=high, raw_p=p)


def compare(left, right, block=DAILY_BLOCK, **meta):
    """Score `right` against the benchmark `left`."""
    a, b = (f.sort_values("position").reset_index(drop=True) for f in (left, right))
    if len(a) != len(b) or not a.date.equals(b.date) or not np.allclose(a.actual, b.actual, rtol=1e-6):
        raise ValueError(f"The two models are not scored on the same dates: {meta}")
    delta = b.loss - a.loss
    return dict(
        **meta,
        n=len(delta),
        first_date=a.date.min().date(),
        last_date=a.date.max().date(),
        loss_benchmark=a.loss.mean(),
        loss_extended=b.loss.mean(),
        difference=delta.mean(),
        **bootstrap(delta, a.position, block, tuple(meta.values())),
    )


def holm(rows, column="holm_p"):
    table = pd.DataFrame(rows)
    known = table.raw_p.notna()
    table[column] = np.nan
    if known.any():
        table.loc[known, column] = multipletests(table.raw_p[known], method="holm")[1]
    return table


def save(frame, name):
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / f"{name}.csv", index=False, float_format="%.10g", lineterminator="\n")
