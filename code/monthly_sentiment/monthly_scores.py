"""Price forecast scores and tests on squared losses."""

import hashlib

import numpy as np
import pandas as pd
from scipy.stats import norm, t
from statsmodels.stats.multitest import multipletests

from monthly_models import PRIMARY

KEY = ["market", "scenario", "horizon"]
DRAWS = 9999
EXPLORATORY_H1 = (
    ("M2", "M4"),
    ("M5", "M6"),
    ("M2", "M3_BERT"),
    ("M2", "M3_VADER"),
    ("M4", "M5_BERT"),
    ("M4", "M5_VADER"),
    ("XGB_M2", "XGB_M5"),
    ("M0", "XGB_M5"),
    ("M0", "MS_mean"),
    ("M0", "BVAR"),
)


def metrics(data):
    observed = data.actual.to_numpy()
    pred = data.prediction.to_numpy()
    anchor = data.origin_price.to_numpy()
    error = pred - observed
    mspe = np.mean(error**2)
    rw = np.mean((anchor - observed) ** 2)
    return dict(
        n=len(data),
        mae=np.abs(error).mean(),
        rmse=np.sqrt(mspe),
        mspe=mspe,
        mspe_ratio=mspe / rw,
        oos_r2=1 - mspe / rw,
        directional_accuracy=np.mean(
            np.sign(pred - anchor) == np.sign(observed - anchor)
        ),
    )


def parts(data):
    return [(name, d.sort_values("origin")) for name, d in data.groupby("model")]


def bootstrap(delta, periods, block, key):
    seed = int.from_bytes(hashlib.sha256(str(key).encode()).digest()[:4], "little")
    rng = np.random.default_rng(seed)
    runs = np.split(delta, np.flatnonzero(np.diff(periods) != 1) + 1)
    effective = sum(len(run) / block for run in runs if len(run) > block)
    if effective < 4:
        return np.nan, np.nan, np.nan, effective
    totals = np.zeros(DRAWS)
    for run in runs:
        length = len(run)
        if length <= block:
            totals += run.sum()
            continue
        full, tail = divmod(length, block)
        double_sum = np.r_[0, np.cumsum(np.tile(run, 2))]
        idx = rng.integers(0, length, size=(DRAWS, full + bool(tail)))
        starts = idx[:, :full]
        totals += (double_sum[starts + block] - double_sum[starts]).sum(axis=1)
        if tail:
            starts = idx[:, -1]
            totals += double_sum[starts + tail] - double_sum[starts]
    means = totals / len(delta)
    centered = means - means.mean()
    observed = delta.mean()
    low, high = observed - np.quantile(centered, [0.975, 0.025])
    p = (1 + (np.abs(centered) >= abs(observed)).sum()) / (DRAWS + 1)
    return low, high, p, effective


def nw_t(values, bandwidth):
    n = len(values)
    centered = values - values.mean()
    variance = centered @ centered / n
    for lag in range(1, bandwidth + 1):
        variance += (
            2 * (1 - lag / (bandwidth + 1)) * (centered[lag:] @ centered[:-lag]) / n
        )
    return values.mean() / np.sqrt(variance / n) if variance > 0 else np.nan


def compare(models, pair, meta, block=None):
    left, right = (models[m] for m in pair)
    np.testing.assert_array_equal(left.origin, right.origin)
    np.testing.assert_array_equal(left.target, right.target)
    np.testing.assert_array_equal(left.actual, right.actual)
    h = meta["horizon"]
    block = block or max(6, 2 * h)
    a = left.prediction.to_numpy()
    b = right.prediction.to_numpy()
    y = left.actual.to_numpy()
    baseline = (y - a) ** 2
    delta = (y - b) ** 2 - baseline
    origin = pd.PeriodIndex(left.origin, freq="M").asi8
    low, high, p, eff = bootstrap(delta, origin, block, (*meta.values(), pair, block))
    return dict(
        **meta,
        restricted=pair[0],
        extended=pair[1],
        n=len(delta),
        first_target=str(left.target.iloc[0]),
        last_target=str(left.target.iloc[-1]),
        mspe_delta=delta.mean(),
        mspe_improvement=-delta.mean() / baseline.mean(),
        ci_low=low,
        ci_high=high,
        raw_p=p,
        block=block,
        effective_blocks=eff,
    )


def adjust(rows):
    table = pd.DataFrame(rows)
    mask = table.raw_p.notna()
    table.loc[mask, "holm_p"] = multipletests(table.loc[mask, "raw_p"], method="holm")[
        1
    ]
    return table


def summarize(forecasts):
    main, exploratory, robustness, diagnostics, score_rows = ([] for _ in range(5))
    for (market, scenario, horizon), frame in forecasts.groupby(KEY):
        meta = dict(market=market, scenario=scenario, horizon=horizon)
        models = dict(parts(frame))
        score_rows.extend(
            dict(
                **meta,
                model=name,
                first_target=str(d.target.iloc[0]),
                last_target=str(d.target.iloc[-1]),
                **metrics(d),
            )
            for name, d in models.items()
        )
        if scenario != "primary_real":
            robustness.extend(
                compare(models, pair, dict(**meta, case=scenario)) for pair in PRIMARY
            )
            continue
        if horizon == 1:
            for pair in PRIMARY:
                main.append(compare(models, pair, meta))
                robustness.append(
                    compare(models, pair, dict(**meta, case="block_12"), block=12)
                )
            exploratory.extend(compare(models, pair, meta) for pair in EXPLORATORY_H1)
            target = frame.target
            cases = {
                "exclude_financial_crisis": ~target.between("2007-12", "2009-06"),
                "exclude_oil_disruption": ~target.between("2020-03", "2020-12"),
                "through_2010": target.le("2010-12"),
                "from_2011": target.ge("2011-01"),
            }
            for case, mask in cases.items():
                subset = dict(parts(frame.loc[mask]))
                robustness.extend(
                    compare(subset, pair, dict(**meta, case=case)) for pair in PRIMARY
                )
            diagnostics.extend(test_diagnostics(models, meta))
        else:
            pairs = (*PRIMARY, ("M2", "M4"), ("M5", "M6"))
            exploratory.extend(compare(models, pair, meta) for pair in pairs)
    return (
        pd.DataFrame(score_rows),
        adjust(main),
        adjust(exploratory),
        pd.DataFrame(robustness),
        pd.DataFrame(diagnostics),
    )


def test_diagnostics(models, meta):
    rows = []
    for method, restricted, extended in (
        ("DM-HLN", "M1", "MS_mean"),
        ("DM-HLN", "M5", "XGB_M5"),
        ("Clark-West", "M0", "M1"),
    ):
        left, right = models[restricted], models[extended]
        np.testing.assert_array_equal(left.origin, right.origin)
        origin = pd.PeriodIndex(left.origin, freq="M").asi8
        assert (np.diff(origin) == 1).all()
        y, a, b = (
            left.actual.to_numpy(),
            left.prediction.to_numpy(),
            right.prediction.to_numpy(),
        )
        delta = (y - a) ** 2 - (y - b) ** 2
        n = len(y)
        bandwidth = max(meta["horizon"] - 1, int(4 * (n / 100) ** (2 / 9)))
        if method == "Clark-West":
            stat = nw_t(delta + (a - b) ** 2, bandwidth)
            p = norm.sf(stat)
        else:
            stat = nw_t(delta, bandwidth) * np.sqrt((n - 1) / n)  # HLN at h=1.
            p = 2 * t.sf(abs(stat), n - 1)
        rows.append(
            dict(
                **meta,
                method=method,
                model_a=restricted,
                model_b=extended,
                n=n,
                hac_bandwidth=bandwidth,
                statistic=stat,
                p_diagnostic=p,
            )
        )
    return rows
