"""Build dollar price targets and match the news predictors to each forecast date."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/price_prediction"
SAVED = ROOT / "results/sentiment"
sys.path.insert(0, str(ROOT / "code/sentiment"))
from news_data import COVERAGE, INTENSITY, SENTIMENT
from panel import (
    INTERACTIONS,
    LATER_START,
    RISK,
    TRAIN_END,
    VALID_START,
    archived_risk,
    available_asof,
    available_gpr,
)

HISTORY = (
    "origin_price",
    "change_1",
    "change_lag2",
    "change_mean5",
    "change_sd20",
    "last_valid_log_return",
    "log_return_missing",
    "return_rms20",
)
VARIANCES = ("garch_next_variance", "ms_garch_next_variance")
GROUPS = {"P0": HISTORY}
GROUPS["P1"] = (*HISTORY, *RISK)
GROUPS["P2V"] = (*GROUPS["P1"], *VARIANCES)
GROUPS["P2"] = (*GROUPS["P2V"], "prior_high")
GROUPS["P3I"] = (*GROUPS["P1"], *INTENSITY, *COVERAGE)
GROUPS["P3"] = (*GROUPS["P3I"], *SENTIMENT)
GROUPS["P4I"] = (*GROUPS["P2"], *INTENSITY, *COVERAGE)
GROUPS["P4"] = (*GROUPS["P4I"], *SENTIMENT)
GROUPS["P5"] = (*GROUPS["P4"], *INTERACTIONS)
PREDICTORS = GROUPS["P5"]


def save(frame, name):
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(
        OUT / f"{name}.csv", index=False, float_format="%.12g", lineterminator="\n"
    )


def native_targets(raw, h):
    change = raw.price - raw.previous_price
    result = pd.DataFrame(
        {
            "forecast_date": raw.date,
            "cutoff_utc": raw.date + pd.Timedelta(days=1),
            "native_row": np.arange(len(raw)),
            "origin_price": raw.price,
            "target_date": raw.date.shift(-h),
            "actual_price": raw.price.shift(-h),
            "interval_min_price": raw.price.rolling(h + 1).min().shift(-h),
            "change_1": change,
            "change_lag2": change.shift(),
            "change_mean5": change.rolling(5).mean(),
            "change_sd20": change.rolling(20).std(),
            "last_valid_log_return": raw.return_pct.ffill(),
            "log_return_missing": raw.return_pct.isna().astype(int),
            "return_rms20": np.sqrt(
                raw.return_pct.pow(2).rolling(20, min_periods=18).mean()
            ),
        }
    )
    result["actual_change"] = result.actual_price - result.origin_price
    result["label_available_utc"] = result.target_date + pd.Timedelta(days=1)
    result["split"] = np.select(
        [
            result.target_date.le(TRAIN_END),
            result.forecast_date.ge(VALID_START) & result.target_date.lt(LATER_START),
            result.forecast_date.ge(LATER_START) & result.target_date.notna(),
        ],
        ["training", "validation", "later"],
        default="boundary_or_end",
    )
    return result


def archived_clock(market, variable):
    d = archived_risk(market)
    cols = [variable, f"{variable}_source_date", f"{variable}_available_utc"]
    source, available = cols[1:]
    stream = d[cols].dropna().drop_duplicates()
    if (
        stream[available].duplicated().any()
        or not stream[available].eq(stream[source] + pd.Timedelta(days=2)).all()
        or not d.loc[d[available].notna(), available].le(d.cutoff_utc).all()
    ):
        raise ValueError(f"{market}: invalid archived {variable} release clock")
    return stream, d.cutoff_utc.max()


def join_inputs(frame, market, daily, econ, last_fit=None):
    for k in RISK:
        if k == "gpr":
            source, last = available_gpr(), frame.cutoff_utc.max()
        else:
            source, last = archived_clock(market, k)
        frame = available_asof(
            frame, source, f"{k}_available_utc", pd.Timedelta(days=5)
        )
        frame[k] = frame[k].where(frame.cutoff_utc.le(last))
    news = daily.loc[
        daily.complete_eight_window_day,
        [
            "news_day",
            "news_available_utc",
            "latest_file_timestamp_utc",
            *COVERAGE,
            *INTENSITY,
            *SENTIMENT,
        ],
    ]
    frame = available_asof(frame, news, "news_available_utc", pd.Timedelta(days=5))
    frame = frame.merge(econ, on="forecast_date", validate="one_to_one")
    frame[INTERACTIONS[0]] = frame.conflict_tone_mean * frame.prior_high
    frame[INTERACTIONS[1]] = frame.negative_tone_intensity * frame.prior_high
    assert_timing(frame, last_fit)
    return frame


def assert_timing(frame, last_fit=None):
    """Rows that end by last_fit, plus a week, only train the forecast models."""
    assert frame.forecast_date.lt(frame.cutoff_utc).all()
    known_target = frame.target_date.notna()
    assert (
        frame.loc[known_target, "target_date"]
        .ge(frame.loc[known_target, "cutoff_utc"])
        .all()
    )
    for k in (*RISK, "news"):
        stamp = frame[f"{k}_available_utc"]
        known = stamp.notna()
        assert stamp[known].le(frame.loc[known, "cutoff_utc"]).all()
        reference = frame["news_day" if k == "news" else f"{k}_source_date"]
        assert stamp[known].eq(reference[known] + pd.Timedelta(days=2)).all()
        if k == "news":
            assert frame.loc[known, "latest_file_timestamp_utc"].lt(stamp[known]).all()
    held = frame.prior_high.notna()
    if last_fit is not None:
        held &= frame.forecast_date.gt(last_fit + pd.Timedelta(days=7))
    assert frame.loc[held, "regime_fit_end"].lt(frame.loc[held, "cutoff_utc"]).all()


def archive_inputs():
    daily = pd.read_csv(
        SAVED / "sentiment_features.csv",
        parse_dates=["news_day", "news_available_utc", "latest_file_timestamp_utc"],
    )
    saved = pd.read_csv(
        SAVED / "forecast_panel.csv",
        usecols=[
            "market",
            "latest_oil_date",
            "prior_high",
            "garch_next_variance",
        ],
        parse_dates=["latest_oil_date"],
    )
    fits = pd.read_csv(SAVED / "econometric_parameters.csv", parse_dates=["fit_end"])
    return daily, saved, fits
