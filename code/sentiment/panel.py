"""Daily panel of news features and volatility targets."""

import numpy as np
import pandas as pd

from news_data import COVERAGE, GDELT2, INTENSITY, ROOT, SENTIMENT

MARKETS = ("Brent", "WTI")
HORIZONS = (1, 5, 20)
START = pd.Timestamp("2015-02-20")
END = pd.Timestamp("2026-10-26")
PRE_FIT = pd.Timestamp("2014-12-31")
TRAIN_END = pd.Timestamp("2019-12-19")
VALID_START = pd.Timestamp("2020-01-01")
LATER_START = pd.Timestamp("2023-01-01")
HISTORY = ("own1", "own5", "own20", "own60", "lag_return")
RISK = ("vix", "ovx", "gpr")
REGIME = "prior_high"
INTERACTIONS = ("mean_tone_x_prior_high", "negative_tone_x_prior_high")
GROUPS = {"S0": HISTORY}
GROUPS["S1"] = (*GROUPS["S0"], *RISK)
GROUPS["S2"] = (*GROUPS["S1"], *INTENSITY, *COVERAGE)
GROUPS["S3"] = (*GROUPS["S2"], *SENTIMENT)
GROUPS["S2R"] = (*GROUPS["S2"], REGIME)
GROUPS["S4"] = (*GROUPS["S3"], REGIME)
GROUPS["S5"] = (*GROUPS["S4"], *INTERACTIONS)
PREDICTORS = GROUPS["S5"]
TIME_FIELDS = ["date", "previous_date"]
RISK_DATES = [
    "forecast_date",
    "forecast_cutoff_utc",
    "vix_source_date",
    "vix_available_assumed_utc",
    "ovx_source_date",
    "ovx_available_assumed_utc",
]


def load_oil(market):
    rows = pd.read_csv(
        ROOT / f"data/cross_market/{market.lower()}_price_returns.csv",
        parse_dates=TIME_FIELDS,
    )
    expected = pd.to_numeric(rows.return_pct, errors="raise")
    if not expected.notna().eq(rows.valid).all() or not rows.date.is_unique:
        raise ValueError(f"{market}: invalid return record or duplicate native date")
    return rows.sort_values("date").loc[lambda d: d.date.le(END)].reset_index(drop=True)


def available_asof(panel, source, stamp, freshness=None, *, strict=False):
    left = panel.assign(cutoff_utc=panel.cutoff_utc.astype("datetime64[ns]"))
    right = source.assign(**{stamp: source[stamp].astype("datetime64[ns]")})
    if right[stamp].duplicated().any():
        raise ValueError(f"Duplicated source availability times: {stamp}")
    return (
        pd.merge_asof(
            left.sort_values("cutoff_utc"),
            right.sort_values(stamp),
            left_on="cutoff_utc",
            right_on=stamp,
            direction="backward",
            tolerance=freshness,
            allow_exact_matches=not strict,
        )
        .sort_values("forecast_date")
        .reset_index(drop=True)
    )


def price_panel(raw):
    squared = raw.return_pct.pow(2)
    history = pd.DataFrame(
        {
            "latest_oil_date": raw.date,
            "lag_return": raw.return_pct,
            **{f"own{n}": squared.rolling(n).mean() for n in (1, 5, 20, 60)},
            "ewma": squared.ewm(alpha=0.06, adjust=False, min_periods=20).mean(),
        }
    )
    targets = pd.DataFrame(
        {
            "forecast_date": raw.date,
            "native_row": np.arange(len(raw)),
            "target_start": raw.previous_date,
            "cutoff_utc": raw.previous_date - pd.Timedelta(days=1),
        }
    )
    for h in HORIZONS:
        targets[f"target_{h}"] = squared.rolling(h).mean().shift(1 - h)
        targets[f"end_{h}"] = raw.date.shift(1 - h)
        targets[f"matures_{h}"] = targets[f"end_{h}"] + pd.Timedelta(days=1)
    targets = targets.loc[targets.forecast_date.ge(START) & targets.cutoff_utc.notna()]
    return available_asof(targets, history, "latest_oil_date", strict=True)


def assign_split(panel, h):
    return np.select(
        [
            panel[f"end_{h}"].le(TRAIN_END),
            panel.forecast_date.ge(VALID_START) & panel[f"end_{h}"].lt(LATER_START),
            panel.forecast_date.ge(LATER_START) & panel[f"end_{h}"].notna(),
        ],
        ["train", "validation", "later"],
        default="embargo_or_end",
    )


def archived_risk(market):
    data = pd.read_csv(
        GDELT2 / f"{market.lower()}_model_panel.csv",
        usecols=[*RISK_DATES, "vix_lag", "ovx_lag"],
        parse_dates=RISK_DATES,
    ).rename(
        columns={
            "forecast_cutoff_utc": "cutoff_utc",
            "vix_lag": "vix",
            "ovx_lag": "ovx",
            **{
                f"{v}_available_assumed_utc": f"{v}_available_utc"
                for v in ("vix", "ovx")
            },
        }
    )
    for k in ("vix", "ovx"):
        data[f"{k}_available_utc"] = data[f"{k}_available_utc"].dt.tz_convert(None)
    data["cutoff_utc"] = data.cutoff_utc.dt.tz_convert(None)
    return data


def available_gpr():
    raw = pd.read_excel(ROOT / "data/raw/data_gpr_daily_recent.xls", engine="xlrd")
    data = pd.DataFrame(
        {
            "gpr": pd.to_numeric(raw.GPRD, errors="raise"),
            "gpr_source_date": pd.to_datetime(raw.date),
        }
    ).dropna()
    data["gpr_available_utc"] = data.gpr_source_date + pd.Timedelta(days=2)
    return data


def assemble(market, raw, daily, regime_data, last_fit=None):
    panel = price_panel(raw)
    risk = archived_risk(market)
    cutoff_pairs = panel[["forecast_date", "cutoff_utc"]].merge(
        risk[["forecast_date", "cutoff_utc"]],
        on="forecast_date",
        suffixes=("", "_archive"),
        validate="one_to_one",
    )
    if not cutoff_pairs.cutoff_utc.eq(cutoff_pairs.cutoff_utc_archive).all():
        raise ValueError(f"{market}: archived risk cutoff mismatch")
    panel = panel.merge(
        risk, on=["forecast_date", "cutoff_utc"], how="left", validate="one_to_one"
    )
    panel = available_asof(panel, available_gpr(), "gpr_available_utc")
    for k in RISK:
        source, available = panel[f"{k}_source_date"], panel[f"{k}_available_utc"]
        age = (panel.cutoff_utc - source).dt.days
        known = panel[k].notna()
        if not (
            available[known].eq(source[known] + pd.Timedelta(days=2))
            & available[known].le(panel.cutoff_utc[known])
        ).all():
            raise ValueError(
                f"{k}: predictor availability must precede or equal cutoff"
            )
        panel[f"{k}_age_days"] = age
        panel[k] = panel[k].where(age.between(2, 7))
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
    panel = available_asof(panel, news, "news_available_utc", pd.Timedelta(days=5))
    panel["news_age_days"] = (panel.cutoff_utc - panel.news_day).dt.days
    panel = panel.merge(
        regime_data, on="latest_oil_date", how="left", validate="many_to_one"
    )
    panel[INTERACTIONS[0]] = panel.conflict_tone_mean * panel.prior_high
    panel[INTERACTIONS[1]] = panel.negative_tone_intensity * panel.prior_high
    panel.insert(0, "market", market)
    # Weekdays from the cutoff through the target price-interval start, inclusive.
    panel["benchmark_bridge_steps"] = np.busday_count(
        panel.cutoff_utc.to_numpy(dtype="datetime64[D]"),
        panel.target_start.to_numpy(dtype="datetime64[D]") + np.timedelta64(1, "D"),
    )
    for h in HORIZONS:
        panel[f"split_{h}"] = assign_split(panel, h)
    assert_timing(panel, last_fit)
    return panel


def assert_timing(panel, last_fit=None):
    """Rows up to `last_fit` may use states from parameters fitted on the same rows."""
    news = panel.loc[panel.news_day.notna()]
    regime = panel.loc[panel.prior_high.notna()]
    if last_fit is not None:
        regime = regime.loc[regime.forecast_date.gt(last_fit + pd.Timedelta(days=7))]
    checks = [
        panel.cutoff_utc.lt(panel.target_start),
        panel.target_start.lt(panel.forecast_date),
        panel.latest_oil_date.lt(panel.cutoff_utc),
        news.news_available_utc.eq(news.news_day + pd.Timedelta(days=2)),
        news.news_available_utc.le(news.cutoff_utc),
        news.latest_file_timestamp_utc.lt(news.news_available_utc),
        regime.regime_fit_end.lt(regime.cutoff_utc),
        regime.prior_high.between(0, 1),
    ]
    for h in HORIZONS:
        training = panel.loc[panel[f"split_{h}"].eq("train")]
        validation = panel.loc[panel[f"split_{h}"].eq("validation")]
        if len(training) and len(validation):
            checks.append(training[f"matures_{h}"].lt(validation.cutoff_utc.min()))
    if not all(c.all() for c in checks):
        raise ValueError("Forecast timing or label embargo violation")
