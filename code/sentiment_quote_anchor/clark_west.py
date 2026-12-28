"""One-sided Clark-West tests for sentiment in the forward monthly forecasts."""

import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests

from experiment import ORIGINS, PAIRS, ROOT, TARGETS, forecast_origin, save
from quotes import SERIES
from timing import PAIRS as MONTHLY_PAIRS
from timing import panel_for, predict, quotes
from monthly_data import SOURCE, TRAIN_START, acquire, read_sources, release
from monthly_models import Tone
from monthly_scores import nw_t

LAGS = 4
QUOTE_AGE = pd.Timedelta(days=8)


def clark_west(actual, small, large):
    gain = (actual - small) ** 2 - (actual - large) ** 2 + (small - large) ** 2
    statistic = float(nw_t(gain, LAGS))
    return statistic, float(norm.sf(statistic))


def rows_for(market, case, actual, forecasts, pairs):
    for restricted, extended in pairs:
        small, large = (forecasts[m].to_numpy() for m in (restricted, extended))
        ratio = np.mean((actual - large) ** 2) / np.mean((actual - small) ** 2)
        statistic, p = clark_west(actual, small, large)
        yield {
            "market": market,
            "case": case,
            "restricted": restricted,
            "extended": extended,
            "n": len(actual),
            "mspe_improvement": 1 - ratio,
            "clark_west_t": statistic,
            "raw_p": p,
        }


def aged_quotes(market):
    code = SERIES[market]
    raw = pd.read_csv(ROOT / f"data/raw/{code}.csv", parse_dates=["observation_date"])
    spot = raw.set_index("observation_date")[code].dropna()
    dates = pd.period_range(TRAIN_START, ORIGINS[-1], freq="M")
    known = [spot.loc[: at - QUOTE_AGE] for at in release(dates, "price")]
    return pd.DataFrame(
        {
            "quote_date": [s.index[-1] for s in known],
            "quote": [s.iloc[-1] for s in known],
        },
        index=dates,
    )


def run():
    acquire(SOURCE)
    _, macro, text, *_ = read_sources(SOURCE)
    tone = Tone(text)
    rows = []
    for market in SERIES:
        nominal, _ = quotes(market)
        panel = panel_for(nominal, macro, market, "nominal_monthly")
        actual = panel.price.loc[TARGETS].to_numpy()
        for case, fast in (("monthly_delayed", False), ("monthly_recent", True)):
            paths = pd.DataFrame(
                [predict(panel, tone, o, 2, fast, True)[0] for o in ORIGINS]
            )
            rows += rows_for(market, case, actual, paths, MONTHLY_PAIRS)
        anchored = panel.join(aged_quotes(market))
        anchored["quote_gap"] = anchored.quote - anchored.price
        paths = pd.DataFrame(
            [forecast_origin(anchored, tone, o, True)[0] for o in ORIGINS]
        )
        rows += rows_for(market, "daily_quote_recent", actual, paths, PAIRS)
    out = pd.DataFrame(rows)
    out["holm_p"] = out.groupby("case").raw_p.transform(
        lambda p: multipletests(p, method="holm")[1]
    )
    save(out, "clark_west")
    return out


if __name__ == "__main__":
    print(run().round(4).to_string(index=False))
