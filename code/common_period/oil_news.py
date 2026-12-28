"""Does the daily oil news measure add to volatility forecasts with one fit through 2019?"""

import sys

import numpy as np
import pandas as pd

from inputs import NEW, risk_series, use_new_inputs
from scoring import ROOT, compare, holm, qlike, save

sys.path.insert(0, str(ROOT / "code/own_sentiment"))
import forecast as F
import news_forecast as N
from periods import TEST_END, TEST_START, TRAIN_END

use_new_inputs(F)
N.LAST = TEST_END


def single_fit(panel):
    """The monthly model of news_forecast.py, with one training set for every test month."""
    terms = {term for model in N.MODELS.values() for term in model}
    panel = panel.replace([np.inf, -np.inf], np.nan).dropna(subset=[*terms, "volatility"])
    ended = panel.target_end.le(TRAIN_END)
    tested = (panel.index >= TEST_START) & panel.target_end.le(TEST_END)
    return pd.concat([
        N.forecast_paths(panel[ended | (tested & (panel.index.to_period("M") == month))])
        for month in panel.index[tested].to_period("M").unique()
    ], ignore_index=True)


def main():
    days = pd.read_csv(NEW / "data/own_sentiment/news_days.csv", parse_dates=["day"], index_col="day")
    rows, kept = [], []
    for market in F.SERIES:
        quotes = F.read_quotes(market)
        paths = single_fit(N.build_panel(quotes, days, risk_series(N.risk_series())))
        paths["position"] = quotes.index.get_indexer(paths.date)
        assert paths.train_n.nunique() == 1
        kept.append(paths.assign(market=market))
        models = {name: paths.assign(loss=qlike(paths.actual, paths[name])) for name in N.MODELS}
        for test, (left, right) in N.TESTS.items():
            rows.append(compare(models[left], models[right], market=market, horizon=N.HORIZON,
                                model="Linear", test=f"oil news {test}"))
    save(pd.concat(kept), "oil_news_paths")
    save(holm(rows), "oil_news_supporting")
    print(holm(rows).to_string(), kept[0].train_n.iloc[0], kept[1].train_n.iloc[0])


if __name__ == "__main__":
    main()
