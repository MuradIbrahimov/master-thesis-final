"""The six main tests on targets that end with the monthly sentiment test."""

import pandas as pd

from scoring import DAILY_BLOCK, OUT, REPORT_BLOCK, compare, holm, save, squared

SAME_END = pd.Timestamp("2026-05-31")  # last target month of monthly_sentiment.py


def pairs(refit):
    """Benchmark and extended forecasts of each main test, with their target ends."""
    daily = pd.read_csv(OUT / "daily_volatility_paths.csv").assign(target_end=lambda x: x.date)
    news = pd.read_csv(OUT / "conflict_news_paths.csv.gz")
    news = news[news.horizon.eq(5) & news.model.eq("Ridge")]
    reports = pd.read_csv(OUT / "report_score_paths.csv")
    reports = reports[reports.target.eq("price") & reports.score.eq("finbert")]
    for market in ("Brent", "WTI"):
        rows = daily[daily.market.eq(market) & daily.refit.eq(refit)]
        yield (dict(market=market, test="M5 against B1-t"), DAILY_BLOCK,
               rows[rows.model.eq("B1-t")], rows[rows.model.eq("M5")])
    for market in ("Brent", "WTI"):
        rows = news[news.market.eq(market) & news.refit.eq(refit)]
        yield (dict(market=market, horizon=5, model="Ridge", test="tone"), DAILY_BLOCK,
               rows[rows.group.eq("S2")], rows[rows.group.eq("S3")])
    for market in ("Brent", "WTI"):
        rows = reports[reports.market.eq(market) & reports.refit.eq(refit)]
        yield (dict(market=market, test="price: finbert score"), REPORT_BLOCK,
               *(rows.assign(loss=squared(rows.actual, rows[c])) for c in ("control", "extended")))


def table(refit, end):
    rows = []
    for meta, block, *models in pairs(refit):
        kept = [m[pd.to_datetime(m.target_end).le(end)].assign(date=lambda x: pd.to_datetime(x.date))
                for m in models]
        rows.append(compare(*kept, block, **meta))
    return holm(rows).drop(columns=["horizon", "model"])


def main():
    saved = pd.read_csv(OUT / "main_table.csv")
    again = table("once", pd.Timestamp.max)
    if (again.difference - saved.difference).abs().max() > 1e-6 or (again.n != saved.n).any():
        raise ValueError("The saved forecasts do not give the main table")
    result = pd.concat([table(refit, SAME_END).assign(refit=refit) for refit in ("once", "every January")])
    save(result, "main_table_same_end")
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
