import numpy as np
import pandas as pd

import forecast as F
import news_forecast as W
import oil_news as N
import reports as R
from oil_direction import direction
from oil_rules_blind import direction as blind_direction


def simulated(signal=0.0, seed=3):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("1998-01-01", "2026-10-27")
    releases = [d for d in pd.date_range("1998-05-08", "2026-10-08", freq="MS") + pd.Timedelta(days=7)]
    table = pd.DataFrame(
        dict(report=[str(d.to_period("M")) for d in releases], release=releases)
    )
    for name in ("finbert", "vader", "negative_share"):
        table[name] = rng.normal(size=len(table))
    table["late_pdf"] = False
    table["finbert_change"] = table.finbert.diff()
    current = np.searchsorted(table.release, days, side="left") - 1
    tone = np.where(current >= 0, table.finbert.to_numpy()[current], 0)
    returns = 2 * np.exp(signal * tone) * rng.standard_normal(len(days)) / 100
    return pd.Series(50 * np.exp(np.cumsum(returns)), index=days), table


def test_forecasts_ignore_the_future():
    quotes, table = simulated()
    cut = pd.Timestamp("2015-06-08")
    changed, later = quotes.copy(), table.copy()
    changed[changed.index > cut] *= 3
    later.loc[later.release > cut, ["finbert", "vader"]] += 5
    for kind in F.CONTROLS:
        for score in ("finbert", "component"):
            a = F.forecast_paths(F.build_panel(quotes, table), kind, score)
            b = F.forecast_paths(F.build_panel(changed, later), kind, score)
            columns = ["naive", "control", "extended"]
            keep = a.release <= cut
            assert keep.sum() > 100
            np.testing.assert_allclose(a.loc[keep, columns], b.loc[keep, columns])


def test_training_targets_end_before_the_forecast():
    quotes, table = simulated()
    panel = F.build_panel(quotes, table)
    assert (panel.quote_date <= panel.release).all()
    done = panel.dropna(subset=["target_end"])
    assert (done.target_end > done.release).all()


def test_planted_signal_is_found_and_noise_is_not():
    for signal, found in ((0.3, True), (0.0, False)):
        quotes, table = simulated(signal)
        paths = F.forecast_paths(F.build_panel(quotes, table), "volatility", "finbert")
        result = F.compare(paths, "volatility", "control", "extended", ("test",))
        assert (result["raw_p"] < 0.01 and result["difference"] < 0) == found


def test_negative_quote_breaks_only_its_window():
    quotes = F.read_quotes("WTI")
    dates = pd.to_datetime(["2020-03-11", "2020-04-07", "2020-05-12"])
    panel = F.build_panel(quotes, pd.DataFrame(dict(release=dates)))
    assert panel.volatility.isna().tolist() == [False, True, False]
    assert panel.price.notna().all()


def test_sentence_rule():
    blocks = [
        "World Oil Markets\n",
        "Crude oil prices rose in the U.S. Gulf Coast mar-\nket last month. Natural gas "
        "use fell because of the mild winter weather.",
        "Brent 71.2 72.3 74.1 75.0 76.2 77.1 78.0 79.3.",
        "OPEC agreed to cut output by 1.5 million barrels per day",
    ]
    assert R.oil_sentences(blocks) == [
        "Crude oil prices rose in the U.S. Gulf Coast market last month."
    ]


def test_archive_table():
    row = '<tr><td>{}</td><td><a href="/outlooks/steo/archives/{}.pdf">PDF</a></td></tr>'
    html = row.format("1/8/2002", "jan02") + row.format("12/06/2001", "dec01")
    table = R.parse_index(html)
    assert table.file.tolist() == ["dec01.pdf", "jan02.pdf"]
    assert table.release.dt.day.tolist() == [6, 8]


def test_oil_direction():
    examples = {
        "Crude oil production fell by 1 million barrels per day.": 1,
        "Crude oil production is expected to increase next year.": -1,
        "World oil demand is projected to grow in 2003.": 1,
        "Slower growth in oil consumption is expected this year.": -1,
        "Global oil inventories will draw down in the third quarter.": 1,
        "We expect larger declines in crude oil inventories.": 1,
        "The Brent crude oil price fell to $43 per barrel.": -1,
        "Unplanned supply disruptions increased in Libya.": 1,
        "Unplanned supply disruptions decreased in Libya.": -1,
        "WTI crude oil averages $2 per barrel less than Brent prices.": 0,
        "Crude oil is shipped through the canal.": 0,
        "Lower-48 crude oil production will rise by 65,000 barrels per day.": -1,
    }
    assert {s: direction(s) for s in examples} == examples


def test_blind_rules_read_simple_statements():
    examples = {
        "Crude oil production fell by 1 million barrels per day.": 1,
        "Crude oil production is expected to increase next year.": -1,
        "World oil demand is projected to grow in 2003.": 1,
        "The Brent crude oil price fell to $43 per barrel.": -1,
        "Crude oil is shipped through the canal.": 0,
    }
    assert {s: blind_direction(s) for s in examples} == examples


def test_news_direction():
    examples = {
        "oil falls by 3 over opec russias plan to boost output": -1,
        "oil prices rise after attack on tanker": 1,
        "oil slides as demand weakens": -1,
        "crude oil exports resume from libya": -1,
        "chinese refiners begin run cuts as iran war tightens oil supply": 1,
        "oil prices bounce back overnight": 0,
    }
    assert {t: N.news_direction(t) for t in examples} == examples
    url = "https://a.com/news/2020/03/10/saudi-arabia-increase-oil-output/123.html?x=oil"
    assert N.headline(url) == "saudi arabia increase oil output"


def test_news_day_ends_before_the_price():
    stamps = pd.Series(["20200101150000", "20200101180000", "20200102150000"])
    assert N.news_day(stamps).dt.day.tolist() == [1, 2, 2]


def news_example(signal=0.0, seed=5):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2015-02-20", "2026-10-26")
    level = pd.Series(rng.normal(size=len(dates)), index=dates).ewm(span=10).mean()
    level /= level.std()
    days = pd.DataFrame(
        dict(
            tagged=np.exp(5 + 0.3 * level),
            articles=16000.0,
            headlines=40.0,
            direction_sum=rng.integers(-15, 16, len(dates)) * 1.0,
        ),
        index=dates,
    )
    quotes = dates[dates.dayofweek < 5]
    known = level.shift(1).fillna(0).reindex(quotes).to_numpy()
    returns = 2 * np.exp(signal * known) * rng.standard_normal(len(quotes)) / 100
    risk = {k: pd.Series(20 + rng.random(len(dates)), index=dates) for k in ("vix", "ovx", "gpr")}
    return pd.Series(50 * np.exp(np.cumsum(returns)), index=quotes), days, risk


def test_news_forecasts_ignore_the_future():
    quotes, days, risk = news_example()
    cut = pd.Timestamp("2022-06-15")
    changed = [x.copy() for x in (quotes, days, *risk.values())]
    for x in changed:
        x[x.index > cut] *= 1 + 2 * np.random.default_rng(1).random()
    changed[1].loc[changed[1].index > cut, "tagged"] *= 3
    a = W.forecast_paths(W.build_panel(quotes, days, risk))
    b = W.forecast_paths(W.build_panel(changed[0], changed[1], dict(zip(risk, changed[2:]))))
    keep = a.date <= cut
    assert keep.sum() > 400
    names = list(W.MODELS)
    np.testing.assert_allclose(a.loc[keep, names], b.loc[b.date.isin(a.date[keep]), names])


def test_news_signal_is_found_and_noise_is_not():
    for signal, found in ((0.5, True), (0.0, False)):
        quotes, days, risk = news_example(signal)
        paths = W.forecast_paths(W.build_panel(quotes, days, risk))
        result, _ = W.compare(paths, quotes, "amount", ("test",))
        assert (result["raw_p"] < 0.01 and result["difference"] < 0) == found


def test_risk_is_the_latest_close_before_the_quote():
    risk = W.risk_series()
    dates = pd.DatetimeIndex(["2020-01-10", "2020-01-13"])
    np.testing.assert_allclose(W.known_by(dates, risk["vix"], 1), [12.54, 12.56])
    np.testing.assert_allclose(W.known_by(dates[:1], risk["ovx"], 1), [33.22])
