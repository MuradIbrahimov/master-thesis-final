"""Monthly oil sentiment after June 2021, from two starting prices."""

import argparse
import sys

import numpy as np
import pandas as pd

from inputs import NEW
from scoring import REPORT_BLOCK, ROOT, compare, holm, save, squared

sys.path[:0] = [str(ROOT / "code/sentiment_quote_anchor"), str(ROOT / "code/sentiment_timing"),
                str(ROOT / "code/monthly_sentiment")]
from clark_west import clark_west
from experiment import TERMS
from monthly_data import PRICE_FILES, SOURCE, acquire, read_sources, release
from monthly_models import SPECS, Tone, design_for, principal_component, ridge
from estimated_tosi import completed
from periods import REFIT_YEARS, TEST_END, TRAIN_END
from timing import panel_for

LOCAL = ROOT / "data/common_period"
HORIZON = 2  # the month after next, seen from the last completed month
SCORES = {
    "monthly_sentiment": LOCAL / "TOSI.xlsx",
    "monthly_sentiment_separate_scores": SOURCE / "data/TOSI.xlsx",
}
QUOTE_AGE = pd.Timedelta(days=8)
LAST_COMPLETE = pd.Period(TEST_END + pd.Timedelta(days=1), "M") - 1  # last month with all quotes
PAIRS = {"start: last monthly average": ("M4", "M5"), "start: latest daily quote": ("E2", "E4")}
AGAINST_QUOTE = {"full model against the quote": ("E0", "E4")}


def monthly(frame, date, column):
    index = pd.PeriodIndex(pd.to_datetime(frame[date]), freq="M")
    series = pd.Series(frame[column].to_numpy(float), index=index).dropna()
    if not series.index.equals(pd.period_range(index[0], series.index[-1], freq="M")):
        raise ValueError(f"{column} has missing months")
    return series


def daily_prices(market):
    code = PRICE_FILES[market]
    raw = pd.read_csv(NEW / f"data/raw/{code}.csv", parse_dates=["observation_date"])
    spot = raw.set_index("observation_date")[code].dropna().loc[:TEST_END]
    first = pd.Period("1987-06" if market == "Brent" else "1986-01", "M")
    means = spot.groupby(spot.index.to_period("M")).mean().loc[first:LAST_COMPLETE]
    return spot, means


def new_controls():
    package = pd.read_excel(SOURCE / "data/Oil_Variables.xlsx")
    production = monthly(package, "Date", "Qoil")
    energy = pd.read_csv(NEW / "data/data_update/processed/observations.csv", low_memory=False)
    world = monthly(energy[energy.variable.eq("world_crude")], "observation_date", "value")
    later = world.loc[production.index[-1]:]
    production = pd.concat([production, production.iloc[-1] * later.iloc[1:] / later.iloc[0]])
    activity = pd.read_excel(LOCAL / "wip.xlsx")
    wip = monthly(activity, activity.columns[0], activity.columns[1])
    stocks = pd.read_excel(LOCAL / "us_crude_stocks.xls", sheet_name="Data 1", skiprows=2)
    stocks = stocks.set_axis(["date", "barrels"], axis=1).dropna().set_index("date").barrels
    change = stocks.groupby(stocks.index.to_period("M")).last().diff() / 1000
    return pd.concat(dict(production=production, wip=wip, inventories=change), axis=1).sort_index().loc["1982-01":]


def new_scores(path):
    """BERT and VADER if the newest file has both, otherwise its TOSI column twice."""
    for sheet in pd.read_excel(path, sheet_name=None).values():
        names = {str(column).strip().lower(): column for column in sheet.columns}
        if {"bert", "vader"} <= set(names):
            date = sheet.columns[0]
            return pd.concat({k: monthly(sheet, date, names[k]) for k in ("bert", "vader")}, axis=1)
    sheet = pd.read_excel(path)
    tosi = monthly(sheet, sheet.columns[0], next(c for c in sheet if "tosi" in str(c).lower()))
    return pd.concat(dict(bert=tosi, vader=tosi), axis=1)


def panels(macro):
    result = {}
    for market in PRICE_FILES:
        spot, price = daily_prices(market)
        panel = panel_for(price, macro, market, "nominal_monthly")
        cutoffs = release(panel.index, "price")
        panel["quote"] = [spot.loc[: at - QUOTE_AGE].iloc[-1] for at in cutoffs]
        panel["quote_gap"] = panel.quote - panel.price
        result[market] = panel
    return result


def issue(train, current):
    """Forecasts from both starting prices for one origin."""
    row = current.iloc[0]
    from_quote = train.assign(price_change=train.price_change - train.quote_gap)
    return dict(
        M4=row.price + ridge(train, current, SPECS["M4"]),
        M5=row.price + ridge(train, current, SPECS["M5"]),
        E0=row.quote,
        E2=row.quote + ridge(from_quote, current, TERMS["E2"]),
        E4=row.quote + ridge(from_quote, current, TERMS["E4"]),
    )


def monthly_refits(panel, tone, origins):
    for origin in origins:
        train, current, _ = design_for(panel, tone, origin, HORIZON, short_text=True)
        yield origin, train, current


def fixed_fit(panel, tone, last_origin, origins):
    """Fit once with what was known at last_origin, then only update the predictors."""
    train, _, _ = design_for(panel, tone, last_origin, HORIZON, short_text=True)
    history = tone.dated.loc[:last_origin]
    _, loading, _ = principal_component(history, tone.reference)
    factor = ((tone.dated - history.mean()) / history.std(ddof=1)) @ loading / np.sqrt(2)
    for origin in origins:
        current = panel.loc[[origin]].assign(tosi=factor.loc[origin])
        yield origin, train, current


def forecasts(panel, tone, first_target, refit):
    last = min(tone.dated.index[-1], panel.index[-1] - HORIZON)
    origins = pd.period_range(first_target - HORIZON, last, freq="M")
    if refit == "every month":
        blocks = [monthly_refits(panel, tone, origins)]
    else:
        start = pd.Period(TRAIN_END, "M")
        blocks = [
            fixed_fit(panel, tone, start if refit == "once" else pd.Period(f"{year - 1}-12", "M"),
                      [o for o in origins if release(o, "price").year == year])
            for year in REFIT_YEARS
            if any(release(o, "price").year == year for o in origins)
        ]
    rows = []
    for block in blocks:
        for origin, train, current in block:
            target = origin + HORIZON
            last_training = train.index[-1] + HORIZON
            if release(last_training, "price") > release(origin, "price"):
                raise ValueError("A training target is not known at the forecast date")
            for model, value in issue(train, current).items():
                rows.append(dict(date=target.to_timestamp(), position=origin.ordinal, model=model,
                                 actual=panel.price.loc[target], prediction=value,
                                 train_n=len(train), last_training_target=str(last_training)))
    paths = pd.DataFrame(rows)
    return paths.assign(loss=squared(paths.actual, paths.prediction))


def tests(paths, **meta):
    models = dict(list(paths.groupby("model")))
    for name, (left, right) in (PAIRS | AGAINST_QUOTE).items():
        a, b = models[left], models[right]
        result = compare(a, b, REPORT_BLOCK, test=name, **meta)
        statistic, p = clark_west(a.actual.to_numpy(), a.prediction.to_numpy(), b.prediction.to_numpy())
        yield result | dict(reduction_pct=-100 * result["difference"] / result["loss_benchmark"],
                            clark_west_t=statistic, clark_west_p=p)


def adjusted(rows):
    """Holm over the four sentiment tests of each version."""
    table = pd.DataFrame(rows)
    main = table.test.isin(PAIRS)
    parts = [holm(part) for _, part in table[main].groupby("version", sort=False)]
    return pd.concat([*parts, table[~main]], ignore_index=True)


def by_period(paths):
    """Where the main result comes from. Written after the results were seen, so no tests."""
    rows = []
    for (market, version), group in paths.groupby(["market", "version"], sort=False):
        if version == "new months only":
            continue
        wide = group.pivot(index="date", columns="model", values="loss")
        for period, part in {
            "2020 to June 2021": wide.loc["2020-01":"2021-06"],
            "July 2021 to February 2026": wide.loc["2021-07":"2026-02"],
            "March to May 2026": wide.loc["2026-03":"2026-05"],
            "2020 to February 2026": wide.loc["2020-01":"2026-02"],
            "June to November 2026": wide.loc["2026-06":"2026-11"],
        }.items():
            for test, (a, b) in PAIRS.items():
                if len(part):
                    rows.append(dict(market=market, version=version, period=period, test=test, n=len(part),
                                     loss_benchmark=part[a].mean(), loss_extended=part[b].mean(),
                                     reduction_pct=100 * (1 - part[b].mean() / part[a].mean())))
    return pd.DataFrame(rows)


def check_archived_sample():
    """The archived files must give the archived 5.76% for WTI before anything is extended."""
    _, macro, text, *_ = read_sources(SOURCE)
    for market, panel in panels(macro).items():
        paths = forecasts(panel, Tone(text), pd.Period("2001-01", "M"), "every month")
        paths = paths[paths.date.le("2021-06-01")]
        for row in tests(paths, market=market):
            print(market, row["test"], row["n"], round(row["reduction_pct"], 2), flush=True)


def run(text, macro, name):
    tone, rows, kept = Tone(text), [], []
    start = pd.Period(TRAIN_END, "M") + 2
    for market, panel in panels(macro).items():
        panel = panel.loc[:LAST_COMPLETE]
        versions = {
            "one fit through 2019": forecasts(panel, tone, start, "once"),
            "refit every January": forecasts(panel, tone, start, "every January"),
            "refit every month from 2001": forecasts(panel, tone, pd.Period("2001-01", "M"), "every month"),
        }
        monthly_paths = versions["refit every month from 2001"]
        versions["new months only"] = monthly_paths[monthly_paths.date.ge("2021-07-01")]
        for version, paths in versions.items():
            rows += tests(paths, market=market, version=version)
            kept.append(paths.assign(market=market, version=version))
    paths = pd.concat(kept)
    paths.to_csv(LOCAL / f"{name}_paths.csv", index=False)
    save(by_period(paths), f"{name}_by_period")
    table = adjusted(rows)
    save(table, name)
    print(table.to_string(), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="only reproduce the archived sample")
    acquire(SOURCE)
    if parser.parse_args().check:
        check_archived_sample()
        return
    macro = new_controls()
    for name, path in SCORES.items():
        run(new_scores(path), macro, name)
    run(completed(new_scores(SCORES["monthly_sentiment"])), macro, "monthly_sentiment_same_end")


if __name__ == "__main__":
    main()
