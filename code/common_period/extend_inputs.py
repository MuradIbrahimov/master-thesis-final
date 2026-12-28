"""Add 27 October to 30 November 2026 to every input of the daily and report experiments."""

import gzip
import json
import shutil
import sys

import numpy as np
import pandas as pd

from inputs import NEW, ROOT, TEST_END, use_new_inputs

for folder in ("sentiment", "gdelt2", "own_sentiment", "connectedness"):
    sys.path.insert(0, str(ROOT / "code" / folder))

LOCAL = ROOT / "data/common_period"
SOURCES = LOCAL / "november"
OLD_END = pd.Timestamp("2026-10-26")
CHECK = pd.Timestamp("2026-03-01")  # the rules are compared with stored values from here
MARKETS = {"Brent": ("DCOILBRENTEU", "brent.xls"), "WTI": ("DCOILWTICO", "wti.xls")}
DELAYS = {
    "next_calendar_day": lambda d: d + pd.Timedelta(days=1),
    "news_two_days": lambda d: d + pd.Timedelta(days=2),
    "two_weekdays": lambda d: d + pd.offsets.BDay(2),
}


def write(frame, name):
    path = NEW / name
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, date_format="%Y-%m-%d")


def same(new, old, name, tolerance=1e-6):
    """Both frames are indexed by date and must agree on every shared column."""
    old = old.reindex(columns=new.columns)
    if not new.index.equals(old.index):
        raise ValueError(f"{name}: dates differ on {new.index.symmetric_difference(old.index)[:5].tolist()}")
    for column in new:
        a, b = new[column], old[column]
        if pd.api.types.is_numeric_dtype(a):
            equal = np.allclose(a.astype(float), b.astype(float), atol=tolerance, rtol=1e-7, equal_nan=True)
        else:
            equal = (a.eq(b) | (a.isna() & b.isna())).all()
        if not equal:
            raise ValueError(f"{name}: {column} does not reproduce the stored values")
    print(f"{name}: {len(new)} old rows reproduced", flush=True)


def extend(name, new, old, key, tolerance=1e-6):
    """Check the overlap, then write the old rows and the later new rows."""
    recent = new[new[key].between(CHECK, OLD_END)].set_index(key)
    same(recent, old[old[key].between(CHECK, OLD_END)].set_index(key), name, tolerance)
    later = new[new[key].gt(OLD_END) & new[key].le(TEST_END)]
    write(pd.concat([old[old[key].le(OLD_END)], later], ignore_index=True), name)
    print(f"{name}: {len(later)} new rows", flush=True)


def until_end(series):
    return series.dropna().sort_index().loc[:TEST_END]


def eia(name):
    sheet = pd.read_excel(SOURCES / name, sheet_name="Data 1", skiprows=2)
    return until_end(pd.Series(sheet.iloc[:, 1].to_numpy(float), pd.to_datetime(sheet.iloc[:, 0])))


def fred(name):
    return until_end(pd.read_csv(SOURCES / name, index_col=0, parse_dates=[0]).iloc[:, 0])


def fund(name, archived):
    """Adjusted closes, rescaled so that they continue the archived level on 26 October."""
    chart = json.loads((SOURCES / name).read_text())["chart"]["result"][0]
    dates = pd.to_datetime(chart["timestamp"], unit="s").normalize()
    close = until_end(pd.Series(chart["indicators"]["adjclose"][0]["adjclose"], dates, dtype=float))
    return close * archived[OLD_END] / close[OLD_END]


def load_series(observations):
    stored = {name: rows.set_index("observation_date").value.dropna().sort_index()
              for name, rows in observations.groupby("variable")}
    gpr = pd.read_excel(SOURCES / "gpr.xls")
    gpr = until_end(pd.Series(gpr.GPRD.to_numpy(float), pd.to_datetime(gpr.date)))
    fresh = {
        "brent": eia("brent.xls"), "wti": eia("wti.xls"), "henry_hub": eia("gas.xls"),
        "heating_oil_spot": eia("heating.xls"), "vix": fred("VIXCLS.csv"), "ovx": fred("OVXCLS.csv"),
        "xle_adjusted_close": fund("xle.json", stored["xle_adjusted_close"]),
        "spy_nav_total": fund("spy.json", stored["spy_nav_total"]), "gpr_original": gpr,
    }
    joined = {}
    for name, values in fresh.items():
        shared = values.index.intersection(stored[name].index)
        shared = shared[shared >= "2026-09-01"]
        gap = (np.log(values[shared]).diff() - np.log(stored[name][shared]).diff()).abs().max()
        print(f"{name}: largest gap in old returns {gap:.2g}, new days {(values.index > OLD_END).sum()}")
        joined[name] = pd.concat([stored[name].loc[:OLD_END], values.loc[OLD_END + pd.Timedelta(days=1):]])
    return joined


def extend_observations(observations, series):
    parts = [observations]
    for name, values in series.items():
        basis = observations.loc[observations.variable.eq(name), "timing_basis"].iloc[-1]
        dates = values.loc[OLD_END + pd.Timedelta(days=1):].index
        parts.append(pd.DataFrame(dict(observation_date=dates, value=values[dates].to_numpy(),
                                       reference_period_end=dates, available_date=[DELAYS[basis](d) for d in dates],
                                       timing_basis=basis, variable=name)))
    result = pd.concat(parts, ignore_index=True)
    write(result, "data/data_update/processed/observations.csv")
    return result


def intervals(prices):
    """Every quote with the quote before it."""
    frame = pd.DataFrame(dict(price=prices, previous_date=prices.index.to_series().shift(),
                              previous_price=prices.shift())).rename_axis("date").reset_index()
    frame["gap_days"] = (frame.date - frame.previous_date).dt.days
    frame["valid"] = frame.price.gt(0) & frame.previous_price.gt(0)
    ratio = (frame.price / frame.previous_price).where(frame.valid)
    return frame.assign(return_pct=100 * np.log(ratio))


def raw_quotes(market):
    code = MARKETS[market][0]
    raw = pd.read_csv(ROOT / f"data/raw/{code}.csv", parse_dates=["observation_date"])
    return raw, raw.set_index("observation_date")[code].dropna()


def extend_oil(series):
    """Quotes, returns and the lagged predictors of the daily volatility models."""
    vix, gpr = series["vix"], series["gpr_original"]
    new_quotes = {}
    for market, (code, _) in MARKETS.items():
        low = market.lower()
        raw, archived = raw_quotes(market)
        quotes = series[low]
        same(quotes.loc[CHECK:archived.index[-1]].to_frame("v"), archived.loc[CHECK:].to_frame("v"), f"{market} quotes")
        added = quotes.loc[OLD_END + pd.Timedelta(days=1):]
        new_quotes[code] = added
        write(pd.concat([raw[raw.observation_date.le(OLD_END)],
                         added.rename_axis("observation_date").rename(code).reset_index()]), f"data/raw/{code}.csv")
        frame = intervals(quotes)
        name = f"data/cross_market/{low}_price_returns.csv"
        extend(name, frame, pd.read_csv(ROOT / name, parse_dates=["date", "previous_date"]), "date")

        rows = frame[frame.valid].copy()
        before = pd.merge_asof(rows[["date"]], vix.rename("vix").rename_axis("at").reset_index(),
                               left_on="date", right_on="at", allow_exact_matches=False)
        rows["gpr_lag1_calendar_day"] = (rows.date - pd.Timedelta(days=1)).map(gpr)
        rows["vix_lag1_observation"], rows["vix_lag_source_date"] = before["vix"].to_numpy(), before["at"].to_numpy()
        rows["gpr_index"], rows["vix_index"] = rows.date.map(gpr), rows.date.map(vix)
        rows["vix_lag_gap_calendar_days"] = (rows.date - rows.vix_lag_source_date).dt.days
        rows["split"] = "test"
        rows = rows.drop(columns="valid").rename(columns={
            "price": f"{low}_price_usd_per_bbl", "previous_price": f"{low}_price_usd_per_bbl_previous_observed",
            "previous_date": "previous_observed_date", "gap_days": "observation_gap_calendar_days",
            "return_pct": f"{low}_return_pct"})
        name = dict(Brent="01_brent_complete_case.csv", WTI="01_wti_robustness.csv")[market]
        old = pd.read_csv(ROOT / "data/processed" / name,
                          parse_dates=["date", "previous_observed_date", "vix_lag_source_date"])
        rows = rows[old.columns].dropna(subset=["gpr_lag1_calendar_day", "vix_lag1_observation"])
        extend(f"data/processed/{name}", rows, old, "date", 1e-5)
        extend_risk(low, frame, series)
    public = pd.DataFrame(new_quotes).rename_axis("observation_date").reset_index()
    public.to_csv(ROOT / "data/raw/oil_quotes_27_october_to_30_november_2026.csv", index=False, lineterminator="\n")
    write(gpr.rename("GPRD").rename_axis("date").reset_index(), "data/raw/gpr_daily.csv")
    gpr.loc[OLD_END + pd.Timedelta(days=1):].rename("GPRD").rename_axis("date").to_csv(
        ROOT / "data/raw/gpr_27_october_to_30_november_2026.csv", lineterminator="\n")


def extend_risk(low, quotes, series):
    """VIX and OVX known two days after their date, at the cutoff of the news models."""
    name = f"data/gdelt2/{low}_model_panel.csv"
    old = pd.read_csv(ROOT / name, low_memory=False)
    columns = ["forecast_date", "forecast_cutoff_utc", "vix_lag", "ovx_lag",
               *[f"{v}_{field}" for v in ("vix", "ovx") for field in ("source_date", "available_assumed_utc")]]
    old = old[columns]
    for column in columns:
        if not column.endswith("_lag"):
            old[column] = pd.to_datetime(old[column], utc=True).dt.tz_localize(None).astype("datetime64[ns]")
    rows = quotes[quotes.valid].rename(columns={"date": "forecast_date"})
    rows = pd.DataFrame(dict(forecast_date=rows.forecast_date,
                             forecast_cutoff_utc=(rows.previous_date - pd.Timedelta(days=1)).astype("datetime64[ns]")))
    for v in ("vix", "ovx"):
        known = series[v].rename(f"{v}_lag").rename_axis(f"{v}_source_date").reset_index()
        known[f"{v}_available_assumed_utc"] = (known[f"{v}_source_date"] + pd.Timedelta(days=2)).astype("datetime64[ns]")
        rows = pd.merge_asof(rows, known, left_on="forecast_cutoff_utc", right_on=f"{v}_available_assumed_utc")
    last = old.forecast_date.max()
    recent = rows[rows.forecast_date.between(CHECK, last)].set_index("forecast_date")
    same(recent, old[old.forecast_date.ge(CHECK)].set_index("forecast_date"), name)
    result = pd.concat([old, rows[rows.forecast_date.gt(last)][columns]])
    for column in columns:
        if column.endswith("_utc"):
            result[column] = pd.to_datetime(result[column]).dt.tz_localize("UTC")
    path = NEW / name
    path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(path, index=False)


def extend_conflict_news():
    """Eight files of GDELT events a day, with the daily rules of code/gdelt2 and code/sentiment."""
    import eight_window_features as E
    import news_data as S

    old_logs = pd.read_csv(ROOT / "data/gdelt/sampled_archive/2026_file_manifest.csv", dtype=str)
    new_logs = pd.read_csv(LOCAL / "november_event_files.csv", dtype=str)
    write(pd.concat([old_logs, new_logs]), "data/gdelt/sampled_archive/2026_file_manifest.csv")
    target = NEW / "data/gdelt/sampled_archive/2026_conflict_events.csv.gz"
    with gzip.open(target, "wt", encoding="utf-8", newline="") as out:
        for i, source in enumerate((ROOT / "data/gdelt/sampled_archive/2026_conflict_events.csv.gz",
                                    LOCAL / "november_events.csv.gz")):
            with gzip.open(source, "rt", encoding="utf-8", newline="") as stream:
                header = stream.readline()
                if i == 0:
                    out.write(header)
                shutil.copyfileobj(stream, out)
    folder = NEW / "data/gdelt2/complement_archive"
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("2026_conflict_events.csv.gz", "2026_file_log.csv"):
        shutil.copy(ROOT / "data/gdelt2/complement_archive" / name, folder / name)
    use_new_inputs(E, S)
    E.OLD, E.NEW = target.parent, folder

    daily, _ = E.year_data(2026)
    complete = daily.complete_eight_window_day
    rate = daily.conflict_rate_per_1000.where(complete)
    three = rate.rolling(3, min_periods=3).mean()
    threat, events = daily.threat_count_sampled.where(complete), daily.all_events_sampled.where(complete)
    daily = daily.assign(
        conflict_rate_1d=rate, conflict_rate_3d=three, conflict_rate_change_3d=three - three.shift(3),
        threat_rate_7d=1000 * threat.rolling(7, min_periods=7).sum() / events.rolling(7, min_periods=7).sum(),
        news_available_utc=daily.news_day + pd.Timedelta(days=2),
        latest_file_timestamp_utc=pd.to_datetime(daily.latest_file_timestamp_utc, format="%Y%m%d%H%M%S"))
    tone = S.daily_event_stats(pd.concat([S.load_events(*paths) for paths in S.year_paths(2026)]))
    daily = S.calendar_features(daily.merge(tone, on="news_day", how="left", validate="one_to_one"))
    name = "results/sentiment/sentiment_features.csv"
    old = pd.read_csv(ROOT / name, parse_dates=["news_day", "news_available_utc", "latest_file_timestamp_utc"])
    daily = daily[old.columns].astype({"tone_event_count": float})
    extend_times(name, daily, old.astype({"tone_event_count": float}))


def extend_times(name, new, old):
    """As extend, but keeps the hour of the last news file."""
    stamps = "latest_file_timestamp_utc"
    recent = new[new.news_day.between(CHECK, OLD_END)].set_index("news_day")
    same(recent, old[old.news_day.between(CHECK, OLD_END)].set_index("news_day"), name)
    later = new[new.news_day.gt(OLD_END) & new.news_day.le(TEST_END)]
    path = NEW / name
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat([old, later]).astype({stamps: str}).replace({stamps: {"NaT": ""}}).to_csv(path, index=False)
    print(f"{name}: {len(later)} new rows, {int(later.complete_eight_window_day.sum())} complete", flush=True)


def extend_oil_news():
    import oil_news as O

    days, _ = O.daily_table(pd.read_csv(LOCAL / "november_oil_files.csv"),
                            pd.read_csv(LOCAL / "november_oil_urls.csv"))
    old = pd.read_csv(ROOT / "data/own_sentiment/news_days.csv", parse_dates=["day"])
    old = old[old.day.le(OLD_END)]
    days = days.rename_axis("day").reset_index()[list(old.columns)]
    same(days[days.day.eq(OLD_END)].set_index("day"), old[old.day.eq(OLD_END)].set_index("day"), "oil news days")
    write(pd.concat([old, days[days.day.gt(OLD_END) & days.day.le(TEST_END)]]), "data/own_sentiment/news_days.csv")


def extend_hybrid(observations, series):
    import prepare_panels as P

    use_new_inputs(P)
    features = {m: P.price_features(series[m]) for m in ("brent", "wti")}
    targets = P.targets_for(features)
    name = "data/data_update/processed/ml_targets.csv"
    ends = [f"target_end_{h}" for h in P.HORIZONS]
    old = pd.read_csv(ROOT / name, parse_dates=["date", *ends])
    done = old[f"target_end_{max(P.HORIZONS)}"].notna() & old.date.ge(CHECK)
    keys = old.loc[done, ["market", "date"]].apply(tuple, axis=1)
    index = targets.set_index(["market", "date"])
    same(index.loc[pd.MultiIndex.from_tuples(keys, names=["market", "date"])],
         old[done].set_index(["market", "date"]), name)
    recent = targets.date.ge(CHECK)
    write(pd.concat([old[old.date.lt(CHECK)], targets[recent]]), name)
    for unchanged in ("data/data_update/processed/ml_predictors.csv", "data/data_update/processed/wti_contracts.csv",
                      "data/connectedness/connectedness_windows.csv"):
        (NEW / unchanged).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / unchanged, NEW / unchanged)


def extend_regime_predictors(observations, series):
    """Connectedness, OVX and production at the previous quote."""
    import prepare as C

    prices = pd.DataFrame({asset: series[name] for asset, name in C.FIELDS.items()}).loc["2024-06-01":]
    returns, starts = pd.DataFrame(index=prices.index), pd.DataFrame(index=prices.index)
    for asset in prices:
        own = intervals(prices[asset].dropna()).set_index("date")
        returns[asset], starts[asset] = own.return_pct, own.previous_date
    six = C.match(returns, starts, list(C.FIELDS))
    windows, _, _ = C.estimate(six, C.WINDOW, "absolute")
    availability = C.quote_availability(observations)
    windows["available"] = windows.date.map(C.window_availability(six, starts, availability, C.WINDOW))

    name = "data/connectedness/connectedness_predictors.csv"
    old = pd.read_csv(ROOT / name, parse_dates=["date", "origin"], low_memory=False, float_precision="round_trip")
    fields = {"vix": ("vix", "value", 7), "ovx": ("ovx", "value", 7), "gpr": ("gpr_original", "value", 7),
              "production": ("us_crude", "yoy_pct", 120)}
    parts = [old]
    for market in C.OILS:
        rows = intervals(series[market.lower()])
        rows = rows[rows.valid & rows.date.ge(CHECK)].reset_index(drop=True)
        frame = pd.DataFrame(dict(date=rows.date, origin=rows.previous_date, y=rows.return_pct))
        for column, (variable, field, age) in fields.items():
            known = observations[observations.variable.eq(variable) & observations[field].notna()]
            known = known.sort_values(["available_date", "observation_date"])
            known = known[known.observation_date.eq(known.observation_date.cummax())]
            frame[column] = pd.merge_asof(frame[["origin"]], known[["available_date", field]], left_on="origin",
                                          right_on="available_date", tolerance=pd.Timedelta(days=age))[field]
        matched, keep = C.align(frame.origin, windows)
        frame["s"] = matched.tci.where(keep)
        mine = old[old.market.eq(market)]
        same(frame[frame.date.le(OLD_END)].set_index("date"), mine[mine.date.ge(CHECK)].set_index("date"),
             f"{market} regime predictors")
        later = frame[frame.date.gt(OLD_END)].copy()
        later["native_row"] = mine.native_row.iloc[-1] + 1 + np.arange(len(later))
        parts.append(later.assign(market=market, split="later"))
    path = NEW / name
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(parts).to_csv(path, index=False, date_format="%Y-%m-%d", float_format="%.17g")


def main():
    dates = ["observation_date", "reference_period_end", "original_release_date", "available_date", "vintage_date"]
    observations = pd.read_csv(ROOT / "data/data_update/processed/observations.csv", low_memory=False, parse_dates=dates)
    series = load_series(observations)
    observations = extend_observations(observations, series)
    extend_oil(series)
    extend_conflict_news()
    extend_oil_news()
    sys.path.insert(0, str(ROOT / "code/data_update"))
    extend_hybrid(observations, series)
    extend_regime_predictors(observations, series)


if __name__ == "__main__":
    main()
