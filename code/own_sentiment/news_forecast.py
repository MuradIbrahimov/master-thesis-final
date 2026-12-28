"""Test whether daily oil news improves volatility forecasts."""

import numpy as np
import pandas as pd

import forecast as F
from reports import DATA, ROOT

HORIZON = 5
FIRST = pd.Timestamp("2020-01-01")
LAST = pd.Timestamp("2026-10-26")
BLOCK = 20
MIN_HEADLINES = 20
HISTORY = ("log_var5", "log_var20", "log_var60", "size1", "change5")
RISK = ("log_vix", "log_ovx", "log_gpr")
AMOUNT = ("amount1", "amount7")
DIRECTION = ("direction7", "direction7_size")
MODELS = {
    "base": (*HISTORY, *RISK),
    "amount": (*HISTORY, *RISK, *AMOUNT),
    "both": (*HISTORY, *RISK, *AMOUNT, *DIRECTION),
}
# (without the news part, with it)
TESTS = {"amount": ("base", "amount"), "direction": ("amount", "both")}
PERIODS = {
    "2020-2022": lambda d: d.dt.year <= 2022,
    "2023-2026": lambda d: d.dt.year >= 2023,
    "2020": lambda d: d.dt.year == 2020,
    "2022": lambda d: d.dt.year == 2022,
    "2026": lambda d: d.dt.year == 2026,
    "without 2020": lambda d: d.dt.year != 2020,
}


def known_by(dates, source, lag, limit=7):
    """Last value dated at least `lag` days before each date and not too old."""
    left = pd.DataFrame(dict(date=dates, cutoff=dates - pd.Timedelta(days=lag)))
    right = source.dropna().rename("value").rename_axis("cutoff").sort_index()
    age = pd.Timedelta(days=limit - lag)
    merged = pd.merge_asof(left, right.reset_index(), on="cutoff", tolerance=age)
    return merged.value.to_numpy()


def risk_series():
    """Daily VIX and OVX closes, collected from the archived OVX panels, and GPR."""
    panels = [
        pd.read_csv(ROOT / f"results/ovx/11a_{market.lower()}_matched_sample.csv")
        for market in F.SERIES
    ]
    series = {}
    for name in ("vix", "ovx"):
        # Closes on quote dates, then the closes used as lags on other dates.
        parts = [
            pd.Series(p[value].to_numpy(float), index=pd.to_datetime(p[date]))
            for date, value in (("date", f"{name}_same_day_raw"), (f"{name}_source_date", f"{name}_lag"))
            for p in panels
        ]
        closes = pd.concat(parts).dropna()
        closes = closes[closes.index.notna()]
        if closes.groupby(level=0).agg(np.ptp).max() > 1e-6:
            raise ValueError(f"{name}: the archived panels disagree")
        series[name] = closes[~closes.index.duplicated()].sort_index()
    gpr = pd.read_excel(ROOT / "data/raw/data_gpr_daily_recent.xls", engine="xlrd")
    series["gpr"] = pd.Series(gpr.GPRD.to_numpy(float), index=pd.to_datetime(gpr.date))
    return series


def news_features(days):
    """Seven-day and one-day news against the 90 days before that day."""

    def total(column, window, need):
        return days[column].rolling(window, min_periods=need).sum()

    share = {w: total("tagged", w, n) / total("articles", w, n) for w, n in ((1, 1), (7, 5), (90, 60))}
    tone = {w: total("direction_sum", w, n) / total("headlines", w, n) for w, n in ((7, 5), (90, 60))}
    gap = (tone[7] - tone[90]).where(total("headlines", 7, 5) >= MIN_HEADLINES)
    return pd.DataFrame(
        dict(
            amount1=np.log(share[1] / share[90]),
            amount7=np.log(share[7] / share[90]),
            direction7=gap,
            direction7_size=gap.abs(),
        )
    ).replace([np.inf, -np.inf], np.nan)


def build_panel(quotes, days, risk):
    """Row t uses quotes and news up to day t. The target is the next five returns."""
    price = quotes.to_numpy(float)
    log_price = np.log(np.where(price > 0, price, np.nan))
    returns = pd.Series(100 * np.diff(log_price, prepend=np.nan), index=quotes.index)
    squared = returns**2
    panel = pd.DataFrame(
        {
            f"log_var{k}": np.log(squared.rolling(k).mean().clip(lower=F.FLOOR))
            for k in (5, 20, 60)
        }
    )
    panel["size1"] = returns.abs()
    panel["change5"] = returns.rolling(5).sum()
    panel["volatility"] = squared.rolling(HORIZON).mean().shift(-HORIZON)
    panel["target_end"] = pd.Series(quotes.index, index=quotes.index).shift(-HORIZON)
    # VIX and OVX close after the oil price, so use the day before. GPR takes two days.
    for name, lag in (("vix", 1), ("ovx", 1), ("gpr", 2)):
        panel[f"log_{name}"] = np.log1p(known_by(quotes.index, risk[name], lag))
    return panel.join(news_features(days))


def forecast_paths(panel, models=MODELS):
    """Refit each month on targets that had ended before the month began."""
    terms = list(dict.fromkeys(t for model in models.values() for t in model))
    panel = panel.replace([np.inf, -np.inf], np.nan).dropna(subset=[*terms, "volatility"])
    outputs = []
    held = panel[(panel.index >= FIRST) & (panel.index <= LAST)]
    for month, part in held.groupby(held.index.to_period("M")):
        train = panel[panel.target_end < month.start_time]
        target = np.log(train.volatility.clip(lower=F.FLOOR)).to_numpy()
        rows = pd.DataFrame(dict(actual=part.volatility, train_n=len(train)))
        for name, columns in models.items():
            design = np.c_[np.ones(len(train)), train[list(columns)]]
            beta = np.linalg.lstsq(design, target, rcond=None)[0]
            smear = np.exp(target - design @ beta).mean()
            # Keep predictors inside the range seen in training.
            new = part[list(columns)].clip(
                train[list(columns)].min(), train[list(columns)].max(), axis=1
            )
            rows[name] = np.exp(np.c_[np.ones(len(new)), new] @ beta) * smear
        outputs.append(rows)
    return pd.concat(outputs).rename_axis("date").reset_index()


def compare(paths, quotes, test, label):
    left, right = TESTS[test]
    base = F.loss("volatility", paths.actual, paths[left])
    delta = (F.loss("volatility", paths.actual, paths[right]) - base).to_numpy()
    position = quotes.index.get_indexer(paths.date)
    low, high, p, _ = F.bootstrap(delta, position, BLOCK, (*label, test))
    return dict(
        n=len(delta),
        loss_without=base.mean(),
        difference=delta.mean(),
        low95=low,
        high95=high,
        raw_p=p,
    ), delta


def main():
    days = pd.read_csv(DATA / "news_days.csv", parse_dates=["day"], index_col="day")
    without_risk = {
        name: tuple(t for t in terms if t not in RISK) for name, terms in MODELS.items()
    }
    tests, extra, periods, saved = [], [], [], []
    for market in F.SERIES:
        quotes = F.read_quotes(market)
        panel = build_panel(quotes, days, risk_series())
        paths = forecast_paths(panel)
        saved.append(paths.assign(market=market))
        plain = forecast_paths(panel, without_risk)
        for test in TESTS:
            meta = dict(market=market, news=test)
            result, delta = compare(paths, quotes, test, ("news", market))
            tests.append(meta | result)
            extra.append(
                meta | compare(plain, quotes, test, ("news without risk", market))[0]
            )
            for name, rule in PERIODS.items():
                keep = rule(paths.date).to_numpy()
                periods.append(
                    meta | dict(period=name, n=keep.sum(), difference=delta[keep].mean())
                )
    tests = F.holm(tests)
    earlier = [pd.read_csv(F.OUT / f"{f}.csv").raw_p for f in ("primary", "followup_tests")]
    every = pd.concat([*earlier, tests.raw_p]).to_frame()
    tests["holm_p_all_twelve"] = F.holm(every).holm_p.to_numpy()[-len(tests) :]
    tables = dict(
        news_tests=tests,
        news_without_risk=F.holm(extra),
        news_periods=pd.DataFrame(periods),
        news_paths=pd.concat(saved, ignore_index=True),
    )
    for name, table in tables.items():
        table.to_csv(
            F.OUT / f"{name}.csv", index=False, float_format="%.8g", lineterminator="\n"
        )


if __name__ == "__main__":
    main()
