"""Test whether the report tone improves volatility and price forecasts."""

import sys

import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests

from reports import DATA, ROOT

sys.path.insert(0, str(ROOT / "code/monthly_sentiment"))
from monthly_scores import bootstrap, nw_t

OUT = ROOT / "results/own_sentiment"
SERIES = {"Brent": "DCOILBRENTEU", "WTI": "DCOILWTICO"}
HORIZON = 20
FIRST = pd.Timestamp("2006-01-01")
FLOOR = 0.01
BLOCK = 6
SCORES = ("finbert", "vader", "negative_share", "finbert_change", "component")
CONTROLS = {
    "volatility": ("log_var5", "log_var20", "log_var60", "change20"),
    "price": ("change20", "change60", "log_var20"),
}
PERIODS = {
    "2006-2019": lambda p: p.release.dt.year <= 2019,
    "2020-2026": lambda p: p.release.dt.year >= 2020,
    "2022": lambda p: p.release.dt.year == 2022,
    "2026": lambda p: p.release.dt.year == 2026,
    "without 2020": lambda p: p.release.dt.year != 2020,
    "without late PDFs": lambda p: ~p.late_pdf,
}


def read_quotes(market):
    raw = pd.read_csv(
        ROOT / f"data/raw/{SERIES[market]}.csv", parse_dates=["observation_date"]
    )
    return raw.set_index("observation_date").iloc[:, 0].dropna()


def build_panel(quotes, reports):
    """Features end on the release date. Targets start with the next quote."""
    price = quotes.to_numpy(float)
    log_price = np.log(np.where(price > 0, price, np.nan))
    squared = np.r_[np.nan, 100 * np.diff(log_price)] ** 2
    rows = []
    for report in reports.itertuples(index=False):
        now = quotes.index.searchsorted(report.release, side="right") - 1
        if now < 60:
            continue
        row = report._asdict() | dict(quote_date=quotes.index[now])
        for k in (5, 20, 60):
            recent = np.nanmean(squared[now - k + 1 : now + 1])
            row[f"var{k}"] = recent
            row[f"log_var{k}"] = np.log(max(recent, FLOOR))
        for k in (20, 60):
            row[f"change{k}"] = 100 * (log_price[now] - log_price[now - k])
        if now + HORIZON < len(price):
            ahead = slice(now + 1, now + HORIZON + 1)
            row |= dict(
                target_end=quotes.index[now + HORIZON],
                volatility=squared[ahead].mean(),
                price=100 * (np.log(price[ahead].mean()) - log_price[now]),
            )
        rows.append(row)
    return pd.DataFrame(rows)


def component(history):
    """Last value of the first principal component of FinBERT and VADER."""
    x = history[["finbert", "vader"]]
    z = ((x - x.mean()) / x.std()).to_numpy()
    loading = np.linalg.svd(z[np.isfinite(z).all(axis=1)], full_matrices=False)[2][0]
    return pd.Series(z @ (loading * np.sign(loading[0])), index=history.index)


def ols(x, y, new):
    design = np.c_[np.ones(len(x)), x]
    beta = np.linalg.lstsq(design, y, rcond=None)[0]
    return float(np.r_[1, new] @ beta), y - design @ beta


def predict(train, current, kind, terms):
    x, new = train[list(terms)].to_numpy(float), current[list(terms)].to_numpy(float)
    if kind == "price":
        return ols(x, train.price.to_numpy(), new)[0]
    value, residual = ols(x, np.log(train.volatility.clip(lower=FLOOR)).to_numpy(), new)
    return float(np.exp(value) * np.exp(residual).mean())


def forecast_paths(panel, kind, score):
    rows = []
    controls = CONTROLS[kind]
    for i in panel.index[panel.release >= FIRST]:
        history = panel.loc[:i].copy()
        if score == "component":
            history["component"] = component(history)
        current = history.loc[i]
        train = history[history.target_end <= current.release]
        train = train.dropna(subset=[*controls, score, kind])
        if not np.isfinite(current[[*controls, score, kind]].to_numpy(float)).all():
            continue
        rows.append(
            dict(
                report=current.report,
                release=current.release,
                target_end=current.target_end,
                late_pdf=bool(current.late_pdf),
                train_n=len(train),
                actual=current[kind],
                naive=0.0 if kind == "price" else current.var20,
                control=predict(train, current, kind, controls),
                extended=predict(train, current, kind, (*controls, score)),
            )
        )
    return pd.DataFrame(rows)


def loss(kind, actual, forecast):
    if kind == "price":
        return (actual - forecast) ** 2
    return np.log(forecast) + actual / forecast


def compare(paths, kind, left, right, label):
    base = loss(kind, paths.actual, paths[left])
    delta = (loss(kind, paths.actual, paths[right]) - base).to_numpy()
    months = pd.PeriodIndex(paths.report, freq="M").asi8
    low, high, p, _ = bootstrap(delta, months, BLOCK, (*label, left, right))
    return dict(
        n=len(delta),
        loss_restricted=base.mean(),
        loss_extended=base.mean() + delta.mean(),
        difference=delta.mean(),
        low95=low,
        high95=high,
        raw_p=p,
    )


def clark_west(paths):
    y, a, b = paths.actual, paths.control, paths.extended
    adjusted = (y - a) ** 2 - ((y - b) ** 2 - (a - b) ** 2)
    t = nw_t(adjusted.to_numpy(), 4)
    return dict(t=t, raw_p=norm.sf(t))


def holm(rows):
    table = pd.DataFrame(rows)
    table["holm_p"] = multipletests(table.raw_p, method="holm")[1]
    return table


def run(panels):
    primary, exploratory, west, benchmarks, periods, saved = ([] for _ in range(6))
    for market, panel in panels.items():
        for kind in CONTROLS:
            for score in SCORES:
                meta = dict(market=market, target=kind, score=score)
                paths = forecast_paths(panel, kind, score)
                saved.append(paths.assign(**meta))
                result = meta | compare(paths, kind, "control", "extended", meta.values())
                if score != "finbert":
                    exploratory.append(result)
                    continue
                primary.append(result)
                if kind == "price":
                    west.append(meta | clark_west(paths))
                for model in ("control", "extended"):
                    benchmarks.append(
                        meta
                        | dict(model=model)
                        | compare(paths, kind, "naive", model, meta.values())
                    )
                delta = loss(kind, paths.actual, paths.extended) - loss(
                    kind, paths.actual, paths.control
                )
                for name, rule in PERIODS.items():
                    chosen = rule(paths)
                    periods.append(
                        meta
                        | dict(
                            period=name, n=chosen.sum(), difference=delta[chosen].mean()
                        )
                    )
    return dict(
        primary=holm(primary),
        clark_west=holm(west),
        exploratory=holm(exploratory),
        benchmarks=pd.DataFrame(benchmarks),
        periods=pd.DataFrame(periods),
        forecast_paths=pd.concat(saved, ignore_index=True),
    )


def main():
    reports = pd.read_csv(DATA / "monthly_scores.csv", parse_dates=["release"])
    files = pd.read_csv(DATA / "reports.csv", parse_dates=["release", "pdf_created"])
    late = files.pdf_created - files.release > pd.Timedelta(days=1)
    reports["late_pdf"] = reports.report.isin(files.report[late])
    panels = {m: build_panel(read_quotes(m), reports) for m in SERIES}
    OUT.mkdir(parents=True, exist_ok=True)
    for name, table in run(panels).items():
        table.to_csv(
            OUT / f"{name}.csv", index=False, float_format="%.8g", lineterminator="\n"
        )


if __name__ == "__main__":
    main()
