"""Regime state as a daily risk alert, January 2020 to 30 November 2026.

Uses the stored Gaussian M5 states and Student-t GARCH forecasts (one fit on 2000 to 2019).
This supplementary test was added after the main results were known.
"""

import sys

import numpy as np
import pandas as pd

from scoring import DAILY_BLOCK as BLOCK, DRAWS, OUT, ROOT

sys.path.insert(0, str(ROOT / "code/figures_and_tables"))
from style import BLUE, GRAY, ORANGE, figure, labels, mdates, plt

FILES = {"Brent": "DCOILBRENTEU", "WTI": "DCOILWTICO"}
MOVE, CUT = 5, 0.5


def frame(market):
    states = pd.read_csv(OUT / "state_paths.csv", parse_dates=["date"])
    state = states[states.market.eq(market) & states.model.eq("M5")].sort_values("date")
    paths = pd.read_csv(OUT / "daily_volatility_paths.csv", parse_dates=["date"])
    garch = paths[paths.market.eq(market) & paths.model.eq("B1-t") & paths.refit.eq("once")].set_index("date")
    d = pd.DataFrame(dict(date=state.date.values[1:], known_on=state.date.values[:-1],
                          high_probability=state.filtered_high_probability.values[:-1]))
    d["move"] = np.sqrt(d.date.map(garch.actual))
    d["garch"] = d.date.map(garch.predicted_second_moment_pct2)
    d = d.dropna().reset_index(drop=True)
    d["alert"] = d.high_probability.gt(CUT)
    d["garch_alert"] = d.garch.ge(np.sort(d.garch)[-d.alert.sum()])
    d["large"] = d.move.ge(MOVE)
    return d


def test(d, column, rng):
    n, a, y = len(d), d[column].to_numpy(float), d.large.to_numpy(float)
    start = rng.integers(0, n - BLOCK + 1, (DRAWS, int(np.ceil(n / BLOCK))))
    rows = (start[:, :, None] + np.arange(BLOCK)).reshape(DRAWS, -1)[:, :n]
    after = (a[rows] * y[rows]).sum(1) / a[rows].sum(1)
    calm = ((1 - a[rows]) * y[rows]).sum(1) / (1 - a[rows]).sum(1)
    est = y[a == 1].mean() - y[a == 0].mean()
    draws = after - calm
    p = (1 + (np.abs(draws - draws.mean()) >= abs(est)).sum()) / (DRAWS + 1)
    return dict(n=n, alerts=int(a.sum()), large_moves=int(y.sum()), large_after_alert=int((a * y).sum()),
                share_after_alert=y[a == 1].mean(), share_after_calm=y[a == 0].mean(),
                ratio=y[a == 1].mean() / y[a == 0].mean(), ratio_low=np.percentile(after / calm, 2.5),
                ratio_high=np.percentile(after / calm, 97.5), caught=(a * y).sum() / y.sum(), raw_p=p)


rng = np.random.default_rng(20261230)
rows, frames = [], {}
for market in FILES:
    d = frames[market] = frame(market)
    for sample, u in (("all", d), ("without 2020", d[d.date.dt.year.ne(2020)].reset_index(drop=True))):
        for column in ("alert", "garch_alert"):
            rows.append(dict(market=market, sample=sample, signal=column, **test(u, column, rng)))
result = pd.DataFrame(rows)
main = result.query("sample == 'all' and signal == 'alert'").sort_values("raw_p")
holm = np.minimum(np.maximum.accumulate(main.raw_p.to_numpy() * np.arange(len(main), 0, -1)), 1)
result.loc[main.index, "holm_p"] = holm
result.to_csv(OUT / "risk_alert.csv", index=False)
print(result.round(4).to_string())

extra = pd.read_csv(ROOT / "data/raw/oil_quotes_27_october_to_30_november_2026.csv", parse_dates=["observation_date"])
fig, axes = figure(2, height=4.0, sharex=True)
for ax, (market, name) in zip(axes, FILES.items()):
    old = pd.read_csv(ROOT / f"data/raw/{name}.csv")
    old.columns = ["date", "price"]
    old = old.assign(date=pd.to_datetime(old.date), price=pd.to_numeric(old.price, errors="coerce"))
    new = extra.rename(columns={"observation_date": "date", name: "price"})[["date", "price"]]
    price = pd.concat([old, new]).dropna().drop_duplicates("date", keep="last").set_index("date").price
    price = price["2020-01-01":"2026-11-30"]
    d = frames[market]
    run = d.alert.ne(d.alert.shift()).cumsum()
    for _, g in d[d.alert].groupby(run):
        ax.axvspan(g.known_on.iloc[0], g.date.iloc[-1], color=ORANGE, alpha=0.20, lw=0)
    ax.plot(price.index, price, color=GRAY, lw=0.8)
    hit, miss = d[d.large & d.alert], d[d.large & ~d.alert]
    ax.scatter(hit.date, price.reindex(hit.date), s=11, color=BLUE, zorder=3, lw=0)
    ax.scatter(miss.date, price.reindex(miss.date), s=15, facecolor="white", edgecolor=BLUE, zorder=4, lw=0.9)
    labels(ax, market)
    ax.set_ylabel("Price (USD/bbl)")
    ax.xaxis.set_major_locator(mdates.YearLocator(1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_xlim(pd.Timestamp("2020-01-01"), pd.Timestamp("2026-11-30"))
handles = [plt.Rectangle((0, 0), 1, 1, color=ORANGE, alpha=0.20, lw=0),
           plt.Line2D([], [], color=BLUE, marker="o", ls="", ms=3.6),
           plt.Line2D([], [], markerfacecolor="white", markeredgecolor=BLUE, marker="o", ls="", ms=4.2)]
fig.legend(handles, ["High-risk alert", "Large move after an alert", "Large move without an alert"],
           loc="outside upper center", ncol=3)
fig.savefig(OUT / "figures/risk_alert.png", dpi=300)
