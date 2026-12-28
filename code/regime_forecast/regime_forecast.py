"""Test whether XGBoost forecasts the next M5 state better than M5 itself."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/common_period"))
from scoring import compare, holm

COMMON = ROOT / "results/common_period"
OUT = ROOT / "results/regime_forecast"
FILES = {"Brent": ("01_brent_complete_case.csv", "brent", "DCOILBRENTEU"),
         "WTI": ("01_wti_robustness.csv", "wti", "DCOILWTICO")}
PREDICTORS = ["last_return", "square1", "square5", "square20", "square60",
              "vix", "gpr", "last_probability"]
CANDIDATES = [
    dict(max_depth=2, learning_rate=0.045, n_estimators=100, min_child_weight=8,
         subsample=0.95, colsample_bytree=1.0, reg_lambda=4.0),
    dict(max_depth=3, learning_rate=0.035, n_estimators=150, min_child_weight=12,
         subsample=0.80, colsample_bytree=0.85, reg_lambda=8.0),
    dict(max_depth=2, learning_rate=0.09, n_estimators=55, min_child_weight=4,
         subsample=0.85, colsample_bytree=0.75, reg_lambda=2.0),
    dict(max_depth=1, learning_rate=0.04, n_estimators=125, min_child_weight=12,
         subsample=1.0, colsample_bytree=0.95, reg_lambda=10.0),
]


def november(market):
    """The rows after 26 October 2026, built with the rules of the archived panel."""
    _, name, series = FILES[market]
    quotes = pd.read_csv(ROOT / "data/raw/oil_quotes_27_october_to_30_november_2026.csv",
                         index_col=0, parse_dates=[0])[series].dropna()
    old = pd.read_csv(ROOT / f"data/raw/{series}.csv", index_col=0, parse_dates=[0]).iloc[:, 0]
    old = pd.to_numeric(old, errors="coerce").dropna()
    prices = pd.concat([old[old.index < quotes.index[0]], quotes])
    returns = 100 * np.log(prices.tail(60)).diff()
    vix = pd.read_csv(ROOT / "data/raw/VIXCLS.csv", index_col=0, parse_dates=[0]).iloc[:, 0]
    vix = pd.to_numeric(vix, errors="coerce").dropna()
    gpr = pd.read_csv(ROOT / "data/raw/gpr_27_october_to_30_november_2026.csv",
                      index_col=0, parse_dates=[0]).iloc[:, 0]
    rows = pd.DataFrame({"r": returns.loc["2026-10-27":"2026-11-30"]})
    rows["vix"] = [vix[vix.index < day].iloc[-1] for day in rows.index]
    rows["gpr"] = gpr.reindex(rows.index - pd.Timedelta(days=1)).to_numpy()
    rows = rows[rows.index.isin(vix.index)]
    return rows


def load(market):
    file, name, _ = FILES[market]
    data = pd.read_csv(ROOT / "data/processed" / file, parse_dates=["date"], index_col="date")
    old = pd.DataFrame({"r": data[f"{name}_return_pct"], "vix": data.vix_lag1_observation,
                        "gpr": data.gpr_lag1_calendar_day})
    new = november(market)
    first = new.index[0]
    if pd.isna(new.gpr.iloc[0]):  # the index of 26 October is in the archived panel
        new.loc[first, "gpr"] = data.gpr_index.loc[first - pd.Timedelta(days=1)]
    return pd.concat([old, new])


def filter_m5(market, frame):
    """Predicted and filtered probabilities of the high state with the stored parameters."""
    table = pd.read_csv(COMMON / "markov_coefficients.csv")
    p = table[table.case.eq(market) & table.model.eq("M5")].set_index("parameter").estimate
    train = frame.index <= "2019-12-31"
    z = [(frame[k] - frame[k][train].mean()) / frame[k][train].std(ddof=0) for k in ("gpr", "vix")]
    to_low = [1 / (1 + np.exp(-(p[f"p[{i}->0].tvtp0"] + p[f"p[{i}->0].tvtp1"] * z[0]
                                + p[f"p[{i}->0].tvtp2"] * z[1]))).to_numpy() for i in (0, 1)]
    mean = np.array([p["const[0]"], p["const[1]"]])
    variance = np.array([p["sigma2[0]"], p["sigma2[1]"]])
    r = frame.r.to_numpy()
    density = np.exp(-(r[:, None] - mean) ** 2 / (2 * variance)) / np.sqrt(2 * np.pi * variance)
    a, b = to_low[0][0], to_low[1][0]
    high = (1 - a) / (1 - a + b)
    predicted, filtered = [], []
    for t in range(len(r)):
        prior = (1 - high) * (1 - to_low[0][t]) + high * (1 - to_low[1][t])
        joint = prior * density[t, 1]
        high = joint / (joint + (1 - prior) * density[t, 0])
        predicted.append(prior)
        filtered.append(high)
    predicted = np.array(predicted)
    second = (1 - predicted) * (variance[0] + mean[0] ** 2) + predicted * (variance[1] + mean[1] ** 2)
    return predicted, np.array(filtered), second


def check(market, frame, filtered, second):
    """The filter must return the probabilities and forecasts already in the thesis."""
    states = pd.read_csv(COMMON / "state_paths.csv", parse_dates=["date"])
    states = states[states.market.eq(market) & states.model.eq("M5")].set_index("date")
    paths = pd.read_csv(COMMON / "daily_volatility_paths.csv", parse_dates=["date"])
    paths = paths[paths.market.eq(market) & paths.model.eq("M5") & paths.refit.eq("once")].set_index("date")
    if not frame.index.equals(states.index):
        raise ValueError(f"{market}: dates differ from the stored state path")
    gap = np.abs(filtered - states.filtered_high_probability.to_numpy())
    test = frame.index.isin(paths.index)
    gap2 = np.abs(second[test] / paths.predicted_second_moment_pct2.to_numpy() - 1)
    print(market, len(frame), "largest gap in probability", gap[250:].max(), "in forecast", gap2.max())
    if gap[250:].max() > 1e-3 or gap2.max() > 1e-3:
        raise ValueError(f"{market}: the stored M5 path is not reproduced")


def predictors(frame, filtered):
    square = frame.r ** 2
    x = pd.DataFrame({f"square{n}": square.rolling(n).mean().shift() for n in (1, 5, 20, 60)})
    x["last_return"] = frame.r.shift()
    x["last_probability"] = pd.Series(filtered, frame.index).shift()
    return x.assign(vix=frame.vix, gpr=frame.gpr)[PREDICTORS]


def fit(config, x, y):
    model = xgb.XGBRegressor(objective="binary:logistic", random_state=22017, n_jobs=1, **config)
    return model.fit(x, y)


def run(market):
    frame = load(market)
    predicted, filtered, second = filter_m5(market, frame)
    check(market, frame, filtered, second)
    x, y, year = predictors(frame, filtered), filtered, frame.index.year
    ready = x.notna().all(axis=1).to_numpy()
    folds = []
    for config in CANDIDATES:
        errors = []
        for held in (2017, 2018, 2019):
            train, valid = ready & (year < held), year == held
            errors.append(np.mean((fit(config, x[train], y[train]).predict(x[valid]) - y[valid]) ** 2))
        folds.append(np.mean(errors))
    best = int(np.argmin(folds))
    train, test = ready & (year <= 2019), year >= 2020
    forecasts = {"M5": predicted[test],
                 "XGBoost": fit(CANDIDATES[best], x[train], y[train]).predict(x[test]),
                 "Last probability": x.last_probability[test].to_numpy()}
    paths = pd.concat([pd.DataFrame(dict(
        market=market, model=name, date=frame.index[test], position=np.flatnonzero(test),
        actual=y[test], prediction=values, loss=(values - y[test]) ** 2,
    )) for name, values in forecasts.items()])
    settings = [dict(market=market, candidate=i, fold_error=e, selected=i == best, train_n=int(train.sum()))
                for i, e in enumerate(folds)]
    return paths, settings


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    paths, settings = zip(*(run(market) for market in FILES))
    paths, settings = pd.concat(paths), [row for part in settings for row in part]
    tests = holm([compare(part[part.model.eq("M5")], part[part.model.eq("XGBoost")],
                          market=market, test="XGBoost against M5")
                  for market, part in paths.groupby("market")])
    paths["same_side"] = paths.prediction.gt(0.5) == paths.actual.gt(0.5)
    scores = paths.groupby(["market", "model"], as_index=False).agg(
        n=("loss", "size"), squared_error=("loss", "mean"), same_side=("same_side", "mean"))
    for name, table in (("paths", paths), ("tests", tests), ("scores", scores),
                        ("settings", pd.DataFrame(settings))):
        table.to_csv(OUT / f"{name}.csv", index=False, float_format="%.10g", lineterminator="\n")
    print(tests.to_string(), scores.to_string(), sep="\n")


if __name__ == "__main__":
    main()
