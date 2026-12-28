"""State probabilities, state agreement and model comparison for the fits through 2019."""

import sys

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr, t
from statsmodels.stats.diagnostic import acorr_ljungbox

from daily_volatility import FAMILIES, SWITCHING, design, evaluate, load, unpack
from inputs import ROOT
from periods import TEST_START, TRAIN_END
from scoring import OUT, compare, holm, save

sys.path[:0] = [str(ROOT / "code/distributions"), str(ROOT / "code/student_t")]
from conditional_fit import matrix, parameter_names, score

STORED = ROOT / "results/distributions"
WINDOW = "2000–2019"
MARKETS = ("Brent", "WTI")
VIX = "vix_lag1_observation"
GPR = "gpr_lag1_calendar_day"


def rows_of(name, **keys):
    table = pd.read_csv(STORED / f"{name}.csv")
    for column, value in keys.items():
        table = table[table[column].eq(value)]
    return table


def markov(market, spec, family):
    data = load(market)
    keys = dict(benchmark=market, spec=spec, family=family, fit_window=WINDOW)
    theta = rows_of("conditional_parameters", **keys).set_index("parameter").estimate.loc[
        parameter_names(spec, family)].to_numpy(float)
    scales = {r.predictor: (r.fit_mean, r.fit_sd) for r in rows_of("conditional_scaling", **keys).itertuples()}
    path = score(data.brent_return_pct.to_numpy(float), matrix(data, scales, spec), data.date, theta, family,
                 int(data.date.le(TRAIN_END).sum()))
    path["actual"] = path.observed_return_pct**2
    return path[["date", "actual", "filtered_high_probability", "predicted_variance_pct2", "qlike", "negative_log_score", "pit"]].assign(
        market=market, model=spec + ("-t" if family == "Student-t" else ""))


def switching(market, name):
    data = load(market)
    spec, family = name.split("-")
    table = pd.read_csv(ROOT / "results/ms_garch/model_parameters.csv")
    theta = table.query("market == @market and window == 'through2019' and model == @name").estimate.to_numpy(float)
    train = data[data.date.le(TRAIN_END)]
    scale = {key: (train[col].mean(), train[col].std(ddof=0)) for key, col in (("gpr", GPR), ("vix", VIX))}
    y = data.brent_return_pct.to_numpy(float)
    path = evaluate(y, design(data, scale, spec), theta, FAMILIES[family], keep=True)[2]
    mean, high = unpack(theta, design(data, scale, spec).shape[1])[0], path[:, 0]
    second = (1 - high) * (path[:, 2] + mean[0] ** 2) + high * (path[:, 3] + mean[1] ** 2)
    # The filter holds the density of the mixture, so Bayes' rule needs the state densities.
    nu = 2 + np.exp(theta[-1]) if FAMILIES[family] else np.inf
    log = [t.logpdf(y, nu, loc=mean[k], scale=np.sqrt(path[:, 2 + k] * (nu - 2) / nu)) if np.isfinite(nu)
           else norm.logpdf(y, mean[k], np.sqrt(path[:, 2 + k])) for k in (0, 1)]
    inside = [t.cdf(y, nu, loc=mean[k], scale=np.sqrt(path[:, 2 + k] * (nu - 2) / nu)) if np.isfinite(nu)
              else norm.cdf(y, mean[k], np.sqrt(path[:, 2 + k])) for k in (0, 1)]
    filtered = high * np.exp(log[1] - path[:, 4])
    return pd.DataFrame(dict(date=data.date, actual=y**2, market=market, model=name, filtered_high_probability=filtered,
                             predicted_variance_pct2=second - ((1 - high) * mean[0] + high * mean[1]) ** 2,
                             qlike=np.log(second) + y**2 / second, negative_log_score=-path[:, 4],
                             pit=(1 - high) * inside[0] + high * inside[1],
                             low_state_sd=np.sqrt(path[:, 2]), high_state_sd=np.sqrt(path[:, 3])))


def agreement(paths):
    states = paths[paths.model.isin(["M5", "M5-t"])].pivot(
        index=["market", "period", "date"], columns="model", values="filtered_high_probability").gt(0.5)
    rows = []
    for (market, period), group in states.groupby(level=["market", "period"]):
        a, b = group["M5"], group["M5-t"]
        same = a.eq(b).mean()
        chance = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
        rows.append(dict(market=market, period=period, n=len(group), high_share_m5=a.mean(), high_share_m5_t=b.mean(),
                         agreement=same, kappa=(same - chance) / (1 - chance)))
    return pd.DataFrame(rows)


def pit_dependence(paths):
    """Ljung-Box test at ten lags on the squared normal scores of the test-period PIT."""
    rows = []
    for (market, model), part in paths[paths.period.eq("test")].groupby(["market", "model"]):
        scores = norm.ppf(part.pit.clip(1e-12, 1 - 1e-12))
        result = acorr_ljungbox(scores**2, lags=[10])
        rows.append(dict(market=market, model=model, n=len(part), statistic=result.lb_stat.iloc[0], p=result.lb_pvalue.iloc[0]))
    return pd.DataFrame(rows)


def fits_and_scores(paths):
    daily = pd.read_csv(OUT / "daily_volatility_scores.csv").query("refit == 'once'")
    test = paths[paths.period.eq("test")].groupby(["market", "model"], as_index=False).agg(
        n=("qlike", "size"), qlike=("qlike", "mean"), nll=("negative_log_score", "mean"))
    scores = pd.concat([daily, test[~test.model.isin(daily.model)]])
    conditional = pd.read_csv(STORED / "conditional_fit.csv").query("fit_window == @WINDOW")
    conditional = conditional.assign(market=conditional.benchmark,
                                     model=conditional.spec + np.where(conditional.family.eq("Student-t"), "-t", ""))
    other = [pd.read_csv(ROOT / f"results/ms_garch/{f}.csv").query("window == 'through2019'")
             for f in ("model_fits", "garch_benchmark_fits")]
    gaussian = pd.read_csv(OUT / "hypotheses_models.csv").query("family == 'Gaussian' and model != 'M4' and model != 'M5'")
    fits = pd.concat([t.reindex(columns=["market", "model", "llf", "aic", "bic"]) for t in (gaussian, conditional, *other)])
    return scores.merge(fits, on=["market", "model"], how="left")[
        ["market", "model", "n", "qlike", "nll", "llf", "aic", "bic"]]


def main():
    paths = []
    for market in MARKETS:
        paths += [markov(market, spec, family) for spec in ("M4", "M5") for family in ("Gaussian", "Student-t")]
        paths += [switching(market, name) for name in SWITCHING]
    paths = pd.concat(paths, ignore_index=True)
    paths["period"] = np.where(paths.date.le(TRAIN_END), "training", np.where(paths.date.ge(TEST_START), "test", "none"))
    old = pd.read_csv(OUT / "daily_volatility_paths.csv", parse_dates=["date"]).query("refit == 'once' and model == 'M5'")
    both = paths.query("model == 'M5'").merge(old, on=["market", "date"])
    print("largest daily M5 QLIKE gap to daily_volatility", (both.qlike - both.loss).abs().max())
    shown = paths[paths.model.isin(["M5", "M5-t", "MG5-T"])]
    save(shown[["market", "model", "date", "period", "filtered_high_probability"]], "state_paths")
    save(agreement(paths), "state_agreement")
    save(pit_dependence(paths), "pit_dependence")
    train = paths[paths.period.eq("training")]
    save(train.groupby(["market", "model"], as_index=False).agg(
        mean_high_probability=("filtered_high_probability", "mean"),
        high_share=("filtered_high_probability", lambda p: p.gt(0.5).mean()),
        median_low_state_sd=("low_state_sd", "median"), median_high_state_sd=("high_state_sd", "median")), "state_summary")
    table = fits_and_scores(paths)
    save(table, "fits_and_scores")
    main_fits = table[table.bic.notna()]
    for market, part in main_fits.groupby("market"):
        print(market, len(part), "rank correlation of BIC and test QLIKE", spearmanr(part.bic, part.qlike).statistic)
    rows = []
    for market in MARKETS:
        data = load(market)
        position = pd.Series(np.arange(len(data)), index=data.date)
        part = paths[paths.market.eq(market) & paths.period.eq("test")].assign(
            position=lambda d: d.date.map(position), loss=lambda d: d.qlike)
        garch = pd.read_csv(OUT / "daily_volatility_paths.csv", parse_dates=["date"]).query(
            "market == @market and refit == 'once' and model == 'B1-t'")
        one = lambda m: garch if m == "B1-t" else part[part.model.eq(m)]
        for left, right in (("M4-t", "M5-t"), ("M5", "M5-t"), ("B1-t", "M5-t"), ("M5-t", "MG5-T"), ("M5", "MG5-G"),
                            ("MG4-G", "MG5-G"), ("MG4-T", "MG5-T")):
            rows.append(compare(one(left), one(right), market=market, benchmark=left, extended=right))
    save(holm(rows), "state_model_checks")


if __name__ == "__main__":
    main()
