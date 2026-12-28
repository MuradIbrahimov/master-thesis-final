"""Data description, estimates and robustness checks of the thesis on the common period."""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from arch import arch_model
from scipy.stats import jarque_bera, kurtosis, skew
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression
from statsmodels.tsa.stattools import adfuller, kpss

from daily_volatility import as_paths, load, pick
from inputs import NEW, ROOT, new_gpr
from scoring import OUT, compare, holm, qlike, save
from periods import TEST_START, TRAIN_END

sys.path.insert(0, str(ROOT / "code/baseline"))
from brent_forecast import forecast_block
from robustness_checks import fit_outputs

MARKETS = ("Brent", "WTI")
LAG = "gpr_lag1_calendar_day"
VIX = "vix_lag1_observation"


def split(data):
    return (data[data.date.le(TRAIN_END)].reset_index(drop=True),
            data[data.date.ge(TEST_START)].reset_index(drop=True))


def paths_of(data, forecasts):
    return as_paths(forecasts, pd.Series(np.arange(len(data)), index=data.date))


def moments():
    rows = []
    for market in MARKETS:
        data = load(market)
        for period, part in zip(("Training 2000-19", "Test 2020-26", "All"), (*split(data), data)):
            r = part.brent_return_pct
            rows.append(dict(market=market, period=period, n=len(r), mean=r.mean(), sd=r.std(),
                             skewness=skew(r), excess_kurtosis=kurtosis(r),
                             corr_abs_return_vix=r.abs().corr(part[VIX]),
                             corr_abs_return_gpr=r.abs().corr(part[LAG]),
                             gaps_over_3_days=int(part.observation_gap_calendar_days.gt(3).sum()),
                             longest_gap=part.observation_gap_calendar_days.max()))
    save(pd.DataFrame(rows), "moments")
    quotes = pd.read_csv(NEW / "data/cross_market/brent_price_returns.csv", parse_dates=["date"])
    quotes = quotes[quotes.valid].groupby(quotes.date.dt.year)
    save(quotes.agg(n=("price", "size"), mean_price=("price", "mean"),
                    return_sd=("return_pct", "std")).reset_index(names="year"), "brent_years")


def diagnostics():
    rows = []
    for market in MARKETS:
        r = split(load(market))[0].brent_return_pct.to_numpy()
        add = lambda test, stat, p: rows.append(dict(market=market, test=test, statistic=stat, p=p))
        add("ADF", *adfuller(r, regression="c", autolag="AIC")[:2])
        add("KPSS", *kpss(r, regression="c", nlags="auto")[:2])
        for name, x in (("Ljung-Box return", r), ("Ljung-Box squared return", r**2)):
            for lag, row in acorr_ljungbox(x, lags=[5, 10, 20]).iterrows():
                add(f"{name}, lag {lag}", row.lb_stat, row.lb_pvalue)
        for lag in (5, 10, 20):
            add(f"ARCH-LM, lag {lag}", *het_arch(r - r.mean(), nlags=lag)[:2])
        add("Jarque-Bera", *jarque_bera(r))
    save(pd.DataFrame(rows), "return_diagnostics")


def garch_checks():
    """An AR(1) mean and an asymmetric variance against the two GARCH benchmarks."""
    specs = {"GARCH": dict(mean="Constant", o=0), "AR(1)-GARCH": dict(mean="AR", lags=1, o=0),
             "GJR-GARCH": dict(mean="Constant", o=1)}
    fits, rows = [], []
    for market in MARKETS:
        data = load(market)
        train, test = split(data)
        y, actual = train.brent_return_pct.to_numpy(), test.brent_return_pct.to_numpy()
        for dist in ("normal", "t"):
            paths = {}
            for spec, options in specs.items():
                result = arch_model(y, vol="GARCH", p=1, q=1, dist=dist, rescale=False, **options).fit(
                    disp="off", options=dict(maxiter=1000, ftol=1e-10))
                if result.convergence_flag:
                    raise RuntimeError(f"{market} {dist} {spec} did not converge")
                p, z = result.params, pd.Series(result.std_resid).dropna()
                fits.append(dict(
                    market=market, distribution=dist, spec=spec, n=result.nobs, bic=result.bic, aic=result.aic,
                    ar1=p.get("y[1]", np.nan), ar1_p=result.pvalues.get("y[1]", np.nan),
                    gamma=p.get("gamma[1]", np.nan), gamma_p=result.pvalues.get("gamma[1]", np.nan),
                    residual_lb10_p=acorr_ljungbox(z, lags=[10]).lb_pvalue.iloc[0],
                    squared_lb10_p=acorr_ljungbox(z**2, lags=[10]).lb_pvalue.iloc[0],
                    arch_lm10_p=het_arch(z - z.mean(), nlags=10)[1]))
                h, error, before, second = result.conditional_volatility[-1] ** 2, result.resid[-1], y[-1], []
                for value in actual:
                    h = p["omega"] + (p["alpha[1]"] + p.get("gamma[1]", 0) * (error < 0)) * error**2 + p["beta[1]"] * h
                    mean = p.get("mu", p.get("Const", 0)) + p.get("y[1]", 0) * before
                    second.append(h + mean**2)
                    error, before = value - mean, value
                forecast = test[["date"]].assign(observed_squared_return_pct2=actual**2, qlike=qlike(actual**2, second))
                paths[spec] = paths_of(data, forecast)
            for spec in ("AR(1)-GARCH", "GJR-GARCH"):
                rows.append(compare(paths["GARCH"], paths[spec], market=market, distribution=dist, test=f"{spec} against GARCH"))
    save(pd.DataFrame(fits), "garch_checks_fits")
    save(holm(rows), "garch_checks")


def three_states():
    y = split(load("Brent"))[0].brent_return_pct.to_numpy()
    model = MarkovRegression(y, k_regimes=3, trend="c", switching_trend=True, switching_variance=True)
    fits = []
    for seed in (41, 67, 103, 131, 173, 211, 257, 307, 353, 401):
        np.random.seed(seed)
        fit = model.fit(em_iter=10, search_reps=8, search_iter=8, maxiter=300, disp=False)
        if fit.mle_retvals.get("converged") and np.isfinite(fit.llf):
            fits.append(fit)
    best = max(fits, key=lambda f: f.llf)
    transition = best.regime_transition[:, :, 0].T
    covariance = np.asarray(best.cov_params())
    save(pd.DataFrame([dict(valid_starts=len(fits), llf=best.llf, bic=best.bic, smallest_transition=transition.min(),
                            smallest_covariance_eigenvalue=np.linalg.eigvalsh(np.nan_to_num(covariance)).min(),
                            missing_standard_errors=int(np.isnan(best.bse).sum()))]), "three_state_model")


def variants(market):
    """Samples and predictor settings of the sensitivity figure: name, data, GPR quantiles."""
    data = load(market)
    if market == "WTI":
        return {"WTI": (data, ("M1", "M3", "M4", "M5"), None)}
    usual = np.quantile(split(data)[0][LAG], [0.1, 0.5, 0.9])
    gpr = new_gpr().set_index("date").GPRD
    older = pd.read_excel(ROOT / "data/raw/data_gpr_daily_recent.xls")
    older = pd.Series(older.GPRD.to_numpy(float), pd.to_datetime(older.DAY.astype(str)))
    gpr = pd.concat([older[older.index < gpr.index.min()], gpr])
    vix = pd.read_csv(NEW / "data/data_update/processed/observations.csv", low_memory=False,
                      parse_dates=["observation_date"])
    vix = vix[vix.variable.eq("vix")].set_index("observation_date").value.dropna().sort_index()
    archived = pd.read_csv(ROOT / "data/processed/01_brent_max.csv", parse_dates=["date"])
    earlier = pd.merge_asof(data[["date"]], vix.shift(4).rename("value").reset_index(), left_on="date",
                            right_on="observation_date", allow_exact_matches=False).value.to_numpy()
    wide = pd.read_csv(NEW / "data/cross_market/brent_price_returns.csv", parse_dates=["date"])
    wide = wide[wide.valid].reset_index(drop=True)
    lagged = pd.merge_asof(wide[["date"]], pd.concat([
        archived.dropna(subset=["vix_index"]).set_index("date").vix_index, vix]).sort_index()
        .loc[lambda s: ~s.index.duplicated()].rename("value").rename_axis("at").reset_index(),
        left_on="date", right_on="at", allow_exact_matches=False)
    wide = pd.DataFrame({"date": wide.date, "brent_return_pct": wide.return_pct,
                         "observation_gap_calendar_days": wide.gap_days,
                         LAG: (wide.date - pd.Timedelta(days=1)).map(gpr), VIX: lagged.value})
    wide = wide.dropna(subset=[LAG, VIX]).reset_index(drop=True)
    shift = lambda days: data.assign(**{LAG: (data.date - pd.Timedelta(days=days)).map(gpr)})
    pair = ("M4", "M5")
    return {
        "Brent": (data, ("M1", "M3", "M4", "M5"), None),
        "Brent from 2007": (data[data.date.ge("2007-01-01")].reset_index(drop=True), pair, None),
        "GPR lag 5 days": (shift(5), pair, usual),
        "GPR lag 7 days": (shift(7), pair, usual),
        "Log GPR": (data.assign(**{LAG: np.log1p(data[LAG])}), pair, usual),
        # The VIX file starts on 3 January 2000, so the first dates have no fifth lag.
        "VIX lag 5 observations": (data.assign(**{VIX: earlier}).dropna(subset=[VIX]).reset_index(drop=True), pair, None),
        "All return dates": (wide, pair, None),
    }


def sensitivity(job):
    market, name = job
    data, models, quantiles = variants(market)[name]
    if data[[LAG, VIX]].isna().any().any():
        raise ValueError(f"{name}: missing predictors")
    train, test = split(data)
    result = forecast_block(train, test, name, models, return_fits=True)
    case = "gpr_log1p" if name == "Log GPR" else name
    effects, coefficients, regimes, fits = fit_outputs(case, result[-1], train, quantiles)
    paths = paths_of(data, result[0])
    row = compare(pick(paths, "M4"), pick(paths, "M5"), case=name, test="M5 against M4")
    print(name, "done", flush=True)
    return [t.assign(case=name) for t in (effects, coefficients, regimes, fits)] + [pd.DataFrame([row])]


def alternative_index(name):
    """Brent M5 with one index of Iacoviello and Tong in place of GPR."""
    data = load("Brent")
    if name != "GPR":
        index = pd.read_csv(NEW / "data/raw/ai_gpr_daily.csv", parse_dates=["Date"]).set_index("Date")[name]
        data = data.assign(**{LAG: (data.date - pd.Timedelta(days=1)).map(index)})
    train, test = split(data)
    result = forecast_block(train, test, name, ("M4", "M5"), return_fits=True)
    effects = fit_outputs(name, {"M5": result[-1]["M5"]}, train)[0]
    paths = paths_of(data, result[0])
    row = compare(pick(paths, "M4"), pick(paths, "M5"), index=name, test="M5 against M4")
    return effects.assign(case=name), pd.DataFrame([row])


def after_the_forecasts():
    """Years, excluded months and tail coverage, from the saved forecast paths."""
    paths = pd.read_csv(OUT / "daily_volatility_paths.csv", parse_dates=["date"])
    paths = paths[paths.refit.eq("once")]
    save(paths.groupby(["market", "model", paths.date.dt.year.rename("year")], as_index=False).agg(
        n=("loss", "size"), qlike=("loss", "mean")), "qlike_by_year")
    shock = paths.date.isin(pd.to_datetime(["2020-04-20", "2020-04-21", "2020-04-22"]))
    cases = {"all dates": ~paths.date.isna(), "without 20 to 22 April 2020": ~shock,
             "without March to May 2020": ~paths.date.between("2020-03-01", "2020-05-31"),
             "without 2020": paths.date.dt.year.ne(2020)}
    save(pd.concat([paths[keep].groupby(["market", "model"], as_index=False).agg(
        n=("loss", "size"), qlike=("loss", "mean")).assign(dates=name) for name, keep in cases.items()]),
        "qlike_without_2020_dates")
    pairs = []
    for market in MARKETS:
        for name, keep in cases.items():
            part = paths[keep & paths.market.eq(market)]
            for left, right in (("M1", "M4"), ("B1-t", "B1")):
                pairs.append(compare(pick(part, left), pick(part, right), market=market, dates=name,
                                     test=f"{right} against {left}"))
    save(pd.DataFrame(pairs), "exclusion_checks")
    gap = []
    for market in MARKETS:
        wide = paths[paths.market.eq(market)].pivot(index="date", columns="model", values="loss")
        for other in ("B1", "B1-t"):
            d = wide.M5 - wide[other]
            gap.append(dict(market=market, against=other, share_2020=d[d.index.year == 2020].sum() / d.sum(),
                            share_20_to_22_april=d.loc["2020-04-20":"2020-04-22"].sum() / d.sum()))
    save(pd.DataFrame(gap), "loss_gap_shares")

    from scipy.stats import norm, t
    parameters = pd.read_csv(OUT / "daily_volatility_parameters.csv")
    rows = []
    for market in MARKETS:
        actual = load(market).set_index("date").brent_return_pct
        for model in ("B1", "B1-t"):
            p = parameters[parameters.market.eq(market) & parameters.model.eq(model)].set_index("parameter").estimate
            d = pick(paths[paths.market.eq(market)], model).set_index("date")
            sd = np.sqrt(d.predicted_second_moment_pct2 - p["mu"] ** 2)
            for level in (0.01, 0.05):
                q = norm.ppf(level) if model == "B1" else t.ppf(level, p["nu"]) * np.sqrt((p["nu"] - 2) / p["nu"])
                below = actual[d.index] < p["mu"] + sd * q
                n, share, z = len(below), below.mean(), 1.959964
                middle = (share + z**2 / (2 * n)) / (1 + z**2 / n)
                half = z / (1 + z**2 / n) * np.sqrt(share * (1 - share) / n + z**2 / (4 * n**2))
                rows.append(dict(market=market, model=model, level=level, n=n, share=share,
                                 wilson_low=middle - half, wilson_high=middle + half))
    save(pd.DataFrame(rows), "tail_coverage")


def main():
    moments()
    diagnostics()
    after_the_forecasts()
    with ProcessPoolExecutor(4) as pool:
        others = [pool.submit(garch_checks), pool.submit(three_states)]
        jobs = [("WTI", "WTI")] + [("Brent", n) for n in ("Brent", "Brent from 2007", "GPR lag 5 days", "GPR lag 7 days",
                                                        "Log GPR", "VIX lag 5 observations", "All return dates")]
        checks = [pool.submit(sensitivity, job) for job in jobs]
        indices = [pool.submit(alternative_index, n) for n in ("GPR", "GPR_AI", "GPR_OIL", "GPR_AER")]
        for job in others:
            job.result()
        tables = [pd.concat(parts) for parts in zip(*(c.result() for c in checks))]
        for table, name in zip(tables, ("effects", "coefficients", "regimes", "fits")):
            save(table, f"markov_{name}")
        save(holm(tables[-1]), "sensitivity_checks")
        effects, rows = (pd.concat(parts) for parts in zip(*(c.result() for c in indices)))
        save(effects, "alternative_gpr_effects")
        save(holm(rows), "alternative_gpr_checks")


if __name__ == "__main__":
    main()
