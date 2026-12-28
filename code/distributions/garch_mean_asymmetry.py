"""Check the GARCH benchmarks with an AR(1) mean and with GJR-GARCH variance."""

import numpy as np
import pandas as pd
from arch import arch_model
from scipy.stats import norm, t
from statsmodels.stats.diagnostic import acorr_ljungbox

from forecast_data import MARKETS, TABLES, add_losses, block_means, masks, panel, save

SPECS = {
    "GARCH": dict(mean="Constant", o=0),
    "AR(1)-GARCH": dict(mean="AR", lags=1, o=0),
    "GJR-GARCH": dict(mean="Constant", o=1),
}
FAMILIES = {"Gaussian": ("normal", "B1"), "Student-t": ("t", "B1-t")}
SAMPLES = {"validation": ("train",), "test": ("train", "validation")}


def forecast(result, y, actual, dates):
    """One-step forecasts with fixed parameters, each made after the previous return."""
    p = result.params
    const = p["mu"] if "mu" in p else p["Const"]
    phi = p.get("y[1]", 0.0)
    omega, alpha, beta = p["omega"], p["alpha[1]"], p["beta[1]"]
    gamma, nu = p.get("gamma[1]", 0.0), p.get("nu", np.inf)
    h = result.conditional_volatility[-1] ** 2
    error = result.resid[-1]
    previous = np.r_[y[-1], actual[:-1]]
    mean = const + phi * previous
    variance = np.empty(len(actual))
    for i, value in enumerate(actual):
        h = omega + (alpha + gamma * (error < 0)) * error**2 + beta * h
        variance[i] = h
        error = value - mean[i]
    z = (actual - mean) / np.sqrt(variance)
    if np.isinf(nu):
        density = norm.logpdf(z)
    else:
        scale = np.sqrt((nu - 2) / nu)
        density = t.logpdf(z / scale, nu) - np.log(scale)
    return add_losses(
        pd.DataFrame(
            dict(
                date=dates,
                observed_return_pct=actual,
                predicted_second_moment_pct2=variance + mean**2,
                negative_log_score=0.5 * np.log(variance) - density,
            )
        )
    )


def check_saved(path, market, period, label):
    """The constant-mean GARCH fits must match the saved B1 and B1-t forecasts."""
    stem = MARKETS[market][2]
    saved = pd.read_csv(TABLES / f"{stem}_forecasts.csv", parse_dates=["date"])
    saved = saved[
        saved.model.eq(label) & saved.period.isin([period, f"{market.lower()}_{period}"])
    ].reset_index(drop=True)
    if saved.empty:
        return np.nan
    assert saved.date.equals(path.date)
    gap = abs(saved.qlike.mean() - path.qlike.mean())
    assert gap < 1e-4, (market, period, label, gap)
    return gap


def main():
    fits, scores, pairs = [], [], []
    for market in MARKETS:
        data = panel(market)
        response = f"{market.lower()}_return_pct"
        for period, sample in SAMPLES.items():
            past = data.loc[data.split.isin(sample), response].to_numpy()
            target = data.loc[data.split.eq(period)]
            actual, dates = target[response].to_numpy(), target.date.reset_index(drop=True)
            for family, (dist, label) in FAMILIES.items():
                paths = {}
                for spec, options in SPECS.items():
                    model = arch_model(
                        past, vol="GARCH", p=1, q=1, dist=dist, rescale=False, **options
                    )
                    result = model.fit(disp="off", options={"maxiter": 1000, "ftol": 1e-10})
                    assert result.convergence_flag == 0, (market, period, family, spec)
                    paths[spec] = path = forecast(result, past, actual, dates)
                    key = dict(benchmark=market, period=period, family=family, spec=spec)
                    z = pd.Series(result.std_resid).dropna()
                    p = result.params
                    fits.append(
                        dict(
                            **key,
                            n=result.nobs,
                            llf=result.loglikelihood,
                            bic=result.bic,
                            ar1=p.get("y[1]", np.nan),
                            ar1_p=result.pvalues.get("y[1]", np.nan),
                            gamma=p.get("gamma[1]", np.nan),
                            gamma_p=result.pvalues.get("gamma[1]", np.nan),
                            alpha=p["alpha[1]"],
                            beta=p["beta[1]"],
                            residual_lb10_p=acorr_ljungbox(z, lags=[10]).lb_pvalue.iloc[0],
                            squared_lb10_p=acorr_ljungbox(z**2, lags=[10]).lb_pvalue.iloc[0],
                        )
                    )
                    scores.append(
                        dict(
                            **key,
                            n=len(path),
                            qlike=path.qlike.mean(),
                            nll=path.negative_log_score.mean(),
                            gap_to_saved_qlike=check_saved(path, market, period, label)
                            if spec == "GARCH"
                            else np.nan,
                        )
                    )
                for spec in ("AR(1)-GARCH", "GJR-GARCH"):
                    change = np.column_stack(
                        [
                            paths[spec][c] - paths["GARCH"][c]
                            for c in ("qlike", "negative_log_score")
                        ]
                    )
                    for scenario, keep in masks(dates).items():
                        if period == "validation" and scenario != "original":
                            continue
                        keep = np.asarray(keep)
                        for block in (10, 20, 60):
                            boot = block_means(change, keep, 17000 + block, block=block)
                            mean = change[keep].mean(axis=0)
                            low, high = 2 * mean - np.quantile(boot, [0.975, 0.025], axis=0)
                            for j, metric in enumerate(("qlike", "nll")):
                                pairs.append(
                                    dict(
                                        benchmark=market,
                                        period=period,
                                        family=family,
                                        spec=spec,
                                        scenario=scenario,
                                        metric=metric,
                                        block=block,
                                        n=int(keep.sum()),
                                        minus_garch=mean[j],
                                        basic95_low=low[j],
                                        basic95_high=high[j],
                                    )
                                )
    save("garch_mean_asymmetry_fit", pd.DataFrame(fits))
    save("garch_mean_asymmetry_scores", pd.DataFrame(scores))
    save("garch_mean_asymmetry_pairs", pd.DataFrame(pairs))


if __name__ == "__main__":
    main()
