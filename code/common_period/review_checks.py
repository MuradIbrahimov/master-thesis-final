"""Residual autocorrelation, paired sentiment gains, connectedness without the target oil and VIX percentiles."""

import hashlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from arch import arch_model
from statsmodels.stats.diagnostic import acorr_ljungbox

from inputs import use_new_inputs
from periods import TRAIN_END, label
from scoring import DRAWS, REPORT_BLOCK, ROOT, bootstrap, compare, holm, qlike, save

sys.path.insert(0, str(ROOT / "code/connectedness"))

RETURNS = {"Brent": ("01_brent_complete_case.csv", "brent_return_pct"), "WTI": ("01_wti_robustness.csv", "wti_return_pct")}
MODELS = ("VO", "VOS", "VOE")


def residual_autocorrelation():
    rows = []
    for market, (name, column) in RETURNS.items():
        data = pd.read_csv(ROOT / "data/processed" / name, parse_dates=["date"])
        y = data.loc[data.date.le(TRAIN_END), column].to_numpy()
        series = {"returns": y}
        for dist in ("normal", "t"):
            fit = arch_model(y, vol="GARCH", p=1, q=1, dist=dist, rescale=False).fit(
                disp="off", options=dict(maxiter=1000, ftol=1e-10))
            series[f"GARCH residuals, {dist}"] = fit.std_resid
        for label_, x in series.items():
            for lag, row in acorr_ljungbox(x, lags=[5, 10, 20]).iterrows():
                rows.append(dict(market=market, series=label_, n=len(x), lag=lag, statistic=row.lb_stat, p=row.lb_pvalue))
    save(pd.DataFrame(rows), "review_residual_autocorrelation")


def losses(paths, target):
    wide = paths.assign(loss=(paths.actual - paths.prediction) ** 2).pivot(index=target, columns="model", values="loss")
    return wide.sort_index()


def monthly_losses(market):
    """Losses of the four models on the same target months, for both designs."""
    timing = pd.read_csv(ROOT / "results/sentiment_timing/forecast_paths.csv.gz")
    anchor = pd.read_csv(ROOT / "results/sentiment_quote_anchor/forecast_paths.csv.gz")
    timing = timing[timing.market.eq(market) & timing.scenario.eq("forward_recent")]
    anchor = anchor[anchor.market.eq(market) & anchor.scenario.eq("recent")]
    replication = losses(timing, "target")[["M4", "M5"]].join(losses(anchor, "target")[["E2", "E4"]], how="outer")
    common = pd.read_csv(ROOT / "data/common_period/monthly_sentiment_paths.csv")
    common = common[common.market.eq(market) & common.version.eq("one fit through 2019")]
    return {"replication": replication, "common test period": losses(common, "date")[["M4", "M5", "E2", "E4"]]}


def reduction_gap(wide, key):
    """Percentage reduction from the monthly average minus the one from the latest quote."""
    x = wide[["M4", "M5", "E2", "E4"]].to_numpy()

    def gap(m):
        return 100 * ((1 - m[..., 1] / m[..., 0]) - (1 - m[..., 3] / m[..., 2]))

    rng = np.random.default_rng(int.from_bytes(hashlib.sha256("|".join(key).encode()).digest()[:4], "little"))
    blocks = -(-len(x) // REPORT_BLOCK)
    starts = rng.integers(0, len(x) - REPORT_BLOCK + 1, (DRAWS, blocks))
    rows = (starts[..., None] + np.arange(REPORT_BLOCK)).reshape(DRAWS, -1)[:, : len(x)]
    draws, estimate = gap(x[rows].mean(axis=1)), gap(x.mean(axis=0))
    low, high = 2 * estimate - np.quantile(draws, [0.975, 0.025])
    return dict(reduction_gap_pp=estimate, gap_low95=low, gap_high95=high)


def paired_sentiment_gains():
    rows = []
    for market in RETURNS:
        for design, wide in monthly_losses(market).items():
            if wide.isna().any().any():
                raise ValueError(f"{market} {design}: the models have different target months")
            average, quote = wide.M5 - wide.M4, wide.E4 - wide.E2
            delta = average - quote
            key = (market, design, "paired sentiment gains")
            rows.append(dict(market=market, design=design, n=len(delta), first=wide.index[0], last=wide.index[-1],
                             from_monthly_average=average.mean(), from_latest_quote=quote.mean(),
                             difference=delta.mean(), **bootstrap(delta, np.arange(len(delta)), REPORT_BLOCK, key),
                             **reduction_gap(wide, key)))
    save(holm(rows), "review_paired_sentiment_gains")


def without_target(job):
    import fit
    from factor_summary import predict
    from fit import BY_CASE, SEED, Layout, arrays, embed, fit_point, sample

    use_new_inputs(fit)
    oil, kind = job
    case = BY_CASE["external_ovx"]
    terms = dict(case.specs)
    frame = sample(oil, case)
    split = label(frame.date, frame.date)
    held = split == "test"
    fitted, paths, fits = [], {}, []
    for tag in MODELS:
        layout = Layout(kind, terms[tag], True)
        y, x, cuts, scale = arrays(frame[split == "train"], terms[tag])
        warm = [(old, embed(theta, before, layout)) for old, before, theta in fitted
                if set(before.terms) < set(layout.terms)]
        seed = [SEED, *map(ord, oil + kind + tag)]
        result = fit_point(layout, y, x, cuts, seed, warm, 4)
        best, rounds = result["best"], 0
        while best is None and rounds < 30:  # continue the best unfinished start
            top = max((a for a in result["attempts"] if a["ll"] is not None), key=lambda a: a["ll"])
            result, rounds = fit_point(layout, y, x, cuts, seed, [("continued", np.array(top["theta"]))], 0), rounds + 1
            best = result["best"]
        if best is None:
            raise RuntimeError(f"{job}: no valid fit for {tag}")
        theta = np.asarray(best["theta"])
        fitted.append((tag, layout, theta))
        path = predict(layout, frame, theta, scale)[0][held]
        paths[tag] = pd.DataFrame(dict(date=path.date, position=frame.native_row[held], actual=path.actual,
                                       loss=qlike(path.actual, path.second_moment)))
        fits.append(dict(market=oil, model=kind, predictors=tag, train_n=len(y), test_n=int(held.sum()), extra_rounds=rounds,
                         first_training=frame.date.iloc[0], ll=best["ll"], boundary=best["boundary"],
                         test_qlike=paths[tag].loss.mean(),
                         correlation_s_external=frame[["s", "external"]].corr().iloc[0, 1]))
    rows = [compare(paths[a], paths["VOE"], market=oil, horizon=1, model=kind, test=f"VOE against {a}")
            for a in ("VO", "VOS")]
    return rows, fits


def connectedness_without_target():
    jobs = [(oil, kind) for kind in ("MS", "MG") for oil in RETURNS]
    with ProcessPoolExecutor(4) as pool:
        rows, fits = zip(*pool.map(without_target, jobs))
    save(holm([row for part in rows for row in part]), "review_without_target")
    save(pd.DataFrame([row for part in fits for row in part]), "review_without_target_fits")


def vix_percentiles():
    """Brent M5-t: probability of entering the high state at other percentiles of VIX."""
    import hypotheses

    y, designs = hypotheses.sample("Brent")
    x = designs["M5"]
    theta = hypotheses.fit_all(y, designs, "Student-t")["M5"]["theta"][:3]
    rows = []
    for low, high in ((5, 95), (10, 90), (15, 85), (20, 80), (25, 75)):
        vix = np.percentile(x[:, 2], [low, high])
        entry = 100 / (1 + np.exp(-(theta[0] + theta[1] * np.median(x[:, 1]) + theta[2] * vix)))
        rows.append(dict(low_percentile=low, high_percentile=high, entry_low_pct=entry[0], entry_high_pct=entry[1]))
    save(pd.DataFrame(rows), "review_vix_percentiles")


if __name__ == "__main__":
    residual_autocorrelation()
    paired_sentiment_gains()
    connectedness_without_target()
    vix_percentiles()
