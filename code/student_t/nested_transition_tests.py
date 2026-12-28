"""Likelihood-ratio tests of H2, H3, H4a and H4b with Student-t innovations."""

from __future__ import annotations

import argparse
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import minimize
from scipy.special import digamma
from scipy.stats import chi2

from oil_models import OUT, SEED, samples
from student_t_markov import _tconst, bounds, design, fit
from t_null_bootstrap import simulate

CHECK = OUT / "nested_test_checkpoints"
MARKETS = ("Brent", "WTI")
TERMS = {
    "M1": ("const",),
    "M3": ("const", "gpr"),
    "M4": ("const", "vix"),
    "M5": ("const", "gpr", "vix"),
}
TESTS = {
    "H2": ("M1", "M3", "gpr"),
    "H3": ("M1", "M4", "vix"),
    "H4a": ("M4", "M5", "gpr"),
    "H4b": ("M3", "M5", "vix"),
}
SLOPES = [(0, 0)] + [
    pair for size in (1.5, -1.5, 4.0, -4.0) for pair in ((size, 0), (0, size))
]


@njit(cache=True)
def _score(y, x, theta, k, nu, tconst, dconst):
    """Log likelihood and its gradient, by differentiating the forward filter."""
    size = 2 * k + 5
    mu = theta[2 * k : 2 * k + 2]
    v0 = math.exp(theta[2 * k + 2])
    v = (v0, v0 * math.exp(theta[2 * k + 3]))
    logv = (theta[2 * k + 2], theta[2 * k + 2] + theta[2 * k + 3])
    dq = np.zeros(size)
    df = np.zeros(size)
    grad = np.zeros(size)
    dl = np.zeros((2, size))
    dens = np.zeros(2)
    f = 0.0
    total = 0.0
    for t in range(len(y)):
        a = 0.0
        b = 0.0
        for j in range(k):
            a += theta[j] * x[t, j]
            b += theta[k + j] * x[t, j]
        p01 = 1.0 / (1.0 + math.exp(-a))
        p11 = 1.0 / (1.0 + math.exp(-b))
        da = p01 * (1.0 - p01)
        db = p11 * (1.0 - p11)
        if t == 0:
            total_flow = p01 + 1.0 - p11
            q = p01 / total_flow
            wa = (1.0 - p11) / total_flow**2 * da
            wb = p01 / total_flow**2 * db
        else:
            q = (1.0 - f) * p01 + f * p11
            wa = (1.0 - f) * da
            wb = f * db
        gap = p11 - p01 if t else 0.0
        for i in range(size):
            dq[i] = df[i] * gap
        for j in range(k):
            dq[j] += wa * x[t, j]
            dq[k + j] += wb * x[t, j]
        q = min(max(q, 1e-300), 1.0 - 1e-15)
        for s in range(2):
            r = y[t] - mu[s]
            u = r * r / v[s] / (nu - 2.0)
            c = 1.0 + u
            log_c = math.log(c)
            dens[s] = tconst - 0.5 * logv[s] - 0.5 * (nu + 1.0) * log_c
            dv = -0.5 + 0.5 * (nu + 1.0) * u / c
            dl[s, 2 * k + s] = (nu + 1.0) * r / (v[s] * (nu - 2.0) * c)
            dl[s, 2 * k + 2] = dv
            if s:
                dl[s, 2 * k + 3] = dv
            dl[s, 2 * k + 4] = (dconst - 0.5 * log_c) * (nu - 2.0) + 0.5 * (nu + 1.0) * u / c
        top = max(dens[0], dens[1])
        l0 = math.exp(dens[0] - top)
        l1 = math.exp(dens[1] - top)
        mix = (1.0 - q) * l0 + q * l1
        total += top + math.log(mix)
        f = q * l1 / mix
        slope = l0 * l1 / (mix * mix)
        for i in range(size):
            grad[i] += (
                dq[i] * (l1 - l0) / mix + (1.0 - f) * dl[0, i] + f * dl[1, i]
            )
            df[i] = slope * dq[i] + f * (1.0 - f) * (dl[1, i] - dl[0, i])
    return total, grad


def negative(theta, y, x, k):
    nu = 2.0 + math.exp(theta[2 * k + 4])
    dconst = 0.5 * (digamma((nu + 1) / 2) - digamma(nu / 2)) - 0.5 / (nu - 2)
    value, grad = _score(y, x, theta, k, nu, _tconst(nu), dconst)
    if not np.isfinite(value) or not np.isfinite(grad).all():
        return 1e50, np.zeros_like(theta)
    return -value, -grad


def quick_fit(y, x, start):
    k = x.shape[1]
    limits = bounds(k, True)
    start = np.clip(start, [b[0] + 1e-7 for b in limits], [b[1] - 1e-7 for b in limits])
    result = minimize(negative, start, args=(y, x, k), jac=True, method="L-BFGS-B",
                      bounds=limits, options=dict(maxiter=500, ftol=1e-10, gtol=1e-5))
    return dict(valid=bool(result.success and result.fun < 1e49), theta=result.x,
                llf=-float(result.fun))


def embed(theta, small, large, slopes=(0.0, 0.0)):
    """Write the smaller model in the parameters of the larger one."""
    k = len(TERMS[small])
    blocks = []
    for state in (0, 1):
        old = dict(zip(TERMS[small], theta[state * k : (state + 1) * k]))
        blocks.extend(old.get(term, slopes[state]) for term in TERMS[large])
    return np.r_[blocks, theta[2 * k :]]


def best(fits):
    valid = [f for f in fits if f["valid"]]
    return max(valid, key=lambda f: f["llf"]) if valid else None


def fit_large(y, x, small, large, theta):
    return best(
        quick_fit(y, x[large], embed(theta, small, large, slopes))
        for slopes in SLOPES
    )


def designs(scaled):
    return {m: design(scaled["gpr"], scaled["vix"], m) for m in TERMS}


def observed(market):
    train, _, response, scale, scaled, _ = samples(market)
    y = train[response].to_numpy(float)
    x = designs(scaled)
    # Start M1-t from the saved Student-t M4 fit with its slopes removed.
    saved = pd.read_csv(OUT / "student_t_model_parameters.csv")
    saved = saved[saved.benchmark.eq(market) & saved.model.eq("M4-t")]
    p = saved.set_index("parameter").estimate
    tail = p[
        ["mean_low", "mean_high", "log_variance_low", "log_variance_ratio", "log_df_minus_2"]
    ].to_numpy(float)
    first = [
        fit(y, x["M1"], "M1", np.r_[a, b, tail], starts=4, maxiter=300, seed=SEED + i,
            compute_covariance=False)
        for i, (a, b) in enumerate(((-3.5, 2.3), (-4.0, 5.0), (-1.0, 1.0), (-5.0, 3.0)))
    ]
    fits = {"M1": best(first)}
    fits["M3"] = fit_large(y, x, "M1", "M3", fits["M1"]["theta"])
    fits["M4"] = fit_large(y, x, "M1", "M4", fits["M1"]["theta"])
    fits["M5"] = best(
        [
            fit_large(y, x, "M3", "M5", fits["M3"]["theta"]),
            fit_large(y, x, "M4", "M5", fits["M4"]["theta"]),
        ]
    )
    return y, x, fits


def one(task):
    market, small, draw, theta = task
    target = CHECK / f"{market}_{small}_{draw:04d}.json"
    if target.exists():
        return
    _, _, _, _, scaled, _ = samples(market)
    x = designs(scaled)
    theta = np.asarray(theta)
    rng = np.random.default_rng(
        np.random.SeedSequence([SEED, 28, MARKETS.index(market), int(small[1]), draw])
    )
    y = simulate(theta, x[small], rng)
    null = quick_fit(y, x[small], theta)
    row = {"market": market, "null": small, "draw": draw}
    for name, (s, large, _) in TESTS.items():
        if s != small:
            continue
        alt = fit_large(y, x, small, large, null["theta"]) if null["valid"] else None
        row[name] = 2 * (alt["llf"] - null["llf"]) if alt else None
    temp = target.with_suffix(".tmp")
    temp.write_text(json.dumps(row))
    os.replace(temp, target)


def main(draws, workers):
    CHECK.mkdir(parents=True, exist_ok=True)
    fits, model_rows, tasks = {}, [], []
    for market in MARKETS:
        y, x, fits[market] = observed(market)
        for model, f in fits[market].items():
            final = fit(y, x[model], model, f["theta"], starts=1, maxiter=300)
            k = len(TERMS[model])
            names = [f"{s}_{t}" for s in ("low_to_high", "high_to_high") for t in TERMS[model]]
            names += ["mean_low", "mean_high", "log_variance_low", "log_variance_ratio",
                      "log_df_minus_2"]
            se = (np.sqrt(np.diag(final["covariance"]))
                  if final["covariance_valid"] else np.full(len(names), np.nan))
            for name, value, error in zip(names, final["theta"], se):
                model_rows.append(dict(market=market, model=model + "-t", parameter=name,
                                       estimate=value, std_error=error, llf=final["llf"],
                                       bic=final["bic"], df=final["nu"],
                                       filtered_high=float(np.mean(final["filtered_high"]))))
        for small in ("M1", "M3", "M4"):
            tasks += [(market, small, d, fits[market][small]["theta"].tolist())
                      for d in range(draws)]
    pd.DataFrame(model_rows).to_csv(OUT / "nested_test_models.csv", index=False,
                                    float_format="%.12g")
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(one, tasks, chunksize=4))
    simulated = pd.DataFrame(
        json.loads(p.read_text()) for p in sorted(CHECK.glob("*.json"))
    )
    rows = []
    for market in MARKETS:
        for name, (small, large, _) in TESTS.items():
            lr = 2 * (fits[market][large]["llf"] - fits[market][small]["llf"])
            sample = simulated.loc[simulated.market.eq(market) & simulated.null.eq(small)
                                   & simulated.draw.lt(draws), name].dropna()
            above = int((sample >= lr).sum())
            p = (above + 1) / (len(sample) + 1)
            rows.append(dict(market=market, hypothesis=name, smaller=small + "-t",
                             larger=large + "-t", lr=lr, chi2_p=chi2.sf(lr, 2),
                             bootstrap_p=p, valid_draws=len(sample), exceedances=above))
    result = pd.DataFrame(rows)
    simulated.sort_values(["market", "null", "draw"]).to_csv(
        OUT / "nested_test_draws.csv", index=False, float_format="%.12g")
    result.to_csv(OUT / "nested_test_summary.csv", index=False, float_format="%.12g")
    print(result.to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--draws", type=int, default=499)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    main(args.draws, args.workers)
