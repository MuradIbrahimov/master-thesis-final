"""H1 to H4b on 2000 to 2019, with Gaussian and Student-t innovations."""

import argparse
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

# One thread per worker, otherwise the workers slow each other down.
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import chi2, norm

from scoring import OUT, ROOT, holm, save

sys.path.insert(0, str(ROOT / "code/student_t"))
sys.path.insert(0, str(ROOT / "code/monte_carlo"))
import nested_transition_tests as nested
from daily_volatility import FILES, load
from periods import TRAIN_END
from student_t_markov import bounds, delta, design, fit
from t_null_bootstrap import simulate

SEED = 20261228
CHECK = OUT / "hypotheses_checkpoints"
NORMAL_DF = 1e7
FAMILIES = ("Gaussian", "Student-t")
FIRST = ((-3.5, 2.3), (-4.0, 5.0), (-1.0, 1.0), (-5.0, 3.0))
KNOWN_2015 = {"M1": -8042.62571, "M3": -8035.50887, "M4": -8029.99711, "M5": -8025.59062}


@lru_cache
def sample(market, last=TRAIN_END):
    data = load(market)
    data = data[data.date.le(last)]
    scaled = {}
    for key, column in (("gpr", "gpr_lag1_calendar_day"), ("vix", "vix_lag1_observation")):
        x = data[column].to_numpy(float)
        scaled[key] = (x - x.mean()) / x.std()
    return data.brent_return_pct.to_numpy(float), {
        m: design(scaled["gpr"], scaled["vix"], m) for m in nested.TERMS
    }


def quick_fit(y, x, start, family):
    k = x.shape[1]
    limits = bounds(k, True)
    if family == "Gaussian":
        limits[-1] = (math.log(NORMAL_DF - 2),) * 2
    inside = np.clip(start, [a + 1e-7 for a, _ in limits], [b - 1e-7 for _, b in limits])
    if family == "Gaussian":
        inside[-1] = limits[-1][0]
    result = minimize(nested.negative, inside, args=(y, x, k), jac=True, method="L-BFGS-B",
                      bounds=limits, options=dict(maxiter=500, ftol=1e-10, gtol=1e-5))
    return dict(valid=bool(result.success and result.fun < 1e49), theta=result.x,
                llf=-float(result.fun))


def fit_large(y, x, small, large, theta, family):
    return nested.best(
        quick_fit(y, x[large], nested.embed(theta, small, large, slopes), family)
        for slopes in nested.SLOPES
    )


def fit_all(y, x, family):
    center, spread = np.median(y), np.var(y)
    fits = {"M1": nested.best(
        quick_fit(y, x["M1"], np.r_[a, b, center, center, math.log(spread * low),
                                    ratio, math.log(6.0)], family)
        for a, b in FIRST for low, ratio in ((0.5, 1.5), (0.7, 2.0), (0.3, 1.0))
    )}
    fits["M3"] = fit_large(y, x, "M1", "M3", fits["M1"]["theta"], family)
    fits["M4"] = fit_large(y, x, "M1", "M4", fits["M1"]["theta"], family)
    fits["M5"] = nested.best(
        fit_large(y, x, small, "M5", fits[small]["theta"], family) for small in ("M3", "M4")
    )
    return fits


def draw(task):
    market, family, small, number, theta = task
    saved = CHECK / f"{market}_{family}_{small}_{number:04d}.json"
    if saved.exists():
        return json.loads(saved.read_text())
    y, x = sample(market)
    theta = np.asarray(theta)
    rng = np.random.default_rng(np.random.SeedSequence(
        [SEED, list(FILES).index(market), FAMILIES.index(family), int(small[1]), number]))
    y = simulate(theta, x[small], rng)
    null = quick_fit(y, x[small], theta, family)
    rows = []
    for name, (s, large, _) in nested.TESTS.items():
        if s == small:
            alt = fit_large(y, x, small, large, null["theta"], family) if null["valid"] else None
            rows.append(dict(market=market, family=family, hypothesis=name, draw=number,
                             lr=2 * (alt["llf"] - null["llf"]) if alt else np.nan))
    saved.write_text(json.dumps(rows))
    return rows


def bic(llf, count, n):
    return -2 * llf + count * math.log(n)


def main(draws, workers):
    CHECK.mkdir(parents=True, exist_ok=True)
    y, x = sample("Brent", pd.Timestamp("2015-12-31"))
    for model, f in fit_all(y, x, "Gaussian").items():
        if abs(f["llf"] - KNOWN_2015[model]) > 0.01:
            raise ValueError(f"{model}: {f['llf']} does not match the archived fit")
    fits, models, tasks, states = {}, [], [], []
    for market in FILES:
        y, x = sample(market)
        constant = norm.logpdf(y, y.mean(), y.std()).sum()
        for family in FAMILIES:
            fits[market, family] = found = fit_all(y, x, family)
            extra = family == "Student-t"
            if not extra:
                models.append(dict(market=market, family=family, model="B0", n=len(y),
                                   llf=constant, bic=bic(constant, 2, len(y))))
            for model, f in found.items():
                k = len(nested.TERMS[model])
                row = dict(market=market, family=family, model=model, n=len(y), llf=f["llf"],
                           bic=bic(f["llf"], 2 * k + 4 + extra, len(y)))
                if extra:
                    row["df"] = 2 + math.exp(f["theta"][-1])
                if model == "M1":
                    # Logits of moving from low to high and of staying high.
                    enter, stay = 1 / (1 + np.exp(-f["theta"][:2]))
                    low = math.exp(f["theta"][4] / 2)
                    row |= dict(days_low=1 / enter, days_high=1 / (1 - stay), sd_low=low,
                                sd_high=low * math.exp(f["theta"][5] / 2))
                models.append(row)
                if model == "M5":
                    theta = f["theta"] if extra else f["theta"][:-1]
                    final = fit(y, x["M5"], "M5", theta, starts=1, maxiter=300,
                                df="estimated" if extra else NORMAL_DF)
                    for kind in ("gpr_entry", "vix_persistence"):
                        states.append(dict(market=market, family=family, change=kind,
                                           covariance_valid=final["covariance_valid"],
                                           **delta(final["theta"], final["covariance"], x["M5"],
                                                   "M5", kind)))
                if model != "M5":
                    tasks += [(market, family, model, d, f["theta"].tolist())
                              for d in range(draws)]
    save(pd.DataFrame(models), "hypotheses_models")
    save(pd.DataFrame(states), "hypotheses_transition_changes")
    print(pd.DataFrame(models).to_string(), pd.DataFrame(states).to_string(), sep="\n", flush=True)
    with ProcessPoolExecutor(workers) as pool:
        simulated = pd.DataFrame([r for rows in pool.map(draw, tasks, chunksize=8) for r in rows])
    rows = []
    for (market, family), found in fits.items():
        for name, (small, large, _) in nested.TESTS.items():
            lr = 2 * (found[large]["llf"] - found[small]["llf"])
            null = simulated[simulated.market.eq(market) & simulated.family.eq(family)
                             & simulated.hypothesis.eq(name)].lr.dropna()
            rows.append(dict(market=market, family=family, hypothesis=name, smaller=small,
                             larger=large, lr=lr, chi2_p=chi2.sf(lr, 2),
                             raw_p=(1 + (null >= lr).sum()) / (1 + len(null)),
                             valid_draws=len(null)))
    table = pd.DataFrame(rows)
    table = pd.concat([holm(part) for _, part in table.groupby("family")])
    save(table, "hypotheses_tests")
    save(simulated, "hypotheses_draws")
    print(table.to_string(), OUT, sep="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, default=499)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    main(args.draws, args.workers)
