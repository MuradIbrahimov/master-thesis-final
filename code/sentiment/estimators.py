"""Forecast models and the oil-only regime and GARCH benchmarks."""

import sys

import numpy as np
import pandas as pd

from panel import PRE_FIT
from news_data import ROOT

for folder in ("machine_learning", "cross_market", "baseline"):
    sys.path.insert(0, str(ROOT / "code" / folder))

from learn import CONFIGS, linear, tree
from applications import regress
from brent_forecast import fit_garch
from regimes import filtered_path, fit_wti

FLOOR = 1e-8
TREE_SEED = 22017
BENCHMARKS = ("Historical", "EWMA", "HAR", "MS-Gaussian", "GARCH-t")
LEARNERS = ("Ridge", "XGBoost")


def train_design(values, training):
    transformed = np.arcsinh(values)
    train = transformed[training]
    low, high = train.min(axis=0), train.max(axis=0)
    clipped = np.clip(transformed, low, high)
    center, sd = train.mean(axis=0), train.std(axis=0)
    scale = np.where(sd > 1e-10, sd, 1)
    return (clipped - center) / scale, low, high, center, scale


def learners(frame, training, horizon, terms):
    x, low, high, center, scale = train_design(
        frame[list(terms)].to_numpy(float), training
    )
    target = frame.loc[training, f"target_{horizon}"].to_numpy()
    target_scale = max(float(target.mean()), FLOOR)
    ridge, coefficients = linear(x[training], target, x, target_scale)
    boost, _, _, _, _ = tree(
        CONFIGS["XGBoost"][0], x[training], target, x, target_scale, TREE_SEED
    )
    meta = [
        dict(
            term=term,
            training_min=minimum,
            training_max=maximum,
            center=mu,
            scale=sd,
            ridge_coefficient=coefficient,
            clipped_validation=int(
                (outside & frame[f"split_{horizon}"].eq("validation")).sum()
            ),
            clipped_later=int((outside & frame[f"split_{horizon}"].eq("later")).sum()),
        )
        for term, minimum, maximum, mu, sd, coefficient, outside in zip(
            terms,
            low,
            high,
            center,
            scale,
            coefficients[1:],
            (
                (np.arcsinh(frame[term]).lt(lo) | np.arcsinh(frame[term]).gt(hi))
                for term, lo, hi in zip(terms, low, high)
            ),
        )
    ]
    meta.append(
        dict(
            term="intercept",
            ridge_coefficient=coefficients[0],
            target_scale=target_scale,
        )
    )
    return {"Ridge": ridge, "XGBoost": boost}, meta


def garch_next(y, params, initial_variance):
    next_variance = np.empty(len(y))
    variance = initial_variance
    for i, value in enumerate(y):
        innovation = (
            params["alpha[1]"] * (value - params["mu"]) ** 2
            if np.isfinite(value)
            else (params["alpha[1]"] * variance)
        )
        variance = params["omega"] + innovation + params["beta[1]"] * variance
        next_variance[i] = variance
    return next_variance


def state_path(y, transition, means, variances, params, names):
    valid = np.isfinite(y)
    if valid.all():
        return filtered_path(y, params, names)[0]
    # Advance the chain without a measurement update if a quote interval is invalid.
    from scipy.special import logsumexp
    from scipy.stats import norm

    p = transition[[1, 0], [0, 1]]
    p = p / p.sum()
    log_likelihood = norm.logpdf(y[:, None], loc=means, scale=np.sqrt(variances))
    state = np.empty((len(y), 2))
    for i, row in enumerate(log_likelihood):
        p = p @ transition
        if valid[i]:
            weights = np.log(p) + row
            p = np.exp(weights - logsumexp(weights))
        state[i] = p
    return state


def fit_oil_only(raw, market, last_fit=PRE_FIT, states_from=None):
    """Return states after the fit, or from `states_from` if rows inside it are needed."""
    training = raw.date.le(last_fit)
    train_y = raw.loc[training, "return_pct"].dropna().to_numpy()
    fit_end = raw.loc[training & raw.return_pct.notna(), "date"].max()
    ms_attempts = []
    params, names = fit_wti(train_y, "pre_news", ms_attempts)
    filtered_train, transition, means, variances = filtered_path(train_y, params, names)
    garch_attempts = []
    garch = fit_garch("B1-t", train_y, "pre_news", garch_attempts)

    y = raw.return_pct.to_numpy()
    states = state_path(y, transition, means, variances, params, names)
    np.testing.assert_allclose(states[training], filtered_train, atol=1e-12)
    prior = (states @ transition)[:, 1]
    first_variance = float(garch["result"].conditional_volatility[0] ** 2)
    next_variance = garch_next(y, garch["params"], first_variance)
    np.testing.assert_allclose(
        next_variance[training][:-1],
        garch["result"].conditional_volatility[1:] ** 2,
        rtol=1e-6,
    )
    # The first eligible predictor date must be after parameter estimation.
    state_data = pd.DataFrame(
        {
            "latest_oil_date": raw.date,
            "prior_high": prior,
            "garch_next_variance": next_variance,
            "regime_fit_end": fit_end,
        }
    ).loc[raw.date.gt(fit_end) if states_from is None else raw.date.ge(states_from)]
    ms_parameters = dict(zip(names, params))
    meta = {"MS-Gaussian": ms_parameters, "GARCH-t": dict(garch["params"])}
    fits = [
        {
            "market": market,
            "model": model,
            "fit_end": fit_end,
            "n_training": len(train_y),
            "parameter": key,
            "estimate": value,
        }
        for model, parameters in meta.items()
        for key, value in parameters.items()
    ]
    attempts = [
        {
            "market": market,
            "model": model,
            "seed": row["seed"],
            "valid": row["valid"],
            "log_likelihood": row.get("llf", row.get("log_likelihood")),
            "warning": row["warnings"],
            "error": row["error"],
        }
        for model, rows in (("MS-Gaussian", ms_attempts), ("GARCH-t", garch_attempts))
        for row in rows
    ]
    return (
        state_data,
        (transition, means**2 + variances, garch["params"]),
        fits,
        attempts,
    )


def recursive_moments(frame, h, params):
    transition, second, garch = params
    bridge = frame.benchmark_bridge_steps.to_numpy()
    high = frame.prior_high.to_numpy()
    prob = np.column_stack([1 - high, high])
    variance = frame.garch_next_variance.to_numpy().copy()
    persistence = garch["alpha[1]"] + garch["beta[1]"]
    ms_result, garch_result = np.zeros(len(frame)), np.zeros(len(frame))
    for step in range(int(bridge.max()) + h):
        in_window = (bridge <= step) & (step < bridge + h)
        ms_result += np.where(in_window, prob @ second, 0)
        garch_result += np.where(in_window, variance + garch["mu"] ** 2, 0)
        prob = prob @ transition
        variance = garch["omega"] + persistence * variance
    return ms_result / h, garch_result / h


def benchmark_forecasts(frame, training, horizon, params):
    ms, garch = recursive_moments(frame, horizon, params)
    forecasts = {
        "Historical": frame.own20,
        "EWMA": frame.ewma,
        "HAR": regress(frame.loc[training], frame, ("own1", "own5", "own20"), horizon),
        "MS-Gaussian": ms,
        "GARCH-t": garch,
    }
    return {model: np.maximum(values, FLOOR) for model, values in forecasts.items()}
