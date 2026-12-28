"""Models for the dollar price change."""

import sys

import numpy as np
import pandas as pd

from price_design import GROUPS, ROOT
from panel import HORIZONS, PRE_FIT
from estimators import CONFIGS, TREE_SEED, garch_next, state_path, train_design
from regimes import filtered_path

sys.path.insert(0, str(ROOT / "code/ms_garch"))
from fit_ms_garch import fit
from model import evaluate, names, unpack
import xgboost as xgb

BENCHMARKS = ("Random walk", "Historical drift", "AR price change", "MS-GARCH mean")
LEARNERS = ("Ridge", "XGBoost")


def archived_states(raw, market, archive, parameters):
    models = parameters.loc[parameters.market.eq(market)]
    ms = models.loc[models.model.eq("MS-Gaussian")]
    garch = models.loc[models.model.eq("GARCH-t")].set_index("parameter").estimate
    ms_train = (
        raw.loc[raw.date.le(ms.fit_end.iloc[0]), "return_pct"].dropna().to_numpy()
    )
    _, transition, means, variances = filtered_path(
        ms_train, ms.estimate.to_numpy(), ms.parameter.to_list()
    )
    returns = raw.return_pct.to_numpy()
    filtered = state_path(
        returns,
        transition,
        means,
        variances,
        ms.estimate.to_numpy(),
        ms.parameter.to_list(),
    )
    prior = (filtered @ transition)[:, 1]
    saved = archive.loc[archive.market.eq(market)].dropna().drop_duplicates()
    assert saved.latest_oil_date.is_unique
    ref = saved.set_index("latest_oil_date")
    key = raw.date.map(ref.prior_high).notna()
    np.testing.assert_allclose(prior[key], raw.date.map(ref.prior_high)[key], atol=2e-8)
    first = ref.index.min()
    next_var = np.full(len(raw), np.nan)
    next_var[raw.date.eq(first)] = ref.at[first, "garch_next_variance"]
    after = raw.date.gt(first)
    next_var[after] = garch_next(
        returns[after], garch, ref.at[first, "garch_next_variance"]
    )
    np.testing.assert_allclose(
        next_var[key], raw.date.map(ref.garch_next_variance)[key], rtol=2e-9
    )
    return pd.DataFrame(
        {
            "forecast_date": raw.date,
            "prior_high": prior,
            "garch_next_variance": next_var,
            "regime_fit_end": ms.fit_end.iloc[0],
        }
    )


def ms_garch_projection(change, theta):
    # Row t+1 computes state prior and variances from returns through t.
    y = np.r_[change, 0.0]
    _, _, path = evaluate(y, np.ones((len(y), 1)), theta, keep=True)
    next_path = path[1:]
    high = next_path[:, 0]
    prob = np.c_[1 - high, high]
    mu, *_ = unpack(theta, 1)
    variance = (prob * (next_path[:, 2:4] + mu**2)).sum(axis=1) - (prob @ mu) ** 2
    assert np.isfinite(variance).all() and (variance > 0).all()
    low_to_high, high_to_high = next_path[0, 5:7]
    transition = np.array(
        [[1 - low_to_high, low_to_high], [1 - high_to_high, high_to_high]]
    )
    result = {"ms_garch_next_variance": variance}
    cumulative = np.zeros(len(change))
    for step in range(1, max(HORIZONS) + 1):
        cumulative += prob @ mu
        if step in HORIZONS:
            result[f"ms_price_change_{step}"] = cumulative.copy()
        prob = prob @ transition
    return result


def econometric_inputs(raw, market, archive, parameters):
    output = archived_states(raw, market, archive, parameters)
    change = (raw.price - raw.previous_price).to_numpy()
    train = raw.date.le(PRE_FIT)
    training = change[train]
    estimation = fit(
        training, np.ones((len(training), 1)), "MG0", False, 161129, n_starts=8
    )
    best = estimation["best"]
    if best is None:
        raise RuntimeError(f"No valid pre-news USD-change MS-GARCH fit for {market}")
    theta = np.array(best["theta"])
    projection = pd.DataFrame(ms_garch_projection(change, theta))
    result = output.join(projection)
    result["ms_garch_fit_end"] = raw.loc[train, "date"].max()
    fit_details = [
        dict(
            market=market,
            parameter=key,
            estimate=val,
            fit_end=result.ms_garch_fit_end.iloc[0],
            training_n=len(training),
            log_likelihood=best["llf"],
            projected_gradient=best["projected_grad"],
            valid_starts=estimation["valid_count"],
            boundary=best["boundary"],
        )
        for key, val in zip(names(1, (), False), theta)
    ]
    return result, fit_details


def fit_ridge(x, y, evaluation, alpha=0.02):
    # Centering the target leaves the intercept unpenalized.
    centered_x = x - x.mean(axis=0)
    centered_y = y - y.mean()
    result = np.linalg.solve(
        centered_x.T @ centered_x + len(x) * alpha * np.eye(x.shape[1]),
        centered_x.T @ centered_y,
    )
    return y.mean() + (evaluation - x.mean(axis=0)) @ result


def learners(train, hold):
    target = train.actual_change.to_numpy()
    scale = max(float(target.std()), 1e-8)
    config = CONFIGS["XGBoost"][0]
    output = {}
    for group, terms in GROUPS.items():
        data = np.concatenate(
            [train[list(terms)].to_numpy(), hold[list(terms)].to_numpy()]
        )
        design, *_ = train_design(data, np.arange(len(data)) < len(train))
        x, dest = design[: len(train)], design[len(train) :]
        output[("Ridge", group)] = fit_ridge(x, target, dest)
        params = dict(
            objective="reg:squarederror",
            max_depth=config["depth"],
            eta=config["eta"],
            min_child_weight=config["child"],
            subsample=config["subsample"],
            colsample_bytree=config["columns"],
            reg_lambda=config["penalty"],
            max_delta_step=0.7,
            max_bin=128,
            tree_method="hist",
            seed=TREE_SEED,
            nthread=1,
        )
        tree = xgb.train(
            params,
            xgb.DMatrix(x, label=target / scale, nthread=1),
            num_boost_round=config["trees"],
        )
        output[("XGBoost", group)] = tree.predict(xgb.DMatrix(dest, nthread=1)) * scale
    return output


def benchmarks(train, hold, h):
    lag_terms = ["change_1", "change_lag2"]
    x = np.c_[np.ones(len(train)), train[lag_terms].to_numpy()]
    test = np.c_[np.ones(len(hold)), hold[lag_terms].to_numpy()]
    coef = np.linalg.lstsq(x, train.actual_change.to_numpy(), rcond=None)[0]
    return {
        ("Random walk", "benchmark"): np.zeros(len(hold)),
        ("Historical drift", "benchmark"): np.full(
            len(hold), train.actual_change.mean()
        ),
        ("AR price change", "benchmark"): test @ coef,
        ("MS-GARCH mean", "benchmark"): hold[f"ms_price_change_{h}"].to_numpy(),
    }
