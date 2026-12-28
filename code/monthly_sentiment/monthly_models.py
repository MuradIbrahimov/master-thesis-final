"""Monthly features, principal component and forecast models."""

import sys

import numpy as np
import pandas as pd
import xgboost as xgb

from monthly_data import BRENT_START, HORIZONS, ROOT, SEED_END, TRAIN_START, release

sys.path.insert(0, str(ROOT / "code/cross_market"))
from regimes import filtered_path, fit_wti

BASE = (
    "lag_change",
    "momentum3",
    "vol6",
    "production_growth",
    "wip_growth",
    "inventories",
)
SPECS = {
    "M2": BASE,
    "M3": (*BASE, "tosi"),
    "M4": (*BASE, "prior_high"),
    "M5": (*BASE, "prior_high", "tosi"),
    "M6": (*BASE, "prior_high", "tosi", "interaction"),
    "M3_BERT": (*BASE, "bert"),
    "M3_VADER": (*BASE, "vader"),
    "M5_BERT": (*BASE, "prior_high", "bert"),
    "M5_VADER": (*BASE, "prior_high", "vader"),
}
PRIMARY = (("M2", "M3"), ("M4", "M5"), ("M0", "M5"))


def principal_component(sample, reference):
    standardized = (sample - sample.mean()) / sample.std(ddof=1)
    if not np.isfinite(standardized.to_numpy()).all():
        raise ValueError(
            "PCA requires finite observations and positive sample variances"
        )
    _, singular, loadings = np.linalg.svd(standardized, full_matrices=False)
    loading = loadings[0]
    sign = loading @ reference
    if abs(sign) < 1e-12:
        sign = loading[0]
    loading = loading if sign >= 0 else -loading
    score = standardized.to_numpy() @ loading / np.sqrt(sample.shape[1])
    return (
        pd.Series(score, index=sample.index, name="tosi"),
        loading,
        singular[0] ** 2 / (singular @ singular),
    )


class Tone:
    def __init__(self, dated):
        self.dated = dated.iloc[1:].copy()
        self.reference = principal_component(self.dated.iloc[:60], np.array([1.0, 0]))[
            1
        ]

    def at(self, cutoff, short_text=False):
        stamp = release(self.dated.index, "text", short_text)
        history = self.dated.loc[stamp <= cutoff]
        if len(history) < 60:
            raise ValueError("Forecast PCA requires the 60-month orientation history")
        score, loading, explained = principal_component(history, self.reference)
        return history.join(score), loading, explained


def forward_regime(prices, market, scenario):
    returns = 100 * np.log(prices).diff().dropna()
    before = returns.loc[:SEED_END]
    attempts = []
    params, terms = fit_wti(before.to_numpy(), f"1994_{market}_{scenario}", attempts)
    filtered, transition, mean, variance = filtered_path(
        returns.to_numpy(), params, terms
    )
    prior = filtered @ transition
    eligible = returns.index > SEED_END
    prob = pd.Series(prior[:, 1], index=returns.index, name="prior_high").where(
        eligible
    )
    expectation = np.exp(mean / 100 + variance / 20000)
    growth = np.ones(2)
    projections = {}
    for step in range(1, max(HORIZONS) + 1):
        growth = expectation * (transition @ growth)
        if step in HORIZONS:
            projections[step] = pd.Series(
                prices.loc[returns.index] * (prior @ growth), index=returns.index
            )
    training = filtered[~eligible]
    diagnostic = []
    for state, name in enumerate(("low", "high")):
        diagnostic.append(
            dict(
                market=market,
                scenario=scenario,
                state=name,
                fit_end=str(SEED_END),
                fit_n=len(before),
                good_starts=sum(a["valid"] for a in attempts),
                mean_pct=mean[state],
                monthly_sd_pct=np.sqrt(variance[state]),
                stay_probability=transition[state, state],
                expected_duration=1 / (1 - transition[state, state]),
                training_filtered_share=training[:, state].mean(),
                training_modal_share=(training.argmax(axis=1) == state).mean(),
                evaluation_prior_share=prior[
                    returns.index >= pd.Period("2000-12", "M"), state
                ].mean(),
            )
        )
    return prob, projections, diagnostic


def feature_panel(prices, macro, prior, market):
    if market == "Brent":
        prices = prices.loc[BRENT_START:]
    log_price = np.log(prices)
    controls = pd.DataFrame(
        {
            "production_growth": 100 * np.log(macro.production).diff(),
            "wip_growth": 100 * np.log(macro.wip).diff(),
            "inventories": macro.inventories,
        }
    )
    panel = pd.DataFrame(
        {
            "price": prices,
            "lag_change": prices.diff(),
            "momentum3": 100 * log_price.diff(3),
            "vol6": 100 * log_price.diff().rolling(6).std(),
            "prior_high": prior,
            "macro_month": prices.index - 2,
        },
        index=prices.index,
    )
    result = panel.join(controls.shift(2))
    assert (
        release(result.macro_month.array, "macro") <= release(result.index, "price")
    ).all()
    return result


def design_for(panel, tome, origin, h, short_text=False):
    cutoff = release(origin, "price")
    factor, *_ = tome.at(cutoff, short_text)
    rows = panel.loc[TRAIN_START:origin].copy()
    date_lag = 0 if short_text else 1
    text_month = rows.index - date_lag
    assert (
        release(text_month, "text", short_text) <= release(rows.index, "price")
    ).all()
    rows = rows.join(factor.shift(date_lag, freq="M"))
    rows["interaction"] = rows.tosi * rows.prior_high
    target_month = rows.index + h
    matured = release(target_month, "price") <= cutoff
    columns = list(SPECS["M6"]) + ["bert", "vader"]
    training = rows.loc[matured].copy()
    training["price_change"] = (
        panel.price.reindex(target_month[matured]).to_numpy()
        - training.price.to_numpy()
    )
    training = training.dropna(subset=[*columns, "price_change"])
    current = rows.loc[[origin]]
    if len(training) < 30 or not np.isfinite(current[columns].to_numpy()).all():
        raise ValueError(f"{origin}: insufficient matched histories")
    assert release(training.index[-1] + h, "price") <= cutoff
    return training, current, factor.index[-1]


def train_scale(train, current, terms):
    x = train[list(terms)].to_numpy(float)
    future = current[list(terms)].to_numpy(float)
    mean, std = x.mean(axis=0), x.std(axis=0)
    std = np.where(std > 1e-12, std, 1)
    return (x - mean) / std, (future - mean) / std


def ridge(train, current, terms):
    x, future = train_scale(train, current, terms)
    y = train.price_change.to_numpy()
    beta = np.linalg.solve(
        x.T @ x + 0.02 * len(x) * np.eye(x.shape[1]), x.T @ (y - y.mean())
    )
    return float((future @ beta).item() + y.mean())


def ar_mean(train, current):
    x = np.c_[np.ones(len(train)), train.lag_change]
    b = np.linalg.lstsq(x, train.price_change, rcond=None)[0]
    return float(b[0] + current.lag_change.iloc[0] * b[1])


def tree(train, current, terms, rounds):
    x, target = train_scale(train, current, terms)
    y = train.price_change.to_numpy()
    out = xgb.train(
        dict(
            objective="reg:squarederror",
            max_depth=2,
            eta=0.05,
            reg_lambda=8,
            min_child_weight=10,
            subsample=1,
            nthread=1,
            seed=8615,
            tree_method="hist",
        ),
        xgb.DMatrix(x, label=y, nthread=1),
        num_boost_round=rounds,
    )
    return float(out.predict(xgb.DMatrix(target, nthread=1)).item())


def tune_tree(panel, tome):
    losses = {25: [], 60: []}
    for origin in pd.period_range("1997-12", "2000-11", freq="M"):
        train, current, _ = design_for(panel, tome, origin, 1)
        actual = panel.price.loc[origin + 1] - current.price.iloc[0]
        for rounds in losses:
            losses[rounds].append((tree(train, current, BASE, rounds) - actual) ** 2)
    means = {k: np.mean(v) for k, v in losses.items()}
    return min(means, key=means.get), means


def bvar_mean(panel, origin):
    # Gaussian VAR(1) with a fixed Minnesota-style normal coefficient prior.
    data = panel.loc[
        TRAIN_START:origin, ["production_growth", "wip_growth", "inventories", "price"]
    ].copy()
    data.price = np.log(data.price)
    mean = data.iloc[:-1].mean()
    scale = data.iloc[:-1].std()
    standardized = ((data - mean) / scale).to_numpy()
    x = np.c_[np.ones(len(data) - 1), standardized[:-1]]
    y = standardized[1:]
    precision = np.diag([0.01, 4.0, 4.0, 4.0, 4.0])
    prior = np.zeros((5, 4))
    prior[4, 3] = 1.0
    beta = np.linalg.solve(x.T @ x + precision, x.T @ y + precision @ prior)
    log_pred = (np.r_[1, standardized[-1]] @ beta)[3] * scale.price + mean.price
    return float(np.exp(log_pred))
