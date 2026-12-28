from __future__ import annotations

import json
import math
import platform
import warnings

import arch
from arch import arch_model
import numpy as np
import pandas as pd
import scipy
import statsmodels
from scipy.special import expit
from scipy.stats import chi2, norm, t as student_t
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

from brent_forecast import (
    ROOT,
    TABLES,
    SPECS,
    SEEDS,
    MARKOV_SETTINGS,
    load_data,
    forecast_block,
    performance,
    scale_predictors,
    fit_markov,
)

SEED = 9092026
BOOTSTRAP_REPS = 120
BOOTSTRAP_MAXITER = 140


def save(frame, name):
    frame.to_csv(
        TABLES / f"09_{name}.csv",
        index=False,
        float_format="%.12g",
        date_format="%Y-%m-%d",
    )


def raw_calendar_and_exclusions(d):
    raw = pd.read_csv(
        ROOT / "data/raw/DCOILBRENTEU.csv", parse_dates=["observation_date"]
    )
    raw = raw.rename(columns={"observation_date": "date", "DCOILBRENTEU": "price"})
    raw.price = pd.to_numeric(raw.price, errors="coerce")
    assert raw.date.is_unique and raw.date.is_monotonic_increasing


    raw = raw.loc[raw.date.le(d.date.max())].copy()
    maximum = pd.read_csv(
        ROOT / "data/processed/01_brent_max.csv",
        parse_dates=["date", "previous_observed_date"],
    )
    assert len(maximum) == 6495 and len(d) == 6410
    assert set(d.date).issubset(set(maximum.date))
    rdates = raw.date.to_numpy(dtype="datetime64[ns]")
    blank = raw.loc[raw.price.isna(), "date"].to_numpy(dtype="datetime64[ns]")
    dates = d.date.to_numpy(dtype="datetime64[ns]")
    previous = d.previous_observed_date.to_numpy(dtype="datetime64[ns]")


    missing_rows_between = np.searchsorted(blank, dates, side="left") - np.searchsorted(
        blank, previous, side="right"
    )
    raw_rows_between = np.searchsorted(rdates, dates, side="left") - np.searchsorted(
        rdates, previous, side="right"
    )
    business_exposure = np.busday_count(
        previous.astype("datetime64[D]"), dates.astype("datetime64[D]")
    )
    assert np.all(business_exposure >= 1)
    extra_unlisted_weekdays = business_exposure - 1 - raw_rows_between
    assert np.all(extra_unlisted_weekdays >= 0)
    log = d[
        ["date", "split", "previous_observed_date", "observation_gap_calendar_days"]
    ].copy()
    log["business_day_exposure"] = business_exposure
    log["intermediate_raw_blank_rows"] = missing_rows_between
    log["intermediate_unlisted_weekdays"] = extra_unlisted_weekdays
    log["year"] = log.date.dt.year
    log["long_gap_gt3_calendar_days"] = log.observation_gap_calendar_days.gt(3)
    log["extra_business_exposure"] = log.business_day_exposure.gt(1)
    assert (
        log.loc[log.split.eq("train"), "long_gap_gt3_calendar_days"].sum() == 167
    )
    assert (
        log.loc[log.split.eq("train"), "observation_gap_calendar_days"].max()
        == 11
    )
    save(log, "calendar_interval_log")
    annual = log.groupby(["year", "split"], as_index=False).agg(
        complete_case_returns=("date", "size"),
        gaps_gt3=("long_gap_gt3_calendar_days", "sum"),
        extra_business_exposure=("extra_business_exposure", "sum"),
        blank_source_rows_within_intervals=("intermediate_raw_blank_rows", "sum"),
        unlisted_weekdays_within_intervals=("intermediate_unlisted_weekdays", "sum"),
        max_calendar_gap=("observation_gap_calendar_days", "max"),
        max_business_exposure=("business_day_exposure", "max"),
    )
    raw_annual = (
        raw.assign(year=raw.date.dt.year)
        .groupby("year")
        .agg(
            raw_date_rows=("date", "size"),
            raw_positive_prices=("price", lambda x: int((x > 0).sum())),
            raw_blank_prices=("price", lambda x: int(x.isna().sum())),
        )
    )
    max_annual = (
        maximum.assign(year=maximum.date.dt.year)
        .groupby("year")
        .size()
        .rename("maximum_usable_returns")
    )
    annual = annual.merge(raw_annual.reset_index(), on="year").merge(
        max_annual.reset_index(), on="year"
    )
    annual["lost_to_common_sample"] = (
        annual.maximum_usable_returns - annual.complete_case_returns
    )
    save(annual, "annual_calendar_coverage")
    missing = maximum.loc[~maximum.date.isin(d.date)].copy()
    assert missing.split.value_counts().to_dict() == {
        "train": 51,
        "validation": 21,
        "test": 13,
    }
    assert missing.vix_index.isna().all() and missing.vix_lag1_observation.isna().all()
    assert missing.gpr_lag1_calendar_day.notna().all()
    save(
        missing[
            [
                "date",
                "split",
                "brent_return_pct",
                "observation_gap_calendar_days",
                "gpr_lag1_calendar_day",
                "vix_index",
                "vix_lag1_observation",
            ]
        ],
        "same_day_vix_exclusions",
    )
    return maximum, log, annual


def scenario(fit, est, predictor, transition):

    assert fit["diag"]["model"] in ("M4", "M5")
    names = fit["result"].model.param_names
    params = np.asarray(fit["params"], float)
    cov = np.asarray(fit["result"].cov_params(), float)
    order = np.asarray(fit["order"], int)
    origin = int(order[0 if transition == "low_to_high" else 1])
    destination = int(order[1])
    assert destination in (0, 1)
    spec = SPECS[fit["diag"]["model"]]
    levels = {
        key: np.quantile(est[col].to_numpy(float), [0.1, 0.5, 0.9])
        for key, col in [
            ("gpr", "gpr_lag1_calendar_day"),
            ("vix", "vix_lag1_observation"),
        ]
    }
    scales = {
        key: (float(est[col].mean()), float(est[col].std(ddof=0)))
        for key, col in [
            ("gpr", "gpr_lag1_calendar_day"),
            ("vix", "vix_lag1_observation"),
        ]
    }

    def at(quantile_index):
        z = {
            key: (
                levels[key][quantile_index if key == predictor else 1] - scales[key][0]
            )
            / scales[key][1]
            for key in levels
        }
        x = np.array([1.0] + [z[key] for key in spec])
        ix = [names.index(f"p[{origin}->0].tvtp{k}") for k in range(len(x))]
        q_to_zero = float(expit(params[ix] @ x))
        result = q_to_zero if destination == 0 else 1 - q_to_zero
        grad = np.zeros(len(params))
        grad[ix] = (1 if destination == 0 else -1) * q_to_zero * (1 - q_to_zero) * x
        assert 0 <= result <= 1
        return result, grad

    p10, g10 = at(0)
    p90, g90 = at(2)
    delta = p90 - p10
    grad = g90 - g10
    se2 = float(grad @ cov @ grad)
    assert se2 >= 0 and np.isfinite(se2)
    se = math.sqrt(se2)
    return dict(
        model=fit["diag"]["model"],
        predictor=predictor,
        transition=transition,
        p10_value=float(levels[predictor][0]),
        p90_value=float(levels[predictor][2]),
        probability_p10=p10,
        probability_p90=p90,
        difference=delta,
        delta_se=se,
        ci95_low=delta - 1.96 * se,
        ci95_high=delta + 1.96 * se,
    )


def summarize_fit(case, fits, est):
    params, regimes, effects, diag = [], [], [], []
    for model, fit in fits.items():
        diagnostics = dict(fit["diag"])
        diagnostics["case"] = case
        diag.append(diagnostics)
        if model in ("B1", "B1-t"):
            for key, value in fit["params"].items():
                params.append(
                    dict(case=case, model=model, parameter=key, estimate=value)
                )
            continue
        for name, value, se in zip(
            fit["result"].model.param_names, fit["params"], fit["result"].bse
        ):
            params.append(
                dict(
                    case=case,
                    model=model,
                    parameter=name,
                    estimate=value,
                    std_error=se if np.isfinite(se) else np.nan,
                )
            )
        for state in (0, 1):
            regimes.append(
                dict(
                    case=case,
                    model=model,
                    state=("low", "high")[state],
                    original_state=int(fit["order"][state]),
                    mean_pct=float(fit["means"][state]),
                    sd_pct=float(np.sqrt(fit["variances"][state])),
                )
            )
        for predictor in SPECS[model]:
            for transition in ("low_to_high", "high_to_high"):
                effects.append(
                    dict(case=case, **scenario(fit, est, predictor, transition))
                )
    return [pd.DataFrame(v) for v in (params, regimes, effects, diag)]


def gap_sensitivity(d, log):
    work = d.copy()
    exposure = log.business_day_exposure.to_numpy(float)
    assert (exposure >= 1).all()
    original_return = work.brent_return_pct.to_numpy(float)
    work.brent_return_pct = original_return / np.sqrt(exposure)
    train = work.loc[work.split.eq("train")].reset_index(drop=True)
    val = work.loc[work.split.eq("validation")].reset_index(drop=True)
    model_set = ("M1", "M4", "M5")
    fc, scales, attempts, diagnostics, parameters, fits = forecast_block(
        train, val, "gap_exposure_validation", model_set=model_set, return_fits=True
    )


    extra = []
    y_train = train.brent_return_pct.to_numpy(float)
    y_val = val.brent_return_pct.to_numpy(float)
    for name, dist in (("B1", "normal"), ("B1-t", "t")):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = arch_model(
                y_train,
                mean="Constant",
                vol="GARCH",
                p=1,
                o=0,
                q=1,
                dist=dist,
                rescale=False,
            ).fit(disp="off", show_warning=True, options={"maxiter": 1000})
        p = res.params
        persistence = float(p["alpha[1]"] + p["beta[1]"])
        valid = bool(
            res.convergence_flag == 0
            and np.isfinite(p).all()
            and p["omega"] > 0
            and p["alpha[1]"] >= 0
            and p["beta[1]"] >= 0
            and persistence <= 1 + 1e-7
            and (dist == "normal" or p["nu"] > 2)
        )
        attempts.append(
            dict(
                period="gap_exposure_validation",
                model=name,
                seed=np.nan,
                valid=valid,
                log_likelihood=res.loglikelihood,
                warning_count=len(caught),
                warnings=" | ".join(
                    f"{w.category.__name__}: {w.message}" for w in caught
                ),
                error="" if valid else "Invalid or explosive GARCH estimate",
            )
        )
        if not valid:
            raise RuntimeError(
                f"Gap sensitivity {name}: unusable fitted recursion; see attempt ledger"
            )
        hprev = float(np.asarray(res.conditional_volatility)[-1] ** 2)
        yprev = float(y_train[-1])
        for i, (date, realized) in enumerate(zip(val.date, y_val)):
            h = float(
                p["omega"]
                + p["alpha[1]"] * (yprev - p["mu"]) ** 2
                + p["beta[1]"] * hprev
            )
            assert h > 0 and np.isfinite(h)
            if name == "B1":
                ld = float(norm.logpdf(realized, p["mu"], np.sqrt(h)))
            else:
                nu = float(p["nu"])
                z = (realized - p["mu"]) / np.sqrt(h) * np.sqrt(nu / (nu - 2))
                ld = float(
                    student_t.logpdf(z, df=nu)
                    + 0.5 * np.log(nu / (nu - 2))
                    - 0.5 * np.log(h)
                )
            second = float(h + p["mu"] ** 2)
            extra.append(
                dict(
                    period="gap_exposure_validation",
                    date=date,
                    forecast_information_through=train.date.iloc[-1]
                    if i == 0
                    else val.date.iloc[i - 1],
                    observed_return_pct=realized,
                    observed_squared_return_pct2=realized**2,
                    observation_gap_calendar_days=int(
                        val.observation_gap_calendar_days.iloc[i]
                    ),
                    model=name,
                    predicted_mean_pct=float(p["mu"]),
                    predicted_variance_pct2=h,
                    predicted_second_moment_pct2=second,
                    predicted_volatility_pct=np.sqrt(h),
                    predicted_low_probability=np.nan,
                    predicted_high_probability=np.nan,
                    log_predictive_density=ld,
                    qlike=np.log(second) + realized**2 / second,
                    squared_error=(second - realized**2) ** 2,
                    absolute_error=abs(second - realized**2),
                    negative_log_score=-ld,
                )
            )
            hprev = h
            yprev = float(realized)
        fits[name] = dict(
            params=p,
            diag=dict(
                period="gap_exposure_validation",
                model=name,
                n=len(y_train),
                llf=res.loglikelihood,
                converged=True,
                successful_starts=1,
                ll_spread=0,
                seed=np.nan,
                missing_se=int(np.isnan(res.std_err).sum()),
                min_variance=float(np.min(np.asarray(res.conditional_volatility) ** 2)),
                min_transition=np.nan,
                alpha_plus_beta=persistence,
                near_integrated=persistence >= 0.995,
                boundary_or_nonstationary=persistence >= 1,
            ),
        )
        diagnostics.append(fits[name]["diag"])
        parameters.extend(
            dict(
                period="gap_exposure_validation",
                model=name,
                parameter=k,
                estimate=float(v),
            )
            for k, v in p.items()
        )
    fc = pd.concat([fc, pd.DataFrame(extra)], ignore_index=True)
    exp_map = dict(zip(log.date, log.business_day_exposure))
    raw_map = dict(zip(d.date, d.brent_return_pct))
    e = fc.date.map(exp_map).to_numpy(float)
    fc["business_day_exposure"] = e
    fc.observed_return_pct = fc.date.map(raw_map).to_numpy(float)
    fc.observed_squared_return_pct2 = fc.observed_return_pct**2
    fc.predicted_mean_pct *= np.sqrt(e)
    fc.predicted_variance_pct2 *= e
    fc.predicted_second_moment_pct2 *= e
    fc.predicted_volatility_pct *= np.sqrt(e)
    fc.log_predictive_density -= 0.5 * np.log(e)
    fc.negative_log_score = -fc.log_predictive_density
    fc.qlike = (
        np.log(fc.predicted_second_moment_pct2)
        + fc.observed_squared_return_pct2 / fc.predicted_second_moment_pct2
    )
    fc.squared_error = (
        fc.predicted_second_moment_pct2 - fc.observed_squared_return_pct2
    ) ** 2
    fc.absolute_error = abs(
        fc.predicted_second_moment_pct2 - fc.observed_squared_return_pct2
    )
    assert (
        np.isfinite(fc.qlike).all() and fc.groupby("model").date.nunique().eq(999).all()
    )
    save(fc, "gap_exposure_validation_forecasts")
    save(performance(fc, ["period", "model"]), "gap_exposure_validation_performance")
    return summarize_fit("gap_exposure", fits, train), attempts, diagnostics, parameters


def vix_exclusion_sensitivity(maximum, d):
    raw = pd.read_csv(ROOT / "data/raw/VIXCLS.csv", parse_dates=["observation_date"])
    raw = raw.rename(
        columns={"observation_date": "vix_source_date", "VIXCLS": "vix_quote"}
    )
    raw.vix_quote = pd.to_numeric(raw.vix_quote, errors="coerce")
    raw = raw.dropna().sort_values("vix_source_date")
    alt = pd.merge_asof(
        maximum.sort_values("date"),
        raw,
        left_on="date",
        right_on="vix_source_date",
        direction="backward",
        allow_exact_matches=False,
    )
    assert len(alt) == 6495 and alt.vix_quote.notna().all()
    assert (alt.vix_source_date < alt.date).all()
    overlap = alt.loc[alt.date.isin(d.date)].merge(
        d[["date", "vix_lag1_observation", "gpr_lag1_calendar_day"]],
        on="date",
        suffixes=("_alt", "_old"),
    )
    assert np.allclose(overlap.vix_quote, overlap.vix_lag1_observation_old, atol=1e-10)
    assert np.allclose(
        overlap.gpr_lag1_calendar_day_alt, overlap.gpr_lag1_calendar_day_old, atol=1e-10
    )
    alt["vix_lag1_observation"] = alt.vix_quote
    alt["vix_lag_source_date"] = alt.vix_source_date
    added = alt.loc[
        ~alt.date.isin(d.date),
        [
            "date",
            "split",
            "vix_quote",
            "vix_source_date",
            "observation_gap_calendar_days",
        ],
    ].copy()
    assert added.split.value_counts().to_dict() == {
        "train": 51,
        "validation": 21,
        "test": 13,
    }
    save(added, "recovered_vix_lag_dates")
    train = alt.loc[alt.split.eq("train")].reset_index(drop=True)
    val = alt.loc[alt.split.eq("validation")].reset_index(drop=True)
    fc, scales, attempts, diagnostics, parameters, fits = forecast_block(
        train,
        val,
        "vix_lag_only_validation",
        model_set=("M1", "M4", "M5"),
        return_fits=True,
    )
    assert fc.groupby("model").date.nunique().eq(1020).all()
    save(fc, "vix_lag_only_validation_forecasts")
    full = performance(fc, ["period", "model"])
    matched = performance(
        fc.loc[fc.date.isin(d.loc[d.split.eq("validation"), "date"])],
        ["period", "model"],
    )
    full["evaluation_set"] = "all_1020_dates"
    matched["evaluation_set"] = "original_999_dates"
    save(
        pd.concat([full, matched], ignore_index=True),
        "vix_lag_only_validation_performance",
    )
    return summarize_fit("vix_lag_only", fits, train), attempts, diagnostics, parameters


def gpr_delay_sensitivity(d):
    raw = pd.read_excel(ROOT / "data/raw/data_gpr_daily_recent.xls", engine="xlrd")
    lookup = pd.Series(
        pd.to_numeric(raw.GPRD, errors="coerce").to_numpy(),
        index=pd.to_datetime(raw.DAY.astype(str), format="%Y%m%d"),
    )
    work = d.copy()
    work["gpr_lag1_calendar_day"] = (work.date - pd.Timedelta(days=7)).map(lookup)
    assert work.gpr_lag1_calendar_day.notna().all()
    train = work.loc[work.split.eq("train")].reset_index(drop=True)
    val = work.loc[work.split.eq("validation")].reset_index(drop=True)
    fc, scales, attempts, diagnostics, parameters, fits = forecast_block(
        train,
        val,
        "gpr_7_calendar_day_proxy_validation",
        model_set=("M5",),
        return_fits=True,
    )
    save(fc, "gpr_7day_proxy_validation_forecasts")
    save(performance(fc, ["period", "model"]), "gpr_7day_proxy_validation_performance")
    return (
        summarize_fit("gpr_7day_proxy", fits, train),
        attempts,
        diagnostics,
        parameters,
    )


def original_fit_and_scenarios(d):
    train = d.loc[d.split.eq("train")].reset_index(drop=True)
    val = d.loc[d.split.eq("validation")].reset_index(drop=True)
    columns, _ = scale_predictors(train, val, "original_audit")
    attempts = []
    fits = {
        name: fit_markov(
            name,
            train.brent_return_pct.to_numpy(float),
            columns,
            "original_audit",
            attempts,
        )
        for name in ("M4", "M5")
    }
    saved = pd.read_csv(TABLES / "04_model_comparison.csv").set_index("model")
    for name, fit in fits.items():
        assert np.isclose(
            fit["result"].llf, saved.loc[name, "log_likelihood"], atol=0.002
        )
        assert len(fit["params"]) == int(saved.loc[name, "parameters"])
        assert np.array_equal(fit["order"], [0, 1])
    lr = 2 * (fits["M5"]["result"].llf - fits["M4"]["result"].llf)
    assert np.isclose(lr, 8.812976, atol=0.01)
    effects = []
    for predictor, transition in (("gpr", "low_to_high"), ("vix", "high_to_high")):
        effects.append(scenario(fits["M5"], train, predictor, transition))
    effects = pd.DataFrame(effects)
    old = pd.read_csv(TABLES / "06_transition_scenarios.csv")
    for i, row in enumerate(effects.itertuples()):
        ref = old.loc[
            old.case.eq("brent_original")
            & old.model.eq("M5")
            & old.predictor.eq(row.predictor)
            & old.transition.eq(row.transition)
        ]
        assert len(ref) == 1
        effects.loc[i, "saved_difference"] = ref.iloc[0].p90_minus_p10
        effects.loc[i, "saved_ci95_low"] = ref.iloc[0].delta_ci95_low
        effects.loc[i, "saved_ci95_high"] = ref.iloc[0].delta_ci95_high
        effects.loc[i, "absolute_difference_discrepancy"] = abs(
            row.difference - ref.iloc[0].p90_minus_p10
        )
        effects.loc[i, "max_ci_bound_discrepancy"] = max(
            abs(row.ci95_low - ref.iloc[0].delta_ci95_low),
            abs(row.ci95_high - ref.iloc[0].delta_ci95_high),
        )
        assert effects.loc[i, "absolute_difference_discrepancy"] < 0.005
        assert effects.loc[i, "max_ci_bound_discrepancy"] < 0.02
    save(effects, "original_transition_contrasts")
    save(pd.DataFrame(attempts), "original_markov_fit_attempts")
    result = pd.DataFrame(
        [
            dict(
                n=len(train),
                ll_m4=fits["M4"]["result"].llf,
                ll_m5=fits["M5"]["result"].llf,
                parameters_m4=8,
                parameters_m5=10,
                lr=lr,
                nominal_chi2_df=2,
                nominal_chi2_p=chi2.sf(lr, 2),
                inferential_status="nominal only; parametric bootstrap reported separately",
            )
        ]
    )
    save(result, "m4_m5_likelihood_ratio")
    return train, columns, fits, effects, result


def _simulate_markov(fit, transitions, rng):

    P = transitions
    assert P.shape[1:] == (2, 2) and np.allclose(P.sum(axis=2), 1)
    n = len(P)
    states = np.empty(n, int)
    p01, p10 = P[0, 0, 1], P[0, 1, 0]
    pi_high = p01 / (p01 + p10)
    states[0] = rng.choice(2, p=[1 - pi_high, pi_high])
    for t in range(1, n):
        states[t] = rng.choice(2, p=P[t, states[t - 1]])
    y = rng.normal(fit["means"][states], np.sqrt(fit["variances"][states]))
    return y


def _sim_transition_path(fit, columns, n):
    spec = SPECS[fit["diag"]["model"]]
    X = np.column_stack([np.ones(n)] + [columns[key][0] for key in spec])
    raw = np.asarray(fit["model"].regime_transition_matrix(fit["params"], exog_tvtp=X))
    order = fit["order"]
    P = raw.transpose(2, 1, 0)[:, order][:, :, order]
    assert P.shape == (n, 2, 2) and np.allclose(P.sum(axis=2), 1, atol=1e-9)
    return P


def _embedded_null(m4):
    p = np.asarray(m4["params"])
    names = list(m4["result"].model.param_names)
    assert names[:4] == [
        "p[0->0].tvtp0",
        "p[1->0].tvtp0",
        "p[0->0].tvtp1",
        "p[1->0].tvtp1",
    ]
    return np.r_[p[:2], 0.0, 0.0, p[2:4], p[4:]]


def _refit_sim(name, y, columns, starts, rep, experiment):
    spec = SPECS[name]
    X = np.column_stack([np.ones(len(y))] + [columns[key][0] for key in spec])
    mod = MarkovRegression(
        y,
        k_regimes=2,
        trend="c",
        switching_trend=True,
        switching_variance=True,
        exog_tvtp=X,
    )
    attempts = []
    winners = []
    for start_id, start in enumerate(starts):
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                res = mod.fit(
                    start_params=start,
                    transformed=True,
                    em_iter=0,
                    search_reps=0,
                    maxiter=BOOTSTRAP_MAXITER,
                    disp=False,
                    cov_type="none",
                )
            p = pd.Series(res.params, index=res.model.param_names)
            valid = bool(
                res.mle_retvals.get("converged", False)
                and np.isfinite(res.llf)
                and np.isfinite(res.params).all()
                and all(p[f"sigma2[{j}]"] > 0 for j in (0, 1))
            )
            if valid:
                raw = np.asarray(res.regime_transition)
                valid = (
                    np.isfinite(raw).all()
                    and raw.min() >= -1e-10
                    and raw.max() <= 1 + 1e-10
                    and np.allclose(raw.sum(axis=0), 1, atol=1e-8)
                )
            attempts.append(
                dict(
                    experiment=experiment,
                    replication=rep,
                    model=name,
                    start=start_id,
                    converged=valid,
                    llf=res.llf,
                    warnings=" | ".join(
                        f"{w.category.__name__}: {w.message}" for w in caught
                    ),
                    error="",
                )
            )
            if valid:
                winners.append((res.llf, res))
        except Exception as exc:
            attempts.append(
                dict(
                    experiment=experiment,
                    replication=rep,
                    model=name,
                    start=start_id,
                    converged=False,
                    llf=np.nan,
                    warnings="",
                    error=repr(exc),
                )
            )
    if not winners:
        return None, attempts
    res = max(winners, key=lambda item: item[0])[1]
    return res, attempts


def _effect_from_result(res, est, predictor, transition):
    names = list(res.model.param_names)
    p = np.asarray(res.params)
    order = np.argsort([p[names.index(f"sigma2[{j}]")] for j in (0, 1)])
    origin = int(order[0 if transition == "low_to_high" else 1])
    destination = int(order[1])
    spec = ("gpr", "vix")
    levels = {
        key: np.quantile(est[col], [0.1, 0.5, 0.9])
        for key, col in [
            ("gpr", "gpr_lag1_calendar_day"),
            ("vix", "vix_lag1_observation"),
        ]
    }
    scales = {
        key: (est[col].mean(), est[col].std(ddof=0))
        for key, col in [
            ("gpr", "gpr_lag1_calendar_day"),
            ("vix", "vix_lag1_observation"),
        ]
    }

    def prob(qindex):
        x = np.array(
            [1.0]
            + [
                (levels[key][qindex if key == predictor else 1] - scales[key][0])
                / scales[key][1]
                for key in spec
            ]
        )
        ix = [names.index(f"p[{origin}->0].tvtp{k}") for k in range(3)]
        qzero = expit(p[ix] @ x)
        return qzero if destination == 0 else 1 - qzero

    return float(prob(2) - prob(0))


def parametric_bootstraps(train, columns, fits, original_effects, original_lr):

    n = len(train)
    rng = np.random.default_rng(SEED)
    m4, m5 = fits["M4"], fits["M5"]
    P4 = _sim_transition_path(m4, columns, n)
    P5 = _sim_transition_path(m5, columns, n)
    null_start = _embedded_null(m4)
    rows, attempts = [], []
    for rep in range(BOOTSTRAP_REPS):
        y = _simulate_markov(m4, P4, rng)
        r4, a4 = _refit_sim(
            "M4",
            y,
            columns,
            [
                m4["params"],
                m4["params"]
                + np.r_[
                    rng.normal(0, 0.08, 4),
                    rng.normal(0, 0.08, 2),
                    rng.normal(0, 0.15, 2),
                ],
            ],
            rep,
            "lr_under_m4",
        )
        r5, a5 = _refit_sim(
            "M5", y, columns, [null_start, m5["params"]], rep, "lr_under_m4"
        )
        attempts.extend(a4 + a5)
        if r4 is None or r5 is None:
            rows.append(
                dict(
                    experiment="lr_under_m4",
                    replication=rep,
                    valid=False,
                    lr=np.nan,
                    ll_m4=np.nan if r4 is None else r4.llf,
                    ll_m5=np.nan if r5 is None else r5.llf,
                )
            )
        else:
            lr = 2 * (r5.llf - r4.llf)

            valid = bool(lr >= -0.02)
            rows.append(
                dict(
                    experiment="lr_under_m4",
                    replication=rep,
                    valid=valid,
                    lr=lr,
                    ll_m4=r4.llf,
                    ll_m5=r5.llf,
                )
            )
    for rep in range(BOOTSTRAP_REPS):
        y = _simulate_markov(m5, P5, rng)
        jitter = np.asarray(m5["params"]).copy()
        jitter[:6] += rng.normal(0, 0.07, 6)
        r5, a5 = _refit_sim(
            "M5", y, columns, [m5["params"], jitter], rep, "effect_under_m5"
        )
        attempts.extend(a5)
        if r5 is None:
            rows.append(
                dict(
                    experiment="effect_under_m5",
                    replication=rep,
                    valid=False,
                    gpr_low_high=np.nan,
                    vix_high_high=np.nan,
                )
            )
        else:
            g = _effect_from_result(r5, train, "gpr", "low_to_high")
            v = _effect_from_result(r5, train, "vix", "high_to_high")
            rows.append(
                dict(
                    experiment="effect_under_m5",
                    replication=rep,
                    valid=bool(np.isfinite([g, v]).all()),
                    gpr_low_high=g,
                    vix_high_high=v,
                )
            )
    sims = pd.DataFrame(rows)
    att = pd.DataFrame(attempts)
    save(sims, "parametric_bootstrap_replications")
    save(att, "parametric_bootstrap_fit_attempts")
    lr_sim = sims.loc[sims.experiment.eq("lr_under_m4") & sims.valid, "lr"].to_numpy(
        float
    )
    n_lr = len(lr_sim)
    lr_observed = float(original_lr.iloc[0].lr)
    tail = int((lr_sim >= lr_observed).sum())
    p = (tail + 1) / (n_lr + 1) if n_lr else np.nan
    mc_se = np.sqrt(p * (1 - p) / (n_lr + 1)) if n_lr else np.nan
    summary = [
        dict(
            experiment="lr_under_m4",
            attempted=BOOTSTRAP_REPS,
            successful=n_lr,
            failures=BOOTSTRAP_REPS - n_lr,
            observed=lr_observed,
            bootstrap_p=p,
            monte_carlo_se=mc_se,
            bootstrap_ci95_low=np.nan,
            bootstrap_ci95_high=np.nan,
            tail_count=tail,
        )
    ]
    eff = sims.loc[sims.experiment.eq("effect_under_m5") & sims.valid]
    for col, predictor, transition in (
        ("gpr_low_high", "gpr", "low_to_high"),
        ("vix_high_high", "vix", "high_to_high"),
    ):
        vals = eff[col].to_numpy(float)
        observed = original_effects.loc[
            original_effects.predictor.eq(predictor)
            & original_effects.transition.eq(transition),
            "difference",
        ].iloc[0]
        lo, hi = np.quantile(vals, [0.025, 0.975]) if len(vals) else (np.nan, np.nan)
        summary.append(
            dict(
                experiment=col,
                attempted=BOOTSTRAP_REPS,
                successful=len(vals),
                failures=BOOTSTRAP_REPS - len(vals),
                observed=observed,
                bootstrap_p=np.nan,
                monte_carlo_se=np.nan,
                bootstrap_ci95_low=lo,
                bootstrap_ci95_high=hi,
                tail_count=np.nan,
            )
        )
    result = pd.DataFrame(summary)
    save(result, "parametric_bootstrap_summary")
    return result


def _saved_transition(model, p, scales, date, data):
    if model == "M1":
        q0 = float(p["p[0->0]"])
        q1 = float(p["p[1->0]"])
    else:
        spec = SPECS[model]
        row = data.loc[date]
        x = [1.0]
        for key in spec:
            col = "gpr_lag1_calendar_day" if key == "gpr" else "vix_lag1_observation"
            mu, sd = scales[key]
            x.append((row[col] - mu) / sd)
        q0, q1 = [
            expit(sum(p[f"p[{j}->0].tvtp{k}"] * x[k] for k in range(len(x))))
            for j in (0, 1)
        ]
    raw = np.array([[q0, 1 - q0], [q1, 1 - q1]])
    order = np.argsort([p["sigma2[0]"], p["sigma2[1]"]])
    out = raw[np.ix_(order, order)]
    assert np.isfinite(out).all() and np.allclose(out.sum(axis=1), 1, atol=1e-8)
    return out


def save_environment():
    versions = dict(
        python=platform.python_version(),
        numpy=np.__version__,
        pandas=pd.__version__,
        scipy=scipy.__version__,
        statsmodels=statsmodels.__version__,
        arch=arch.__version__,
        seeds_stage05=list(SEEDS),
        markov_settings_stage05=MARKOV_SETTINGS,
        audit_seed=SEED,
        parametric_bootstrap_attempts_per_experiment=BOOTSTRAP_REPS,
        parametric_bootstrap_maxiter=BOOTSTRAP_MAXITER,
    )
    (TABLES / "09_environment.json").write_text(
        json.dumps(versions, indent=2), encoding="utf-8"
    )
def run():
    TABLES.mkdir(parents=True, exist_ok=True)
    d = load_data()
    maximum, log, annual = raw_calendar_and_exclusions(d)
    save_environment()
    all_param = []
    all_regimes = []
    all_effects = []
    all_diag = []
    all_attempts = []
    for output, attempts, diagnostics, parameters in (
        gap_sensitivity(d, log),
        vix_exclusion_sensitivity(maximum, d),
        gpr_delay_sensitivity(d),
    ):
        params, regimes, effects, diags = output
        all_param.append(params)
        all_regimes.append(regimes)
        all_effects.append(effects)
        all_diag.append(diags)
        all_attempts.extend(attempts)
    save(pd.concat(all_param, ignore_index=True), "sensitivity_parameters")
    save(pd.concat(all_regimes, ignore_index=True), "sensitivity_regimes")
    save(pd.concat(all_effects, ignore_index=True), "sensitivity_transition_contrasts")
    save(pd.concat(all_diag, ignore_index=True), "sensitivity_diagnostics")
    save(pd.DataFrame(all_attempts), "sensitivity_fit_attempts")
    train, columns, fits, effects, lr = original_fit_and_scenarios(d)
    boot = parametric_bootstraps(train, columns, fits, effects, lr)
    return dict(
        annual_coverage=annual,
        original_lr=lr,
        original_effects=effects,
        parametric_bootstrap=boot,
        sensitivity_performance=pd.concat(
            [
                pd.read_csv(TABLES / "09_gap_exposure_validation_performance.csv"),
                pd.read_csv(TABLES / "09_vix_lag_only_validation_performance.csv"),
                pd.read_csv(TABLES / "09_gpr_7day_proxy_validation_performance.csv"),
            ],
            ignore_index=True,
        ),
    )
