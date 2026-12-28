"""Fit the model groups and score their forecasts."""

import hashlib
import importlib.metadata
import json
import platform

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from estimators import BENCHMARKS, LEARNERS, benchmark_forecasts, fit_oil_only, learners
from news_data import GDELT, GDELT2, OUT, ROOT, save, year_paths
from panel import GROUPS, HORIZONS, MARKETS, PREDICTORS, assemble, load_oil

MIN_TRAIN = 200
MIN_EVAL = 80
REPS = 4000
BLOCK = 20
LARGE_GAP = 8
SPLITS = ("train", "validation", "later", "embargo_or_end")
PAIRS = (
    ("S0", "S1"),
    ("S1", "S2"),
    ("S2", "S3"),
    ("S3", "S4"),
    ("S4", "S5"),
    ("S2R", "S4"),
)
SENSITIVITIES = {
    "exclude_mar_apr_2020": ("2020-03-01", "2020-04-30", False),
    "exclude_2020": ("2020-01-01", "2020-12-31", False),
    "exclude_2022": ("2022-01-01", "2022-12-31", False),
    "2020_only": ("2020-01-01", "2020-12-31", True),
    "2022_only": ("2022-01-01", "2022-12-31", True),
}


def seed_for(*items):
    digest = hashlib.sha256("|".join(map(str, items)).encode()).digest()
    return int.from_bytes(digest[:4], "little")


def loss(y, prediction):
    if not (np.isfinite(prediction).all() and (prediction > 0).all()):
        raise ValueError("Invalid forecast scale")
    error = prediction - y
    return np.log(prediction) + y / prediction, np.abs(error), error**2


def boot_interval(delta, native_row, block, seed):
    n = len(delta)
    if n < MIN_EVAL:
        return dict(
            ci_low=np.nan,
            ci_high=np.nan,
            p_raw=np.nan,
            effective_blocks=np.nan,
            resampleable_n=np.nan,
        )
    breaks = np.flatnonzero(np.diff(native_row) > LARGE_GAP) + 1
    segments = np.split(delta, breaks)
    resampleable = sum(len(seg) for seg in segments if len(seg) > block)
    effective = resampleable / block
    if effective < 4:
        return dict(
            ci_low=np.nan,
            ci_high=np.nan,
            p_raw=np.nan,
            effective_blocks=effective,
            resampleable_n=resampleable,
        )
    rng = np.random.default_rng(seed)
    sums = np.zeros(REPS)
    for segment in segments:
        if len(segment) <= block:
            sums += segment.sum()
            continue
        full, tail = divmod(len(segment), block)
        starts = rng.integers(0, len(segment) - block + 1, (REPS, full + bool(tail)))
        csum = np.r_[0, np.cumsum(segment)]
        offsets = starts[:, :full]
        sums += (csum[offsets + block] - csum[offsets]).sum(axis=1)
        if tail:
            offset = starts[:, -1]
            sums += csum[offset + tail] - csum[offset]
    means = sums / n
    centered = means - means.mean()
    estimate = delta.mean()
    low, high = estimate - np.quantile(centered, [0.975, 0.025])
    p = (1 + (np.abs(centered) >= abs(estimate)).sum()) / (REPS + 1)
    return dict(
        ci_low=low,
        ci_high=high,
        p_raw=p,
        effective_blocks=effective,
        resampleable_n=resampleable,
    )


def coverage(panel, h, market):
    fields = (*PREDICTORS, "ewma", "garch_next_variance", f"target_{h}")
    finite = panel[list(fields)].replace([np.inf, -np.inf], np.nan).notna()
    eligible = finite.all(axis=1)
    case = panel[f"split_{h}"]
    coverage_rows, missing_rows = [], []
    train_dates = int((case.eq("train") & eligible).sum())
    for split in SPLITS:
        base = case.eq(split)
        matched = base & eligible & (split != "embargo_or_end")
        sample = panel.loc[matched]
        n = len(sample)
        minimum = MIN_TRAIN if split == "train" else MIN_EVAL
        coverage_rows.append(
            dict(
                market=market,
                horizon=h,
                split=split,
                forecast_dates=int(base.sum()),
                valid_target=int((base & finite[f"target_{h}"]).sum()),
                history_risk_target=int(
                    (base & finite[[*GROUPS["S1"], f"target_{h}"]].all(axis=1)).sum()
                ),
                intensity_target=int(
                    (base & finite[[*GROUPS["S2"], f"target_{h}"]].all(axis=1)).sum()
                ),
                sentiment_target=int(
                    (base & finite[[*GROUPS["S3"], f"target_{h}"]].all(axis=1)).sum()
                ),
                complete_before_split_rule=int((base & eligible).sum()),
                matched=n,
                first_forecast=sample.forecast_date.min(),
                last_forecast=sample.forecast_date.max(),
                first_cutoff=sample.cutoff_utc.min(),
                last_target=sample[f"end_{h}"].max(),
                status="outside_split"
                if split == "embargo_or_end"
                else (
                    "supported"
                    if train_dates >= MIN_TRAIN and n >= minimum
                    else "insufficient_support"
                ),
            )
        )
        missing_rows.extend(
            dict(
                market=market,
                horizon=h,
                split=split,
                field=field,
                forecast_dates=int(base.sum()),
                missing=int((base & ~finite[field]).sum()),
                missing_given_target=int(
                    (base & finite[f"target_{h}"] & ~finite[field]).sum()
                ),
            )
            for field in fields
        )
    return eligible, coverage_rows, missing_rows


def measure(frame, key, model, group, prediction, h):
    qlike, ae, se = loss(frame[f"target_{h}"].to_numpy(), prediction)
    return frame[
        [
            "forecast_date",
            "cutoff_utc",
            "native_row",
            "target_start",
            "news_day",
            "news_age_days",
            "prior_high",
        ]
    ].assign(
        **key,
        model=model,
        group=group,
        split=frame[f"split_{h}"],
        target_end=frame[f"end_{h}"],
        actual=frame[f"target_{h}"],
        prediction=prediction,
        qlike=qlike,
        absolute_error=ae,
        squared_error=se,
    )


def fit_market(panel, market, h, params):
    eligible, sample_rows, missing_rows = coverage(panel, h, market)
    supported = {row["split"] for row in sample_rows if row["status"] == "supported"}
    frame = panel.loc[eligible & panel[f"split_{h}"].isin(supported)]
    if frame.empty:
        return [], [], sample_rows, missing_rows
    training = frame[f"split_{h}"].eq("train").to_numpy()
    key = dict(market=market, horizon=h)
    outputs, coefficients = [], []
    for group, terms in GROUPS.items():
        predictions, details = learners(frame, training, h, terms)
        outputs.extend(
            measure(frame, key, model, group, values, h)
            for model, values in predictions.items()
        )
        coefficients.extend(dict(**key, group=group, **row) for row in details)
    for model, values in benchmark_forecasts(frame, training, h, params).items():
        outputs.append(measure(frame, key, model, "benchmark", values, h))
    return outputs, coefficients, sample_rows, missing_rows


def performance(predictions):
    result = predictions.groupby(
        ["market", "horizon", "split", "model", "group"], as_index=False
    ).agg(
        n=("actual", "size"),
        qlike=("qlike", "mean"),
        mae=("absolute_error", "mean"),
        mse=("squared_error", "mean"),
        min_prediction=("prediction", "min"),
        max_prediction=("prediction", "max"),
        zero_targets=("actual", lambda x: x.eq(0).sum()),
    )
    return result.assign(rmse=np.sqrt(result.mse)).drop(columns="mse")


def compare(restricted, extended, key, block=BLOCK, case="all"):
    pair = restricted.merge(
        extended,
        on=["forecast_date", "native_row"],
        suffixes=("_restricted", "_extended"),
        validate="one_to_one",
    ).sort_values("native_row")
    if len(pair) != len(restricted) or len(pair) != len(extended):
        raise ValueError("Forecast groups have different dates")
    np.testing.assert_array_equal(pair.actual_restricted, pair.actual_extended)
    if case == "news_age_2_days":
        pair = pair.loc[pair.news_age_days_restricted.eq(2)]
    if case in SENSITIVITIES:
        start, end, keep = SENSITIVITIES[case]
        overlap = pair.target_start_restricted.le(end) & pair.target_end_restricted.ge(
            start
        )
        pair = pair.loc[overlap if keep else ~overlap]
    if pair.empty:
        return None
    delta = (pair.qlike_extended - pair.qlike_restricted).to_numpy()
    seed = seed_for(*key.values(), case, block)
    return dict(
        **key,
        case=case,
        n=len(pair),
        block_length=block,
        draws=REPS,
        seed=seed,
        qlike_delta=delta.mean(),
        mae_delta=(
            pair.absolute_error_extended - pair.absolute_error_restricted
        ).mean(),
        rmse_delta=np.sqrt(pair.squared_error_extended.mean())
        - np.sqrt(pair.squared_error_restricted.mean()),
        **boot_interval(delta, pair.native_row.to_numpy(), block, seed),
    )


def comparisons(predictions):
    rows, sensitivities = [], []
    held = predictions.loc[predictions.split.ne("train")]
    for (market, h, split), part in held.groupby(["market", "horizon", "split"]):
        paths = {(m, g): d for (m, g), d in part.groupby(["model", "group"])}
        for model in LEARNERS:
            tests = [((model, a), (model, b)) for a, b in PAIRS]
            tests += [((m, "benchmark"), (model, "S3")) for m in ("HAR", "GARCH-t")]
            for a, b in tests:
                primary = (
                    model == "Ridge"
                    and a[1] == "S2"
                    and b[1] == "S3"
                    and h == 5
                    and split == "validation"
                )
                key = dict(
                    market=market,
                    horizon=h,
                    split=split,
                    model=model,
                    restricted_model=a[0],
                    restricted=a[1],
                    extended=b[1],
                    family="primary" if primary else "exploratory",
                )
                rows.append(compare(paths[a], paths[b], key))
                if model == "Ridge" and (a[1], b[1]) in (("S2", "S3"), ("S4", "S5")):
                    cases = ("news_age_2_days",)
                    if split == "validation":
                        cases += tuple(SENSITIVITIES)
                    for case in cases:
                        result = compare(paths[a], paths[b], key, case=case)
                        if result is not None:
                            sensitivities.append(result)
                    sensitivities.append(
                        compare(paths[a], paths[b], key, block=60, case="block_60")
                    )
    paired = pd.DataFrame(rows)
    paired["p_holm"] = np.nan
    for family in ("primary", "exploratory"):
        mask = paired.family.eq(family) & paired.p_raw.notna()
        if mask.any():
            paired.loc[mask, "p_holm"] = multipletests(
                paired.loc[mask, "p_raw"], method="holm"
            )[1]
    return paired, pd.DataFrame(sensitivities)


def provenance():
    paths = [
        GDELT2 / "corrected_news_features.csv",
        ROOT / "data/raw/data_gpr_daily_recent.xls",
        *GDELT.glob("pilot_raw/*.export.CSV.zip"),
    ]
    for market in MARKETS:
        paths.extend(
            [
                GDELT2 / f"{market.lower()}_model_panel.csv",
                ROOT / f"data/cross_market/{market.lower()}_price_returns.csv",
            ]
        )
    for year in range(2015, 2027):
        paths.extend(path for pair in year_paths(year) for path in pair)
    hashes = []
    for path in sorted(paths):
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        hashes.append(
            dict(
                path=path.relative_to(ROOT).as_posix(),
                sha256=digest,
                bytes=path.stat().st_size,
            )
        )
    save(pd.DataFrame(hashes), "input_manifest")
    packages = (
        "numpy",
        "pandas",
        "scipy",
        "statsmodels",
        "arch",
        "xgboost",
        "torch",
        "matplotlib",
        "xlrd",
    )
    env = {
        "Python": platform.python_version(),
        **{p: importlib.metadata.version(p) for p in packages},
    }
    (OUT / "environment.json").write_text(
        json.dumps(env, indent=2) + "\n", encoding="utf-8"
    )


def main():
    daily = pd.read_csv(
        OUT / "sentiment_features.csv",
        parse_dates=["news_day", "news_available_utc", "latest_file_timestamp_utc"],
    )
    panels, outputs, coefficients, coverage_rows, missing_rows, fits, attempts = (
        [] for _ in range(7)
    )
    for market in MARKETS:
        raw = load_oil(market)
        states, params, fit_rows, attempt_rows = fit_oil_only(raw, market)
        fits.extend(fit_rows)
        attempts.extend(attempt_rows)
        panel = assemble(market, raw, daily, states)
        panels.append(panel)
        for h in HORIZONS:
            results = fit_market(panel, market, h, params)
            for store, new in zip(
                (outputs, coefficients, coverage_rows, missing_rows), results
            ):
                store.extend(new)
            print(
                market, h, [(r["split"], r["matched"]) for r in results[2]], flush=True
            )
    save(pd.concat(panels, ignore_index=True), "forecast_panel")
    save(pd.DataFrame(coverage_rows), "forecast_coverage")
    save(pd.DataFrame(missing_rows), "missing_predictors")
    save(pd.DataFrame(fits), "econometric_parameters")
    save(pd.DataFrame(attempts), "econometric_fit_attempts")
    save(pd.DataFrame(coefficients), "ridge_coefficients")
    if not outputs:
        raise ValueError("No market/horizon has enough matched forecasts")
    forecasts = pd.concat(outputs, ignore_index=True)
    if (
        not forecasts.groupby(["market", "horizon", "split", "forecast_date"])
        .size()
        .eq(len(GROUPS) * len(LEARNERS) + len(BENCHMARKS))
        .all()
    ):
        raise ValueError("Forecast coverage is not matched across specifications")
    forecasts.to_csv(
        OUT / "forecast_predictions_and_losses.csv.gz",
        index=False,
        float_format="%.12g",
        lineterminator="\n",
        compression={"method": "gzip", "compresslevel": 6, "mtime": 0},
    )
    save(performance(forecasts), "forecast_performance")
    paired, sensitivity = comparisons(forecasts)
    save(paired, "paired_comparisons")
    save(
        paired.loc[paired.restricted.eq("S2") & paired.extended.eq("S3")],
        "incremental_sentiment",
    )
    save(
        paired.loc[paired.restricted.eq("S4") & paired.extended.eq("S5")],
        "regime_interactions",
    )
    save(sensitivity, "sensitivity")
    provenance()


if __name__ == "__main__":
    main()
