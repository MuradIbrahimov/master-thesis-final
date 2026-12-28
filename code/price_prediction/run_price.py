"""Run the price comparison and its tests."""

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from price_design import (
    GROUPS,
    OUT,
    PREDICTORS,
    VALID_START,
    archive_inputs,
    join_inputs,
    native_targets,
    save,
)
from panel import HORIZONS, MARKETS, START, load_oil
from price_models import BENCHMARKS, LEARNERS, benchmarks, econometric_inputs, learners
from evaluate import seed_for
from price_inference import interval

RW = "Random walk"
FEATURE_TESTS = (
    ("P0", "P1"),
    ("P1", "P2V"),
    ("P2V", "P2"),
    ("P1", "P3I"),
    ("P3I", "P3"),
    ("P2", "P4I"),
    ("P4I", "P4"),
    ("P3", "P4"),
    ("P2", "P4"),
    ("P4", "P5"),
)
CRISES = {
    "Mar–Apr 2020": ("2020-03-01", "2020-04-30"),
    "2020": ("2020-01-01", "2020-12-31"),
    "2022": ("2022-01-01", "2022-12-31"),
}
KEY = ["market", "horizon", "split", "sample"]


def forecast_blocks(panel):
    yield VALID_START, panel.split.eq("validation")
    later = panel.split.eq("later")
    for year in sorted(panel.loc[later, "forecast_date"].dt.year.unique()):
        yield (
            pd.Timestamp(year=int(year), month=1, day=1),
            later & panel.forecast_date.dt.year.eq(year),
        )


def training_mask(frame, boundary):
    eligible_split = (
        frame.split.eq("training")
        if boundary == VALID_START
        else frame.split.isin(["training", "validation", "later"])
    )
    return eligible_split & frame.label_available_utc.lt(boundary)


def predict_group(panel, h, sample):
    output = []
    for boundary, mask in forecast_blocks(panel):
        if not mask.any():
            continue
        train = panel.loc[training_mask(panel, boundary)]
        hold = panel.loc[mask]
        if len(train) < 200:
            raise ValueError(f"{sample} h={h}: fewer than 200 matured training labels")
        fit_end = train.label_available_utc.max()
        assert fit_end < hold.cutoff_utc.min()
        predictions = benchmarks(train, hold, h)
        if sample == "matched":
            predictions.update(learners(train, hold))
        keep = [
            "market",
            "split",
            "native_row",
            "forecast_date",
            "cutoff_utc",
            "target_date",
            "origin_price",
            "actual_price",
            "actual_change",
            "prior_high",
            "interval_min_price",
        ]
        for (model, group), change in predictions.items():
            price = hold.origin_price.to_numpy() + change
            error = hold.actual_price.to_numpy() - price
            assert np.isfinite(price).all()
            output.append(
                hold[keep].assign(
                    horizon=h,
                    sample=sample,
                    model=model,
                    group=group,
                    train_n=len(train),
                    refit_boundary_utc=boundary,
                    latest_training_label_utc=fit_end,
                    forecast_change=change,
                    forecast_price=price,
                    absolute_error=np.abs(error),
                    squared_error=error**2,
                    direction_correct=np.sign(hold.actual_change).eq(np.sign(change)),
                )
            )
    return pd.concat(output, ignore_index=True)


def scores(predictions, extra_keys=()):
    keys = [*KEY, *extra_keys]
    grouped = predictions.groupby([*keys, "model", "group"], as_index=False).agg(
        n=("actual_price", "size"),
        mae=("absolute_error", "mean"),
        mse=("squared_error", "mean"),
        directional_accuracy=("direction_correct", "mean"),
        actual_up_share=("actual_change", lambda x: x.gt(0).mean()),
        forecast_flat_share=("forecast_change", lambda x: x.eq(0).mean()),
    )
    baseline = grouped.loc[grouped.model.eq(RW), [*keys, "mse"]].rename(
        columns={"mse": "rw_mse"}
    )
    grouped = grouped.merge(baseline, on=keys, validate="many_to_one")
    ratio = grouped.mse / grouped.rw_mse.where(grouped.rw_mse.gt(0))
    return grouped.assign(
        rmse=np.sqrt(grouped.mse),
        relative_rmse=np.sqrt(ratio),
        oos_r_squared=1 - ratio,
    ).drop(columns=["mse", "rw_mse"])


def paired(restricted, extended, meta, block):
    left = restricted.sort_values("native_row")
    right = extended.sort_values("native_row")
    np.testing.assert_array_equal(left.native_row, right.native_row)
    np.testing.assert_array_equal(left.actual_price, right.actual_price)
    n = len(left)
    squared = right.squared_error.to_numpy() - left.squared_error.to_numpy()
    absolute = right.absolute_error.to_numpy() - left.absolute_error.to_numpy()
    seed = seed_for(*meta.values(), block)
    draws = 4000 if meta["family"] == "primary" else 40000
    ma = interval(absolute, left.native_row.to_numpy(), block, seed, draws)
    ms = interval(squared, left.native_row.to_numpy(), block, seed, draws)
    return dict(
        **meta,
        n=n,
        block_length=block,
        bootstrap_seed=seed,
        bootstrap_draws=draws,
        mae_delta=absolute.mean(),
        mse_delta=squared.mean(),
        rmse_delta=np.sqrt(right.squared_error.mean())
        - np.sqrt(left.squared_error.mean()),
        mse_ci_low=ms["ci_low"],
        mse_ci_high=ms["ci_high"],
        **ma,
    )


def comparisons(predictions):
    rows, longer = [], []
    matched = predictions.loc[predictions["sample"].eq("matched")]
    for (market, h, split, _), frame in matched.groupby(KEY):
        models = {(m, g): d for (m, g), d in frame.groupby(["model", "group"])}
        rw = (RW, "benchmark")
        tests = [(rw, key) for key in models if key != rw]
        tests += [((m, a), (m, b)) for m in LEARNERS for a, b in FEATURE_TESTS]
        for a, b in tests:
            primary = (
                h == 5
                and split == "validation"
                and (
                    (b[0] == "Ridge" and (a[1], b[1]) in (("P2V", "P2"), ("P4I", "P4")))
                    or (a == rw and b == ("Ridge", "P5"))
                )
            )
            meta = dict(
                market=market,
                horizon=h,
                split=split,
                family="primary" if primary else "exploratory",
                restricted_model=a[0],
                restricted_group=a[1],
                model=b[0],
                group=b[1],
            )
            rows.append(paired(models[a], models[b], meta, max(20, 2 * h)))
            if primary:
                longer.append(paired(models[a], models[b], meta, 60))
    result = pd.DataFrame(rows)
    for family in ("primary", "exploratory"):
        mask = result.family.eq(family) & result.p_raw.notna()
        result.loc[mask, "p_holm"] = multipletests(
            result.loc[mask, "p_raw"], method="holm"
        )[1]
    return result, pd.DataFrame(longer)


def coverage(panel, h, market):
    columns = [*PREDICTORS, f"ms_price_change_{h}"]
    complete = panel[columns].notna().all(axis=1)
    valid_target = panel.actual_change.notna()
    rows, missing = [], []
    for split, frame in panel.groupby("split"):
        idx = frame.index
        eligible = complete.loc[idx] & valid_target.loc[idx]
        rows.append(
            dict(
                market=market,
                horizon=h,
                split=split,
                native_dates=len(idx),
                targets=int(valid_target.loc[idx].sum()),
                common_ready=int(eligible.sum()),
                matched_use=int(eligible.sum()) if split != "boundary_or_end" else 0,
                nonpositive_price_intervals=int(frame.interval_min_price.le(0).sum()),
                nonpositive_intervals_ready=int(
                    (frame.interval_min_price.le(0) & eligible).sum()
                ),
            )
        )
        missing.extend(
            dict(
                market=market,
                horizon=h,
                split=split,
                field=k,
                missing=frame[k].isna().sum(),
            )
            for k in columns
        )
    return complete & valid_target, rows, missing


def regime_scores(predictions):
    matched = predictions.loc[predictions["sample"].eq("matched")].copy()
    matched["regime"] = np.where(matched.prior_high.ge(0.5), "high prior", "low prior")
    return scores(matched, ("regime",))


def crisis_scores(predictions):
    validation = predictions.loc[
        predictions["sample"].eq("matched") & predictions.split.eq("validation")
    ]
    results = []
    for label, (start, end) in CRISES.items():
        overlap = validation.forecast_date.le(end) & validation.target_date.ge(start)
        for desc, condition in ((label, overlap), (f"Exclude {label}", ~overlap)):
            results.append(scores(validation.loc[condition]).assign(case=desc))
    return pd.concat(results, ignore_index=True)


def run():
    daily, archive, parameters = archive_inputs()
    paths, coverage_rows, missing_rows, estimations, input_panels = (
        [] for _ in range(5)
    )
    for market in MARKETS:
        raw = load_oil(market)
        econ, detail = econometric_inputs(raw, market, archive, parameters)
        estimations.extend(detail)
        for h in HORIZONS:
            panel = native_targets(raw, h).loc[lambda d: d.forecast_date.ge(START)]
            panel = join_inputs(panel, market, daily, econ).assign(
                market=market, horizon=h
            )
            assert panel.ms_garch_fit_end.lt(panel.cutoff_utc).all()
            ready, counts, missing = coverage(panel, h, market)
            coverage_rows.extend(counts)
            missing_rows.extend(missing)
            matched = predict_group(panel.loc[ready], h, "matched")
            price_only = predict_group(
                panel.loc[panel.actual_change.notna()], h, "price-only"
            )
            paths.extend((matched, price_only))
            input_panels.append(panel.assign(matched_ready=ready))
            print(
                market, h, [(r["split"], r["matched_use"]) for r in counts], flush=True
            )
    forecasts = pd.concat(paths, ignore_index=True)
    matched = forecasts.loc[forecasts["sample"].eq("matched")]
    assert (
        matched.groupby([*KEY, "native_row"])
        .size()
        .eq(len(BENCHMARKS) + len(GROUPS) * len(LEARNERS))
        .all()
    )
    assert not forecasts.duplicated([*KEY, "native_row", "model", "group"]).any()
    save(pd.DataFrame(coverage_rows), "coverage")
    save(pd.DataFrame(missing_rows), "missing_predictors")
    save(pd.DataFrame(estimations), "ms_garch_price_parameters")
    OUT.mkdir(exist_ok=True, parents=True)
    for frame, key in (
        (forecasts, "forecast_paths"),
        (pd.concat(input_panels), "predictor_panel"),
    ):
        frame.to_csv(
            OUT / f"{key}.csv.gz",
            index=False,
            float_format="%.12g",
            lineterminator="\n",
            compression={"method": "gzip", "compresslevel": 6, "mtime": 0},
        )
    save(scores(forecasts), "model_comparison")
    pair, longer = comparisons(forecasts)
    save(pair, "statistical_comparisons")
    save(pair.loc[pair.model.eq(pair.restricted_model)], "incremental_features")
    save(longer, "primary_block_sensitivity")
    save(regime_scores(forecasts), "regime_performance")
    save(crisis_scores(forecasts), "crisis_sensitivity")
    wti = forecasts.loc[forecasts.market.eq("WTI") & forecasts.interval_min_price.le(0)]
    save(wti, "negative_wti_windows")


if __name__ == "__main__":
    run()
