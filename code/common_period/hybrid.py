"""Hybrid learners and the XLE comparison with one fit through 2019."""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd

from inputs import keep_old_rows, use_new_inputs
from scoring import ROOT, compare, holm, qlike, save

sys.path.insert(0, str(ROOT / "code/machine_learning"))
from learn import CONFIGS, MODELS, SEEDS, run
import ml_design as D
import features
import fit
import prepare_panels
from applications import models_for, regress, sample
from benchmarks import matched, qlike as mean_qlike
from features import fold_oil, source
from periods import TEST_END, TRAIN_END, label

use_new_inputs(D, features, fit, prepare_panels)
LOCAL = ROOT / "data/common_period"
FOLD_YEARS = (2017, 2018, 2019)
LONGEST_SEQUENCE = 60
GROUPS = ("F1", "F4", "F5")
XLE_PAIRS = (("X0", "X1"), ("X1", "X2-B"), ("X2-B", "X3-B"), ("X1", "X2-W"),
             ("X2-W", "X3-W"), ("X3-B", "X3-W"))


def oil_fit(job):
    oil, year = job
    last = TEST_END.year if year > TRAIN_END.year else year
    rows = fold_oil(oil, year, last, last - year + 1)
    return rows.assign(market=oil, available=rows.origin.map(source(oil.lower()).available_date))


def prepare(workers):
    """Regime and GARCH predictors: yearly expanding fits, then one fit through 2019."""
    LOCAL.mkdir(parents=True, exist_ok=True)
    jobs = [(oil, year) for oil in ("Brent", "WTI") for year in range(2010, TRAIN_END.year + 2)]
    with ProcessPoolExecutor(workers) as pool:
        oil = pd.concat(pool.map(oil_fit, jobs)).sort_values(["market", "origin"])
    if oil.available.isna().any() or oil.parameter_fit_end.gt(oil.origin).any():
        raise ValueError("An oil predictor uses parameters that were not known yet")
    dates = ["date", "origin", "available", "parameter_fit_end"]
    save_predictors(oil, "oil_features.csv", dates, "market")


def save_predictors(new, name, dates, group):
    path = LOCAL / name
    if path.exists():
        old = pd.read_csv(path, parse_dates=dates)
        new = pd.concat([keep_old_rows(rows, new[new[group].eq(key)], "origin", f"{name} {key}")
                         for key, rows in old.groupby(group)])
    new.to_csv(path, index=False)


def garch_feature(asset):
    D.oil_features = saved_oil_features
    save_predictors(D.chronological_garch(asset, TRAIN_END.year), f"garch_{asset}.csv",
                    ["date", "origin", "available", "parameter_fit_end"], "market")


@lru_cache(maxsize=1)
def saved_oil_features():
    return pd.read_csv(LOCAL / "oil_features.csv",
                       parse_dates=["date", "origin", "available", "parameter_fit_end"])


def panel(asset):
    D.oil_features = saved_oil_features
    frame = D.base_view(asset).copy()
    garch = pd.read_csv(LOCAL / f"garch_{asset}.csv", parse_dates=["date", "origin"])
    frame["garch_feature"] = frame.date.map(garch.set_index("date").second_moment)
    return frame


def split_rows(frame, h):
    """Mark training and test rows. A row without a complete target gets neither."""
    kind = label(frame.date, frame[f"end_{h}"])
    return frame.assign(split=np.where(kind == "train", "training", kind))


def choose(kind, frame, columns, train, h):
    """Pick one of the existing candidate settings on the last three training years."""
    trials = []
    for index, config in enumerate(CONFIGS[kind]):
        losses, steps = [], []
        for _, fit, held in D.folds(frame, h, FOLD_YEARS):
            fit, held = fit & train, held & train
            prediction, _, details, _ = run(kind, config, frame, columns, fit, held, h, tuning=True)
            losses.append(mean_qlike(frame.loc[held, f"target_{h}"].to_numpy(), prediction))
            steps.append(details["steps"])
        trials.append((float(np.mean(losses)), index, int(np.median(steps))))
    return min(trials), trials


def as_paths(rows, h, prediction, **meta):
    return pd.DataFrame(dict(
        date=rows.date.to_numpy(), position=rows.native_row.to_numpy(),
        target_end=rows[f"end_{h}"].to_numpy(), actual=rows[f"target_{h}"].to_numpy(),
        prediction=prediction, loss=qlike(rows[f"target_{h}"].to_numpy(), prediction),
    )).assign(**meta)


def learn(job):
    asset, h = job
    frame = split_rows(D.context(panel(asset), asset, "extended"), h)
    ready = frame.run_length.ge(LONGEST_SEQUENCE) & frame.ewma.notna()
    train = (ready & frame.split.eq("training")).to_numpy()
    held = (ready & frame.split.eq("test")).to_numpy()
    columns, rows = D.specs(asset), frame[held]
    fitted, specifications = matched(asset, "extended", h, frame, train, held, columns)
    meta = dict(asset=asset, horizon=h)
    paths = [as_paths(rows, h, values, model=name, group="benchmark", **meta)
             for name, (values, _) in fitted.items()]
    settings = []
    for kind in (*MODELS, "Ridge"):
        config, steps = {}, None
        if kind != "Ridge":  # ridge has one fixed penalty
            (_, index, steps), trials = choose(kind, frame, columns["F1"], train, h)
            config = CONFIGS[kind][index]
            settings += [dict(**meta, model=kind, candidate=i, fold_qlike=loss, steps=n,
                              selected=i == index) for loss, i, n in trials]
        seeds = SEEDS if kind in ("RNN", "LSTM") else SEEDS[:1]
        for group in GROUPS:
            forecasts = [run(kind, config, frame, columns[group], train, held, h,
                             seed, epochs=steps)[0] for seed in seeds]
            paths.append(as_paths(rows, h, np.mean(forecasts, axis=0), model=kind, group=group, **meta))
    counts = dict(**meta, train_n=int(train.sum()), test_n=int(held.sum()),
                  first_training=frame.date[train].min(),
                  last_training_target=frame.loc[train, f"end_{h}"].max(),
                  first_test=rows.date.min(), last_test_target=rows[f"end_{h}"].max())
    fits = [dict(**meta, **{k: v for k, v in row.items() if k not in ("coefficients", "scaling")})
            for row in specifications]
    print(asset, h, counts, flush=True)
    return pd.concat(paths), settings, counts, fits


def compare_learners(paths, kinds):
    rows = []
    for (asset, h), part in paths.groupby(["asset", "horizon"]):
        def pick(model, group):
            return part[part.model.eq(model) & part.group.eq(group)]
        for kind in kinds:
            meta = dict(asset=asset, horizon=h, model=kind)
            rows.append(compare(pick("GARCH-T", "benchmark"), pick(kind, "F1"),
                                test="learner against GARCH-t", **meta))
            rows.append(compare(pick(kind, "F4"), pick(kind, "F5"),
                                test="regime probability", **meta))
    return holm(rows)


def xle():
    """The HAR models of code/applications/applications.py on their own common dates."""
    frame, paths, rows = panel("XLE"), [], []
    models = models_for("XLE", "oil")
    for h in D.HORIZONS:
        data = split_rows(sample(frame, models, h), h)
        train, held = data[data.split.eq("training")], data[data.split.eq("test")]
        part = {name: as_paths(held, h, regress(train, held, terms, h), model=name, horizon=h,
                               train_n=len(train)) for name, terms in models.items()}
        rows += [compare(part[a], part[b], horizon=h, test=f"{b} against {a}") for a, b in XLE_PAIRS]
        paths += part.values()
    return pd.concat(paths), holm(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--prepare", action="store_true", help="refit the predictor models first")
    args = parser.parse_args()
    if args.prepare:
        prepare(args.workers)
    jobs = [(asset, h) for h in D.HORIZONS for asset in D.MARKETS]
    with ProcessPoolExecutor(args.workers) as pool:
        if args.prepare:
            list(pool.map(garch_feature, D.MARKETS))
        paths, settings, counts, fits = zip(*pool.map(learn, jobs))
    paths = pd.concat(paths)
    paths.to_csv(LOCAL / "hybrid_paths.csv", index=False)
    save(paths.groupby(["asset", "horizon", "model", "group"], as_index=False).agg(
        n=("loss", "size"), qlike=("loss", "mean")), "hybrid_scores")
    save(compare_learners(paths, MODELS), "hybrid_supporting")
    save(compare_learners(paths, ["Ridge"]), "hybrid_ridge_supporting")
    save(pd.DataFrame([row for part in settings for row in part]), "hybrid_settings")
    save(pd.DataFrame(counts), "hybrid_dates")
    save(pd.DataFrame([row for part in fits for row in part]), "hybrid_benchmark_fits")
    paths, comparisons = xle()
    paths.to_csv(LOCAL / "xle_paths.csv", index=False)
    save(paths.groupby(["horizon", "model"], as_index=False).agg(
        n=("loss", "size"), train_n=("train_n", "first"), qlike=("loss", "mean")), "xle_scores")
    save(comparisons, "xle_supporting")


if __name__ == "__main__":
    main()
