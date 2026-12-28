"""Check the oil-direction score on the labels and rerun the four forecast tests."""

import argparse

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from statsmodels.stats.multitest import multipletests

import forecast as F
from check_scores import CLASSES, OUT, SAMPLE, agreement, draw_sample
from reports import DATA

SCORE = "oil_direction"
# Rows of the labelled sheet whose labels were read before the rules were written.
SEEN = {*range(1, 41), 42, 49, 69, 74, 80, 81, 85, 94, 98, 99, 100, 101, 103, 105, 137, 141}


def check_labels():
    keys = ["report", "number"]
    scored = pd.read_csv(DATA / "sentence_scores.csv").merge(
        pd.read_csv(DATA / "sentence_directions.csv"), on=keys, validate="1:1"
    )
    sample = draw_sample(scored)
    methods = dict(
        oil_direction=sample.direction.map(dict(zip((-1, 0, 1), CLASSES))),
        FinBERT=sample[["positive", "negative", "neutral"]].idxmax(axis=1),
    )
    unseen = ~pd.Series(range(1, SAMPLE + 1)).isin(SEEN)
    rows = []
    for name in ("author_first", "claude"):
        label = pd.read_csv(DATA / f"labels_{name}.csv").label
        for part, keep in (("all", unseen | True), ("labels not seen", unseen)):
            right = {m: (p == label)[keep] for m, p in methods.items()}
            only_new = (right["oil_direction"] & ~right["FinBERT"]).sum()
            only_old = (right["FinBERT"] & ~right["oil_direction"]).sum()
            p = binomtest(only_new, only_new + only_old).pvalue
            for method, predicted in methods.items():
                rows.append(
                    dict(labels=name, part=part, method=method)
                    | agreement(label[keep], predicted[keep])
                    | dict(mcnemar_p=p)
                )
    pd.DataFrame(rows).to_csv(
        OUT / "followup_labels.csv", index=False, float_format="%.6g", lineterminator="\n"
    )


def run_forecasts():
    reports = pd.read_csv(DATA / "monthly_directions.csv", parse_dates=["release"])
    reports["late_pdf"] = False
    tests, west, periods, saved = [], [], [], []
    for market in F.SERIES:
        panel = F.build_panel(F.read_quotes(market), reports)
        for kind in F.CONTROLS:
            meta = dict(market=market, target=kind, score=SCORE)
            paths = F.forecast_paths(panel, kind, SCORE)
            saved.append(paths.drop(columns="late_pdf").assign(**meta))
            tests.append(
                meta | F.compare(paths, kind, "control", "extended", meta.values())
            )
            if kind == "price":
                west.append(meta | F.clark_west(paths))
            delta = F.loss(kind, paths.actual, paths.extended) - F.loss(
                kind, paths.actual, paths.control
            )
            for name, rule in F.PERIODS.items():
                if name != "without late PDFs":
                    keep = rule(paths)
                    periods.append(
                        meta
                        | dict(period=name, n=keep.sum(), difference=delta[keep].mean())
                    )
    tests = F.holm(tests)
    first = pd.read_csv(OUT / "primary.csv").raw_p
    both = multipletests(np.r_[first, tests.raw_p], method="holm")[1]
    tests["holm_p_with_first_four"] = both[len(first) :]
    tables = dict(
        followup_tests=tests,
        followup_clark_west=F.holm(west),
        followup_periods=pd.DataFrame(periods),
        followup_paths=pd.concat(saved, ignore_index=True),
    )
    for name, table in tables.items():
        table.to_csv(
            OUT / f"{name}.csv", index=False, float_format="%.8g", lineterminator="\n"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("labels", "forecasts"))
    if parser.parse_args().step == "labels":
        check_labels()
    else:
        run_forecasts()
