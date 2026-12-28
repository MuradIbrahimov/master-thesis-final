"""Monthly forecasts that start from the latest daily spot quote."""

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from quotes import CACHE, SERIES, anchors, load_batch, vintage_batches

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/sentiment_quote_anchor"
sys.path.insert(0, str(ROOT / "code/sentiment_timing"))
from timing import OUT as PREVIOUS
from timing import panel_for, quotes as monthly_quotes, timeline
from monthly_data import (
    END,
    FIRST,
    MAT,
    SOURCE,
    TRAIN_START,
    acquire,
    read_sources,
    release,
)
from monthly_models import BASE, Tone, design_for, ridge
from monthly_scores import adjust, compare, metrics

PAIRS = (("E1", "E3"), ("E2", "E4"), ("E0", "E4"))
EXPLORATORY = (("E1", "E2"), ("E3", "E4"), ("E4", "E5"))
CONTROLS = (*BASE, "quote_gap")
TERMS = {
    "E1": CONTROLS,
    "E2": (*CONTROLS, "prior_high"),
    "E3": (*CONTROLS, "tosi"),
    "E4": (*CONTROLS, "prior_high", "tosi"),
    "E5": (*CONTROLS, "prior_high", "tosi", "interaction"),
}
SCENARIOS = {"recent": True, "delayed": False}
CRISES = {
    "financial_crisis": ("2007-12", "2009-06"),
    "oil_disruption": ("2020-03", "2020-12"),
}
TARGETS = pd.period_range(FIRST + 1, END, freq="M")
HORIZON = 2
ORIGINS = TARGETS - HORIZON


def save(frame, name):
    frame.to_csv(
        OUT / f"{name}.csv", index=False, float_format="%.12g", lineterminator="\n"
    )


def quote_panels(cache):
    dates = pd.period_range(TRAIN_START, ORIGINS[-1], freq="M")
    cutoffs = release(dates, "price")
    records, manifest = [], []
    for batch in vintage_batches(cutoffs):
        rows, source = load_batch(batch, cache)
        records.extend(rows)
        manifest.append(source)
    verified = pd.DataFrame(
        records, columns=["market", "cutoff", "quote_date", "quote", "vintage_date"]
    )
    result = {}
    for market, code in SERIES.items():
        raw = pd.read_csv(
            ROOT / f"data/raw/{code}.csv", parse_dates=["observation_date"]
        )
        spot = raw.set_index("observation_date")[code]
        assert spot.index.is_unique and spot.index.is_monotonic_increasing
        rows = anchors(
            spot, cutoffs, verified.loc[verified.market.eq(market)].set_index("cutoff")
        )
        rows.index = dates
        result[market] = rows
    return result, pd.DataFrame(manifest)


def forecast_origin(panel, tone, origin, fast):
    train, current, pca_end = design_for(panel, tone, origin, HORIZON, short_text=fast)
    assert train.index.equals(pd.period_range(TRAIN_START, origin - HORIZON, freq="M"))
    assert pca_end == origin - int(not fast)
    train["price_change"] -= train.quote_gap
    quote = current.quote.iloc[0]
    estimates = {"E0": quote}
    for model, terms in TERMS.items():
        estimates[model] = quote + ridge(train, current, terms)
    assert np.isfinite(list(estimates.values())).all()
    return estimates, train, current


def generate(cache):
    quote_data, vintage_manifest = quote_panels(cache)
    acquire(SOURCE)
    _, macro, text, *_ = read_sources(SOURCE)
    tone = Tone(text)
    rows = []
    for market in SERIES:
        monthly, _ = monthly_quotes(market)
        panel = panel_for(monthly, macro, market, "nominal_monthly").join(
            quote_data[market]
        )
        panel["quote_gap"] = panel.quote - panel.price
        assert panel.loc[TRAIN_START : ORIGINS[-1], "quote"].notna().all()
        for scenario, fast in SCENARIOS.items():
            for origin, target in zip(ORIGINS, TARGETS, strict=True):
                forecasts, train, current = forecast_origin(panel, tone, origin, fast)
                at = current.iloc[0]
                clock = timeline(origin, HORIZON, fast)
                assert clock["cutoff_utc"] == at.cutoff and clock["fully_future"]
                for model, prediction in forecasts.items():
                    rows.append(
                        dict(
                            market=market,
                            scenario=scenario,
                            model=model,
                            origin=str(origin),
                            target=str(target),
                            cutoff=at.cutoff,
                            quote_date=at.quote_date,
                            vintage_date=at.vintage_date,
                            quote_source=at.quote_source,
                            origin_price=at.quote,
                            completed_month_mean=at.price,
                            text_reference=clock["text_reference"],
                            macro_reference=clock["macro_reference"],
                            latest_training_target=clock["latest_training_target"],
                            train_n=len(train),
                            actual=panel.price.loc[target],
                            prediction=prediction,
                        )
                    )
        print(f"{market}: {len(TARGETS)} matched targets", flush=True)
    paths = pd.DataFrame(rows)
    quote_table = pd.concat(
        [
            frame.assign(market=market, origin=frame.index.astype(str))
            for market, frame in quote_data.items()
        ],
        ignore_index=True,
    )
    return paths, quote_table, vintage_manifest


def verify(paths):
    assert not paths.duplicated(["market", "scenario", "model", "target"]).any()
    expected = (*TERMS, "E0")
    for _, frame in paths.groupby(["market", "scenario"]):
        assert set(frame.model) == set(expected)
        for _, model in frame.groupby("model"):
            assert tuple(model.target) == tuple(TARGETS.astype(str))
        assert frame.groupby("target").actual.nunique().eq(1).all()
        assert frame.groupby("target").origin_price.nunique().eq(1).all()
    for _, group in paths.groupby(["market", "target"]):
        assert (
            group.train_n.nunique()
            == group.origin_price.nunique()
            == group.actual.nunique()
            == 1
        )
        for model in ("E0", "E1", "E2"):
            assert group.loc[group.model.eq(model), "prediction"].nunique() == 1
    benchmark = paths.loc[paths.model.eq("E0")]
    np.testing.assert_array_equal(benchmark.origin_price, benchmark.prediction)


def score(paths):
    scores, tests, subsets = [], [], []
    for (market, scenario), group in paths.groupby(["market", "scenario"]):
        meta = dict(market=market, scenario=scenario, horizon=HORIZON)
        scopes = {
            "full_sample": group,
            "vintage_confirmed": group.loc[group.quote_source.eq("ALFRED")],
        }
        for name, (start, end) in CRISES.items():
            crisis = group.target.between(start, end)
            scopes[name] = group.loc[crisis]
            scopes[f"exclude_{name}"] = group.loc[~crisis]
        for scope, sample in scopes.items():
            models = {k: v.sort_values("origin") for k, v in sample.groupby("model")}
            for model, entries in models.items():
                score_row = dict(**meta, scope=scope, model=model, **metrics(entries))
                (scores if scope == "full_sample" else subsets).append(score_row)
            if scope in CRISES:
                continue
            family = (
                ("primary" if scenario == "recent" else "delayed")
                if scope == "full_sample"
                else "subset"
            )
            for pair in PAIRS:
                tests.append(
                    compare(
                        models, pair, dict(**meta, scope=scope, family=family), block=6
                    )
                )
            if scope == "full_sample":
                for pair in EXPLORATORY:
                    tests.append(
                        compare(
                            models,
                            pair,
                            dict(**meta, scope=scope, family="exploratory"),
                            block=6,
                        )
                    )
    tests = pd.DataFrame(tests)
    groups = [
        tests.loc[tests.family.eq(key)] for key in ("primary", "delayed", "exploratory")
    ]
    groups.extend(
        g
        for _, g in tests.loc[tests.family.eq("subset")].groupby(["scope", "scenario"])
    )
    omnibus = pd.concat(
        [adjust(g.to_dict("records")) for g in groups], ignore_index=True
    )
    return pd.DataFrame(scores), omnibus, pd.DataFrame(subsets)


def compare_previous(scores, tests):
    forward = pd.read_csv(PREVIOUS / "model_comparison.csv")
    monthly = pd.read_csv(ROOT / "results/monthly_sentiment/model_comparison.csv")
    forward = forward.loc[forward.scenario.isin(["forward_recent", "forward_delayed"])]
    monthly = monthly.loc[
        monthly.scenario.isin(["primary_real", "nominal_monthly", "short_text_lag"])
        & monthly.horizon.eq(1)
    ]
    archived = pd.read_csv(PREVIOUS / "statistical_inference.csv")
    archived = archived.loc[
        archived.scenario.str.startswith("forward")
        & archived.restricted.eq("M4")
        & archived.extended.eq("M5")
    ]
    current = tests.loc[
        tests.scope.eq("full_sample")
        & tests.restricted.eq("E2")
        & tests.extended.eq("E4")
    ]
    fields = [
        "market",
        "scenario",
        "n",
        "mspe_delta",
        "mspe_improvement",
        "ci_low",
        "ci_high",
        "raw_p",
        "holm_p",
    ]
    before_after = pd.concat(
        [
            archived[fields].assign(
                design="completed_month_mean", comparison="M5 vs M4"
            ),
            current[fields].assign(
                design="latest_available_quote", comparison="E4 vs E2"
            ),
        ],
        ignore_index=True,
    )
    return pd.concat(
        [
            forward.assign(design="previous_forward", relative_to="previous_M0"),
            monthly.assign(design="previous_nowcast", relative_to="previous_M0"),
            scores.assign(design="latest_quote_forward", relative_to="E0"),
        ],
        ignore_index=True,
    ), before_after


def run(cache):
    OUT.mkdir(exist_ok=True, parents=True)
    paths, availability, snapshots = generate(cache)
    verify(paths)
    scores, tests, subsets = score(paths)
    previous, bridge = compare_previous(scores, tests)
    coverage = paths.groupby(["market", "scenario", "model"], as_index=False).agg(
        n=("target", "size"),
        first_target=("target", "min"),
        last_target=("target", "max"),
        min_train=("train_n", "min"),
        max_train=("train_n", "max"),
        verified_quotes=("quote_source", lambda values: values.eq("ALFRED").sum()),
        proxy_quotes=("quote_source", lambda values: values.eq("8_day_proxy").sum()),
    )
    inputs = [
        *(ROOT / f"data/raw/{code}.csv" for code in SERIES.values()),
        *(
            SOURCE / MAT / name
            for name in ("BertFtTr.mat", "VaderFtTr.mat", "Data.mat")
        ),
        PREVIOUS / "model_comparison.csv",
        PREVIOUS / "statistical_inference.csv",
        ROOT / "results/monthly_sentiment/model_comparison.csv",
    ]
    input_hashes = pd.DataFrame(
        [
            dict(name=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            for path in inputs
        ]
    )
    for data, name in [
        (scores, "model_comparison"),
        (tests, "paired_comparisons"),
        (subsets, "sensitivity_model_scores"),
        (coverage, "coverage"),
        (availability, "quote_availability"),
        (snapshots, "vintage_manifest"),
        (input_hashes, "input_hashes"),
        (previous, "previous_model_comparison"),
        (bridge, "sentiment_comparison_to_previous"),
    ]:
        save(data, name)
    paths.to_csv(
        OUT / "forecast_paths.csv.gz",
        index=False,
        float_format="%.14g",
        lineterminator="\n",
        compression={"method": "gzip", "mtime": 0},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    run(parser.parse_args().cache)
