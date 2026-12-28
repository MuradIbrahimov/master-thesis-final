import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/sentiment_timing"
sys.path.insert(0, str(ROOT / "code/monthly_sentiment"))
from monthly_data import (
    SOURCE,
    PRICE_FILES,
    END,
    FIRST,
    TRAIN_START,
    acquire,
    read_sources,
    native_monthly,
    release,
)
from monthly_models import (
    Tone,
    forward_regime,
    feature_panel,
    design_for,
    ar_mean,
    ridge,
    SPECS,
)
from monthly_scores import compare, adjust, metrics

PAIRS = [("M1", "M1S"), ("M2", "M3"), ("M4", "M5")]
MODELS = ["M0", "M1", "M1S", "M2", "M3", "M4", "M5"]
OLD = ROOT / "results/monthly_sentiment"
CLOCKS = {
    "primary_real": (1, False),
    "short_text_lag": (1, True),
    "nominal_monthly": (1, False),
    "forward_delayed": (2, False),
    "forward_recent": (2, True),
}


def quotes(market):
    field = PRICE_FILES[market]
    raw = pd.read_csv(ROOT / f"data/raw/{field}.csv", parse_dates=["observation_date"])
    assert (
        raw.observation_date.is_unique and raw.observation_date.is_monotonic_increasing
    )
    data = raw.dropna(subset=[field])
    group = data.groupby(data.observation_date.dt.to_period("M"))
    price, count = native_monthly(market)
    audit = group.agg(
        mean=(field, "mean"),
        last=(field, "last"),
        minimum=(field, "min"),
        quote_day=("observation_date", "last"),
        n=(field, "size"),
    ).loc[price.index]
    np.testing.assert_array_equal(audit.n, count)
    np.testing.assert_allclose(audit["mean"], price)
    assert price.notna().all() and price.gt(0).all()
    return price, audit


def panel_for(price, macro, market, case):
    prior, _, _ = forward_regime(price, market, case)
    return feature_panel(price, macro, prior, market)


def timeline(origin, h, fast):
    target = origin + h
    stamp = release(origin, "price")
    text = origin - int(not fast)
    controls = origin - 2
    latest = origin
    assert release(text, "text", fast) <= stamp < release(text + 1, "text", fast)
    assert release(controls, "macro") <= stamp < release(controls + 1, "macro")
    assert release(latest, "price") <= stamp < release(latest + 1, "price")
    return dict(
        origin=str(origin),
        cutoff_utc=stamp,
        price_available=release(origin, "price"),
        text_reference=str(text),
        text_available=release(text, "text", fast),
        macro_reference=str(controls),
        macro_available=release(controls, "macro"),
        latest_training_target=str(latest),
        latest_training_origin=str(origin - h),
        training_label_available=release(latest, "price"),
        pca_end=str(text),
        target=str(target),
        target_start=target.start_time,
        target_end=target.end_time.normalize(),
        fully_future=stamp < target.start_time,
    )


def predict(panel, tone, origin, h, fast, all_models=True):
    train, current, last = design_for(panel, tone, origin, h, fast)
    assert last == origin - int(not fast) and train.index.max() + h == origin
    assert train.index.equals(pd.period_range(TRAIN_START, origin - h, freq="M"))
    anchor = current.price.iloc[0]
    x = np.c_[np.ones(len(train)), train.lag_change, train.tosi]
    coef = np.linalg.lstsq(x, train.price_change.to_numpy(), rcond=None)[0]
    forecast = {
        "M1S": anchor
        + float(np.r_[1, current.lag_change.iloc[0], current.tosi.iloc[0]] @ coef)
    }
    if all_models:
        forecast.update(M0=anchor, M1=anchor + ar_mean(train, current))
        for key in ("M2", "M3", "M4", "M5"):
            forecast[key] = anchor + ridge(train, current, SPECS[key])
    return forecast, len(train), current.prior_high.iloc[0]


def generate():
    acquire(SOURCE)
    prices, macro, text, *_ = read_sources(SOURCE)
    tone = Tone(text)
    archived = pd.read_csv(OLD / "forecast_paths.csv.gz")
    rows, audit = [], []
    for market in PRICE_FILES:
        nom, quotes_table = quotes(market)
        real = prices[market]
        if market == "Brent":
            real = real.loc["1987-06":]
        panels = {
            True: panel_for(real, macro, market, "primary_real"),
            False: panel_for(nom, macro, market, "nominal_monthly"),
        }
        for scenario, (h, fast) in CLOCKS.items():
            saved = scenario in ("primary_real", "short_text_lag", "nominal_monthly")
            panel = panels[scenario in ("primary_real", "short_text_lag")]
            subset = archived.loc[
                archived.market.eq(market)
                & archived.scenario.eq(scenario)
                & archived.horizon.eq(1)
            ]
            if saved:
                matrix = subset.pivot(
                    index="origin", columns="model", values="prediction"
                )
                history = subset.loc[subset.model.eq("M0")].set_index("origin")
            for target in pd.period_range(FIRST + 1, END, freq="M"):
                origin = target - h
                timing = timeline(origin, h, fast)
                pred, n, prior = predict(panel, tone, origin, h, fast, not saved)
                anchor = panel.price.loc[origin]
                actual = panel.price.loc[target]
                if saved:
                    prior_row = history.loc[str(origin)]
                    for field in (
                        "text_reference",
                        "macro_reference",
                        "latest_training_target",
                        "target",
                    ):
                        assert prior_row[field] == timing[field]
                    assert pd.Timestamp(prior_row.cutoff_utc) == timing["cutoff_utc"]
                    assert n == prior_row.train_n
                    np.testing.assert_allclose(
                        [
                            prior_row.origin_price,
                            prior_row.actual,
                            prior_row.prior_high,
                        ],
                        [anchor, actual, prior],
                        atol=1e-8,
                    )
                    pred.update(
                        matrix.loc[
                            str(origin), ["M0", "M1", "M2", "M3", "M4", "M5"]
                        ].to_dict()
                    )
                else:
                    assert timing["fully_future"]
                    pred["EOM"] = quotes_table.loc[origin, "last"]
                quote = quotes_table.loc[target]
                meta = dict(market=market, scenario=scenario, **timing, train_n=n)
                audit.append(
                    dict(
                        **meta,
                        last_daily_quote=quotes_table.loc[origin, "quote_day"],
                        target_quote_count=quote.n,
                        target_min_nominal=quote.minimum,
                        target_mean_nominal=quote["mean"],
                        target_last_nominal=quote["last"],
                    )
                )
                for model, value in pred.items():
                    rows.append(
                        dict(
                            **meta,
                            model=model,
                            origin_price=anchor,
                            actual=actual,
                            prediction=value,
                            prior_high=prior,
                            reused=saved and model != "M1S",
                        )
                    )
    return pd.DataFrame(rows), pd.DataFrame(audit)


def score(paths):
    rows = []
    tests = []
    for (market, scenario), part in paths.groupby(["market", "scenario"]):
        models = {k: g.sort_values("origin") for k, g in part.groupby("model")}
        meta = dict(market=market, scenario=scenario, horizon=1)
        for k, g in models.items():
            rows.append(dict(**meta, model=k, **metrics(g)))
        family = {"forward_delayed": "principal", "forward_recent": "fast"}.get(
            scenario, "nowcast"
        )
        for pair in PAIRS:
            tests.append(compare(models, pair, dict(**meta, family=family)))
        if scenario.startswith("forward"):
            for pair in [("M3", "M5"), ("M1", "M3"), ("M1", "M5")]:
                tests.append(compare(models, pair, dict(**meta, family="benchmark")))
    for market, part in paths.groupby("market"):
        for delayed, recent in [
            ("forward_delayed", "forward_recent"),
            ("primary_real", "short_text_lag"),
        ]:
            for model in ("M1S", "M3", "M5"):
                sides = {
                    arm: part.loc[
                        part.scenario.eq(arm) & part.model.eq(model)
                    ].sort_values("origin")
                    for arm in (delayed, recent)
                }
                meta = dict(
                    market=market,
                    scenario=model,
                    horizon=1,
                    family="direct" if delayed == "forward_delayed" else "nowcast",
                )
                tests.append(compare(sides, (delayed, recent), meta))
    table = pd.concat(
        [
            adjust([row for row in tests if row["family"] == key])
            for key in ("principal", "fast", "direct", "nowcast", "benchmark")
        ],
        ignore_index=True,
    )
    assert table.groupby("family").size().to_dict() == dict(
        principal=6, fast=6, direct=6, nowcast=24, benchmark=12
    )
    return pd.DataFrame(rows), table


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    paths, audit = generate()
    verify(paths)
    examples = audit.loc[
        audit.target.isin(["2005-05", "2008-10", "2015-03", "2020-04"])
    ].drop(columns=["target_mean_nominal", "target_min_nominal", "target_last_nominal"])
    examples.to_csv(OUT / "representative_dates.csv", index=False, lineterminator="\n")
    scores, tests = score(paths)
    coverage = paths.groupby(["market", "scenario", "model"], as_index=False).agg(
        n=("target", "size"),
        first_target=("target", "min"),
        last_target=("target", "max"),
        min_train=("train_n", "min"),
        max_train=("train_n", "max"),
        reused=("reused", "sum"),
    )
    for data, name in [
        (audit, "timing_audit"),
        (coverage, "matched_coverage"),
        (scores, "model_comparison"),
        (tests, "statistical_inference"),
        (
            tests.loc[
                tests.family.isin(["principal", "fast"])
                | (tests.family.eq("nowcast") & tests.extended.isin(MODELS))
            ],
            "incremental_sentiment",
        ),
        (
            tests.loc[tests.family.eq("direct") | tests.extended.eq("short_text_lag")],
            "direct_timing",
        ),
    ]:
        data.to_csv(
            OUT / f"{name}.csv", index=False, float_format="%.12g", lineterminator="\n"
        )
    paths.to_csv(
        OUT / "forecast_paths.csv.gz",
        index=False,
        float_format="%.14g",
        compression={"method": "gzip", "mtime": 0},
        lineterminator="\n",
    )


def verify(paths):
    for _, part in paths.groupby(["market", "scenario"]):
        assert not part.duplicated(["model", "origin"]).any()
        assert part.groupby("model").target.apply(tuple).nunique() == 1
        assert part.groupby("target").actual.nunique().eq(1).all()
        assert part.target.nunique() == 246
    assert paths.groupby(["market", "scenario", "origin"]).train_n.nunique().eq(1).all()
    assert paths.groupby(["market", "target"]).train_n.nunique().eq(2).all()
    for _, part in paths[paths.scenario.str.startswith("forward")].groupby(
        ["market", "target"]
    ):
        assert (
            part.train_n.nunique()
            == part.actual.nunique()
            == part.origin_price.nunique()
            == 1
        )
        for model in ("M0", "M1", "M2", "M4", "EOM"):
            assert part.loc[part.model.eq(model), "prediction"].nunique() == 1


if __name__ == "__main__":
    run()
