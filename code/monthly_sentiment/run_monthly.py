"""Reproduce the monthly oil-market sentiment experiment."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from monthly_data import (
    BRENT_START,
    END,
    FIRST,
    HORIZONS,
    MARKETS,
    OUT,
    SOURCE,
    acquire,
    manifest,
    native_monthly,
    read_sources,
    release,
    save,
)
from monthly_models import (
    BASE,
    SPECS,
    Tone,
    ar_mean,
    bvar_mean,
    design_for,
    feature_panel,
    forward_regime,
    principal_component,
    ridge,
    tree,
    tune_tree,
)
from monthly_scores import summarize


def reconstruct(text, static, tome):
    full, _, share = principal_component(text, tome.reference)
    spreadsheet = pd.concat([full, static.rename("static")], axis=1)
    diagnostic = [
        dict(check="Figure3_source_PC1_variance_share", value=share),
        dict(
            check="Figure3_source_PC1_static_TOSI_xlsx_correlation",
            value=spreadsheet.corr().iloc[0, 1],
        ),
    ]
    result = []
    for month in tome.dated.index[59:]:
        stamp = release(month, "text")
        series, direction, fraction = tome.at(stamp)
        assert series.index[-1] == month
        result.append(
            dict(
                month=month,
                pca_training_n=len(series),
                recursive_tosi=series.tosi.iloc[-1],
                weight_bert=direction[0],
                weight_vader=direction[1],
                explained_fraction=fraction,
            )
        )
    coverage = text.assign(
        availability_utc=release(text.index, "text"),
        table5_component=text.index.isin(tome.dated.index),
        workbook_tosi=static,
    )
    return coverage.join(
        pd.DataFrame(result).set_index("month")
    ).reset_index(), diagnostic


def run_market(price, macro, tome, market, scenario, horizons, rounds=None):
    price = price.dropna()
    if market == "Brent":
        price = price.loc[BRENT_START:]
    expected = pd.period_range(price.index[0], price.index[-1], freq="M")
    assert price.index.equals(expected) and price.gt(0).all()
    prior, projected, states = forward_regime(price, market, scenario)
    panel = feature_panel(price, macro, prior, market)
    tune_rows = []
    if scenario == "primary_real":
        rounds, fit = tune_tree(panel, tome)
        tune_rows = [
            dict(market=market, rounds=k, rolling_training_mspe=v, selected=k == rounds)
            for k, v in fit.items()
        ]
    forecasts = forecast(panel, projected, tome, market, scenario, horizons, rounds)
    return forecasts, states, tune_rows, panel, projected


def forecast(panel, projected, tome, market, scenario, horizons, rounds=None):
    rows = []
    for h in horizons:
        for origin in pd.period_range(FIRST, END - h, freq="M"):
            train, current, text_month = design_for(
                panel, tome, origin, h, scenario == "short_text_lag"
            )
            anchor = current.price.iloc[0]
            predictions = {
                "M0": anchor,
                "M1": anchor + ar_mean(train, current),
                "MS_mean": projected[h].loc[origin],
            }
            specs = (
                SPECS
                if h == 1 and scenario == "primary_real"
                else {k: v for k, v in SPECS.items() if "_" not in k}
            )
            predictions.update(
                {k: anchor + ridge(train, current, terms) for k, terms in specs.items()}
            )
            if h == 1 and scenario == "primary_real":
                predictions.update(
                    XGB_M2=anchor + tree(train, current, BASE, rounds),
                    XGB_M5=anchor + tree(train, current, SPECS["M5"], rounds),
                    BVAR=bvar_mean(panel, origin),
                )
            for name, value in predictions.items():
                assert np.isfinite(value)
                rows.append(
                    dict(
                        market=market,
                        scenario=scenario,
                        horizon=h,
                        model=name,
                        origin=str(origin),
                        cutoff_utc=release(origin, "price"),
                        target=str(origin + h),
                        latest_training_target=str(train.index[-1] + h),
                        train_n=len(train),
                        text_reference=str(text_month),
                        macro_reference=str(origin - 2),
                        prior_high=current.prior_high.iloc[0],
                        origin_price=anchor,
                        actual=panel.price.loc[origin + h],
                        prediction=value,
                    )
                )
    return rows


def run(folder):
    acquire(folder)
    prices, macro, text, static, original, metadata, checks = read_sources(folder)
    manifest(folder, metadata)
    tome = Tone(text)
    reconstruction, diagnostics = reconstruct(text, static, tome)
    save(reconstruction, "sentiment_reconstruction")
    save(pd.DataFrame([*checks, *diagnostics]), "source_checks")
    save(pd.DataFrame(original), "gifuni_saved_mspe_ratios")
    outcomes, regime_rows, tunes, coverage, state_plot = ([] for _ in range(5))
    for market in MARKETS:
        nominal_price, nominal_counts = native_monthly(market)
        for scenario, price, horizons in (
            ("primary_real", prices[market], HORIZONS),
            ("nominal_monthly", nominal_price, (1,)),
        ):
            forecasts, states, tune, panel, projected = run_market(
                price, macro, tome, market, scenario, horizons
            )
            outcomes.extend(forecasts)
            regime_rows.extend(states)
            tunes.extend(tune)
            if scenario == "primary_real":
                outcomes.extend(
                    forecast(panel, projected, tome, market, "short_text_lag", (1,))
                )
                state_plot.extend(
                    dict(
                        market=market,
                        month=str(month),
                        real_price=row.price,
                        prior_high=row.prior_high,
                    )
                    for month, row in panel.iterrows()
                )
            coverage.append(
                dict(
                    market=market,
                    scenario=scenario,
                    source_start=str(price.index[0]),
                    usable_start=str(panel.price.first_valid_index()),
                    last_quote=str(price.index[-1]),
                    usable_quote_months=panel.price.count(),
                    raw_min_quotes_per_month=nominal_counts.min()
                    if scenario == "nominal_monthly"
                    else np.nan,
                )
            )
            if scenario == "primary_real":
                coverage.append({**coverage[-1], "scenario": "short_text_lag"})
            print(market, scenario, len(forecasts), flush=True)
    forecast_paths = pd.DataFrame(outcomes)
    for (_, scenario, h), group in forecast_paths.groupby(
        ["market", "scenario", "horizon"]
    ):
        counts = group.groupby("model").size()
        assert counts.nunique() == 1 and counts.iloc[0] == 247 - h
        assert not group.duplicated(["model", "origin"]).any()
    result = summarize(forecast_paths)
    for data, name in zip(
        result,
        (
            "model_comparison",
            "primary_comparisons",
            "exploratory_comparisons",
            "robustness",
            "test_diagnostics",
        ),
    ):
        save(data, name)
    assert len(result[1]) == 6 and len(result[2]) == 40
    labels = forecast_paths.loc[forecast_paths.model.eq("M0")]
    match = labels.groupby(["market", "scenario", "horizon"], as_index=False).agg(
        matched_n=("target", "size"),
        first_origin=("origin", "min"),
        last_origin=("origin", "max"),
        first_target=("target", "min"),
        last_target=("target", "max"),
        first_training_n=("train_n", "min"),
        last_training_n=("train_n", "max"),
    )
    save(
        match.merge(pd.DataFrame(coverage), on=["market", "scenario"], how="left"),
        "sample_coverage",
    )
    save(pd.DataFrame(regime_rows), "regime_diagnostics")
    save(pd.DataFrame(tunes), "xgboost_training_selection")
    save(pd.DataFrame(state_plot), "monthly_price_and_regime")
    forecast_paths.to_csv(
        OUT / "forecast_paths.csv.gz",
        index=False,
        float_format="%.12g",
        lineterminator="\n",
        compression={"method": "gzip", "mtime": 0},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=SOURCE)
    run(parser.parse_args().source_dir)
