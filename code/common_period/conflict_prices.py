"""Does conflict news add to daily price forecasts? Settings are those of code/price_prediction."""

import sys

import numpy as np
import pandas as pd

from conflict_news import load_news
from inputs import use_new_inputs
from scoring import ROOT, compare, holm, save, squared

sys.path.insert(0, str(ROOT / "code/price_prediction"))
from oil_states import load_states
from panel import HORIZONS, MARKETS, START, load_oil
from periods import NEWS_TRAIN_END, fit_windows, label
import price_design
from price_design import PREDICTORS, join_inputs, native_targets
from price_models import benchmarks, fit, learners, ms_garch_projection, names

use_new_inputs(price_design)
SUPPORTING = {
    "tone": ("P4I", "P4"),
    "regime probability": ("P2V", "P2"),
    "full model against random walk": (None, "P5"),
}


def states_and_means(raw, market):
    """Oil-only inputs with every parameter fitted through the last training target."""
    states = load_states(market)[0].rename(columns={"latest_oil_date": "forecast_date"})
    change = (raw.price - raw.previous_price).to_numpy()
    training = change[raw.date.le(NEWS_TRAIN_END)]
    result = fit(training, np.ones((len(training), 1)), "MG0", False, 161129, n_starts=8)
    best = result["best"]
    if best is None:
        raise RuntimeError(f"{market}: no valid MS-GARCH fit on dollar changes")
    projection = pd.DataFrame(ms_garch_projection(change, np.array(best["theta"])))
    projection["forecast_date"] = raw.date
    parameters = [dict(market=market, parameter=k, estimate=v, boundary=best["boundary"],
                       valid_starts=result["valid_count"])
                  for k, v in zip(names(1, (), False), best["theta"])]
    return states.merge(projection, on="forecast_date", validate="one_to_one"), parameters


def main():
    news = load_news()
    kept, support, parameters = [], [], []
    for market in MARKETS:
        raw = load_oil(market)
        inputs, fitted = states_and_means(raw, market)
        parameters += fitted
        for h in HORIZONS:
            panel = native_targets(raw, h).loc[lambda d: d.forecast_date.ge(START)]
            panel = join_inputs(panel, market, news, inputs, NEWS_TRAIN_END)
            ready = panel[[*PREDICTORS, f"ms_price_change_{h}", "actual_change"]].notna().all(axis=1)
            split = label(panel.forecast_date, panel.target_date, NEWS_TRAIN_END)
            rows = panel[ready.to_numpy() & (split != "")].reset_index(drop=True)
            split = label(rows.forecast_date, rows.target_date, NEWS_TRAIN_END)
            [(seen, held)] = fit_windows(rows.label_available_utc, rows.cutoff_utc, split)
            train, test = rows[seen], rows[held]
            predictions = benchmarks(train, test, h) | learners(train, test)
            paths = pd.concat([
                pd.DataFrame(dict(
                    market=market, horizon=h, model=model, group=group, date=test.forecast_date,
                    position=test.native_row, target_end=test.target_date,
                    actual=test.actual_change, prediction=change, train_n=len(train),
                    last_training_target=train.target_date.max(),
                    loss=squared(test.actual_change, change),
                    absolute_error=np.abs(test.actual_change - change)))
                for (model, group), change in predictions.items()
            ])
            kept.append(paths)
            walk = paths[paths.model.eq("Random walk")]
            for model in ("Ridge", "XGBoost"):
                for name, (left, right) in SUPPORTING.items():
                    group = {g: paths[paths.model.eq(model) & paths.group.eq(g)]
                             for g in (left, right) if g}
                    base = group.get(left, walk)
                    support.append(compare(base, group[right], market=market, horizon=h,
                                           model=model, test=name) | dict(
                        mae_difference=group[right].absolute_error.mean() - base.absolute_error.mean()))
            print(market, h, len(train), len(test), flush=True)
    paths = pd.concat(kept)
    paths.to_csv(ROOT / "results/common_period/conflict_prices_paths.csv.gz", index=False,
                 float_format="%.8g", compression={"method": "gzip", "mtime": 0})
    scores = paths.groupby(["market", "horizon", "model", "group"], as_index=False).agg(
        n=("loss", "size"), mspe=("loss", "mean"), mae=("absolute_error", "mean"))
    save(scores, "conflict_prices_scores")
    save(holm(support), "conflict_prices_supporting")
    save(pd.DataFrame(parameters), "conflict_prices_ms_garch_parameters")
    print(holm(support).to_string())


if __name__ == "__main__":
    main()
