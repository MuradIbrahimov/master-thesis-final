"""Does conflict news add to volatility forecasts? Settings are those of code/sentiment."""

import sys

import numpy as np
import pandas as pd

from inputs import NEW, use_new_inputs
from scoring import ROOT, compare, holm, qlike, save

sys.path.insert(0, str(ROOT / "code/sentiment"))
import panel as news_panel
from estimators import benchmark_forecasts, learners, train_design
from oil_states import load_states
from panel import GROUPS, HORIZONS, MARKETS, PREDICTORS, assemble, load_oil
from periods import NEWS_TRAIN_END, fit_windows, label

use_new_inputs(news_panel)
LEARNERS = ("Ridge", "XGBoost")
SUPPORTING = {
    "intensity": ("S1", "S2"),
    "tone": ("S2", "S3"),
    "regime probability": ("S3", "S4"),
    "interaction": ("S4", "S5"),
}


def load_news():
    return pd.read_csv(
        NEW / "results/sentiment/sentiment_features.csv",
        parse_dates=["news_day", "news_available_utc", "latest_file_timestamp_utc"],
    )


def build(market, news):
    """The oil-only regime and GARCH models are fitted through the last training target."""
    states, parameters = load_states(market)
    return assemble(market, load_oil(market), news, states, NEWS_TRAIN_END), parameters


def eligible(panel, h):
    fields = [*PREDICTORS, "ewma", "garch_next_variance", f"target_{h}"]
    complete = panel[fields].replace([np.inf, -np.inf], np.nan).notna().all(axis=1)
    split = label(panel.forecast_date, panel[f"end_{h}"], NEWS_TRAIN_END)
    rows = panel[complete.to_numpy() & (split != "")].reset_index(drop=True)
    return rows.assign(split=label(rows.forecast_date, rows[f"end_{h}"], NEWS_TRAIN_END))


def outside_share(rows, terms):
    """Share of test values beyond the training range, before clipping."""
    training = rows.split.eq("train").to_numpy()
    values = rows[list(terms)].to_numpy(float)
    _, low, high, _, _ = train_design(values, training)
    held = np.arcsinh(values[~training])
    return ((held < low) | (held > high)).mean(axis=0)


def as_paths(rows, h, prediction):
    return pd.DataFrame(dict(
        date=rows.forecast_date, position=rows.native_row, target_end=rows[f"end_{h}"],
        actual=rows[f"target_{h}"], prediction=prediction,
        loss=qlike(rows[f"target_{h}"], prediction),
    ))


def run_groups(rows, h, groups, yearly=False):
    parts = []
    for seen, held in fit_windows(rows[f"matures_{h}"], rows.cutoff_utc, rows.split, yearly):
        for group in groups:
            predictions, details = learners(rows, seen, h, GROUPS[group])
            for model, values in predictions.items():
                parts.append(as_paths(rows[held], h, values[held]).assign(
                    model=model, group=group, train_n=int(seen.sum()),
                    last_training_target=rows.loc[seen, f"end_{h}"].max()))
    return pd.concat(parts, ignore_index=True), details


def pick(paths, model, group):
    return paths[paths.model.eq(model) & paths.group.eq(group)]


def main():
    news = load_news()
    kept, main_rows, yearly_rows, support, clipped = ([] for _ in range(5))
    for market in MARKETS:
        panel, parameters = build(market, news)
        for h in HORIZONS:
            rows = eligible(panel, h)
            paths, _ = run_groups(rows, h, GROUPS)
            held = rows.split.eq("test").to_numpy()
            benchmarks = pd.concat([
                as_paths(rows[held], h, np.asarray(values)[held]).assign(model=name, group="benchmark")
                for name, values in benchmark_forecasts(rows, ~held, h, parameters).items()
            ])
            kept.append(pd.concat([paths, benchmarks]).assign(market=market, horizon=h, refit="once"))
            clipped += [dict(market=market, horizon=h, predictor=t, share_outside=s)
                        for t, s in zip(GROUPS["S3"], outside_share(rows, GROUPS["S3"]))]
            for model in LEARNERS:
                for name, (left, right) in SUPPORTING.items():
                    meta = dict(market=market, horizon=h, model=model, test=name)
                    result = compare(pick(paths, model, left), pick(paths, model, right), **meta)
                    if name == "tone" and h == 5 and model == "Ridge":
                        main_rows.append(result)
                    else:
                        support.append(result)
            if h == 5:
                yearly, _ = run_groups(rows, h, ("S2", "S3"), yearly=True)
                kept.append(yearly.assign(market=market, horizon=h, refit="every January"))
                yearly_rows.append(compare(
                    pick(yearly, "Ridge", "S2"), pick(yearly, "Ridge", "S3"), market=market,
                    horizon=h, model="Ridge", test="tone", refit="every January"))
            print(market, h, rows.split.value_counts().to_dict(), flush=True)
    paths = pd.concat(kept)
    paths.to_csv(ROOT / "results/common_period/conflict_news_paths.csv.gz", index=False,
                 float_format="%.8g", compression={"method": "gzip", "mtime": 0})
    save(paths.groupby(["market", "horizon", "refit", "model", "group"], as_index=False).agg(
        n=("loss", "size"), qlike=("loss", "mean")), "conflict_news_scores")
    save(pd.DataFrame(main_rows), "conflict_news_main")
    save(pd.DataFrame(yearly_rows), "conflict_news_yearly")
    save(holm(support), "conflict_news_supporting")
    save(pd.DataFrame(clipped), "conflict_news_outside_training_range")
    print(pd.DataFrame(main_rows + yearly_rows).to_string(), holm(support).to_string(), sep="\n")


if __name__ == "__main__":
    main()
