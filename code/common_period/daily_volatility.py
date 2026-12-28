"""One-step volatility models fitted once through 2019 and tested from 2020."""

import sys

import numpy as np
import pandas as pd

from inputs import NEW, use_new_inputs
from scoring import OUT, ROOT, compare, holm, save

sys.path[:0] = [str(ROOT / "code/baseline"), str(ROOT / "code/ms_garch"), str(ROOT / "code/distributions")]
import forecast_data
from brent_forecast import MODELS, forecast_block
from fit_ms_garch import FAMILIES, design, sample
from model import evaluate, unpack
from periods import REFIT_YEARS, TEST_END, TEST_START, TRAIN_END

use_new_inputs(forecast_data)
forecast_data.PROCESSED = NEW / "data/processed"
FILES = {
    "Brent": ("01_brent_complete_case.csv", "brent_return_pct"),
    "WTI": ("01_wti_robustness.csv", "wti_return_pct"),
}
STORED = {
    "Brent": (("tables/05_forecasts.csv", "test", MODELS),),
    "WTI": (("tables/06_wti_forecasts.csv", "wti_test", ("M1", "M3", "M4", "M5")),),
}
SUPPORTING = (("M1", "M5"), ("M4", "M5"), ("B1", "M5"))
SWITCHING = ("MG0-G", "MG0-T", "MG4-G", "MG4-T", "MG5-G", "MG5-T")


def load(market):
    name, column = FILES[market]
    data = pd.read_csv(NEW / "data/processed" / name, parse_dates=["date"])
    data = data.rename(columns={column: "brent_return_pct"})
    return data[data.date.le(TEST_END)].reset_index(drop=True)


def as_paths(forecasts, position):
    return forecasts.assign(
        position=forecasts.date.map(position),
        actual=forecasts.observed_squared_return_pct2,
        loss=forecasts.qlike,
    )


def pick(paths, model):
    return paths[paths.model.eq(model)]


def check_against_stored(market, forecasts):
    """The rerun must reproduce the test forecasts already in the thesis."""
    rows = []
    for name, period, models in STORED[market]:
        old = pd.read_csv(ROOT / "results" / name, parse_dates=["date"])
        old = old[old.period.eq(period)]
        for model in models:
            a = old[old.model.eq(model)].set_index("date").qlike
            b = pick(forecasts, model).set_index("date").qlike.loc[:a.index[-1]]
            if not a.index.equals(b.index):
                raise ValueError(f"{market} {model}: dates differ from the stored forecasts")
            rows.append(dict(market=market, model=model, n=len(a), stored_qlike=a.mean(),
                             rerun_qlike=b.mean(), largest_daily_gap=(a - b).abs().max()))
    return rows


def new_switching_rows(market, stored):
    """Run the stored MS-GARCH parameters over the days after the stored forecasts."""
    table = pd.read_csv(ROOT / "results/ms_garch/model_parameters.csv")
    table = table[table.market.eq(market) & table.window.eq("through2019")]
    parts = []
    for model in SWITCHING:
        spec, family = model.split("-")
        theta = table[table.model.eq(model)].estimate.to_numpy(float)
        data, train, scale = sample(market, "through2019")
        frame = data[data.date.ge(train.date.min())]
        y, x = frame[f"{market.lower()}_return_pct"].to_numpy(), design(frame, scale, spec)
        path = evaluate(y, x, theta, FAMILIES[family], keep=True)[2]
        mean, high = unpack(theta, x.shape[1])[0], path[:, 0]
        second = (1 - high) * (path[:, 2] + mean[0] ** 2) + high * (path[:, 3] + mean[1] ** 2)
        rows = pd.DataFrame(dict(date=frame.date, model=model, observed_return_pct=y,
                                 predicted_second_moment_pct2=second, qlike=np.log(second) + y**2 / second,
                                 negative_log_score=-path[:, 4]))
        old = stored[stored.model.eq(model)]
        again = rows[rows.date.isin(old.date)]
        if not np.allclose(again.qlike, old.qlike, atol=1e-5):
            raise ValueError(f"{market} {model}: the parameters do not give the stored forecasts")
        parts.append(rows[rows.date.gt(old.date.max())])
    return pd.concat(parts)


def switching_paths(market, position):
    paths = pd.read_csv(ROOT / "results/ms_garch/forecast_paths.csv", parse_dates=["date"])
    paths = paths[paths.market.eq(market) & paths.window.eq("through2019") & paths.period.eq("test")]
    paths = pd.concat([paths, new_switching_rows(market, paths)])
    paths = paths.assign(observed_squared_return_pct2=paths.observed_return_pct**2)
    return as_paths(paths, position)


def main():
    kept, main_rows, support, checks, parameters, attempts, yearly_rows = ([] for _ in range(7))
    for market in FILES:
        data = load(market)
        position = pd.Series(np.arange(len(data)), index=data.date)
        fit, test = data[data.date.le(TRAIN_END)], data[data.date.ge(TEST_START)]
        result = forecast_block(fit.reset_index(drop=True), test.reset_index(drop=True), "test")
        forecasts = result[0]
        checks += check_against_stored(market, forecasts)
        attempts.append(pd.DataFrame(result[2]).assign(market=market))
        parameters.append(pd.DataFrame(result[4]).assign(market=market))
        parameters.append(
            pd.DataFrame(result[1]).melt("predictor", ["mean", "sd"], "parameter", "estimate")
            .assign(market=market, model="scaling",
                    parameter=lambda d: d.predictor + "_" + d.parameter).drop(columns="predictor")
        )
        paths = as_paths(forecasts, position)
        kept.append(paths.assign(market=market, refit="once"))
        main_rows.append(compare(pick(paths, "B1-t"), pick(paths, "M5"), market=market,
                                 test="M5 against B1-t"))
        for left, right in SUPPORTING:
            support.append(compare(pick(paths, left), pick(paths, right), market=market,
                                   benchmark=left, extended=right))
        switching = switching_paths(market, position)
        for model in SWITCHING:
            support.append(compare(pick(paths, "B1-t"), pick(switching, model), market=market,
                                   benchmark="B1-t", extended=model))
        blocks = []
        for year in REFIT_YEARS:
            part = test[test.date.dt.year.eq(year)].reset_index(drop=True)
            before = data[data.date.dt.year.lt(year)].reset_index(drop=True)
            blocks.append(forecast_block(before, part, str(year), ("B1-t", "M5"))[0])
        yearly = as_paths(pd.concat(blocks, ignore_index=True), position)
        kept.append(yearly.assign(market=market, refit="every January"))
        yearly_rows.append(compare(pick(yearly, "B1-t"), pick(yearly, "M5"), market=market,
                                   test="M5 against B1-t", refit="every January"))
        print(market, "done", flush=True)
    columns = ["market", "refit", "model", "date", "position", "actual",
               "predicted_second_moment_pct2", "negative_log_score", "loss"]
    save(pd.concat(kept)[columns], "daily_volatility_paths")
    save(pd.DataFrame(main_rows), "daily_volatility_main")
    save(pd.DataFrame(yearly_rows), "daily_volatility_yearly")
    save(holm(support), "daily_volatility_supporting")
    save(pd.DataFrame(checks), "daily_volatility_check")
    save(pd.concat(parameters)[["market", "model", "parameter", "estimate"]],
         "daily_volatility_parameters")
    save(pd.concat(attempts), "daily_volatility_fit_attempts")
    scores = pd.concat(kept)
    save(scores.groupby(["market", "refit", "model"], as_index=False).agg(
        n=("loss", "size"), qlike=("loss", "mean"), nll=("negative_log_score", "mean")),
        "daily_volatility_scores")
    print(pd.DataFrame(checks).to_string(), OUT)


if __name__ == "__main__":
    main()
