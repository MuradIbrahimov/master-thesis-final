"""One-step forecasts from the revised MS-GARCH models."""

import json

import numpy as np
import pandas as pd

from fit_ms_garch import FAMILIES, MARKETS, design, sample
from forecast_data import block_means
from model import TERMS, evaluate, unpack
from revised_fit import OUT, SEED

FIRST = OUT.parent / "ms_garch"
PERIODS = {"validation": "primary", "test": "through2019"}
LOSSES = {"qlike": "qlike", "nll": "negative_log_score"}
DRAWS = 4000


def revised_path(market, period, spec, family, theta):
    data, train, scale = sample(market, PERIODS[period])
    frame = data.loc[data.date.ge(train.date.min())]
    if period == "validation":
        frame = frame.loc[frame.split.ne("test")]
    y = frame[f"{market.lower()}_return_pct"].to_numpy()
    x = design(frame, scale, spec)
    _, _, path = evaluate(y, x, theta, FAMILIES[family], keep=True)
    mean = unpack(theta, x.shape[1])[0]
    high = path[:, 0]
    second = (1 - high) * (path[:, 2] + mean[0] ** 2) + high * (
        path[:, 3] + mean[1] ** 2
    )
    return pd.DataFrame(
        dict(
            market=market,
            period=period,
            model=f"{spec}r-{family}",
            date=frame.date,
            observed_return_pct=y,
            predicted_high=high,
            predicted_second_moment_pct2=second,
            qlike=np.log(second) + y**2 / second,
            negative_log_score=-path[:, 4],
        )
    ).loc[frame.split.eq(period)]


def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    result = np.empty(len(p))
    result[order] = np.minimum(adjusted, 1)
    return result


def compare(wide, left, right, loss, block):
    diff = (wide[loss][left] - wide[loss][right]).to_numpy()
    draws = block_means(
        diff, np.ones(len(diff), bool), SEED + block, block=block, draws=DRAWS
    )
    point = diff.mean()
    low, high = np.quantile(draws, [0.025, 0.975])
    return dict(
        left=left,
        right=right,
        loss=loss,
        block=block,
        n=len(diff),
        left_minus_right=point,
        low95=2 * point - high,
        high95=2 * point - low,
        p=(1 + np.sum(np.abs(draws - draws.mean()) >= abs(point))) / (1 + DRAWS),
    )


def main():
    stored = json.loads((OUT / "estimates.json").read_text())
    paths = [
        revised_path(
            market,
            period,
            spec,
            family,
            np.array(stored[f"{market}|{window}|{spec}|{family}|level"]),
        )
        for period, window in PERIODS.items()
        for market in MARKETS
        for spec in TERMS
        for family in FAMILIES
    ]
    revised = pd.concat(paths)
    keep = list(revised.columns)
    first = pd.read_csv(FIRST / "forecast_paths.csv", parse_dates=["date"])
    first = first.loc[
        (first.window.eq("primary") & first.period.eq("validation"))
        | (first.window.eq("through2019") & first.period.eq("test"))
    ]
    single = pd.read_csv(FIRST / "benchmark_forecast_paths.csv", parse_dates=["date"])
    single = single.loc[single.model.isin(["B1", "B1-t"])]
    everything = pd.concat([revised, first[keep[:4] + keep[4:]], single[keep]])
    losses, tests = [], []
    for (period, market), part in everything.groupby(["period", "market"], sort=False):
        wide = part.pivot(
            index="date",
            columns="model",
            values=["observed_return_pct", *LOSSES.values()],
        )
        assert wide.notna().all().all()
        observed = wide["observed_return_pct"]
        assert np.allclose(observed.sub(observed.iloc[:, 0], axis=0), 0, atol=1e-7)
        wide = pd.concat({k: wide[v] for k, v in LOSSES.items()}, axis=1)
        means = {k: wide[k].mean() for k in LOSSES}
        losses.append(pd.DataFrame(means).assign(period=period, market=market))
        pairs = [("MG0r-T", "B1-t"), ("MG0r-T", "MG0-T")]
        pairs += [
            (f"{spec}r-{family}", f"{spec}-{family}")
            for spec in TERMS
            for family in FAMILIES
            if (spec, family) != ("MG0", "T")
        ]
        pairs += [
            (f"{spec}r-{family}", "B1-t" if family == "T" else "B1")
            for spec in TERMS
            for family in FAMILIES
            if (spec, family) != ("MG0", "T")
        ]
        pairs += [("MG4r-T", "MG0r-T"), ("MG5r-T", "MG4r-T")]
        for left, right in pairs:
            for loss in LOSSES:
                for block in (5, 10, 20):
                    tests.append(
                        dict(
                            period=period,
                            market=market,
                            **compare(wide, left, right, loss, block),
                        )
                    )
    tests = pd.DataFrame(tests)
    main_family = (
        tests.left.eq("MG0r-T")
        & tests.right.isin(["B1-t", "MG0-T"])
        & tests.loss.eq("qlike")
        & tests.block.eq(10)
    )
    assert main_family.sum() == 8
    tests["main"] = main_family
    tests.loc[main_family, "p_holm"] = holm(tests.loc[main_family, "p"])
    options = dict(index=False, float_format="%.10g", lineterminator="\n")
    revised.to_csv(OUT / "forecast_paths.csv", date_format="%Y-%m-%d", **options)
    losses = pd.concat(losses).rename_axis("model").reset_index()
    losses[["period", "market", "model", *LOSSES]].to_csv(
        OUT / "forecast_losses.csv", **options
    )
    tests.to_csv(OUT / "forecast_comparisons.csv", **options)
    print(tests.loc[main_family].round(4).to_string())


if __name__ == "__main__":
    main()
