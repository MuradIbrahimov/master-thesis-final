"""Simulation checks for the revised MS-GARCH model."""

import argparse
import json
from multiprocessing import Pool

import numpy as np
import pandas as pd

from fit_ms_garch import MARKETS
from model import simulate
from revised_fit import OUT, SEED, training
from revised_model import assess, fit

NULL_DRAWS = 499
FIRST_DRAWS = 200
RECOVERY_DRAWS = 200
TRUTH = {}


def share(truth):
    """Give each worker the true parameters, also where processes are spawned."""
    TRUTH.update(truth)


def best(y, x, restriction, seed, starts, warm=()):
    records = fit(y, x, True, restriction, seed, starts, warm, finalists=3)
    return next(r for r in records if r["valid"]), records


def null_draw(job):
    """No regimes in the data: how much does a second state still gain?"""
    market, index = job
    theta, x = TRUTH[market, "single"]
    seed = [SEED, 1, list(MARKETS).index(market), index]
    y, _ = simulate(x, theta, True, seed)
    single, _ = best(y, x, "single", seed + [1], 2, [theta])
    level, _ = best(y, x, "level", seed + [2], 30)
    row = dict(
        market=market, draw=index, level_gain=2 * (level["llf"] - single["llf"])
    )
    if index < FIRST_DRAWS:
        _, records = best(y, x, "free", seed + [3], 10)
        records += fit(y, x, True, "free", 0, 0, [level["theta"]])
        records.sort(key=lambda r: -r["llf"])
        fitted, _, _ = assess(y, x, "MG0", True, "free", records)
        row.update(
            free_gain=2 * (fitted["llf"] - single["llf"]),
            free_at_bound=fitted["at_bound"],
            free_mean_gap=abs(fitted["low_mean"] - fitted["high_mean"]),
        )
    return row


def recovery_draw(job):
    market, index = job
    theta, x = TRUTH[market, "level"]
    seed = [SEED, 2, list(MARKETS).index(market), index]
    y, _ = simulate(x, theta, True, seed)
    _, records = best(y, x, "level", seed + [1], 20, [theta])
    row, table, estimate = assess(y, x, "MG0", True, "level", records)
    return [
        dict(
            market=market,
            draw=index,
            at_bound=row["at_bound"],
            high_share=row["high_share"],
            truth=theta[[0, 1, 2, 3, 4, 5, 7, 10][i]],
            **p,
        )
        for i, p in enumerate(table)
    ]


def main(part):
    stored = json.loads((OUT / "estimates.json").read_text())
    observed = {}
    for market in MARKETS:
        y, x = training(market, "primary", "MG0")
        single, _ = best(y, x, "single", [SEED, 0], 20)
        level = np.array(stored[f"{market}|primary|MG0|T|level"])
        TRUTH[market, "single"] = np.array(single["theta"]), x
        TRUTH[market, "level"] = level, x
        row = pd.read_csv(OUT / "fits.csv").query(
            "market == @market and window == 'primary' and model == 'MG0-T'"
        ).set_index("restriction").llf
        observed[market] = {
            "single_llf": single["llf"],
            "level_gain": 2 * (row["level"] - single["llf"]),
            "free_gain": 2 * (row["free"] - single["llf"]),
        }
    options = dict(index=False, float_format="%.8g", lineterminator="\n")
    if part == "null":
        jobs = [(m, i) for i in range(NULL_DRAWS) for m in MARKETS]
        with Pool(initializer=share, initargs=(TRUTH,)) as pool:
            draws = pd.DataFrame(pool.imap(null_draw, jobs))
        draws.to_csv(OUT / "simulation_no_regimes.csv", **options)
        rows = []
        for market, d in draws.groupby("market"):
            free = d.dropna(subset=["free_gain"])
            seen = observed[market]
            rows.append(
                dict(
                    market=market,
                    **seen,
                    draws=len(d),
                    level_gain_95=d.level_gain.quantile(0.95),
                    level_p=(1 + d.level_gain.ge(seen["level_gain"]).sum())
                    / (1 + len(d)),
                    first_model_draws=len(free),
                    first_model_gain_95=free.free_gain.quantile(0.95),
                    first_model_p=(1 + free.free_gain.ge(seen["free_gain"]).sum())
                    / (1 + len(free)),
                    first_model_at_bound=free.free_at_bound.ne("").mean(),
                    first_model_high_persistence_at_bound=free.free_at_bound.str
                    .contains("high_garch_persistence").mean(),
                    first_model_median_mean_gap=free.free_mean_gap.median(),
                )
            )
        result = pd.DataFrame(rows)
        result.to_csv(OUT / "simulation_no_regimes_summary.csv", **options)
    else:
        jobs = [(m, i) for i in range(RECOVERY_DRAWS) for m in MARKETS]
        with Pool(initializer=share, initargs=(TRUTH,)) as pool:
            draws = pd.DataFrame(
                [r for rows in pool.imap(recovery_draw, jobs) for r in rows]
            )
        draws.to_csv(OUT / "simulation_recovery.csv", **options)
        draws["covered"] = (
            (draws.estimate - draws.truth).abs() <= 1.96 * draws.standard_error
        ).where(draws.standard_error.notna())
        result = (
            draws.groupby(["market", "parameter"], sort=False)
            .agg(
                truth=("truth", "first"),
                median=("estimate", "median"),
                q05=("estimate", lambda v: v.quantile(0.05)),
                q95=("estimate", lambda v: v.quantile(0.95)),
                coverage=("covered", "mean"),
                with_interval=("standard_error", lambda v: v.notna().mean()),
                at_bound=("at_bound", lambda v: v.ne("").mean()),
            )
            .reset_index()
        )
        result.to_csv(OUT / "simulation_recovery_summary.csv", **options)
    print(result.round(4).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("part", choices=("null", "recovery"))
    main(parser.parse_args().part)
