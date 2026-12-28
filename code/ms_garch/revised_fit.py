"""Fit the revised MS-GARCH models and the first version from 60 random starts."""

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "distributions"))
from fit_ms_garch import FAMILIES, MARKETS, WINDOWS, design, sample
from model import TERMS
from revised_model import RESTRICTIONS, assess, fit

OUT = Path(__file__).resolve().parents[2] / "results/ms_garch_revised"
SEED = 271226
STARTS = 60


def training(market, window, spec):
    _, train, scale = sample(market, window)
    return (
        train[f"{market.lower()}_return_pct"].to_numpy(),
        design(train, scale, spec),
    )


def stored_start(job):
    """The first version also starts from its published estimates."""
    market, window, spec, family, restriction = job
    if restriction != "free":
        return ()
    published = pd.read_csv(OUT.parent / "ms_garch/model_parameters.csv")
    return (
        published.loc[
            published.market.eq(market)
            & published.window.eq(window)
            & published.model.eq(f"{spec}-{family}"),
            "estimate",
        ].to_numpy(),
    )


def run(job):
    market, window, spec, family, restriction = job
    y, x = training(market, window, spec)
    student = FAMILIES[family]
    seed = [SEED, *(sorted(s).index(v) for s, v in zip(
        (MARKETS, WINDOWS, TERMS, FAMILIES, RESTRICTIONS), job))]
    records = fit(y, x, student, restriction, seed, STARTS, stored_start(job))
    return job, assess(y, x, spec, student, restriction, records)


def reliable(first, second):
    """Four conditions that a reliable fit must meet."""
    single = all(
        row["at_bound"] == ""
        and row["smallest_scaled_eigenvalue"] >= 0.01
        and row["starts_at_best"] >= 5
        and row["high_share_range_at_best"] < 0.01
        for row in (first, second)
    )
    return bool(single and abs(first["high_share"] - second["high_share"]) < 0.15)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [
        (market, window, spec, family, restriction)
        for restriction in RESTRICTIONS
        for window in WINDOWS
        for market in MARKETS
        for spec in TERMS
        for family in FAMILIES
        if window == "primary" or restriction == "level"
        or (restriction == "free" and window == "through2019")
    ]
    fits, parameters, thetas = [], [], {}
    with Pool() as pool:
        for job, (row, table, theta) in pool.imap_unordered(run, jobs):
            market, window, spec, family, restriction = job
            key = dict(
                market=market,
                window=window,
                model=f"{spec}-{family}",
                restriction=restriction,
            )
            fits.append({**key, **row})
            parameters += [{**key, **p} for p in table]
            if theta is not None:
                thetas["|".join(job)] = theta.tolist()
    order = ["restriction", "window", "market", "model"]
    fits = pd.DataFrame(fits).sort_values(order, ignore_index=True)
    index = fits.set_index(order)
    verdict = []
    for restriction in ("free", "level"):
        for market in MARKETS:
            for model in sorted(fits.model.unique()):
                a, b = (
                    index.loc[(restriction, w, market, model)]
                    for w in ("primary", "through2019")
                )
                verdict.append(
                    dict(
                        restriction=restriction,
                        market=market,
                        model=model,
                        reliable=reliable(a, b),
                        bound_2015=a.at_bound,
                        bound_2019=b.at_bound,
                        eigenvalue_2015=a.smallest_scaled_eigenvalue,
                        eigenvalue_2019=b.smallest_scaled_eigenvalue,
                        starts_2015=a.starts_at_best,
                        starts_2019=b.starts_at_best,
                        high_share_2015=a.high_share,
                        high_share_2019=b.high_share,
                    )
                )
    options = dict(index=False, float_format="%.10g", lineterminator="\n")
    fits.to_csv(OUT / "fits.csv", **options)
    pd.DataFrame(parameters).sort_values(order, kind="stable").to_csv(
        OUT / "parameters.csv", **options
    )
    pd.DataFrame(verdict).to_csv(OUT / "reliability.csv", **options)
    (OUT / "estimates.json").write_text(
        json.dumps(dict(sorted(thetas.items())), indent=1) + "\n"
    )
    print(pd.DataFrame(verdict).round(3).to_string())


if __name__ == "__main__":
    main()
