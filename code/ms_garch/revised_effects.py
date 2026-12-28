"""VIX and GPR effects, and the dates of the states, in the revised models."""

import json

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import chi2

from fit_ms_garch import FAMILIES, MARKETS, design, sample
from model import TERMS, evaluate
from revised_fit import OUT
from revised_model import observed_information, tying

WINDOWS = ("primary", "through2019")


def effects(x, theta, covariance, terms):
    """Change in a probability from the 10th to the 90th percentile."""
    k = x.shape[1]
    for column, term in enumerate(terms, start=1):
        at = np.tile(np.median(x, axis=0), (2, 1))
        at[:, column] = np.quantile(x[:, column], [0.1, 0.9])
        for state, name in enumerate(("entry", "persistence")):
            band = slice(state * k, (state + 1) * k)
            p = expit(at @ theta[band])
            slope = (p * (1 - p))[:, None] * at
            gradient = slope[1] - slope[0]
            error = np.sqrt(gradient @ covariance[band, band] @ gradient)
            change = p[1] - p[0]
            yield dict(
                predictor=term,
                effect=name,
                at_p10=100 * p[0],
                at_p90=100 * p[1],
                change_pp=100 * change,
                low95=100 * (change - 1.96 * error),
                high95=100 * (change + 1.96 * error),
            )


def main():
    stored = json.loads((OUT / "estimates.json").read_text())
    verdict = pd.read_csv(OUT / "reliability.csv").query("restriction == 'level'")
    reliable = verdict.set_index(["market", "model"]).reliable
    fits = pd.read_csv(OUT / "fits.csv").query("restriction == 'level'")
    llf = fits.set_index(["window", "market", "model"]).llf
    rows, tests, spells = [], [], []
    for window in WINDOWS:
        for market in MARKETS:
            _, train, scale = sample(market, window)
            y = train[f"{market.lower()}_return_pct"].to_numpy()
            for family, student in FAMILIES.items():
                for small, large in (("MG0", "MG4"), ("MG4", "MG5")):
                    gain = 2 * (
                        llf[window, market, f"{large}-{family}"]
                        - llf[window, market, f"{small}-{family}"]
                    )
                    tests.append(
                        dict(
                            window=window,
                            market=market,
                            family=family,
                            added="VIX" if large == "MG4" else "GPR",
                            likelihood_ratio=gain,
                            p_chi2_2df=chi2.sf(gain, 2),
                            both_reliable=bool(
                                reliable[market, f"{small}-{family}"]
                                and reliable[market, f"{large}-{family}"]
                            ),
                        )
                    )
                for spec in TERMS:
                    model = f"{spec}-{family}"
                    if not reliable[market, model]:
                        continue
                    theta = np.array(stored[f"{market}|{window}|{spec}|{family}|level"])
                    x = design(train, scale, spec)
                    key = dict(window=window, market=market, model=f"{spec}r-{family}")
                    matrix, _ = tying(x.shape[1], student, "level")
                    information = (
                        matrix.T @ observed_information(y, x, theta, student) @ matrix
                    )
                    covariance = matrix @ np.linalg.inv(information) @ matrix.T
                    rows += [
                        {**key, **e}
                        for e in effects(x, theta, covariance, TERMS[spec])
                    ]
                    _, _, path = evaluate(y, x, theta, student, keep=True)
                    high = path[:, 1] > 0.5
                    change = np.flatnonzero(np.diff(high)) + 1
                    edges = np.r_[0, change, len(high)]
                    spells += [
                        dict(
                            **key,
                            state="high" if high[a] else "low",
                            first=train.date.iloc[a].date(),
                            last=train.date.iloc[b - 1].date(),
                            observations=b - a,
                        )
                        for a, b in zip(edges[:-1], edges[1:])
                    ]
    options = dict(index=False, float_format="%.8g", lineterminator="\n")
    pd.DataFrame(rows).to_csv(OUT / "transition_effects.csv", **options)
    pd.DataFrame(tests).to_csv(OUT / "nested_tests.csv", **options)
    pd.DataFrame(spells).to_csv(OUT / "state_spells.csv", **options)
    print(pd.DataFrame(rows).round(2).to_string())
    print(pd.DataFrame(tests).round(4).to_string())


if __name__ == "__main__":
    main()
