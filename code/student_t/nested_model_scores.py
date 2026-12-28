"""Validation scores and probability changes for the models in nested_test_models.csv."""

from __future__ import annotations

import numpy as np
import pandas as pd

from oil_models import OUT, diagnostics, samples
from student_t_markov import delta, design, fit

MODELS = ("M1", "M3", "M4", "M5")


def main():
    estimates = pd.read_csv(OUT / "nested_test_models.csv")
    scores, changes = [], []
    for market in ("Brent", "WTI"):
        train, val, response, _, ztrain, zval = samples(market)
        y, yv = train[response].to_numpy(float), val[response].to_numpy(float)
        for model in MODELS:
            saved = estimates[estimates.market.eq(market) & estimates.model.eq(model + "-t")]
            theta = saved.estimate.to_numpy(float)
            x = design(ztrain["gpr"], ztrain["vix"], model)
            xv = design(zval["gpr"], zval["vix"], model)
            fitted = fit(y, x, model, theta, starts=1, maxiter=300)
            assert abs(fitted["llf"] - saved.llf.iloc[0]) < 1e-4
            row, _ = diagnostics(y, yv, x, xv, theta, model, 2 + np.exp(theta[-1]),
                                 market, model + "-t", val.date)
            scores.append(dict(market=market, model=model + "-t", llf=saved.llf.iloc[0],
                               bic=saved.bic.iloc[0], qlike=row["qlike"],
                               nll=row["negative_log_score"]))
            if model == "M5":
                for kind in ("gpr_entry", "vix_persistence"):
                    changes.append(dict(market=market, model=model + "-t", change=kind,
                                        **delta(theta, fitted["covariance"], x, model, kind)))
    scores, changes = pd.DataFrame(scores), pd.DataFrame(changes)
    scores.to_csv(OUT / "nested_test_scores.csv", index=False, float_format="%.12g")
    changes.to_csv(OUT / "nested_test_changes.csv", index=False, float_format="%.12g")
    print(scores.to_string(), changes.to_string(), sep="\n")


if __name__ == "__main__":
    main()
