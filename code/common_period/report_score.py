"""Does the tone of EIA oil reports add to the latest price and volatility?"""

import sys

import numpy as np
import pandas as pd

from inputs import use_new_inputs
from scoring import REPORT_BLOCK, ROOT, compare, holm, qlike, save, squared

sys.path.insert(0, str(ROOT / "code/own_sentiment"))
import forecast as F
from periods import fit_windows, label
from reports import DATA

use_new_inputs(F)
SCORES = ("finbert", "direction")
LOSS = {"price": squared, "volatility": qlike}


def load(market):
    reports = pd.read_csv(DATA / "monthly_scores.csv", parse_dates=["release"])
    rules = pd.read_csv(DATA / "monthly_directions_blind.csv")
    rules = rules.rename(columns={"oil_direction": "direction"})[["report", "direction"]]
    reports = reports.merge(rules, on="report", validate="one_to_one")
    return F.build_panel(F.read_quotes(market), reports)


def forecasts(panel, kind, score, yearly=False):
    """Fit the control and the extended model on the same rows."""
    controls = F.CONTROLS[kind]
    panel = panel.dropna(subset=[*controls, score, kind, "target_end"]).reset_index(drop=True)
    split = label(panel.release, panel.target_end)
    outputs = []
    for seen, held in fit_windows(panel.target_end, panel.release, split, yearly):
        train, test = panel[seen], panel[held]
        rows = dict(date=test.release, position=test.index, actual=test[kind],
                    target_end=test.target_end, train_n=len(train),
                    last_training_target=train.target_end.max())
        for name, terms in (("control", controls), ("extended", (*controls, score))):
            rows[name] = [F.predict(train, row, kind, terms) for _, row in test.iterrows()]
        rows["naive"] = np.zeros(len(test)) if kind == "price" else test.var20
        outputs.append(pd.DataFrame(rows))
    return pd.concat(outputs, ignore_index=True)


def scored(paths, kind, model):
    return paths.assign(loss=LOSS[kind](paths.actual, paths[model]))


def main():
    main_rows, yearly_rows, support, kept, coefficients = [], [], [], [], []
    for market in F.SERIES:
        panel = load(market)
        for kind in ("price", "volatility"):
            for score in SCORES:
                meta = dict(market=market, target=kind, score=score)
                paths = forecasts(panel, kind, score)
                kept.append(paths.assign(refit="once", **meta))
                result = compare(scored(paths, kind, "control"), scored(paths, kind, "extended"),
                                 REPORT_BLOCK, market=market, test=f"{kind}: {score} score")
                if kind == "price" and score == "finbert":
                    main_rows.append(result)
                    yearly = forecasts(panel, kind, score, yearly=True)
                    kept.append(yearly.assign(refit="every January", **meta))
                    yearly_rows.append(compare(
                        scored(yearly, kind, "control"), scored(yearly, kind, "extended"),
                        REPORT_BLOCK, market=market, test=f"{kind}: {score} score",
                        refit="every January"))
                    support.append(compare(scored(paths, kind, "naive"),
                                           scored(paths, kind, "extended"), REPORT_BLOCK,
                                           market=market, test="price: full model against no change"))
                else:
                    support.append(result)
                terms = [*F.CONTROLS[kind], score]
                train = panel.dropna(subset=[*terms, kind, "target_end"])
                train = train[label(train.release, train.target_end) == "train"]
                y = train[kind] if kind == "price" else np.log(train[kind].clip(lower=F.FLOOR))
                beta = np.linalg.lstsq(np.c_[np.ones(len(train)), train[terms]], y, rcond=None)[0]
                coefficients += [meta | dict(term=t, estimate=b)
                                 for t, b in zip(["intercept", *terms], beta)]
    save(pd.DataFrame(main_rows), "report_score_main")
    save(pd.DataFrame(yearly_rows), "report_score_yearly")
    save(holm(support), "report_score_supporting")
    save(pd.concat(kept), "report_score_paths")
    save(pd.DataFrame(coefficients), "report_score_parameters")
    print(pd.DataFrame(main_rows + yearly_rows).to_string(), holm(support).to_string(), sep="\n")


if __name__ == "__main__":
    main()
