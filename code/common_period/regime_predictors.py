"""OVX, connectedness and production as regime predictors, with one fit through 2019."""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from inputs import use_new_inputs
from scoring import ROOT, compare, holm, qlike, save

sys.path.insert(0, str(ROOT / "code/connectedness"))
import fit
from fit import BY_CASE, OILS, SEED, Layout, arrays, embed, fit_point, sample
from factor_summary import predict
from periods import label

use_new_inputs(fit)
# sample: (benchmark, extended model)
PAIRS = {"total": (("V", "VS"),), "ovx": (("V", "VO"), ("VO", "VOS")), "production": (("VO", "VOP"),)}


def fit_sample(job):
    oil, kind, name = job
    terms = dict(BY_CASE[name].specs)
    needed = {tag for pair in PAIRS[name] for tag in pair}
    frame = sample(oil, BY_CASE[name])
    # The target is the squared return on `date`.
    split = label(frame.date, frame.date)
    held = split == "test"
    fitted, paths, fits = [], {}, []
    for tag in (t for t in terms if t in needed):
        layout = Layout(kind, terms[tag], True)
        y, x, cuts, scale = arrays(frame[split == "train"], terms[tag])
        warm = [(old, embed(theta, before, layout)) for old, before, theta in fitted
                if set(before.terms) < set(layout.terms)]
        result = fit_point(layout, y, x, cuts, [SEED, *map(ord, oil + kind + tag)], warm, 4)
        best = result["best"]
        if best is None:
            raise RuntimeError(f"{job}: no valid fit for {tag}")
        theta = np.asarray(best["theta"])
        fitted.append((tag, layout, theta))
        path = predict(layout, frame, theta, scale)[0][held]
        paths[tag] = pd.DataFrame(dict(
            date=path.date, position=frame.native_row[held], actual=path.actual,
            loss=qlike(path.actual, path.second_moment)))
        fits.append(dict(market=oil, model=kind, sample=name, predictors=tag, train_n=len(y),
                         test_n=int(held.sum()), first_training=frame.date.iloc[0], ll=best["ll"],
                         boundary=best["boundary"], valid_starts=sum(a["valid"] for a in result["attempts"]),
                         test_qlike=paths[tag].loss.mean()))
    rows = [compare(paths[a], paths[b], market=oil, horizon=1, model=kind, sample=name,
                    test=f"{b} against {a}") for a, b in PAIRS[name]]
    print(job, flush=True)
    return rows, fits


def main():
    jobs = [(oil, kind, name) for name in PAIRS for kind in ("MS", "MG") for oil in OILS]
    with ProcessPoolExecutor(3) as pool:
        rows, fits = zip(*pool.map(fit_sample, jobs))
    save(holm([row for part in rows for row in part]), "regime_predictors_supporting")
    save(pd.DataFrame([row for part in fits for row in part]), "regime_predictors_fits")


if __name__ == "__main__":
    main()
