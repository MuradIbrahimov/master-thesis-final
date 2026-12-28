"""Score the reports with the rules written without the labels and check them on the labels."""

import pandas as pd
from scipy.stats import binomtest

from check_scores import CLASSES, OUT, agreement, draw_sample
from oil_rules_blind import direction
from reports import DATA


def write_scores():
    text = pd.read_csv(DATA / "sentences.csv")
    text["direction"] = [direction(s) for s in text.sentence]
    text[["report", "number", "direction"]].to_csv(
        DATA / "sentence_directions_blind.csv", index=False, lineterminator="\n"
    )
    monthly = text.groupby(["report", "release"], as_index=False).agg(
        sentences=("direction", "size"), oil_direction=("direction", "mean")
    )
    monthly["oil_direction"] = monthly.oil_direction.where(monthly.sentences >= 5)
    monthly.to_csv(
        DATA / "monthly_directions_blind.csv", index=False, float_format="%.8f", lineterminator="\n"
    )


def check_labels():
    keys = ["report", "number"]
    scored = pd.read_csv(DATA / "sentence_scores.csv")
    for column, name in (("blind", "_blind"), ("first", "")):
        rules = pd.read_csv(DATA / f"sentence_directions{name}.csv")
        rules = rules.rename(columns={"direction": column})
        scored = scored.merge(rules, on=keys, validate="1:1")
    sample = draw_sample(scored)
    words = dict(zip((-1, 0, 1), CLASSES))
    methods = {
        "rules without labels": sample.blind.map(words),
        "first rules": sample["first"].map(words),
        "FinBERT": sample[["positive", "negative", "neutral"]].idxmax(axis=1),
    }
    rows = []
    for name in ("author_first", "author_second", "claude"):
        label = pd.read_csv(DATA / f"labels_{name}.csv").label
        right = {method: predicted == label for method, predicted in methods.items()}
        new, old = right["rules without labels"], right["FinBERT"]
        better, worse = (new & ~old).sum(), (old & ~new).sum()
        p = binomtest(better, better + worse).pvalue
        for method, predicted in methods.items():
            rows.append(
                dict(labels=name, method=method) | agreement(label, predicted)
                | dict(mcnemar_p_rules_against_finbert=p)
            )
    pd.DataFrame(rows).to_csv(
        OUT / "blind_labels.csv", index=False, float_format="%.6g", lineterminator="\n"
    )


if __name__ == "__main__":
    write_scores()
    check_labels()
