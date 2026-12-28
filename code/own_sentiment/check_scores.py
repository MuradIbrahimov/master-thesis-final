"""Draw the blind labelling sample and check the scores without any forecast."""

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportion_confint

from reports import DATA, ROOT

OUT = ROOT / "results/own_sentiment"
QUESTION = (
    "Imagine you own oil. Does this sentence alone sound positive, negative or "
    "neutral for the value of your oil? Pick neutral for plain facts and mixed news. "
    "Do not look up what happened later."
)
CLASSES = ["negative", "neutral", "positive"]
SAMPLE, SEED = 150, 22017
# The first author set is the main one. The Claude set comes from an AI annotator.
LABELS = ("author_first", "author_second", "claude")


def draw_sample(sentences):
    """Equal numbers from five-year periods, shuffled, with no model score."""
    period = (sentences.report.str[:4].astype(int) - 1997) // 5
    share = SAMPLE // period.nunique()
    chosen = sentences.groupby(period).sample(share, random_state=SEED)
    return chosen.sample(frac=1, random_state=SEED).reset_index(drop=True)


def write_sheet(sample, path):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font
    from openpyxl.worksheet.datavalidation import DataValidation

    book = Workbook()
    sheet = book.active
    sheet.title = "Labels"
    sheet.append(["No.", "Sentence", "Label"])
    for number, sentence in enumerate(sample.sentence, 1):
        sheet.append([number, sentence, None])
    choice = DataValidation(type="list", formula1=f'"{",".join(CLASSES)}"')
    sheet.add_data_validation(choice)
    choice.add(f"C2:C{len(sample) + 1}")
    for cell in sheet[1]:
        cell.font = Font(bold=True)
    for row in sheet.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    for column, width in zip("ABC", (6, 110, 14)):
        sheet.column_dimensions[column].width = width
    sheet.freeze_panes = "A2"
    guide = book.create_sheet("Instructions")
    guide["A1"] = QUESTION
    guide["A1"].alignment = Alignment(wrap_text=True, vertical="top")
    guide.column_dimensions["A"].width = 90
    book.save(path)


def agreement(label, predicted):
    table = pd.crosstab(
        pd.Categorical(label, CLASSES), pd.Categorical(predicted, CLASSES), dropna=False
    ).to_numpy()
    n, hits = table.sum(), np.diag(table)
    accuracy = hits.sum() / n
    chance = table.sum(0) @ table.sum(1) / n**2
    f1 = 2 * hits / np.maximum(table.sum(0) + table.sum(1), 1)
    low, high = proportion_confint(hits.sum(), n, method="wilson")
    return dict(
        n=n,
        agreement=accuracy,
        low95=low,
        high95=high,
        macro_f1=f1.mean(),
        kappa=(accuracy - chance) / (1 - chance),
        opposite_sign=table[0, 2] + table[2, 0],
        signed_labels=table[[0, 2]].sum(),
    )


def check_labels():
    """Compare each label set with the models and with the other label sets."""
    sample = draw_sample(pd.read_csv(DATA / "sentence_scores.csv"))
    labels = {}
    for name in LABELS:
        table = pd.read_csv(DATA / f"labels_{name}.csv")
        assert table.number.tolist() == list(range(1, SAMPLE + 1))
        assert table.label.isin(CLASSES).all()
        labels[name] = table.label
    models = dict(
        FinBERT=sample[["positive", "negative", "neutral"]].idxmax(axis=1),
        VADER=np.select(
            [sample.vader >= 0.05, sample.vader <= -0.05],
            ["positive", "negative"],
            "neutral",
        ),
    )
    rows = []
    for name, label in labels.items():
        majority = np.repeat(label.mode()[0], SAMPLE)
        for model, predicted in (models | dict(Majority=majority)).items():
            rows.append(dict(labels=name, compared=model) | agreement(label, predicted))
    for left, right in itertools.combinations(LABELS, 2):
        rows.append(
            dict(labels=left, compared=right) | agreement(labels[left], labels[right])
        )
    pd.DataFrame(rows).to_csv(
        OUT / "label_check.csv", index=False, float_format="%.6g", lineterminator="\n"
    )


def compare_with_gifuni():
    import sys

    sys.path.insert(0, str(ROOT / "code/monthly_sentiment"))
    from monthly_data import SOURCE, acquire, read_sources

    acquire(SOURCE)
    text = read_sources(SOURCE)[2]
    own = pd.read_csv(DATA / "monthly_scores.csv")
    # A report issued early in one month describes the month before.
    own.index = pd.PeriodIndex(own.report, freq="M") - 1
    joined = own[["finbert", "vader"]].join(text, rsuffix="_gifuni", how="inner").dropna()
    joined.columns = ["finbert", "vader", "gifuni_bert", "gifuni_vader"]
    rows = [
        dict(
            own=a,
            gifuni=b,
            n=len(joined),
            pearson=joined[a].corr(joined[b]),
            spearman=joined[a].rank().corr(joined[b].rank()),
        )
        for a in ("finbert", "vader")
        for b in ("gifuni_bert", "gifuni_vader")
    ]
    pd.DataFrame(rows).to_csv(
        OUT / "gifuni_check.csv", index=False, float_format="%.6g", lineterminator="\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sheet", type=Path, help="write the empty labelling sheet")
    parser.add_argument("--labels", action="store_true", help="compare the label sets")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.sheet:
        write_sheet(draw_sample(pd.read_csv(DATA / "sentences.csv")), args.sheet)
    elif args.labels:
        check_labels()
    else:
        compare_with_gifuni()
