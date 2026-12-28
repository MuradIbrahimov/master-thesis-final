"""Estimation and test period of the main experiments."""

import numpy as np
import pandas as pd

TRAIN_END = pd.Timestamp("2019-12-31")
# The news experiments keep their earlier, stricter last training target.
NEWS_TRAIN_END = pd.Timestamp("2019-12-19")
TEST_START = pd.Timestamp("2020-01-01")
TEST_END = pd.Timestamp("2026-11-30")
# The first test ended on 26 October. Forecasts from 28 October were scored once, alone.
FRESH_START = pd.Timestamp("2026-10-28")
# Quotes from this day on have not been opened.
UNSEEN_START = pd.Timestamp("2026-12-01")
REFIT_YEARS = tuple(range(TEST_START.year, TEST_END.year + 1))


def label(forecast_date, target_end, last_target=TRAIN_END):
    """Return "train", "test" or "" for each row."""
    if last_target > TRAIN_END:
        raise ValueError("Training targets must end by 2019-12-31")
    forecast_date = pd.Series(pd.to_datetime(forecast_date)).reset_index(drop=True)
    target_end = pd.Series(pd.to_datetime(target_end)).reset_index(drop=True)
    return np.select(
        [
            target_end.le(last_target),
            forecast_date.ge(TEST_START) & target_end.le(TEST_END),
        ],
        ["train", "test"],
        default="",
    )


def fit_windows(known_on, forecast_from, split, yearly=False):
    """Yield (training mask, test mask) pairs."""
    known_on = pd.Series(pd.to_datetime(known_on)).reset_index(drop=True)
    forecast_from = pd.Series(pd.to_datetime(forecast_from)).reset_index(drop=True)
    split = pd.Series(split).reset_index(drop=True)
    train, test = split.eq("train"), split.eq("test")
    if not yearly:
        blocks = [(train, test)]
    else:
        blocks = []
        for year in REFIT_YEARS:
            held = test & forecast_from.dt.year.clip(lower=TEST_START.year).eq(year)
            if not held.any():
                continue
            first = pd.Timestamp(year=year, month=1, day=1)
            seen = train if year == TEST_START.year else split.ne("") & known_on.lt(first)
            blocks.append((seen, held))
    for seen, held in blocks:
        if not held.any():
            continue
        if known_on[seen].max() > forecast_from[held].min():
            raise ValueError("A training target is not known before the first forecast")
        yield seen.to_numpy(), held.to_numpy()
