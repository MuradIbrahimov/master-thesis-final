"""Read the inputs that were extended to 30 November 2026."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from periods import TEST_END

NEW = ROOT / "data/common_period/inputs"


def new_gpr():
    return pd.read_csv(NEW / "data/raw/gpr_daily.csv", parse_dates=["date"])


def available_gpr():
    """As in code/sentiment/panel.py: the index of a day is known two days later."""
    raw = new_gpr()
    return pd.DataFrame(dict(gpr=raw.GPRD, gpr_source_date=raw.date,
                             gpr_available_utc=raw.date + pd.Timedelta(days=2)))


def use_new_inputs(*modules):
    """Point the data folders and end dates of older modules at the extended files."""
    for module in modules:
        for name in ("ROOT", "GDELT", "GDELT2", "P", "DATA", "LOCAL"):
            folder = getattr(module, name, None)
            if isinstance(folder, Path) and not folder.is_relative_to(NEW):
                setattr(module, name, NEW / folder.relative_to(ROOT))
        if hasattr(module, "END"):
            module.END = TEST_END
        if hasattr(module, "available_gpr"):
            module.available_gpr = available_gpr


def keep_old_rows(old, new, date, name, tolerance=1e-3):
    """Repeated fits differ in late digits, so stored rows stay and only later rows are added."""
    last = old[date].max()
    again = new[new[date].le(last)]
    if len(again) != len(old):
        raise ValueError(f"{name}: {len(again)} rows instead of {len(old)}")
    for column in old.select_dtypes("number"):
        gap = np.nanmax(np.abs(again[column].to_numpy(float) - old[column].to_numpy(float))
                        / (1 + np.abs(old[column].to_numpy(float))))
        if gap > tolerance:
            raise ValueError(f"{name}: {column} differs from the stored rows by {gap}")
    return pd.concat([old, new[new[date].gt(last)]], ignore_index=True)


def risk_series(archived):
    """The archived daily VIX, OVX and GPR of code/own_sentiment/news_forecast.py, continued."""
    observations = pd.read_csv(NEW / "data/data_update/processed/observations.csv", low_memory=False,
                               usecols=["variable", "observation_date", "value"], parse_dates=["observation_date"])
    result = {}
    for name, variable in (("vix", "vix"), ("ovx", "ovx"), ("gpr", "gpr_original")):
        rows = observations[observations.variable.eq(variable)].set_index("observation_date").value.dropna()
        old = archived[name]
        result[name] = pd.concat([old, rows[rows.index > old.index.max()].sort_index()])
    return result
