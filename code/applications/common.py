import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/applications"
LOCAL = ROOT / "data/applications"
P = ROOT / "data/data_update/processed"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(frame, name, local=False):
    dest = (LOCAL if local else OUT) / f"{name}.csv"
    temp = dest.with_suffix(".tmp")
    frame.to_csv(
        temp,
        index=False,
        lineterminator="\n",
        float_format="%.12g",
        date_format="%Y-%m-%d",
    )
    temp.replace(dest)


def read(name, folder=P, **kwargs):
    return pd.read_csv(folder / f"{name}.csv", low_memory=False, **kwargs)


def close(a, b, tol=1e-7):
    np.testing.assert_allclose(a, b, atol=tol, rtol=0, equal_nan=True)
