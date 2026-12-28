"""Download the replication inputs and check their dates."""

import hashlib
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/monthly_sentiment"
REVISION = "f08eedd471910633d9333b4f67879f94570138c8"
URL = f"https://raw.githubusercontent.com/gifuniluigi/ijof-wom_esui/{REVISION}/"
SOURCE = Path(tempfile.gettempdir()) / "thesis-gifuni-pinned-inputs"
TABLE5 = "tables/Table5/PanelA_mspe/TOSI"
MAT = f"{TABLE5}/functions"
FIG = "figures/Results"
WORKBOOKS = ("TOSI", "Oil_Variables", "OPU_uncertainty", "VIX_uncertainty", "GECON")
FILES = (
    "README.md",
    *(f"data/{book}.xlsx" for book in WORKBOOKS),
    f"{TABLE5}/Get_Table5_TOSI.m",
    f"{MAT}/PCA.m",
    f"{MAT}/standardize.m",
    f"{MAT}/Data.mat",
    f"{MAT}/BertFtTr.mat",
    f"{MAT}/VaderFtTr.mat",
    "figures/Figure3.m",
    f"{FIG}/BertFtTr.mat",
    f"{FIG}/VaderFtTr.mat",
    f"{FIG}/msfeTOSI.mat",
)
MARKETS = ("Brent", "WTI")
HORIZONS = (1, 3, 6)
FIRST = pd.Period("2000-12", "M")
SEED_END = pd.Period("1994-12", "M")
TRAIN_START = SEED_END + 1
BRENT_START = pd.Period("1987-06", "M")
END = pd.Period("2021-06", "M")
PRICE_FILES = dict(Brent="DCOILBRENTEU", WTI="DCOILWTICO")


def save(data, name):
    OUT.mkdir(parents=True, exist_ok=True)
    data.to_csv(
        OUT / f"{name}.csv", index=False, float_format="%.12g", lineterminator="\n"
    )


def acquire(folder):
    for path in FILES:
        destination = folder / path
        if destination.is_file():
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL + path, timeout=60) as response:
            body = response.read()
        temporary = destination.with_suffix(".tmp")
        temporary.write_bytes(body)
        temporary.replace(destination)


def month_index(dates):
    index = pd.PeriodIndex(pd.to_datetime(dates), freq="M", name="month")
    if not index.equals(pd.period_range(index[0], index[-1], freq="M", name="month")):
        raise ValueError("Source dates must be unique, consecutive months")
    return index


def release(month, series, short_text=False):
    if series == "price":
        return (month + 1).to_timestamp() + pd.Timedelta(days=19)
    lag = {"text": 1 if short_text else 2, "macro": 3}[series]
    return (month + lag).to_timestamp()


def read_sources(folder):
    metadata = {}
    sheets = {}
    for book in WORKBOOKS:
        path = f"data/{book}.xlsx"
        spreadsheet = pd.ExcelFile(folder / path)
        metadata[path] = []
        for sheet in spreadsheet.sheet_names:
            data = pd.read_excel(spreadsheet, sheet_name=sheet)
            dated = book != "VIX_uncertainty" or sheet == "Index"
            if dated:
                data.index = month_index(data.iloc[:, 0])
            sheets[book, sheet] = data
            metadata[path].append((sheet, data))

    oil = sheets["Oil_Variables", "Oil_Data"]
    dates = oil.index[oil.index <= END]
    assert dates.equals(pd.period_range("1982-01", END, freq="M", name="month"))
    arrays = loadmat(folder / MAT / "Data.mat")
    prices = pd.DataFrame(
        arrays["OilPriceVariables"], index=dates, columns=["WTI", "RAC", "Brent"]
    )
    macro = pd.DataFrame(
        arrays["oil_variables"],
        index=dates,
        columns=["production", "wip", "inventories"],
    )
    assert prices.notna().all().all() and prices.gt(0).all().all()
    assert prices.index[prices.RAC.ne(prices.Brent)][0] == BRENT_START
    workbook_difference = (
        prices
        - oil[["Real_WTI", "Real_RAC", "Real_Brent"]]
        .set_axis(prices.columns, axis=1)
        .loc[dates]
    )
    assert workbook_difference.abs().max().max() < 0.02
    np.testing.assert_allclose(macro.inventories, oil.Delta_inv.loc[dates])
    metadata[f"{MAT}/Data.mat"] = [
        ("OilPriceVariables", prices),
        ("oil_variables", macro),
        ("date", pd.DataFrame(index=dates)),
    ]
    text = pd.DataFrame(index=dates)
    for stem, col in (("BertFtTr", "bert"), ("VaderFtTr", "vader")):
        full = loadmat(folder / FIG / f"{stem}.mat")[stem].ravel()
        table = loadmat(folder / MAT / f"{stem}.mat")[stem].ravel()
        np.testing.assert_array_equal(full[1:], table)
        text[col] = full
        metadata[f"{FIG}/{stem}.mat"] = [(stem, text[[col]].copy())]
        metadata[f"{MAT}/{stem}.mat"] = [(stem, text[[col]].iloc[1:].copy())]
    assert text.notna().all().all() and dates[227] == FIRST

    original = loadmat(folder / FIG / "msfeTOSI.mat")["msfeTOSI"]
    assert original.shape == (246, 24, 6) and len(dates[228:]) == 246
    metadata[f"{FIG}/msfeTOSI.mat"] = [
        ("msfeTOSI", pd.DataFrame(original.reshape(246, -1), index=dates[228:]))
    ]
    ratios = [
        dict(
            market=market,
            horizon=h,
            n=np.isfinite(original[:, h - 1, col]).sum(),
            published_mspe_ratio=np.nanmean(original[:, h - 1, col])
            / np.nanmean(original[:, h - 1, col + 3]),
        )
        for col, market in [(0, "WTI"), (2, "Brent")]
        for h in HORIZONS
    ]
    checks = [
        dict(check=f"{m}_MAT_vs_XLSX_max_abs", value=workbook_difference[m].abs().max())
        for m in prices
    ]
    checks.append(
        dict(
            check="Qoil_MAT_vs_XLSX_max_abs",
            value=(macro.production - oil.Qoil).abs().max(),
        )
    )
    static = sheets["TOSI", "TOSI"].TOSI.reindex(dates)
    return prices, macro, text, static, ratios, metadata, checks


def native_monthly(market):
    name = PRICE_FILES[market]
    raw = pd.read_csv(ROOT / f"data/raw/{name}.csv", parse_dates=["observation_date"])
    group = raw.groupby(raw.observation_date.dt.to_period("M"))[name]
    start = BRENT_START if market == "Brent" else pd.Period("1986-01", "M")
    return group.mean().loc[start:END], group.count().loc[start:END]


def manifest(folder, metadata):
    rows = []
    for relative in FILES:
        path = folder / relative
        entries = metadata.get(relative, [("code/documentation", pd.DataFrame())])
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        for item, frame in entries:
            dated = isinstance(frame.index, pd.PeriodIndex) and len(frame) > 0
            rows.append(
                dict(
                    path=relative,
                    url=URL + relative,
                    revision=REVISION,
                    sha256=digest,
                    bytes=path.stat().st_size,
                    item=item,
                    rows=len(frame) if len(frame) else None,
                    variables=" | ".join(map(str, frame.columns))
                    if frame.shape[1] < 30
                    else "24 horizons × 6 models",
                    missing_cells=int(frame.isna().sum().sum()) if len(frame) else None,
                    frequency="monthly" if dated else "",
                    start_month=str(frame.index[0]) if dated else "",
                    end_month=str(frame.index[-1]) if dated else "",
                    reuse="local research; no dataset license located",
                )
            )
    for market, identifier in PRICE_FILES.items():
        path = ROOT / f"data/raw/{identifier}.csv"
        raw = pd.read_csv(path)
        rows.append(
            dict(
                path=path.relative_to(ROOT).as_posix(),
                url=f"https://fred.stlouisfed.org/series/{identifier}",
                revision="thesis snapshot",
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                bytes=path.stat().st_size,
                item=market,
                rows=len(raw),
                variables="observation_date | " + identifier,
                missing_cells=int(raw[identifier].isna().sum()),
                frequency="daily quote",
                start_month=raw.observation_date.min()[:7],
                end_month=raw.observation_date.max()[:7],
                reuse="existing thesis snapshot",
            )
        )
    save(pd.DataFrame(rows), "input_manifest")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=SOURCE)
    acquire(parser.parse_args().source_dir)
