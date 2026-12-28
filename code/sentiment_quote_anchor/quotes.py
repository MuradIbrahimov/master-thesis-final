"""Oil quotes known at each forecast date, from ALFRED snapshots."""

import argparse
import csv
import hashlib
import io
import itertools
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import pandas as pd

FIRST_VINTAGE = pd.Timestamp("2011-04-06")
CACHE = Path(tempfile.gettempdir()) / "thesis-oil-quote-vintages"
SERIES = {"Brent": "DCOILBRENTEU", "WTI": "DCOILWTICO"}
GRAPH = "https://alfred.stlouisfed.org/graph/alfredgraph.csv"


def vintage_dates(cutoffs):
    return cutoffs - pd.Timedelta(days=2)


def vintage_batches(cutoffs):
    eligible = vintage_dates(cutoffs)
    return itertools.batched(eligible[eligible >= FIRST_VINTAGE], 4)


def request_details(days):
    requested = [
        (market, series, day) for day in days for market, series in SERIES.items()
    ]
    url = (
        GRAPH
        + "?"
        + urlencode(
            {
                "id": ",".join(series for _, series, _ in requested),
                "vintage_date": ",".join(
                    day.strftime("%Y-%m-%d") for _, _, day in requested
                ),
                "cosd": (days[0] - pd.Timedelta(days=31)).strftime("%Y-%m-%d"),
                "coed": days[-1].strftime("%Y-%m-%d"),
            }
        )
    )
    return requested, url


def parse_vintages(raw, requested):
    names = [f"{series}_{day:%Y%m%d}" for _, series, day in requested]
    with io.StringIO(raw.decode("utf-8-sig")) as stream:
        header = next(csv.reader(stream))
    if header != ["observation_date", *names]:
        raise ValueError(f"Unexpected ALFRED response columns {header}")
    table = pd.read_csv(io.BytesIO(raw), parse_dates=["observation_date"]).set_index(
        "observation_date"
    )
    if not table.index.is_unique or not table.index.is_monotonic_increasing:
        raise ValueError("Unexpected ALFRED date sequence")
    rows = []
    for (market, _, day), name in zip(requested, names, strict=True):
        observed = table.loc[:day, name].dropna()
        if observed.empty or day - observed.index[-1] > pd.Timedelta(days=21):
            raise ValueError(
                f"Missing recent ALFRED snapshot for {market} on {day:%Y-%m-%d}"
            )
        rows.append(
            (
                market,
                day + pd.Timedelta(days=2),
                observed.index[-1],
                float(observed.iloc[-1]),
                day,
            )
        )
    return rows


def load_batch(days, cache, download=False):
    requested, url = request_details(days)
    path = cache / f"{days[0]:%Y%m%d}-{days[-1]:%Y%m%d}.csv"
    if path.exists():
        raw = path.read_bytes()
    elif download:
        for attempt in range(3):
            try:
                with urlopen(url, timeout=55) as response:
                    raw = response.read()
                break
            except OSError:
                if attempt == 2:
                    raise
        parse_vintages(raw, requested)
        path.write_bytes(raw)
    else:
        raise FileNotFoundError(f"{path}. Run quotes.py to fetch the dated snapshots.")
    rows = parse_vintages(raw, requested)
    return rows, {
        "first_vintage": days[0],
        "last_vintage": days[-1],
        "sha256": hashlib.sha256(raw).hexdigest(),
        "url": url,
    }


def acquire(cache):
    cache.mkdir(parents=True, exist_ok=True)
    days = pd.period_range("1995-01", "2021-04", freq="M")
    cutoffs = (days + 1).to_timestamp() + pd.Timedelta(days=19)
    batches = list(vintage_batches(cutoffs))
    with ThreadPoolExecutor(max_workers=6) as pool:
        for rows, manifest in pool.map(
            lambda batch: load_batch(batch, cache, True), batches
        ):
            print(
                f"{manifest['last_vintage']:%Y-%m-%d}: {len(rows)} quotes", flush=True
            )


def anchors(raw, cutoffs, verified):
    raw = raw.dropna().sort_index()
    date, value, vintage, source = [], [], [], []
    for cutoff, day in zip(cutoffs, vintage_dates(cutoffs), strict=True):
        if day >= FIRST_VINTAGE:
            row = verified.loc[cutoff]
            date.append(row.quote_date)
            value.append(row.quote)
            vintage.append(row.vintage_date)
            source.append("ALFRED")
        else:
            known = raw.loc[: cutoff - pd.Timedelta(days=8)]
            date.append(known.index[-1])
            value.append(known.iloc[-1])
            vintage.append(pd.NaT)
            source.append("8_day_proxy")
    result = pd.DataFrame(
        {
            "cutoff": cutoffs,
            "quote_date": date,
            "quote": value,
            "vintage_date": vintage,
            "quote_source": source,
        }
    )
    assert result.quote_date.lt(result.cutoff).all()
    assert (
        result.dropna(subset=["vintage_date"])
        .eval("quote_date <= vintage_date < cutoff")
        .all()
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    acquire(parser.parse_args().cache)
