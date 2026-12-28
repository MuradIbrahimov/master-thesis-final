"""Collect oil news from GDELT and score its amount and direction by day."""

import argparse
import io
import re
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import requests

from oil_direction import direction
from reports import DATA

# GDELT's own bucket, which also serves data.gdeltproject.org.
BASE = "https://storage.googleapis.com/data.gdeltproject.org/gdeltv2/"
FIRST, LAST = "2015-02-20", "2026-10-26"
HOURS = range(0, 24, 3)
CLOSE = pd.Timedelta(hours=15)
THEME = b"ECON_OILPRICE"
OTHER_OIL = r"(?:palm|soya|soy|soybean|olive|cooking|edible|vegetable|coconut|sunflower|essential|cbd|fish) oils?"
OIL = re.compile(r"\b(?:oil|crude|brent|wti|opec|petroleum)\b")
MIN_FILES = 6

RISE = r"soar(?:s|ed|ing)?|spik(?:e|es|ed|ing)|hik(?:e|es|ed|ing)|rall(?:y|ies|ied)|ramps?|ramping"
FALL = r"slump(?:s|ed|ing)?|tumbl(?:e|es|ed|ing)|plunging|crash(?:es|ed|ing)?|curb(?:s|ed|ing)?|slash(?:es|ed|ing)?|halt(?:s|ed|ing)?|suspend(?:s|ed|ing)?|div(?:e|es|ed|ing)"
MOVE = (
    rf"(?:{RISE}|{FALL}|ris(?:e|es|ing)|rose|f[ae]ll(?:s|ing)?|gain(?:s|ed)?|jump(?:s|ed)?|drop(?:s|ped)?|climb(?:s|ed)?"
    r"|surg(?:e|es|ed|ing)|sink(?:s|ing)?|sank|slip(?:s|ped)?|slid(?:e|es|ing)?|eas(?:e|es|ed)|recover(?:s|ed|y)?|rebound(?:s|ed)?"
    r"|settles?|collaps(?:e|es|ed)|plung(?:e|es|ed)|ends?|edges?|up|down|higher|lower|high|low|steady|firm|weak|strong)"
)
NAME = r"(?:(?:oil|crude|brent|wti|gas|gasoline|fuel|petrol|futures|prices?|benchmark|us) )*(?:oil|crude|brent|wti|futures|prices?)"
# What prices did is already in the returns, so statements about them are removed.
PRICE = re.compile(
    rf"\b(?:{MOVE} (?:in )?(?:global |world )?{NAME} prices?|{NAME}(?: {MOVE})+|{NAME} prices?|price[sd]?|brent|wti)\b"
)
HEADLINE_WORDS = (
    (r"exports?|shipments?|flows?", "supply"),
    (r"imports?", "demand"),
    (r"pre attack", ""),
    (
        r"attack(?:s|ed)?|blockades?|closures?|explosions?|strikes?|disrupt(?:s|ed|ing)?"
        r"|bans?|banned",
        "disruption",
    ),
    (r"tighten(?:s|ed)?|threat(?:s|en|ens|ened)?|dry(?:ing)? up", "cut"),
    (r"gains and losses|weigh(?:s|ed|ing)? on", ""),
    (r"fail(?:s|ed)? to|unlikely to|refus(?:e|es|ed) to|rejects?|rebuffs?", "not"),
    # Share prices, not inventories.
    (r"(?<!crude )(?<!fuel )(?<!gasoline )stocks?", ""),
    (r"resum(?:e|es|ed|ing)|restart(?:s|ed|ing)?|restor(?:e|es|ed|ing)|reopen(?:s|ed|ing)?", "boost"),
    (RISE, "rise"),
    (FALL, "cut"),
)


def headline(url):
    """The words of the web address that carry the headline."""
    path = url.lower().split("//", 1)[-1].partition("/")[2]
    parts = [re.findall(r"[a-z]+", part.split("?")[0]) for part in path.split("/")]
    return re.sub(rf"\b{OTHER_OIL}\b", "", " ".join(max(parts, key=len, default=[])))


def news_direction(text):
    """Direction for the owner of oil from supply, demand and inventories only."""
    text = PRICE.sub(" , ", text)
    for words, plain in HEADLINE_WORDS:
        text = re.sub(rf"\b(?:{words})\b", plain, text)
    return direction(text)


def read_file(stamp):
    """Count all articles in one GDELT file and keep those on the oil price."""
    for attempt in range(5):
        try:
            reply = requests.get(f"{BASE}{stamp}.gkg.csv.zip", timeout=60)
            if reply.status_code == 404:
                return dict(stamp=stamp, status="missing", articles=0, tagged=0), []
            reply.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(reply.content)) as archive:
                lines = archive.read(archive.namelist()[0]).split(b"\n")
            break
        except (requests.RequestException, zipfile.BadZipFile):
            time.sleep(2**attempt)
    else:
        return dict(stamp=stamp, status="failed", articles=0, tagged=0), []
    rows = [line.split(b"\t") for line in lines if line]
    urls = [
        row[4].decode("utf8", "replace")
        for row in rows
        if len(row) > 7 and THEME in row[7]
    ]
    return dict(stamp=stamp, status="ok", articles=len(rows), tagged=len(urls)), urls


def collect():
    stamps = [
        (day + pd.Timedelta(hours=hour)).strftime("%Y%m%d%H%M%S")
        for day in pd.date_range(pd.Timestamp(FIRST) - pd.Timedelta(days=1), LAST)
        for hour in HOURS
    ]
    log, kept = [], []
    with ProcessPoolExecutor(16) as pool:
        for i, (info, urls) in enumerate(pool.map(read_file, stamps, chunksize=16)):
            log.append(info)
            kept += [(info["stamp"], url) for url in urls]
            if i % 1000 == 0:
                print(i, len(kept), flush=True)
    pd.DataFrame(log).to_csv(DATA / "news_files.csv", index=False, lineterminator="\n")
    pd.DataFrame(kept, columns=["stamp", "url"]).to_csv(
        DATA / "news_urls.csv.gz", index=False, lineterminator="\n"
    )


def news_day(stamps):
    times = pd.to_datetime(stamps.astype(str), format="%Y%m%d%H%M%S")
    return (times - CLOSE).dt.ceil("D")


def daily_table(files, urls):
    files = files.assign(day=news_day(files.stamp), ok=files.status.eq("ok"))
    days = files.groupby("day").agg(
        files=("ok", "sum"), articles=("articles", "sum"), tagged=("tagged", "sum")
    )
    urls = urls.assign(day=news_day(urls.stamp), text=urls.url.map(headline))
    urls = urls[urls.text.str.contains(OIL)].drop_duplicates(["day", "text"])
    urls["direction"] = urls.text.map(news_direction)
    scored = urls.groupby("day").direction.agg(headlines="size", direction_sum="sum")
    days = days.join(scored).asfreq("D")
    days[["headlines", "direction_sum"]] = days[["headlines", "direction_sum"]].fillna(0)
    days.loc[~(days.files >= MIN_FILES)] = np.nan
    return days, urls[["day", "text", "direction"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("collect", "score"))
    if parser.parse_args().step == "collect":
        return collect()
    days, urls = daily_table(
        pd.read_csv(DATA / "news_files.csv"), pd.read_csv(DATA / "news_urls.csv.gz")
    )
    days.to_csv(DATA / "news_days.csv", lineterminator="\n")
    urls.to_csv(DATA / "news_headlines.csv.gz", index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
