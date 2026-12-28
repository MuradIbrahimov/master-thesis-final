"""Download the news files of 27 October to 30 November 2026."""

import argparse
import csv
import gzip
import sys
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from inputs import ROOT, TEST_END

sys.path[:0] = [str(ROOT / "code/gdelt"), str(ROOT / "code/own_sentiment")]
import download_gdelt as events
import oil_news as oil

LOCAL = ROOT / "data/common_period"
FIRST = pd.Timestamp("2026-10-27")
events.BASE = oil.BASE  # the storage bucket behind data.gdeltproject.org


def stamps(first=FIRST):
    return [f"{day:%Y%m%d}{hour:02d}0000" for day in pd.date_range(first, TEST_END) for hour in range(0, 24, 3)]


def collect_events(pool):
    results = list(pool.map(events.one, stamps(), chunksize=4))
    manifest = pd.DataFrame([meta for meta, _ in results], columns=events.FILE_COLUMNS)
    manifest.to_csv(LOCAL / "november_event_files.csv", index=False)
    with gzip.open(LOCAL / "november_events.csv.gz", "wt", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(events.EVENT_COLUMNS)
        for _, rows in results:
            writer.writerows(rows)
    print(manifest.status.value_counts().to_dict(), manifest.error[manifest.status.ne("ok")].tolist()[:3])


def collect_oil(pool):
    results = list(pool.map(oil.read_file, stamps(FIRST - pd.Timedelta(days=2)), chunksize=4))
    files = pd.DataFrame([info for info, _ in results])
    files.to_csv(LOCAL / "november_oil_files.csv", index=False)
    urls = [(info["stamp"], url) for info, found in results for url in found]
    pd.DataFrame(urls, columns=["stamp", "url"]).to_csv(LOCAL / "november_oil_urls.csv", index=False)
    print(files.status.value_counts().to_dict(), len(urls))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=("events", "oil"))
    kind = parser.parse_args().kind
    with ProcessPoolExecutor(8) as pool:
        dict(events=collect_events, oil=collect_oil)[kind](pool)
