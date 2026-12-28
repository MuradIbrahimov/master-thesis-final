"""Estimate TOSI for April to September 2026 from real oil news and check it on known months."""

import argparse
import io
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import requests

from scoring import OUT, ROOT, save

sys.path.insert(0, str(ROOT / "code/own_sentiment"))
from oil_news import BASE, OIL, THEME, headline
from periods import TRAIN_END

LOCAL = ROOT / "data/common_period"
FIRST, LAST = "2015-03-01", "2026-09-30"
HOURS = (0, 12)
MEASURES = ["tone", "vader", "finbert"]
MIN_HEADLINES = 50
MIN_CORRELATION = 0.6
LEADS = range(1, 5)


def read_file(stamp):
    """Address and tone of each oil article in one GDELT file."""
    for attempt in range(5):
        try:
            reply = requests.get(f"{BASE}{stamp}.gkg.csv.zip", timeout=60)
            if reply.status_code == 404:
                return stamp, "missing", []
            reply.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(reply.content)) as archive:
                lines = archive.read(archive.namelist()[0]).split(b"\n")
            break
        except (requests.RequestException, zipfile.BadZipFile):
            time.sleep(2**attempt)
    else:
        return stamp, "failed", []
    rows = [line.split(b"\t") for line in lines if THEME in line]
    found = []
    for row in rows:
        if len(row) > 15 and THEME in row[7]:
            text = headline(row[4].decode("utf8", "replace"))
            if OIL.search(text) and row[15]:
                found.append((stamp, text, float(row[15].split(b",")[0])))
    return stamp, "ok", found


def collect(year):
    days = pd.date_range(FIRST, LAST)
    stamps = [f"{day:%Y%m%d}{hour:02d}0000" for day in days[days.year == year] for hour in HOURS]
    with ProcessPoolExecutor(8) as pool:
        results = list(pool.map(read_file, stamps, chunksize=8))
    status = pd.DataFrame([r[:2] for r in results], columns=["stamp", "status"])
    print(year, status.status.value_counts().to_dict(), flush=True)
    articles = pd.DataFrame([row for r in results for row in r[2]], columns=["stamp", "text", "tone"])
    status.to_csv(LOCAL / f"tosi_news_files_{year}.csv", index=False)
    articles.to_csv(LOCAL / f"tosi_news_{year}.csv", index=False)


def score():
    from score_text import finbert, vader

    years = range(int(FIRST[:4]), int(LAST[:4]) + 1)
    news = pd.concat([pd.read_csv(LOCAL / f"tosi_news_{year}.csv", dtype={"stamp": str}) for year in years])
    news["day"] = news.stamp.str[:8]
    news = news.groupby(["day", "text"], as_index=False).tone.mean()
    texts = news.text.drop_duplicates().tolist()
    revision = (ROOT / "data/own_sentiment/finbert_revision.txt").read_text().strip()
    scores = finbert(texts, revision, batch=64)
    table = pd.DataFrame(dict(text=texts, vader=vader(texts), finbert=scores.positive - scores.negative))
    news = news.merge(table, on="text", validate="many_to_one")
    news["month"] = news.day.str[:4] + "-" + news.day.str[4:6]
    monthly = news.groupby("month").agg(headlines=("text", "size"), **{m: (m, "mean") for m in MEASURES})
    monthly.to_csv(LOCAL / "tosi_news_monthly.csv")
    print(monthly.describe().to_string())


def estimate():
    """Estimated TOSI for every month, from one fit through 2019."""
    monthly = pd.read_csv(LOCAL / "tosi_news_monthly.csv", index_col="month")
    monthly.index = pd.PeriodIndex(monthly.index, freq="M")
    monthly = monthly.reindex(pd.period_range(FIRST, LAST, freq="M"))
    measures = monthly[MEASURES].where(monthly.headlines.ge(MIN_HEADLINES))
    sheet = pd.read_excel(LOCAL / "TOSI.xlsx")
    published = pd.Series(sheet.TOSI.to_numpy(float), pd.PeriodIndex(sheet.Date, freq="M")).dropna()
    design = np.column_stack([np.ones(len(measures)), measures])
    train = measures.notna().all(axis=1) & (measures.index <= pd.Period(TRAIN_END, "M"))
    known = published.reindex(measures.index)
    weights = np.linalg.lstsq(design[train], known[train], rcond=None)[0]
    return pd.DataFrame(dict(published=known, estimated=design @ weights)), published, train


def check():
    table, published, train = estimate()
    test = table[table.index > pd.Period(TRAIN_END, "M")].dropna()
    error = ((test.published - test.estimated) ** 2).mean()
    mean = ((test.published - table.published[train].mean()) ** 2).mean()
    last = np.mean([((test.published - published.shift(k).reindex(test.index)) ** 2).mean() for k in LEADS])
    correlation = test.published.corr(test.estimated)
    result = pd.DataFrame([dict(
        train_n=int(train.sum()), train_correlation=table[train].corr().iloc[0, 1], n=len(test),
        correlation=correlation, mse_estimate=error, mse_training_mean=mean, mse_last_value=last,
        passed=correlation >= MIN_CORRELATION and error < min(mean, last))])
    save(result, "estimated_tosi_check")
    print(result.T.to_string())


def completed(text):
    """The published scores with the estimated months added, if the check was passed."""
    if not pd.read_csv(OUT / "estimated_tosi_check.csv").passed.all():
        raise ValueError("The estimate did not pass its check")
    table, published, _ = estimate()
    months = table.estimated.loc[published.index[-1] + 1:]
    if months.isna().any() or not np.allclose(text.bert.loc[published.index], published):
        raise ValueError("The estimated months do not continue the published file")
    save(months.rename_axis("month").reset_index(), "estimated_tosi_months")
    return pd.concat([text, pd.concat(dict(bert=months, vader=months), axis=1)])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("collect", "score", "check"))
    parser.add_argument("--year", type=int)
    options = parser.parse_args()
    if options.step == "collect":
        collect(options.year)
    else:
        dict(score=score, check=check)[options.step]()


if __name__ == "__main__":
    main()
