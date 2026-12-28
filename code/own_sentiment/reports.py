"""Download the EIA Short-Term Energy Outlook archive and extract oil sentences."""

import argparse
import hashlib
import re
import time
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/own_sentiment"
INDEX = "https://www.eia.gov/outlooks/steo/outlook.php"
ARCHIVE = "https://www.eia.gov/outlooks/steo/archives/"
ROW = re.compile(
    r"<td>\s*(\d{1,2}/\d{1,2}/\d{4})\s*</td>\s*"
    r"<td>\s*<a[^>]*archives/([a-z]{3})(\d{2})\.pdf",
    re.I,
)
OIL = re.compile(r"\b(oil|crude|petroleum|opec|brent|wti|barrels?)\b", re.I)
NUMBER = re.compile(r"^[\W\d]*\d[\W\d]*$")
NOTE = re.compile(
    r"^\W*\(?[a-z0-9]\)\s|^\W*(data source|historical data|sources?|notes?)\b.{0,3}:"
    r"|petroleum supply (monthly|annual)|natural gas monthly|electric power monthly"
    r"|international petroleum monthly|(\. ){3}|^\W*figure \d|\bfigure \d+\.$"
    r"|\bopec\W+(=\W+)?organization|\b(includes?|excludes?) crude oil, lease condensate",
    re.I,
)
ABBREVIATIONS = re.compile(
    r"\b(U\.S|Dr|Mr|Ms|No|vs|Inc|Fig|approx|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept?|Oct|Nov|Dec)\.$"
)


def fetch(url):
    headers = {"User-Agent": "thesis-research-script/1.0", "Accept": "*/*"}
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=90) as response:
        return response.read()


def parse_index(html):
    # Some rows of the archive table have no opening tag, so match the cells.
    rows = []
    for date, month, year in ROW.findall(html):
        report = pd.to_datetime(f"{month.title()} {year}", format="%b %y")
        rows.append(
            dict(
                report=report.to_period("M"),
                release=pd.to_datetime(date, format="%m/%d/%Y"),
                file=f"{month}{year}.pdf".lower(),
            )
        )
    table = pd.DataFrame(rows).drop_duplicates().sort_values("report")
    if table.report.duplicated().any() or not table.release.is_monotonic_increasing:
        raise ValueError("The archive table needs one increasing release date per report")
    return table.reset_index(drop=True)


def split_sentences(text):
    pieces = re.split(r"(?<=[.!?])[\"”’)]*\s+(?=[\"“(]?[A-Z])", text)
    sentences = []
    for piece in pieces:
        if sentences and ABBREVIATIONS.search(sentences[-1]):
            sentences[-1] += " " + piece
        else:
            sentences.append(piece)
    return sentences


def join_blocks(blocks):
    """Rejoin a sentence that a column or page break split into two blocks."""
    joined = []
    for block in blocks:
        block = block.strip()
        if joined and block[:1].islower() and joined[-1][-1:] not in ".!?:":
            joined[-1] += "\n" + block
        elif block:
            joined.append(block)
    return joined


def oil_sentences(blocks):
    """Keep oil sentences from text blocks."""
    kept = {}
    for block in join_blocks(blocks):
        text = re.sub(r"(?<=[a-z])-\s*\n\s*(?=[a-z])", "", block)
        text = re.sub(r"\s+", " ", text)
        parts = re.split(r"[•▪●\uf000-\uf0ff]", text)
        for sentence in (s for part in parts for s in split_sentences(part)):
            sentence = sentence.strip(" -")
            words = sentence.split()
            numeric = sum(bool(NUMBER.match(word)) for word in words)
            if (
                6 <= len(words) <= 80
                and sentence.rstrip("\"”’)").endswith((".", "!", "?"))
                and OIL.search(sentence)
                and not NOTE.search(sentence)
                and numeric <= 0.3 * len(words)
            ):
                kept.setdefault(sentence, None)
    return list(kept)


def pdf_blocks(path):
    """Return text blocks from pages that are not mainly tables or charts."""
    import pymupdf

    blocks = []
    with pymupdf.open(path) as document:
        for page in document:
            words = page.get_text().split()
            if sum(bool(NUMBER.match(w)) for w in words) > 0.35 * len(words):
                continue
            blocks += [b[4] for b in page.get_text("blocks") if b[6] == 0]
        return blocks, document.metadata.get("creationDate") or "", document.page_count


def creation_date(value):
    digits = re.match(r"(?:D:)?(\d{8})", value)
    if digits:
        return pd.to_datetime(digits[1], format="%Y%m%d", errors="coerce")
    return pd.to_datetime(value.removeprefix("D:"), errors="coerce")


def main(cache):
    cache.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    table = parse_index(fetch(INDEX).decode("utf-8", "replace"))
    manifest, sentences, seen = [], [], set()
    for row in table.itertuples():
        path = cache / row.file.lower()
        if not path.is_file():
            body = fetch(ARCHIVE + row.file)
            if not body.startswith(b"%PDF"):
                raise ValueError(f"{row.file} is not a PDF")
            path.write_bytes(body)
            time.sleep(1)
        blocks, created, pages = pdf_blocks(path)
        found = oil_sentences(blocks)
        # A sentence printed in an earlier report is a standing note, not news.
        kept = [s for s in found if s not in seen]
        seen.update(found)
        manifest.append(
            dict(
                report=row.report,
                release=row.release.date(),
                url=ARCHIVE + row.file,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                pdf_created=creation_date(created).date(),
                pages=pages,
                repeated=len(found) - len(kept),
                sentences=len(kept),
            )
        )
        sentences += [
            dict(report=row.report, release=row.release.date(), number=i, sentence=s)
            for i, s in enumerate(kept, 1)
        ]
    pd.DataFrame(manifest).to_csv(DATA / "reports.csv", index=False, lineterminator="\n")
    pd.DataFrame(sentences).to_csv(DATA / "sentences.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache/thesis-steo")
    main(parser.parse_args().cache)
