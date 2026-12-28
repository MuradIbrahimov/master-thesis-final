"""Build daily conflict tone from the GDELT files."""

import gzip
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/sentiment"
GDELT = ROOT / "data/gdelt"
GDELT2 = ROOT / "data/gdelt2"

sys.path.insert(0, str(ROOT / "code/gdelt"))
sys.path.insert(0, str(ROOT / "code/gdelt2"))
from download_gdelt import EVENT_COLUMNS, records
from eight_window_features import THREAT

TONE = (
    "conflict_tone_mean",
    "negative_tone_intensity",
    "positive_tone_intensity",
    "conflict_tone_sd",
    "threat_tone_mean",
    "other_conflict_tone_mean",
)
SENTIMENT = (
    "conflict_tone_mean",
    "negative_tone_intensity",
    "conflict_tone_change_3d",
    "conflict_tone_mean_7d",
    "conflict_tone_sd",
)
INTENSITY = ("conflict_rate_1d", "conflict_rate_change_3d", "threat_rate_7d")
COVERAGE = ("all_events_sampled", "mentions_sampled")


def save(frame, name):
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(
        OUT / f"{name}.csv", index=False, float_format="%.12g", lineterminator="\n"
    )


def year_paths(year):
    return (
        (
            GDELT / f"sampled_archive/{year}_conflict_events.csv.gz",
            GDELT / f"sampled_archive/{year}_file_manifest.csv",
        ),
        (
            GDELT2 / f"complement_archive/{year}_conflict_events.csv.gz",
            GDELT2 / f"complement_archive/{year}_file_log.csv",
        ),
    )


def load_events(path, log_path):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        header = stream.readline().strip().split(",")
    if tuple(header) != EVENT_COLUMNS:
        raise ValueError(f"Unexpected GDELT event schema in {path}")
    keys = [
        "event_id",
        "date_added_utc",
        "file_timestamp_utc",
        "event_root",
        "quad_class",
    ]
    event = pd.read_csv(
        path, usecols=[*keys, "avg_tone"], dtype=dict.fromkeys(keys, str)
    )
    log = pd.read_csv(log_path, dtype=str).rename(
        columns={"timestamp_utc": "file_timestamp_utc"}
    )
    ok = log.loc[log.status.eq("ok"), "file_timestamp_utc"]
    if (
        not event.file_timestamp_utc.isin(ok).all()
        or not event.quad_class.isin(["3", "4"]).all()
        or event[keys].isna().any().any()
        or not event.date_added_utc.str.fullmatch(r"[0-9]{14}").all()
        or not event.date_added_utc.le(event.file_timestamp_utc).all()
    ):
        raise ValueError(
            f"GDELT event archive failed classification or timing checks: {path}"
        )
    return event


def daily_event_stats(events):
    events = events.sort_values("date_added_utc").drop_duplicates("event_id").copy()
    events["news_day"] = pd.to_datetime(events.date_added_utc.str[:8], format="%Y%m%d")
    events["threat"] = events.event_root.isin(THREAT)
    tone = pd.to_numeric(events.avg_tone, errors="coerce")
    if (tone.notna() & ~tone.between(-100, 100)).any():
        raise ValueError("GDELT AvgTone lies outside its documented scale")
    events = events.assign(
        avg_tone=tone,
        negative=(-tone).clip(lower=0),
        positive=tone.clip(lower=0),
        threat_tone=tone.where(events.threat),
        other_tone=tone.where(~events.threat),
    )
    return events.groupby("news_day", as_index=False).agg(
        reconstructed_conflict_count=("event_id", "size"),
        reconstructed_threat_count=("threat", "sum"),
        tone_event_count=("avg_tone", "count"),
        conflict_tone_mean=("avg_tone", "mean"),
        negative_tone_intensity=("negative", "mean"),
        positive_tone_intensity=("positive", "mean"),
        conflict_tone_sd=("avg_tone", "std"),
        threat_tone_mean=("threat_tone", "mean"),
        other_conflict_tone_mean=("other_tone", "mean"),
        positive_tone_events=("avg_tone", lambda x: x.gt(0).sum()),
    )


def calendar_features(frame):
    spine = pd.date_range(frame.news_day.min(), frame.news_day.max(), name="news_day")
    result = frame.set_index("news_day").reindex(spine)
    complete = result.complete_eight_window_day.eq(True)
    result["complete_eight_window_day"] = complete
    result[list(TONE)] = result[list(TONE)].where(complete, axis=0)
    daily = result.conflict_tone_mean
    result["conflict_tone_change_3d"] = (daily - daily.shift(3)).where(
        daily.rolling(4, min_periods=4).count().eq(4)
    )
    result["conflict_tone_mean_7d"] = daily.rolling(7, min_periods=7).mean()
    return result.reset_index()


def build_daily():
    base = pd.read_csv(
        GDELT2 / "corrected_news_features.csv",
        dtype={"latest_file_timestamp_utc": str},
        parse_dates=["news_day"],
    )
    base["news_available_utc"] = pd.to_datetime(
        base.pop("news_available_assumed_utc"), utc=True
    ).dt.tz_localize(None)
    if not base.news_available_utc.eq(base.news_day + pd.Timedelta(days=2)).all():
        raise ValueError("Archived GDELT availability differs from day + 2")
    base["latest_file_timestamp_utc"] = pd.to_datetime(
        base.latest_file_timestamp_utc, format="%Y%m%d%H%M%S"
    )
    annual = []
    for year in base.news_day.dt.year.unique():
        raw = pd.concat([load_events(*p) for p in year_paths(year)], ignore_index=True)
        annual.append(daily_event_stats(raw))
        print(f"Verified archived event rows for {year}: {len(raw):,}", flush=True)
    events = pd.concat(annual).drop_duplicates("news_day")
    merged = base.merge(events, on="news_day", how="left", validate="one_to_one")
    for field in ("conflict", "threat"):
        np.testing.assert_array_equal(
            merged[f"reconstructed_{field}_count"].fillna(0),
            merged[f"{field}_count_sampled"],
        )
    np.testing.assert_allclose(
        merged.conflict_tone_mean, merged.general_conflict_tone, atol=1e-10
    )
    merged["tone_event_count"] = merged.tone_event_count.fillna(0).astype(int)
    merged["positive_tone_events"] = merged.positive_tone_events.fillna(0).astype(int)
    result = calendar_features(
        merged.drop(
            columns=[
                "general_conflict_tone",
                "year",
                "reconstructed_conflict_count",
                "reconstructed_threat_count",
            ]
        )
    )
    np.testing.assert_allclose(
        result.positive_tone_intensity - result.negative_tone_intensity,
        result.conflict_tone_mean,
        atol=1e-12,
    )
    return result


def pilot_selection():
    rows = []
    for path in sorted((GDELT / "pilot_raw").glob("*.export.CSV.zip")):
        event = []
        seen = set()
        for row in records(path.read_bytes()):
            if len(row) != 61:
                raise ValueError(f"Unexpected GDELT raw export width in {path}")
            if row[0] not in seen:
                event.append((row[29] in ("3", "4"), row[34]))
                seen.add(row[0])
        frame = pd.DataFrame(event, columns=["conflict", "tone"])
        frame["tone"] = pd.to_numeric(frame.tone, errors="coerce")
        conflict, other = (
            frame.loc[frame.conflict, "tone"],
            frame.loc[~frame.conflict, "tone"],
        )
        rows.append(
            dict(
                window_utc=pd.to_datetime(path.name[:14], format="%Y%m%d%H%M%S"),
                all_events=len(frame),
                conflict_events=len(conflict),
                conflict_share=frame.conflict.mean(),
                all_tone_n=frame.tone.count(),
                conflict_tone_n=conflict.count(),
                other_tone_n=other.count(),
                all_mean_tone=frame.tone.mean(),
                conflict_mean_tone=conflict.mean(),
                nonconflict_mean_tone=other.mean(),
                conflict_minus_all_tone=conflict.mean() - frame.tone.mean(),
                conflict_positive_share=conflict.dropna().gt(0).mean(),
                nonconflict_positive_share=other.dropna().gt(0).mean(),
            )
        )
    if not rows:
        raise FileNotFoundError(f"No raw pilot event exports in {GDELT / 'pilot_raw'}")
    return pd.DataFrame(rows)


def describe(frame):
    items = list(dict.fromkeys((*TONE, *SENTIMENT, *INTENSITY, *COVERAGE)))
    complete = frame.loc[frame.complete_eight_window_day].copy()
    desc = complete[items].describe().T.rename_axis("feature").reset_index()
    desc["complete_days"] = len(complete)
    desc["missing_on_complete_days"] = len(complete) - desc["count"]
    save(desc, "descriptive_statistics")
    use = [
        "conflict_tone_mean",
        "negative_tone_intensity",
        "positive_tone_intensity",
        *SENTIMENT[2:],
        *INTENSITY,
        *COVERAGE,
    ]
    paired = complete[use].dropna()
    corr = paired.corr().rename_axis("feature").reset_index()
    corr["complete_case_days"] = len(paired)
    save(corr, "correlation_matrix")
    frame = frame.assign(year=frame.news_day.dt.year)
    complete = complete.assign(year=complete.news_day.dt.year)
    annual = (
        frame.groupby("year")
        .agg(
            calendar_days=("news_day", "size"),
            listed_days=("windows_listed", "count"),
            complete_days=("complete_eight_window_day", "sum"),
            signed_tone_days=("conflict_tone_mean", "count"),
            trailing_tone_days=("conflict_tone_mean_7d", "count"),
        )
        .join(
            complete.groupby("year").agg(
                sampled_conflict_events=("conflict_count_sampled", "sum"),
                sampled_all_event_rows=("all_events_sampled", "sum"),
                conflict_events_with_tone=("tone_event_count", "sum"),
                conflict_events_positive_tone=("positive_tone_events", "sum"),
                mean_conflict_tone=("conflict_tone_mean", "mean"),
                mean_threat_tone=("threat_tone_mean", "mean"),
                mean_other_conflict_tone=("other_conflict_tone_mean", "mean"),
            )
        )
    )
    annual["conflict_to_all_event_rows"] = (
        annual.sampled_conflict_events / annual.sampled_all_event_rows
    )
    annual["positive_share_of_conflict_tone_events"] = (
        annual.conflict_events_positive_tone / annual.conflict_events_with_tone
    )
    save(annual.reset_index(), "news_coverage")
    save(pilot_selection(), "pilot_selection_bias")


if __name__ == "__main__":
    daily = build_daily()
    save(daily, "sentiment_features")
    describe(daily)
