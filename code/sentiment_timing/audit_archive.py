import sys
import pandas as pd

sys.path.insert(0, "code/sentiment_timing")
import timing as tm


def archived_schedule():
    paths = pd.read_csv(tm.OLD / "forecast_paths.csv.gz")
    rows = []
    for (arm, h, origin), group in paths.groupby(["scenario", "horizon", "origin"]):
        month = pd.Period(origin, "M")
        schedule = tm.timeline(month, h, arm == "short_text_lag")
        for field in (
            "target",
            "text_reference",
            "macro_reference",
            "latest_training_target",
        ):
            assert group[field].eq(schedule[field]).all()
        assert pd.to_datetime(group.cutoff_utc).eq(schedule["cutoff_utc"]).all()
        assert group.train_n.eq(month.ordinal - tm.TRAIN_START.ordinal + 1 - h).all()
        assert group.prior_high.between(0, 1).all()
        rows.append(dict(scenario=arm, horizon=h, **schedule, forecast_rows=len(group)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    archived_schedule().to_csv(
        tm.OUT / "original_timestamp_checks.csv", index=False, lineterminator="\n"
    )
