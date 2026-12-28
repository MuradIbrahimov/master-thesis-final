import unittest

import numpy as np
import pandas as pd

from estimators import garch_next, state_path, train_design
from evaluate import boot_interval
from news_data import TONE, calendar_features, daily_event_stats
from panel import assign_split, available_asof, price_panel


class TemporalTests(unittest.TestCase):
    def test_calendar_changes_and_trailing_mean_respect_missing_days(self):
        days = pd.date_range("2020-01-01", periods=12)
        frame = pd.DataFrame(
            {
                "news_day": days,
                "complete_eight_window_day": True,
                **{name: np.arange(12.0) for name in TONE},
            }
        ).drop(index=3)
        result = calendar_features(frame).set_index("news_day")
        self.assertFalse(result.loc[days[3], "complete_eight_window_day"])
        self.assertTrue(pd.isna(result.loc[days[6], "conflict_tone_change_3d"]))
        self.assertTrue(pd.isna(result.loc[days[9], "conflict_tone_mean_7d"]))
        self.assertEqual(result.loc[days[10], "conflict_tone_mean_7d"], 7)
        self.assertEqual(result.loc[days[10], "conflict_tone_change_3d"], 3)
        before = result.loc[: days[10], "conflict_tone_mean_7d"]
        frame.loc[frame.news_day.eq(days[11]), "conflict_tone_mean"] = -100
        pd.testing.assert_series_equal(
            before,
            calendar_features(frame).set_index("news_day").loc[: days[10], before.name],
        )

    def test_news_release_clock_and_freshness(self):
        days = pd.date_range("2021-01-01", periods=12)
        forecast = pd.DataFrame(
            {"forecast_date": days + pd.Timedelta(days=2), "cutoff_utc": days}
        )
        news = pd.DataFrame(
            {
                "news_day": days[[0, 9]],
                "available": days[[2, 11]],
                "tone": [-3, 99],
            }
        )
        merged = available_asof(forecast, news, "available", pd.Timedelta(days=5))
        self.assertTrue(pd.isna(merged.loc[1, "tone"]))
        self.assertEqual(merged.loc[2, "tone"], -3)
        self.assertEqual(merged.loc[7, "tone"], -3)
        self.assertTrue(pd.isna(merged.loc[8, "tone"]))
        self.assertEqual(merged.loc[11, "tone"], 99)

    def test_native_target_uses_future_returns_but_history_cannot(self):
        dates = pd.Series(pd.bdate_range("2019-08-01", periods=120))
        raw = pd.DataFrame(
            {
                "date": dates,
                "previous_date": dates.shift(),
                "return_pct": np.arange(120.0),
            }
        )
        first = price_panel(raw)
        cutoff = first.loc[first.native_row.eq(83), "cutoff_utc"].iloc[0]
        raw.loc[raw.date.ge(cutoff), "return_pct"] += 10_000
        later = price_panel(raw)
        earlier = first.cutoff_utc.le(cutoff)
        for predictor in ("lag_return", "own1", "own20", "own60", "ewma"):
            pd.testing.assert_series_equal(
                first.loc[earlier, predictor], later.loc[earlier, predictor]
            )
        target = first.loc[first.native_row.eq(83)].iloc[0]
        self.assertEqual(target.target_5, np.square(np.arange(83.0, 88.0)).mean())
        self.assertEqual(target.matures_5, dates[87] + pd.Timedelta(days=1))
        raw.loc[85, "return_pct"] = np.nan
        self.assertTrue(np.isnan(price_panel(raw).loc[83, "target_5"]))

    def test_label_embargo(self):
        frame = pd.DataFrame(
            {
                "forecast_date": pd.to_datetime(
                    ["2019-12-13", "2019-12-16", "2022-12-28", "2023-01-03"]
                ),
                "end_5": pd.to_datetime(
                    ["2019-12-19", "2019-12-20", "2023-01-04", "2023-01-09"]
                ),
            }
        )
        np.testing.assert_array_equal(
            assign_split(frame, 5),
            ["train", "embargo_or_end", "embargo_or_end", "later"],
        )

    def test_training_transform_ignores_holdout_extremes(self):
        values = np.array([[0, -4], [2, -3], [4, -2], [6, 10.0]])
        training = np.array([True, True, True, False])
        before = train_design(values, training)
        values[~training] = [1_000_000, 1_000_000]
        after = train_design(values, training)
        for a, b in zip(before, after):
            np.testing.assert_array_equal(a, b)

    def test_garch_filter_does_not_read_future_innovations(self):
        params = {"mu": 0.1, "omega": 0.2, "alpha[1]": 0.12, "beta[1]": 0.8}
        y = np.array([1.0, np.nan, 2.0, 1.0])
        before = garch_next(y, params, 2.1)
        y[2:] = [1000, -1000]
        np.testing.assert_array_equal(before[:2], garch_next(y, params, 2.1)[:2])

    def test_markov_prior_does_not_read_future_returns(self):
        names = ("p[0->0]", "p[1->0]", "const[0]", "const[1]", "sigma2[0]", "sigma2[1]")
        params = np.array([0.95, 0.1, 0, 0, 1, 9])
        transition = np.array([[0.95, 0.05], [0.1, 0.9]])
        y = np.array([1.0, np.nan, 2.0, -3.0])
        before = state_path(y, transition, params[2:4], params[4:], params, names)
        y[2:] = [100, 100]
        after = state_path(y, transition, params[2:4], params[4:], params, names)
        np.testing.assert_array_equal(
            (before @ transition)[:2], (after @ transition)[:2]
        )
        np.testing.assert_allclose(before[1], before[0] @ transition)

    def test_deduplication_and_event_tone_units(self):
        rows = pd.DataFrame(
            {
                "event_id": ["1", "1", "2"],
                "date_added_utc": [
                    "20200102000000",
                    "20200101000000",
                    "20200101030000",
                ],
                "avg_tone": [50, -6, 2],
                "event_root": ["13", "13", "12"],
            }
        )
        stats = daily_event_stats(rows).iloc[0]
        self.assertEqual(stats.tone_event_count, 2)
        self.assertEqual(stats.conflict_tone_mean, -2)
        self.assertEqual(stats.negative_tone_intensity, 3)
        self.assertEqual(stats.positive_tone_intensity, 1)

    def test_bootstrap_does_not_treat_small_contiguous_runs_as_independent(self):
        delta = np.ones(120)
        native = np.arange(120) * 10
        self.assertEqual(
            boot_interval(delta, native, block=20, seed=1)["effective_blocks"], 0
        )
        supported = boot_interval(delta, np.arange(120), block=20, seed=1)
        self.assertEqual(supported["ci_low"], 1)
        self.assertEqual(supported["ci_high"], 1)


if __name__ == "__main__":
    unittest.main()
