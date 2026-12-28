import unittest

import numpy as np
import pandas as pd

from timing import (
    CLOCKS,
    FIRST,
    OUT,
    Tone,
    panel_for,
    predict,
    quotes,
    timeline,
    verify,
)


from audit_archive import archived_schedule


class TimingTests(unittest.TestCase):
    def test_calendar(self):
        for date in ("2005-01", "2008-09", "2015-12", "2020-03"):
            at = pd.Period(date, "M")
            for h, fast in CLOCKS.values():
                row = timeline(at, h, fast)
                self.assertEqual(row["fully_future"], h == 2)
                self.assertEqual(row["cutoff_utc"].day, 20)
                self.assertEqual(row["latest_training_target"], date)
                self.assertEqual(row["text_reference"], str(at - int(not fast)))
                self.assertEqual(row["macro_reference"], str(at - 2))

    def test_april(self):
        price, raw = quotes("WTI")
        self.assertAlmostEqual(raw.loc["2020-04", "minimum"], -36.98)
        self.assertAlmostEqual(price.loc["2020-04"], 347.50 / 21, places=5)

    def test_future_shock(self):
        dates = pd.period_range("1982-01", "2005-12", freq="M")
        rng = np.random.default_rng(550)
        prices = pd.Series(np.exp(3 + rng.normal(0, 0.12, len(dates))), index=dates)
        macro = pd.DataFrame(
            rng.uniform(1, 10, (len(dates), 3)),
            index=dates,
            columns=["production", "wip", "inventories"],
        )
        sentiment = pd.DataFrame(
            rng.normal(size=(len(dates), 2)), index=dates, columns=["bert", "vader"]
        )

        def simulate():
            panel = panel_for(prices, macro, "WTI", "nominal_monthly")
            return predict(panel, Tone(sentiment), FIRST, 2, False)

        before = simulate()
        prices.loc[FIRST + 1 :] *= 2
        macro.loc[FIRST - 1 :] *= 2
        sentiment.loc[FIRST:] *= -5
        after = simulate()
        self.assertEqual(before, after)

    def test_saved_design(self):
        self.assertEqual(archived_schedule().forecast_rows.sum(), 23012)

    def test_pairs(self):
        paths = pd.read_csv(OUT / "forecast_paths.csv.gz")
        verify(paths)
        self.assertEqual(len(paths), 246 * 2 * (3 * 7 + 2 * 8))
        self.assertTrue(
            paths.loc[paths.scenario.str.startswith("forward"), "fully_future"].all()
        )
        self.assertTrue(
            paths.loc[paths.scenario.str.startswith("forward"), "train_n"]
            .between(69, 314)
            .all()
        )
        self.assertTrue(
            paths.groupby(["market", "scenario", "target"]).actual.nunique().eq(1).all()
        )
        with self.assertRaises(AssertionError):
            verify(paths.iloc[1:])


if __name__ == "__main__":
    unittest.main()
