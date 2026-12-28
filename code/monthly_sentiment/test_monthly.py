import unittest

import numpy as np
import pandas as pd

from monthly_data import FIRST, month_index, release
from monthly_models import (
    Tone,
    design_for,
    feature_panel,
    filtered_path,
    principal_component,
)
from monthly_scores import bootstrap, compare, metrics


class MonthlyTests(unittest.TestCase):
    def test_release_timestamps_are_causal(self):
        self.assertEqual(release(FIRST, "price"), pd.Timestamp("2001-01-20"))
        self.assertLessEqual(release(FIRST - 1, "text"), release(FIRST, "price"))
        self.assertGreater(release(FIRST, "text"), release(FIRST, "price"))
        self.assertLessEqual(release(FIRST - 2, "macro"), release(FIRST, "price"))
        self.assertGreater(release(FIRST - 1, "macro"), release(FIRST, "price"))
        with self.assertRaises(ValueError):
            month_index(["2000-01-01", "2000-03-01"])

    def test_pca_matches_matlab_scaling_and_orientation(self):
        x = pd.DataFrame({"bert": [1.0, 3.0, 2.0, 4.0], "vader": [2.0, 8.0, 2.5, 9.0]})
        score, weight, share = principal_component(x, np.array([1.0, 0]))
        z = (x - x.mean()) / x.std(ddof=1)
        np.testing.assert_allclose(weight, np.ones(2) / np.sqrt(2))
        np.testing.assert_allclose(score, z.sum(axis=1) / 2)
        self.assertGreater(share, 0.9)
        flipped, _, _ = principal_component(x, -weight)
        np.testing.assert_allclose(score, -flipped)

    def fixture(self):
        dates = pd.period_range("1982-01", "2002-12", freq="M")
        t = np.arange(len(dates))
        text = pd.DataFrame(
            {"bert": np.sin(t / 8), "vader": np.sin(t / 7)}, index=dates
        )
        prices = pd.Series(22 + np.cos(t / 3) + t / 10, index=dates)
        macro = pd.DataFrame(
            {
                "production": 10 + t,
                "wip": 10 + t / 2,
                "inventories": np.cos(t / 2),
            },
            index=dates,
        )
        return text, prices, macro

    def test_future_changes_do_not_enter_pca_or_training(self):
        text, prices, macro = self.fixture()
        build = lambda: feature_panel(prices, macro, prices * 0 + 0.2, "WTI")
        before, current, text_month = design_for(build(), Tone(text), FIRST, 6)
        self.assertEqual(text_month, FIRST - 1)
        self.assertEqual(before.index[-1], FIRST - 6)
        factor, _, _ = Tone(text).at(release(FIRST, "price"))
        self.assertAlmostEqual(
            before.tosi.iloc[0], factor.tosi.loc[before.index[0] - 1]
        )
        text.loc[FIRST:, :] *= 100
        prices.loc[FIRST + 1 :] *= 100
        macro.loc[FIRST - 1 :, :] *= 100
        after, now, _ = design_for(build(), Tone(text), FIRST, 6)
        pd.testing.assert_frame_equal(before, after)
        pd.testing.assert_frame_equal(current, now)

    def test_regime_prior_cannot_read_future_returns(self):
        named = ["p[0->0]", "p[1->0]", "const[0]", "const[1]", "sigma2[0]", "sigma2[1]"]
        params = np.array([0.96, 0.15, 0, 1, 2, 20])
        path, transition, *_ = filtered_path(np.array([1, 2, -1, 4]), params, named)
        changed, *_ = filtered_path(np.array([1, 2, -1, -100]), params, named)
        np.testing.assert_array_equal(
            (path @ transition)[:3], (changed @ transition)[:3]
        )

    def test_metrics_and_matched_dates(self):
        frame = pd.DataFrame(
            {
                "origin_price": [10, 10],
                "actual": [12, 8],
                "prediction": [11, 8],
                "origin": ["2000-12", "2001-01"],
                "target": ["2001-01", "2001-02"],
            }
        )
        result = metrics(frame)
        self.assertEqual(result["mae"], 0.5)
        self.assertAlmostEqual(result["rmse"], np.sqrt(0.5))
        self.assertEqual(result["mspe_ratio"], 0.125)
        self.assertEqual(result["oos_r2"], 0.875)
        self.assertEqual(result["directional_accuracy"], 1)
        with self.assertRaises(AssertionError):
            compare(
                {"a": frame, "b": frame.assign(target=["2001-02", "2001-03"])},
                ("a", "b"),
                {"horizon": 1},
            )

    def test_bootstrap_seed_is_reproducible(self):
        d = np.linspace(-1, 1.5, 120)
        key = ("Brent", 1, "same")
        self.assertEqual(
            bootstrap(d, np.arange(120), 6, key), bootstrap(d, np.arange(120), 6, key)
        )


if __name__ == "__main__":
    unittest.main()
