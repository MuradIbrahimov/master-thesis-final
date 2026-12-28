import unittest

import numpy as np
import pandas as pd

from price_design import GROUPS, native_targets
from price_models import fit_ridge, ms_garch_projection
from run_price import training_mask
from news_data import SENTIMENT
from panel import VALID_START


class PriceTests(unittest.TestCase):
    def test_negative_wti_and_rebound_stay_in_dollar_targets(self):
        days = pd.to_datetime(["2020-04-17", "2020-04-20", "2020-04-21", "2020-04-22"])
        quotes = pd.DataFrame(
            {
                "date": days,
                "price": [18.31, -36.98, 8.91, 13.64],
                "previous_price": [19.87, 18.31, -36.98, 8.91],
                "return_pct": [-8, np.nan, np.nan, 42.58],
            }
        )
        targets = native_targets(quotes, 1)
        np.testing.assert_allclose(
            targets.actual_change.iloc[:3], [-55.29, 45.89, 4.73]
        )
        np.testing.assert_allclose(targets.actual_price.iloc[:3], [-36.98, 8.91, 13.64])
        np.testing.assert_array_equal(targets.log_return_missing, [0, 1, 1, 0])
        self.assertEqual(
            targets.label_available_utc.iloc[0], pd.Timestamp("2020-04-21")
        )

    def test_native_targets_and_training_embargo(self):
        dates = pd.bdate_range("2019-12-02", "2020-01-15")
        quote = pd.Series(np.arange(len(dates), dtype=float))
        raw = pd.DataFrame(
            {
                "date": dates,
                "price": quote,
                "previous_price": quote - 1,
                "return_pct": 1.0,
            }
        )
        targets = native_targets(raw, 5)
        np.testing.assert_allclose(targets.actual_change.dropna(), 5)
        fit = targets.loc[training_mask(targets, VALID_START)]
        self.assertLess(fit.label_available_utc.max(), VALID_START)
        self.assertLessEqual(fit.target_date.max(), pd.Timestamp("2019-12-19"))
        raw.loc[raw.date.gt("2019-12-10"), "price"] *= 100
        after = native_targets(raw, 5)
        cols = ["change_1", "change_mean5", "origin_price"]
        before = targets.forecast_date.le("2019-12-10")
        pd.testing.assert_frame_equal(
            targets.loc[before, cols], after.loc[before, cols]
        )

    def test_state_projection_never_reads_targets(self):
        theta = np.array([-2.7, 2.5, 0.1, 0.0, 0.85, 0.3, -0.5, 1.5, 0.7, 0.5])
        change = np.array([0.1, -0.2, 0.3, 0.1, 0.5])
        first = ms_garch_projection(change, theta)
        second = ms_garch_projection(np.r_[change[:3], 500, -1000], theta)
        for key in first:
            np.testing.assert_array_equal(first[key][:3], second[key][:3])

    def test_incremental_specs_hold_intensity_and_other_inputs_fixed(self):
        for low, high in (("P3I", "P3"), ("P4I", "P4")):
            self.assertTupleEqual(GROUPS[high], (*GROUPS[low], *SENTIMENT))
        self.assertTupleEqual(GROUPS["P2"], (*GROUPS["P2V"], "prior_high"))

    def test_ridge_direct_change_allows_negative_predictions(self):
        x = np.arange(6.0).reshape(-1, 1)
        y = 2 * x[:, 0] - 3
        np.testing.assert_allclose(fit_ridge(x, y, x, alpha=0), y)


if __name__ == "__main__":
    unittest.main()
