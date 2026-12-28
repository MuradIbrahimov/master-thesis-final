import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from experiment import (
    HORIZON,
    ORIGINS,
    OUT,
    TARGETS,
    TRAIN_START,
    forecast_origin,
    verify,
)
from quotes import anchors, parse_vintages, request_details


class AvailabilityTests(unittest.TestCase):
    def test_select_latest_nonmissing_quote_at_vintage(self):
        day = pd.Timestamp("2020-04-18")
        requested, _ = request_details((day,))
        csv = (
            "observation_date,DCOILBRENTEU_20200418,DCOILWTICO_20200418\n"
            "2020-04-09,20.23,22.90\n"
            "2020-04-13,20.23,22.36\n"
            "2020-04-14,19.95,\n"
            "2020-04-20,12,-36.98\n"
        )
        brent, wti = parse_vintages(csv.encode(), requested)
        self.assertEqual(brent[2:4], (pd.Timestamp("2020-04-14"), 19.95))
        self.assertEqual(wti[2:4], (pd.Timestamp("2020-04-13"), 22.36))
        self.assertEqual(wti[1], pd.Timestamp("2020-04-20"))

    def test_wrong_vintage_response_is_rejected(self):
        requested, _ = request_details((pd.Timestamp("2020-04-18"),))
        wrong = b"observation_date,DCOILBRENTEU_20200420,DCOILWTICO_20200418\n"
        with self.assertRaises(ValueError):
            parse_vintages(wrong, requested)

    def test_fallback_is_bounded_and_vintage_is_used_when_present(self):
        cutoffs = pd.to_datetime(["2011-03-20", "2011-04-20"])
        spot = pd.Series(
            [50, 51, 52, 53],
            index=pd.to_datetime(
                ["2011-03-11", "2011-03-14", "2011-04-11", "2011-04-19"]
            ),
        )
        verified = pd.DataFrame(
            {
                "quote_date": [pd.Timestamp("2011-04-14")],
                "quote": [55],
                "vintage_date": [pd.Timestamp("2011-04-18")],
            },
            index=cutoffs[1:],
        )
        rows = anchors(spot, cutoffs, verified)
        self.assertEqual(rows.quote.tolist(), [50, 55])
        self.assertEqual(rows.quote_source.tolist(), ["8_day_proxy", "ALFRED"])
        with self.assertRaises(KeyError):
            anchors(spot, cutoffs, verified.iloc[:0])


class ExperimentTests(unittest.TestCase):
    def test_each_training_label_uses_its_own_quote_and_forecast_is_in_levels(self):
        origin = ORIGINS[0]
        idx = pd.period_range(TRAIN_START, origin - HORIZON, freq="M")
        train = pd.DataFrame(
            {
                "price_change": np.linspace(0, 1, len(idx)),
                "quote_gap": np.linspace(1, 2, len(idx)),
            },
            index=idx,
        )
        current = pd.DataFrame({"quote": [40]})
        expected = train.price_change - train.quote_gap
        with (
            patch("experiment.design_for", return_value=(train, current, origin)),
            patch("experiment.ridge", return_value=3) as ridge,
        ):
            estimates, _, _ = forecast_origin(pd.DataFrame(), None, origin, fast=True)
        for args in ridge.call_args_list:
            np.testing.assert_array_equal(args.args[0].price_change, expected)
        self.assertEqual(estimates["E0"], 40)
        self.assertEqual(estimates["E4"], 43)

    def test_outputs_match_calendar_and_bootstrap_families(self):
        paths = pd.read_csv(
            OUT / "forecast_paths.csv.gz",
            parse_dates=["cutoff", "quote_date", "vintage_date"],
        )
        verify(paths)
        self.assertEqual(len(paths), 2 * 2 * 6 * len(TARGETS))
        target_start = pd.PeriodIndex(paths.target, freq="M").to_timestamp()
        self.assertTrue(paths.cutoff.lt(target_start).all())
        self.assertTrue(paths.quote_date.lt(paths.cutoff).all())
        self.assertTrue(paths.train_n.between(69, 314).all())
        vintages = paths.loc[paths.quote_source.eq("ALFRED")]
        self.assertEqual(vintages.target.nunique(), 122)
        april = paths.loc[paths.market.eq("WTI") & paths.target.eq("2020-04"), "actual"]
        np.testing.assert_allclose(april, 347.50 / 21)
        tests = pd.read_csv(OUT / "paired_comparisons.csv")
        counts = (
            tests.loc[tests.scope.eq("full_sample")].groupby("family").size().to_dict()
        )
        self.assertEqual(counts, {"primary": 6, "delayed": 6, "exploratory": 12})
        self.assertTrue(tests.holm_p.ge(tests.raw_p).all())
        self.assertTrue(tests.block.eq(6).all())


if __name__ == "__main__":
    unittest.main()
