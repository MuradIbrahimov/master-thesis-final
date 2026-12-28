"""Tests of the common-period code. Run with: python -m pytest code/common_period"""

import sys

import numpy as np
import pandas as pd
import pytest

from scoring import OUT, ROOT, compare
from periods import (NEWS_TRAIN_END, TEST_END, TEST_START, TRAIN_END, UNSEEN_START, fit_windows, label)

sys.path.insert(0, str(ROOT / "code/sentiment"))
from estimators import learners
from panel import GROUPS

PATHS = {
    "daily_volatility_paths.csv": (["market", "refit"], ["model"]),
    "conflict_news_paths.csv.gz": (["market", "horizon", "refit"], ["model", "group"]),
    "conflict_prices_paths.csv.gz": (["market", "horizon"], ["model", "group"]),
    "report_score_paths.csv": (["market", "target", "refit"], ["score"]),
}


def days(*values):
    return pd.Series(pd.to_datetime(values))


def test_label_uses_the_whole_target():
    forecast = days("2019-12-30", "2019-12-30", "2020-01-02", "2026-11-24", "2026-11-24")
    end = days("2019-12-31", "2020-01-02", "2020-01-03", "2026-11-30", "2026-12-01")
    assert list(label(forecast, end)) == ["train", "", "test", "test", ""]
    with pytest.raises(ValueError):
        label(forecast, end, pd.Timestamp("2020-01-02"))


def test_targets_unknown_at_the_first_forecast_are_rejected():
    split = ["train", "test"]
    with pytest.raises(ValueError):
        list(fit_windows(days("2020-01-05", "2020-01-10"), days("2019-12-20", "2020-01-02"), split))


def test_yearly_refits_only_use_earlier_years():
    dates = pd.Series(pd.bdate_range("2018-01-01", "2023-06-30"))
    split = label(dates, dates)
    for seen, held in fit_windows(dates + pd.Timedelta(days=1), dates, split, yearly=True):
        assert dates[seen].max().year < dates[held].min().year


@pytest.mark.parametrize("name", PATHS)
def test_saved_forecasts_share_dates_and_periods(name):
    keys, models = PATHS[name]
    paths = pd.read_csv(OUT / name, parse_dates=["date"])
    assert paths.date.min() >= TEST_START
    assert pd.to_datetime(paths.get("target_end", paths.date)).max() <= TEST_END < UNSEEN_START
    for _, part in paths.groupby(keys):
        dates = part.groupby(models).date.apply(tuple)
        assert dates.nunique() == 1
    if "last_training_target" in paths:
        once = paths[paths.refit.eq("once")] if "refit" in paths else paths
        last = NEWS_TRAIN_END if name.startswith("conflict") else TRAIN_END
        assert pd.to_datetime(once.last_training_target).max() <= last


def test_scaling_and_fitting_ignore_test_rows():
    rng = np.random.default_rng(1)
    terms, n = GROUPS["S3"], 400
    frame = pd.DataFrame(rng.lognormal(size=(n, len(terms))), columns=list(terms))
    frame["target_5"], frame["split_5"] = rng.lognormal(size=n), ""
    training = np.arange(n) < 300
    changed = frame.copy()
    changed.loc[301:, [*terms, "target_5"]] *= 1000
    before, after = (learners(f, training, 5, terms)[0] for f in (frame, changed))
    for model in before:
        np.testing.assert_allclose(before[model][:301], after[model][:301])


def test_models_on_different_dates_cannot_be_compared():
    frame = pd.DataFrame(dict(date=pd.bdate_range("2020-01-01", periods=100), position=range(100),
                              actual=1.0, loss=0.5))
    assert compare(frame, frame, model="same")["difference"] == 0
    with pytest.raises(ValueError):
        compare(frame, frame.iloc[1:], model="shorter")


def test_hybrid_and_xle_models_use_the_common_period():
    dates = pd.read_csv(OUT / "hybrid_dates.csv")
    assert pd.to_datetime(dates.last_training_target).max() <= TRAIN_END
    assert pd.to_datetime(dates.first_test).min() >= TEST_START
    assert pd.to_datetime(dates.last_test_target).max() <= TEST_END
    scores = pd.read_csv(OUT / "hybrid_scores.csv").groupby(["asset", "horizon"]).n
    assert (scores.nunique() == 1).all()


@pytest.mark.parametrize("name", ["monthly_sentiment", "monthly_sentiment_separate_scores",
                                  "monthly_sentiment_same_end"])
def test_monthly_sentiment_uses_the_same_months_in_both_starts(name):
    path = ROOT / f"data/common_period/{name}_paths.csv"
    if not path.exists():
        pytest.skip("the monthly forecasts are not in the repository")
    paths = pd.read_csv(path)
    fixed = paths[paths.version.eq("one fit through 2019")]
    assert (pd.PeriodIndex(fixed.last_training_target, freq="M") <= pd.Period("2019-12", "M")).all()
    assert fixed.date.min() >= "2020-02-01" and paths.date.max() <= "2026-11-01"
    for _, group in paths.groupby(["market", "version"]):
        assert group.groupby("model").date.apply(tuple).nunique() == 1
        assert group.groupby("date").actual.nunique().eq(1).all()


def test_side_checks_agree_with_the_main_scores():
    main = pd.read_csv(OUT / "daily_volatility_scores.csv").query("refit == 'once'").set_index(["market", "model"])
    checks = pd.read_csv(OUT / "sensitivity_checks.csv").set_index("case")
    index = pd.read_csv(OUT / "alternative_gpr_checks.csv").set_index("index")
    for market in ("Brent", "WTI"):
        for column, model in (("loss_benchmark", "M4"), ("loss_extended", "M5")):
            assert checks.at[market, column] == pytest.approx(main.at[(market, model), "qlike"], abs=1e-4)
    assert index.at["GPR", "loss_extended"] == pytest.approx(main.at[("Brent", "M5"), "qlike"], abs=1e-4)
    for table in ("sensitivity_checks", "alternative_gpr_checks", "garch_checks", "state_model_checks"):
        dates = pd.read_csv(OUT / f"{table}.csv")
        assert set(dates.first_date) == {"2020-01-02"} and set(dates.last_date) == {"2026-11-30"}


def test_states_agree_with_the_m5_transition_changes():
    changes = pd.read_csv(OUT / "hypotheses_transition_changes.csv").query("family == 'Gaussian'")
    effects = pd.read_csv(OUT / "markov_effects.csv").query("model == 'M5'")
    for row in changes.itertuples():
        kind, move = (("gpr", "low_to_high") if row.change == "gpr_entry" else ("vix", "high_to_high"))
        other = effects.query("case == @row.market and predictor == @kind and transition == @move")
        assert 100 * other.p90_minus_p10.item() == pytest.approx(row.effect_pp, abs=0.02)
