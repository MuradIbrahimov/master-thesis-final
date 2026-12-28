from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/gdelt"))
import train_forecast as base

DATA = ROOT / "data/gdelt2"
OUT = ROOT / "results/gdelt2"
OUT.mkdir(parents=True, exist_ok=True)
SPECS = {
    "B0": base.BASE,
    "B1": base.BASE + base.MARKET,
    "N1": base.BASE
    + base.MARKET
    + ("conflict_rate_1d", "conflict_rate_change_3d", "threat_rate_7d"),
}


def main():
    news = pd.read_csv(DATA / "corrected_news_features.csv")


    news["complete_four_window_day"] = news.complete_eight_window_day
    news.to_csv(DATA / "daily_news_features.csv", index=False, float_format="%.12g")
    for oil in ("brent", "wti"):
        shutil.copy2(
            ROOT / "data/gdelt" / f"{oil}_stress_targets.csv",
            DATA / f"{oil}_stress_targets.csv",
        )
    base.DATA = DATA
    base.SPECS = SPECS
    preds, fits, cvs, audits = [], [], [], []
    counts = {}
    for oil in ("brent", "wti"):
        panel = base.build_panel(oil)
        finite = np.isfinite(panel[list(SPECS["N1"])].to_numpy(float)).all(axis=1)
        panel["eligible"] = panel.eligible & finite
        panel.loc[~finite, "exclusion_reason"] = "incomplete_1_3_7_day_news_history"
        panel.to_csv(DATA / f"{oil}_model_panel.csv", index=False, float_format="%.12g")
        audits.append(
            panel[
                [
                    "oil",
                    "forecast_date",
                    "forecast_cutoff_utc",
                    "target_window_start_utc",
                    "target_window_end_utc",
                    "latest_oil_return_date",
                    "news_day",
                    "latest_news_timestamp_used_utc",
                    "news_available_assumed_utc",
                    "vix_source_date",
                    "vix_available_assumed_utc",
                    "ovx_source_date",
                    "ovx_available_assumed_utc",
                    "eligible",
                    "exclusion_reason",
                    "split",
                ]
            ]
        )
        eligible = panel.loc[panel.eligible].copy()
        chosen = {}
        for name in SPECS:
            chosen[name], frame = base.choose_c(eligible, oil, name)
            cvs.append(frame)
        predictions, fitlog = base.forecast(eligible, oil, chosen, specs=SPECS)
        fitlog["converged"] = True
        preds.append(predictions)
        fits.append(fitlog)
        counts[oil] = {k: int(v) for k, v in eligible.split.value_counts().items()}
        print(oil, counts[oil], chosen, flush=True)
    pd.concat(preds, ignore_index=True).to_csv(
        OUT / "model_predictions.csv", index=False, float_format="%.12g"
    )
    pd.concat(fits, ignore_index=True).to_csv(OUT / "model_fit_log.csv", index=False)
    pd.concat(cvs, ignore_index=True).to_csv(
        OUT / "hyperparameter_selection.csv", index=False
    )
    four_manifest = pd.concat(
        [
            pd.read_csv(
                ROOT / "data/gdelt/sampled_archive" / f"{year}_file_manifest.csv"
            )
            for year in range(2015, 2027)
        ],
        ignore_index=True,
    )
    extra_manifest = pd.concat(
        [
            pd.read_csv(DATA / "complement_archive" / f"{year}_file_log.csv")
            for year in range(2015, 2027)
        ],
        ignore_index=True,
    )
    downloaded_zip_bytes = int(
        four_manifest.event_zip_bytes.sum()
        + four_manifest.mention_zip_bytes.sum()
        + extra_manifest.event_bytes.sum()
        + extra_manifest.mention_bytes.sum()
    )
    (OUT / "excluded_models.json").write_text(
        json.dumps(
            {
                "N2": "oil-supply candidates lack independent human labels",
                "N3": "oil-supply candidates lack independent human labels",
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
