"""Fit the oil-only regime and GARCH models once and save their daily states."""

import json
import sys

import numpy as np
import pandas as pd

from inputs import keep_old_rows, use_new_inputs
from scoring import OUT, ROOT, save

sys.path.insert(0, str(ROOT / "code/sentiment"))
import panel
from estimators import fit_oil_only
from panel import MARKETS, START, load_oil
from periods import NEWS_TRAIN_END

use_new_inputs(panel)
STATES, PARAMETERS = OUT / "oil_states.csv", OUT / "oil_state_parameters.json"


def load_states(market):
    """Daily states and the parameters for the multi-step benchmark forecasts."""
    states = pd.read_csv(STATES, parse_dates=["latest_oil_date", "regime_fit_end"])
    states = states[states.market.eq(market)].drop(columns="market").reset_index(drop=True)
    saved = json.loads(PARAMETERS.read_text(encoding="utf-8"))[market]
    return states, (np.array(saved["transition"]), np.array(saved["second_moments"]), saved["garch"])


def main():
    states, parameters, fits, attempts = [], {}, [], []
    for market in MARKETS:
        daily, (transition, second, garch), fitted, tried = fit_oil_only(
            load_oil(market), market, NEWS_TRAIN_END, START)
        states.append(daily.assign(market=market))
        parameters[market] = dict(transition=np.asarray(transition).tolist(),
                                  second_moments=np.asarray(second).tolist(),
                                  garch={k: float(v) for k, v in dict(garch).items()})
        fits += fitted
        attempts += tried
    states = pd.concat(states)
    if STATES.exists():  # the same fit to 2019, so only the new days are added
        old = pd.read_csv(STATES, parse_dates=["latest_oil_date", "regime_fit_end"])
        states = pd.concat([keep_old_rows(old[old.market.eq(m)], states[states.market.eq(m)],
                                          "latest_oil_date", f"{m} states") for m in MARKETS])
        save(states[old.columns], "oil_states")
        return
    save(states, "oil_states")
    PARAMETERS.write_text(json.dumps(parameters, indent=2) + "\n", encoding="utf-8")
    save(pd.DataFrame(fits), "oil_state_fits")
    save(pd.DataFrame(attempts), "oil_state_fit_attempts")


if __name__ == "__main__":
    main()
