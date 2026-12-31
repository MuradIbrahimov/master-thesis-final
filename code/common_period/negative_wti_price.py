"""WTI spot price around the negative quote of 20 April 2020 and the returns it rules out."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/figures_and_tables"))
from style import BLUE, GRAY, ORANGE, figure, plt

quotes = pd.read_csv(ROOT / "data/raw/DCOILWTICO.csv")
quotes.columns = ["date", "price"]
quotes = quotes.assign(date=pd.to_datetime(quotes.date), price=pd.to_numeric(quotes.price, errors="coerce")).dropna()
previous = quotes.price.shift()
valid = quotes.price.gt(0) & previous.gt(0)
quotes["log_return"] = 100 * np.log(quotes.price.where(valid) / previous.where(valid))
days = quotes[quotes.date.between("2020-04-17", "2020-04-23")]

plt.rcParams["axes.unicode_minus"] = False
fig, ax = figure(height=2.3)
places = np.arange(len(days))
ax.bar(places, days.price, width=0.55, color=np.where(days.price.lt(0), ORANGE, BLUE))
ax.axhline(0, color=GRAY, lw=0.8)
for x, price in zip(places, days.price):
    ax.annotate(f"{price:.2f}", (x, price), (0, 3 if price > 0 else -3), textcoords="offset points",
                ha="center", va="bottom" if price > 0 else "top")
ax.set_xticks(places, [f"{date.day} April\n" + ("Excluded" if np.isnan(value) else f"{value:+.2f}%")
                       for date, value in zip(days.date, days.log_return)])
ax.annotate("Log return", (0, 0), (-6, -15), xycoords="axes fraction", textcoords="offset points",
            ha="right", va="top", color=GRAY)
ax.set(ylabel="WTI price (USD/bbl)", ylim=(-46, 28), yticks=(-40, -20, 0, 20))
ax.grid(visible=False)
ax.tick_params(axis="x", length=0)
fig.savefig(ROOT / "results/common_period/figures/negative_wti_price.png", dpi=300)
print(days.to_string(index=False))
