"""Score the forecasts dated 28 October to 30 November 2026 on their own."""

import pandas as pd

from same_end import pairs
from scoring import OUT, compare, save
from periods import FRESH_START, TEST_END


def main():
    if (OUT / "fresh_check.csv").exists():
        raise SystemExit("The fresh check was already done. Its result is not changed.")
    rows, without_target = [], []
    for meta, block, *models in pairs("once"):
        kept = [m[pd.to_datetime(m.date).ge(FRESH_START)].assign(date=lambda x: pd.to_datetime(x.date)) for m in models]
        if len(kept[0]):
            rows.append(compare(*kept, block, **meta))
        else:
            without_target.append(dict(market=meta["market"], test=meta["test"], n=0))
    table = pd.DataFrame(rows + without_target)
    if pd.to_datetime(table.last_date).max() > TEST_END:
        raise ValueError("A forecast ends after the test period")
    save(table[["market", "test", "n", "first_date", "last_date", "loss_benchmark", "loss_extended", "difference"]],
         "fresh_check")
    print(table.to_string())


if __name__ == "__main__":
    main()
