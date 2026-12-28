"""One table for the six main tests, from the saved results of each experiment."""

import pandas as pd

from scoring import OUT, holm, save

EXPERIMENTS = {
    "daily_volatility": ("GPR and VIX regimes: M5 against Student-t GARCH", "next return", "QLIKE"),
    "conflict_news": ("Conflict-news tone: ridge S3 against S2", "next 5 returns", "QLIKE"),
    "report_score": ("Oil-report sentiment: P2 against P1", "mean of next 20 quotes", "MSPE"),
}
COLUMNS = ["question", "market", "horizon", "loss", "n", "first_date", "last_date",
           "loss_benchmark", "loss_extended", "difference", "low95", "high95", "raw_p", "holm_p"]


def table(kind):
    parts = []
    for name, (question, horizon, loss) in EXPERIMENTS.items():
        rows = pd.read_csv(OUT / f"{name}_{kind}.csv")
        parts.append(rows.assign(question=question, horizon=horizon, loss=loss))
    result = holm(pd.concat(parts, ignore_index=True))[COLUMNS]
    if len(result) != 6:
        raise ValueError("The main family has six tests")
    result["better"] = result.difference.lt(0) & result.holm_p.lt(0.05)
    return result


def main():
    for kind, name in (("main", "main_table"), ("yearly", "main_table_refit_every_january")):
        result = table(kind)
        save(result, name)
        print(result.drop(columns=["first_date", "last_date"]).to_string(index=False))


if __name__ == "__main__":
    main()
