
import numpy as np
import pandas as pd
from scipy.stats import chi2, norm

import data_and_states as states
from style import MARKETS, TEST, VALIDATION, panel, result

PERIODS = {"training": "Training 2000–15", "validation": VALIDATION, "test": TEST}
GPR_MODELS = {
    "M4": "M4 VIX", "M5": "M5 original GPR", "E1": "E1 general AI-GPR",
    "E2": "E2 Oil GPR", "E3": "E3 keyword GPR",
}


def fmt(value, digits):
    return f"{value:.{digits}f}" if np.isfinite(value) else "—"


def interval(low, high):
    return f"[{low:+.2f}, {high:+.2f}]" if np.isfinite(low) and np.isfinite(high) else "—"


def pvalue(value):
    return f"{value:.4g}" if np.isfinite(value) else "—"


def select(data, columns, digits=None):
    rows = data[list(columns)].rename(columns=columns).copy()
    for col, n in (digits or {}).items():
        rows[col] = rows[col].map(lambda value: fmt(value, n))
    return rows


def hypothesis():
    fits = result("tables/06_brent_wti_model_comparison").set_index(["benchmark", "model"])
    brent_b0 = result("tables/03_model_comparison").iloc[0].bic
    wti = panel("WTI").query("split == 'train'").wti_return_pct.dropna()
    assert len(wti) == 3633
    wti_b0 = len(wti) * (np.log(2 * np.pi * wti.var(ddof=0)) + 1) + 2 * np.log(len(wti))
    rows = [
        ["H1", "BIC for B0 / M1", f"{brent_b0:.1f} / {fits.at[('Brent', 'M1'), 'bic']:.1f}",
         f"{wti_b0:.1f} / {fits.at[('WTI', 'M1'), 'bic']:.1f}", "M1 has lower BIC in both markets"],
    ]
    effects = result("distributions/transition_effect_stability").query(
        "fit_window == @states.ARCHIVE and spec == 'M5'"
    ).set_index(["benchmark", "family", "predictor", "transition"])
    gauss = result("lr_bootstrap/10_lr_bootstrap_summary").iloc[0].add_one_p
    student = result("student_t/student_t_null_bootstrap_summary").set_index("benchmark").add_one_p
    tests = [
        ("H2", "M3", "M1", "gpr", "low_to_high", "LR favors M3 in both; M5 entry p < 0.05 only for Brent Gaussian"),
        ("H3", "M4", "M1", "vix", "high_to_high", "LR favors M4 in both; M5 stay p < 0.05 only for Brent Gaussian"),
        ("H4a", "M5", "M4", None, None, "Incremental GPR passes only for Brent Gaussian"),
        ("H4b", "M5", "M3", None, None, "Incremental VIX passes the nominal test in both"),
    ]
    for h, alt, null, predictor, direction, decision in tests:
        values = []
        for market in MARKETS:
            lr = 2 * (fits.at[(market, alt), "log_likelihood"] - fits.at[(market, null), "log_likelihood"])
            cell = f"{lr:.3f} (p {pvalue(chi2.sf(lr, 2))})"
            if predictor:
                for family, model in [("Gaussian", "M5"), ("Student-t", "M5-t")]:
                    e = effects.loc[(market, family, predictor, direction)]
                    p = 2 * norm.sf(abs(e.effect_pp / e.delta_se_pp))
                    cell += f"; {model} {e.effect_pp:+.2f} pp (p {pvalue(p)})"
            if h == "H4a":
                cell += "; bootstrap p "
                if market == "Brent":
                    cell += f"Gaussian {gauss:.3f}, "
                cell += f"Student-t {student[market]:.2f}"
            values.append(cell)
        extra = {"H2": "; GPR entry", "H3": "; VIX stay", "H4a": "; bootstrap p"}.get(h, "")
        rows.append([h, f"{alt} vs {null}, LR χ²(2){extra}", *values, decision])
    tests = result("comparisons/harmonized_paired_losses").query(
        "split == 'validation' and primary"
    )
    assert len(tests) == 156
    cells = []
    for market in MARKETS:
        d = tests.loc[tests.asset.eq(market)]
        cells.append(f"{d.holm_p.lt(.05).sum()}/{len(d)}; min p {d.holm_p.min():.4f}")
    xle = tests.query("asset == 'XLE'")
    rows.append(["H5", "156 validation comparisons, Holm p", *cells,
                 f"No rejection; XLE {xle.holm_p.lt(.05).sum()}/{len(xle)}, min p {xle.holm_p.min():.4f}"])
    return pd.DataFrame(rows, columns=["Hypothesis", "Test", "Brent", "WTI", "Decision"])


def m5_contrasts():
    boot = result("tables/09_parametric_bootstrap_summary").set_index("experiment")
    keys = {("gpr", "low_to_high"): "gpr_low_high", ("vix", "high_to_high"): "vix_high_high"}
    transition = {"low_to_high": "Low → high", "high_to_high": "High → high"}
    rows = []
    for row in states.contrasts().itertuples():
        key = keys.get((row.predictor, row.transition))
        bounds = "—" if key is None else interval(
            100 * boot.at[key, "bootstrap_ci95_low"], 100 * boot.at[key, "bootstrap_ci95_high"])
        rows.append([row.predictor.upper(), transition[row.transition], f"{100 * row.probability_p10:.2f}",
                     f"{100 * row.probability_p90:.2f}", f"{row.effect_pp:+.2f}",
                     interval(row.delta95_low, row.delta95_high), bounds])
    return pd.DataFrame(rows, columns=["Predictor", "Transition", "P at p10 (%)", "P at p90 (%)",
                                       "Change (pp)", "Delta 95% CI (pp)", "Bootstrap 95% CI (pp)"])


def markov():
    fits = {m: result(f"tables/04_{m.lower()}_parameters").set_index("parameter") for m in ("M1", "M4", "M5")}
    labels = [
        ("P(low → low)", "p[0->0]", None, None),
        ("P(high → low)", "p[1->0]", None, None),
        ("Low-origin logit intercept", None, "p[0->0].tvtp0", "p[0->0].tvtp0"),
        ("High-origin logit intercept", None, "p[1->0].tvtp0", "p[1->0].tvtp0"),
        ("GPR slope, low origin", None, None, "p[0->0].tvtp1"),
        ("GPR slope, high origin", None, None, "p[1->0].tvtp1"),
        ("VIX slope, low origin", None, "p[0->0].tvtp1", "p[0->0].tvtp2"),
        ("VIX slope, high origin", None, "p[1->0].tvtp1", "p[1->0].tvtp2"),
        ("Low-state mean (%)", "const[0]", "const[0]", "const[0]"),
        ("High-state mean (%)", "const[1]", "const[1]", "const[1]"),
        ("Low-state variance (%²)", "sigma2[0]", "sigma2[0]", "sigma2[0]"),
        ("High-state variance (%²)", "sigma2[1]", "sigma2[1]", "sigma2[1]"),
    ]
    rows = []
    for label, *terms in labels:
        cells = [f"{fits[m].at[k, 'estimate']:.{n}f} ({fits[m].at[k, 'std_error']:.{n}f})"
                 if k else "—" for m, k in zip(fits, terms) for n in [2 if "(%)" in label else 4]]
        rows.append([label, *cells])
    return pd.DataFrame(rows, columns=["Parameter", "M1", "M4", "M5"])


def descriptives():
    brent = panel("Brent")
    annual = brent.groupby(brent.date.dt.year.rename("Year")).agg(
        n=("brent_return_pct", "count"), price=("brent_price_usd_per_bbl", "mean"),
        sd=("brent_return_pct", "std")).loc[[2008, 2014, 2015, 2020, 2022, 2026]].reset_index()
    return select(annual, {"Year": "Year", "n": "n", "price": "Mean price (USD/bbl)", "sd": "Return SD (%)"},
                  {"Mean price (USD/bbl)": 2, "Return SD (%)": 2})


def split_moments():
    d = result("tables/02_split_descriptive")
    d.period = d.period.map({"train": PERIODS["training"], "validation": VALIDATION, "test": TEST})
    return select(d, {"oil": "Market", "period": "Period", "n": "n", "mean_pct": "Mean (%)", "sd_pct": "SD (%)",
                      "skewness": "Skewness", "excess_kurtosis": "Excess kurtosis"},
                  {"Mean (%)": 2, "SD (%)": 2, "Skewness": 2, "Excess kurtosis": 2})


def forecasts_short():
    brent = result("tables/05_performance").set_index(["model", "period"])
    wti = result("tables/06_wti_forecast_performance").set_index(["model", "period"])
    rows = []
    for model in ("B0", "B1", "B1-t", "M1", "M3", "M4", "M5"):
        a = [brent.at[(model, p), c] for p, c in [("validation", "qlike"), ("test", "qlike"), ("test", "log_score")]]
        b = [wti.at[(model, p), c] for p, c in [("wti_validation", "qlike"), ("wti_test", "qlike"), ("wti_test", "log_score")]] \
            if model in wti.index.get_level_values("model") else [np.nan] * 3
        rows.append([model, *[fmt(v, 4) for v in a+b]])
    return pd.DataFrame(rows, columns=["Model", "Brent validation QLIKE", "Brent test QLIKE", "Brent test NLL",
                                       "WTI validation QLIKE", "WTI test QLIKE", "WTI test NLL"])


def fit_vs_forecast():
    d = result("ms_garch/primary_training_model_comparison").merge(
        result("ms_garch/forecast_and_residual_diagnostics").query("window == 'primary' and period == 'validation'"),
        on=["market", "model"], validate="one_to_one").set_index(["market", "model"])
    order = ("B1", "B1-t", "M1", "M3", "M4", "M4-t", "M5", "M5-t",
             "MG0-G", "MG0-T", "MG4-G", "MG4-T", "MG5-G", "MG5-T")
    rows = [[model, *[fmt(d.at[(market, model), col], n) for market in MARKETS
                      for col, n in [("bic", 1), ("qlike", 4), ("log_score", 4)]]] for model in order]
    return pd.DataFrame(rows, columns=["Model", "Brent BIC", "Brent QLIKE", "Brent NLL",
                                       "WTI BIC", "WTI QLIKE", "WTI NLL"])


def april():
    d = result("ms_garch/test_sensitivity").query("model in ['B1', 'B1-t', 'M1', 'M5']")
    order = ["original", "exclude_apr20_22", "exclude_mar_may", "exclude_2020"]
    d = d.pivot(index=["benchmark", "model"], columns="scenario", values="qlike").reindex(
        pd.MultiIndex.from_product([MARKETS, ["B1", "B1-t", "M1", "M5"]], names=["benchmark", "model"]))
    return select(d.reset_index(), dict(zip(["benchmark", "model", *order],
        ["Market", "Model", "Full test", "Without 20–22 Apr 2020", "Without Mar–May 2020", "Without 2020"])),
        {title: 4 for title in ("Full test", "Without 20–22 Apr 2020", "Without Mar–May 2020", "Without 2020")})


def april_shares():
    d = result("ms_garch/test_sensitivity").query("model in ['B1', 'M5']").copy()
    total = (d.qlike * d.n).groupby([d.benchmark, d.scenario, d.model]).sum().unstack()
    gap = total["M5"] - total["B1"]
    return {market: 100 * (1 - gap.at[(market, "exclude_apr20_22")] / gap.at[(market, "original")])
            for market in MARKETS}


def data_sources():
    inventory = result("data_update/data_inventory").set_index("variable")
    series = [
        ("Brent spot price", "brent"), ("WTI spot price", "wti"), ("VIX", "vix"), ("OVX", "ovx"),
        ("Daily GPR", "gpr_original"), ("Alternative GPR", "gpr_ai", "gpr_oil", "gpr_keyword_matched"),
        ("US crude production", "us_crude"), ("Commercial crude inventories", "us_crude_stocks_first_print"),
        ("WTI futures spread", "wti_front", "wti_second"), ("Henry Hub gas price", "henry_hub"),
        ("Heating oil spot price", "heating_oil_spot"), ("XLE adjusted price", "xle_adjusted_close"),
        ("XLE and SPY NAV returns", "xle_nav_total", "spy_nav_total"), ("Conflict news", "gdelt_conflict_rate_per_1000"),
    ]
    rows = []
    for label, *keys in series:
        d = inventory.loc[keys]
        provider = d.provider.str.replace(" via Stage 12", "", regex=False)
        period = f"{d.first_observation.min()} to {d.last_observation.max()}"
        rows.append([label, " / ".join(provider.unique()), " / ".join(d.series_id), period,
                     " / ".join(d.frequency.map({"D": "Daily", "M": "Monthly", "W": "Weekly"}).unique())])
    return pd.DataFrame(rows, columns=["Variable", "Provider", "Series ID", "Period", "Frequency"])[
        ["Variable", "Provider", "Series ID", "Frequency", "Period"]]


def windows(state_paths, forecast_paths):
    train = state_paths.query("period == 'training' and family == 'Gaussian'").rename(columns={"benchmark": "market"})
    d = pd.concat([train[["market", "period", "date"]],
                   forecast_paths.query("model == 'B1-t'")[["market", "period", "date"]]])
    w = d.groupby(["market", "period"]).date.agg(["min", "max", "size"]).reindex(
        pd.MultiIndex.from_product([MARKETS, PERIODS], names=["market", "period"])).reset_index()
    w.period = w.period.map(PERIODS)
    return select(w, {"market": "Market", "period": "Period", "min": "Start", "max": "End", "size": "n"})


def predictor_percentiles():
    rows = []
    for market in MARKETS:
        data = panel(market, complete=True).query("split == 'train'")
        for col, name in (("gpr_lag1_calendar_day", "GPR"), ("vix_lag1_observation", "VIX")):
            rows.append([market, name, *[fmt(x, 2) for x in data[col].quantile([.1, .5, .9])]])
    return pd.DataFrame(rows, columns=["Market", "Predictor", "p10", "Median", "p90"])


def models():
    rows = [
        ("B0, B1, B1-t", "Constant variance and Gaussian or Student-t GARCH"),
        ("M1, M2", "Two- and three-state Gaussian Markov models"),
        ("M3, M4, M5", "GPR, VIX, or GPR and VIX transitions"),
        ("M4-t, M5-t", "Student-t Markov switching with VIX or GPR and VIX"),
        ("M6, M7", "VIX and OVX transitions, with GPR in M7"),
        ("E1, E2, E3", "General AI-GPR, Oil GPR and keyword GPR"),
        ("MG0-G, MG0-T", "MS-GARCH with constant transitions"),
        ("MG4-G, MG4-T", "MS-GARCH with VIX transitions"),
        ("MG5-G, MG5-T", "MS-GARCH with GPR and VIX transitions"),
        ("GARCH-G, GARCH-T", "Gaussian and Student-t GARCH benchmarks"),
        ("MS-GARCH-G, MS-GARCH-T", "Gaussian and Student-t switching GARCH benchmarks"),
        ("Constant, Historical, EWMA, HAR", "Simple volatility benchmarks"),
        ("Brent-based HAR, WTI-based HAR", "HAR with oil-market features"),
        ("Ridge, XGBoost, RNN, LSTM", "Regularized regression, boosting and recurrent learners"),
        ("F0, F1, F4, F5", "Own history, risk indices, econometric moments and state probabilities"),
    ]
    return pd.DataFrame(rows, columns=["Model", "Specification"])


def ovx():
    rows = []
    for market in MARKETS:
        root = f"ovx/11a_{market.lower()}"
        scores = result(f"{root}_performance").pivot(index="model", columns="period", values="qlike")
        fits = result(f"{root}_model_fit").loc[lambda d: d.case.str.endswith("_validation")].set_index("model")
        for model, null in (("M4", None), ("M5", "M4"), ("M6", "M4"), ("M7", "M6")):
            m = model + "_new"
            p = np.nan
            if null:
                n = null + "_new"
                p = chi2.sf(2 * (fits.at[m, "llf"] - fits.at[n, "llf"]), fits.at[m, "k"] - fits.at[n, "k"])
            rows.append([market, model, null or "—", pvalue(p), fmt(scores.at[m, "validation"], 4),
                         fmt(scores.at[m, "test"], 4)])
    return pd.DataFrame(rows, columns=["Market", "Model", "LR baseline", "Nominal LR p", "Validation QLIKE", "Test QLIKE"])


def alternative_gpr():
    scenarios = result("tables/07_transition_scenarios").set_index(["model", "transition"])
    forecast = result("tables/07_forecast_performance").pivot(index="model", columns="period", values="qlike")
    rows = []
    for model, label in GPR_MODELS.items():
        row = [label]
        for direction in states.DIRECTIONS:
            r = scenarios.loc[(model, direction)]
            row += [f"{r.difference_pp:+.2f}", interval(r.ci95_low_pp, r.ci95_high_pp)]
        rows.append(row + [fmt(forecast.at[model, "validation"], 4), fmt(forecast.at[model, "exploratory_test"], 4)])
    return pd.DataFrame(rows, columns=["Model", "Entry (pp)", "Entry 95% CI (pp)", "Stay (pp)",
                                       "Stay 95% CI (pp)", "Validation QLIKE", "Test QLIKE"])


def learners():
    d = result("machine_learning/principal_tests")
    d["Value"] = [f"{x:+.4f} (p {p:.4f})" for x, p in zip(d.qlike_delta, d.holm_p)]
    w = d.pivot(index=["asset", "horizon"], columns=["comparison", "model"], values="Value")
    w = w.reindex(columns=pd.MultiIndex.from_product([["garch", "regime"], ["XGBoost", "RNN", "LSTM"]]))
    w.columns = [f"{model} {'vs GARCH-T' if comp == 'garch' else 'F5 vs F4'}" for comp, model in w.columns]
    w.insert(0, "Market and horizon", [f"{asset} H{h}" for asset, h in w.index])
    return w.reset_index(drop=True)


def ms_garch_tables(market):
    states_data = result("ms_garch/state_characteristics").query("window == 'primary' and market == @market")
    state = select(states_data, {"model": "Model", "state": "State", "mean_pct": "Mean (%)",
                                 "reference_sd_pct": "Ref. SD (%)", "omega": "ω", "alpha": "α", "beta": "β"},
                   {"Mean (%)": 2, "Ref. SD (%)": 2, "ω": 5, "α": 5, "β": 5})
    params = result("ms_garch/model_parameters").query("window == 'primary' and market == @market")
    df = params.query("parameter == 'log_df_minus_2'").set_index("model").estimate
    logit = params.loc[params.parameter.str.contains("_logit_to_high_")].copy()
    logit[["Origin", "Term"]] = logit.parameter.str.split("_logit_to_high_", regex=False, expand=True)
    w = logit.pivot(index=["model", "Origin"], columns="Term", values="estimate").reindex(
        pd.MultiIndex.from_product([states_data.model.unique(), ["low", "high"]], names=["model", "Origin"]))
    w["df"] = w.index.get_level_values("model").map(2 + np.exp(df))
    w = select(w.reset_index(), {"model": "Model", "Origin": "Origin", "intercept": "Intercept",
                                 "vix": "VIX", "gpr": "GPR", "df": "df"},
               {"Intercept": 4, "VIX": 4, "GPR": 4, "df": 3})
    return state, w


def diagnostics():
    d = result("tables/02_test_summary")
    d[["Market", "Test"]] = d.Test.str.split(" ", n=1, expand=True)
    left = d.loc[d.Market.eq("Brent"), ["Test", "Test statistic", "P-value"]]
    right = d.loc[d.Market.eq("WTI"), ["Test", "Test statistic", "P-value"]]
    return left.merge(right, on="Test", suffixes=(" Brent", " WTI")).rename(columns={
        "Test statistic Brent": "Brent statistic", "P-value Brent": "Brent p",
        "Test statistic WTI": "WTI statistic", "P-value WTI": "WTI p",
    })


def all_tables(paths, forecast_data):
    g = result("ms_garch/garch_benchmark_fits")
    g["Market and fit end"] = g.market + " " + g.window.map({"primary": "2015", "through2019": "2019"})
    overlap = states.overlap(paths)[1]
    overlap.Period = overlap.Period.replace({"exploratory_test": "test"}).map(PERIODS)
    for col in ("M5 high share", "M5-t high share", "Agreement"):
        overlap[col+" (%)"] = (100 * overlap.pop(col)).map(lambda x: fmt(x, 2))
    overlap["Cohen κ"] = overlap["Cohen κ"].map(lambda x: fmt(x, 2))
    sim = result("comparisons/paired_estimator_summary").query("sample == 'paired vs Student-t estimated df'").copy()
    sim.coverage *= 100
    economic = result("economic_factors/bootstrap_summary").query("stage == 'primary'").copy()
    economic["sample"] = economic["sample"].map({"first_print": "Inventory", "production": "Production", "futures": "Futures spread"})
    allocation = result("applications/illustrative_allocation").query(
        "period == 'later' and cost_bps == 5 and rule in ['Own GARCH', 'Oil volatility', 'Oil regime']")
    connected = result("connectedness/primary_conditional_tests").copy()
    connected.kind = connected.kind.map({"MS": "Markov switching", "MG": "MS-GARCH"})
    brent_states, brent_logits = ms_garch_tables("Brent")
    wti_states, wti_logits = ms_garch_tables("WTI")
    return {
        "descriptive_statistics": descriptives(), "split_moments": split_moments(),
        "predictor_percentiles": predictor_percentiles(), "diagnostic_tests": diagnostics(),
        "garch_estimates": select(g, {"Market and fit end": "Market and fit end", "model": "Model",
                                     "mean_pct": "Mean (%)", "omega": "ω", "alpha": "α", "beta": "β", "df": "df"},
                                 {"Mean (%)": 2, "ω": 5, "α": 5, "β": 5, "df": 3}),
        "markov_estimates": markov(), "hypothesis_tests": hypothesis(), "models_compared": models(),
        "data_sources": data_sources(), "estimation_windows": windows(paths, forecast_data),
        "m5_contrasts": m5_contrasts(), "brent_wti_forecasts": forecasts_short(), "fit_vs_forecast": fit_vs_forecast(),
        "ms_garch_states": brent_states, "ms_garch_states_wti": wti_states,
        "ms_garch_transition_logits": brent_logits, "ms_garch_transition_logits_wti": wti_logits,
        "state_overlap": overlap, "april_2020_influence": april(),
        "monte_carlo": select(sim, {"dgp": "DGP", "estimator": "Estimator", "valid_estimates": "Fits",
                                    "valid_ci": "Intervals", "bias_pp": "Bias (pp)", "rmse_pp": "RMSE (pp)",
                                    "coverage": "Coverage (%)"},
                              {"Bias (pp)": 2, "RMSE (pp)": 2, "Coverage (%)": 2}),
        "appendix_ovx": ovx(), "appendix_alternative_gpr": alternative_gpr(),
        "appendix_economic_factors": select(economic, {"market": "Market", "sample": "Factor", "observed_lr": "LR",
                                                        "valid": "Draws", "p_value": "p", "holm_p": "Holm p"},
                                             {"LR": 3, "p": 4, "Holm p": 4}),
        "appendix_allocation": select(allocation, {"rule": "Rule", "annualized_return_pct": "Return (%)",
                                                  "annualized_volatility_pct": "Volatility (%)",
                                                  "max_drawdown_pct": "Max drawdown (%)", "annualized_turnover_pct": "Turnover (%)"},
                                       {key: 2 for key in ["Return (%)", "Volatility (%)", "Max drawdown (%)", "Turnover (%)"]}),
        "appendix_connectedness": select(connected, {"market": "Market", "kind": "Model", "observed_lr": "LR",
                                                    "valid": "Draws", "p_conditional": "p",
                                                    "holm_conditional_upper": "Holm p"},
                                          {"LR": 3, "p": 4, "Holm p": 4}),
        "appendix_learners": learners(),
    }
