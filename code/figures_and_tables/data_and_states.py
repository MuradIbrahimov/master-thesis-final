import numpy as np
import pandas as pd
import matplotlib.dates as mdates
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
from scipy import stats
from scipy.special import expit

from style import (
    BLUE, ORANGE, GRAY, COLORS, MARKETS, VALIDATION, TEST, csv, export, figure,
    intervals, labels, panel, result, years,
)

DIRECTIONS = ("low_to_high", "high_to_high")
TRANSITIONS = ("P(low → high)", "P(high → high)")
ARCHIVE = "archive_2000–2015"
REFIT = "2000–2019"


def data_figures():
    brent = panel("Brent")
    fig, axes = figure(2, height=3.5, sharex=True)
    for ax, col, label in zip(axes, ("brent_price_usd_per_bbl", "brent_return_pct"),
                              ("Brent price (USD/bbl)", "Brent return (%)")):
        ax.plot(brent.date, brent[col], color=BLUE, lw=0.65)
        ax.set_ylabel(label)
        years(ax)
    export(fig, "brent_price_returns")

    fig, axes = figure(2, height=3.5, sharex=True)
    for ax, market in zip(axes, MARKETS):
        data = panel(market)
        vol = data[f"{market.lower()}_return_pct"].rolling(22).std()
        ax.plot(data.date, vol, color=BLUE)
        ax.set_ylabel("22-return SD (%)")
        labels(ax, market)
        years(ax)
    export(fig, "rolling_volatility")

    fig, axes = figure(2, height=3.5, sharex=True)
    for ax, key in zip(axes, ("vix", "gpr")):
        values = brent[f"{key}_index"]
        ax.plot(brent.date, values, color=BLUE, lw=0.55)
        for which, value in values.quantile([0.1, 0.9]).items():
            ax.axhline(value, label=f"p{which * 100:.0f} = {value:.1f}",
                       ls="--" if which < 0.5 else ":", color=GRAY)
        ax.set_ylabel(key.upper())
        ax.legend(loc="upper left", ncol=2)
        years(ax)
    export(fig, "vix_gpr")

    fig, axes = figure(2, 2, height=4.6)
    acf_fig, acf_axes = figure(2, 2, height=4.2, sharex=True, sharey=True)
    garch = result("ms_garch/garch_benchmark_fits").query("window == 'primary' and model == 'B1-t'")
    for i, market in enumerate(MARKETS):
        data = panel(market, complete=True)
        returns = data.loc[data.split.eq("train"), f"{market.lower()}_return_pct"].dropna().to_numpy()
        mean, sd = returns.mean(), returns.std()
        df = garch.set_index("market").at[market, "df"]
        fits = (("Normal", stats.norm(loc=mean, scale=sd), BLUE),
                ("Student-t", stats.t(df, loc=mean, scale=sd * np.sqrt((df - 2) / df)), ORANGE))
        density, qq = axes[i]
        density.hist(returns, bins=55, density=True, color="#dbe4ed", log=True)
        grid = np.linspace(returns.min(), returns.max(), 500)
        quantiles = (np.arange(len(returns)) + 0.5) / len(returns)
        for label, dist, color in fits:
            density.plot(grid, dist.pdf(grid), label=label, color=color)
            qq.plot(dist.ppf(quantiles), np.sort(returns), color=color)
        density.set_ylim(bottom=0.00002)
        density.set(xlabel="Return (%)", ylabel="Density")
        qq.axline((0, 0), slope=1, color=GRAY, ls=":", lw=0.7)
        qq.set(xlabel="Theoretical quantile (%)", ylabel="Sample quantile (%)")
        labels(density, market)
        if not i:
            density.legend(loc="upper right")
        for col, values in enumerate((returns, returns**2)):
            ax = acf_axes[i, col]
            centered = values - values.mean()
            acf = [centered[k:] @ centered[:-k] / (centered @ centered) for k in range(1, 41)]
            band = 1.96 / np.sqrt(len(values))
            ax.axhspan(-band, band, color="#e0e8ef")
            ax.vlines(range(1, 41), 0, acf, color=BLUE)
            ax.axhline(0, color=GRAY, lw=0.6)
            labels(ax, f"{market} · {'Return' if col == 0 else 'Squared return'}")
            if not col:
                ax.set_ylabel("Autocorrelation")
            if i:
                ax.set_xlabel("Lag (observations)")
    export(fig, "return_distributions")
    export(acf_fig, "return_acf")


def state_paths():
    data = result("distributions/conditional_predictive_paths", ["date"])
    return data.loc[data.spec.eq("M5") & data.fit_window.isin((ARCHIVE, REFIT))].copy()


def transition_paths():
    paths = state_paths()
    pars = result("distributions/conditional_parameters")
    scales = result("distributions/conditional_scaling")
    oil = panel("Brent", complete=True).set_index("date")
    combined = []
    for (family, window), rows in paths.query("benchmark == 'Brent'").groupby(["family", "fit_window"]):
        rows = rows.sort_values("date").set_index("date")
        key = "benchmark == 'Brent' and spec == 'M5' and family == @family and fit_window == @window"
        coef = pars.query(key).set_index("parameter").estimate
        scale = scales.query(key).set_index("predictor")
        raw = oil.loc[rows.index, ["gpr_lag1_calendar_day", "vix_lag1_observation"]]
        z = (raw.set_axis(["gpr", "vix"], axis=1) - scale.fit_mean) / scale.fit_sd
        x = z.assign(intercept=1)[["intercept", "gpr", "vix"]].to_numpy()
        for direction in DIRECTIONS:
            rows[direction] = expit(x @ coef[[f"{direction}_{p}" for p in ("intercept", "gpr", "vix")]])
        previous = rows.filtered_high_probability.shift().iloc[1:]
        expected = (1 - previous) * rows.low_to_high + previous * rows.high_to_high
        error = np.max(np.abs(expected.iloc[1:] - rows.predicted_high_probability.iloc[1:]))
        if error > 2e-8:
            raise ValueError(f"{family}, {window}: stored probability replay differs by {error:g}")
        print(f"{family}, {window}: maximum stored high-state prediction error {error:.3g}")
        combined.append(rows.join(z).reset_index())

    stored = result("tables/04_m5_daily_transitions", ["date"]).set_index("date")
    scale = result("tables/04_training_scaling").set_index("predictor")
    original = result("tables/04_m5_parameters").set_index("parameter").estimate
    z = (oil.loc[stored.index, ["gpr_lag1_calendar_day", "vix_lag1_observation"]]
         .set_axis(["gpr", "vix"], axis=1) - scale.mean_training) / scale.sd_training
    x = z.assign(intercept=1)[["intercept", "gpr", "vix"]].to_numpy()
    rebuilt = np.column_stack([
        expit(-x @ original[[f"p[{state}->0].tvtp{k}" for k in range(3)]])
        for state in range(2)
    ])
    error = np.max(np.abs(rebuilt - stored[list(DIRECTIONS)].to_numpy()))
    if error > 2e-8:
        raise ValueError(f"Original Gaussian M5 stored daily transition error {error:g}")
    print(f"Original Gaussian M5: maximum stored daily transition error {error:.3g}")
    return pd.concat(combined, ignore_index=True)


def overlap(paths):
    states = paths.pivot(index=["benchmark", "period", "date"], columns="family",
                         values="filtered_high_probability").dropna().gt(0.5)
    rows = []
    for (market, period), group in states.groupby(level=["benchmark", "period"]):
        a, b = group["Gaussian"], group["Student-t"]
        agreement = a.eq(b).mean()
        expected = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
        rows.append((market, period, len(group), a.mean(), b.mean(), agreement,
                     (agreement - expected) / (1 - expected) if expected < 1 else np.nan))
    return states, pd.DataFrame(rows, columns=[
        "Market", "Period", "n", "M5 high share", "M5-t high share", "Agreement", "Cohen κ"
    ])


def regime_figures(paths):
    brent = panel("Brent")
    state = paths.query("benchmark == 'Brent' and family == 'Gaussian'").sort_values("date")
    fig, ax = figure(height=2.65)
    ax.plot(brent.date, brent.brent_price_usd_per_bbl, color=GRAY, zorder=2)
    ax.fill_between(state.date, 0, 1, where=state.filtered_high_probability.gt(0.5),
                    transform=ax.get_xaxis_transform(), step="post", color=BLUE, alpha=0.23,
                    label="M5 high state (P > 0.5)")
    ax.set_ylabel("Brent price (USD/bbl)")
    ax.legend(loc="upper left")
    years(ax)
    export(fig, "brent_high_state")

    m2 = result("tables/03_m2_probabilities", ["date"])
    fig, axes = figure(3, height=3.75, sharex=True)
    for ax, state, color in zip(axes, ("Low", "Medium", "High"), COLORS):
        ax.plot(m2.date, m2[f"smoothed_{state.lower()}"], color=color)
        ax.set(ylabel=f"P({state.lower()})", ylim=(-0.03, 1.03))
        years(ax, False)
    export(fig, "appendix_m2_states")

    daily = transition_paths()
    fig, axes = figure(5, height=6.9, sharex=True)
    for family, color in (("Gaussian", BLUE), ("Student-t", ORANGE)):
        rows = daily.loc[daily.family.eq(family)]
        for ax, key in zip(axes[:2], DIRECTIONS):
            for idx, (_, segment) in enumerate(rows.groupby("fit_window", sort=True)):
                ax.plot(segment.date, segment[key], color=color, lw=0.6,
                        label=("M5" if family == "Gaussian" else "M5-t") if not idx else None)
    axes[0].legend(loc="upper left", ncol=2)
    rows = daily.query("family == 'Gaussian'").sort_values("date")
    axes[2].plot(rows.date, rows.observed_return_pct.abs(), color=GRAY, lw=0.5)
    for ax, key in zip(axes[3:], ("gpr", "vix")):
        for _, segment in rows.groupby("fit_window"):
            ax.plot(segment.date, segment[key], color=GRAY, lw=0.55)
    for ax, label in zip(axes, (*TRANSITIONS, "|Return| (%)", "GPR z-score", "VIX z-score")):
        ax.set_ylabel(label)
        years(ax)
    export(fig, "daily_transitions")

    states, summary = overlap(paths)
    fig, axes = figure(2, height=2.85, sharex=True)
    for ax, market in zip(axes, MARKETS):
        rows = states.xs(market).reset_index().set_index("date").sort_index()
        for y, (family, color) in enumerate((("Gaussian", BLUE), ("Student-t", ORANGE))):
            high = rows[family]
            changes = high.loc[high.ne(high.shift())]
            edges = mdates.date2num(changes.index.append(pd.DatetimeIndex([rows.index[-1] + pd.Timedelta(days=1)])))
            ax.broken_barh([(edges[0], edges[-1] - edges[0])], (y - 0.34, 0.68), facecolors="#e6eaee")
            ax.broken_barh(list(zip(edges[:-1][changes], np.diff(edges)[changes])),
                           (y - 0.34, 0.68), facecolors=color)
        k = summary.query("Market == @market").set_index("Period")["Cohen κ"]
        ax.set_yticks([0, 1], ["M5", "M5-t"])
        ax.set_ylim(-0.55, 1.68)
        ax.invert_yaxis()
        years(ax)
        ax.set_ylabel(market)
        for left, period in zip(("2000", "2016", "2020"), ("training", "validation", "exploratory_test")):
            ax.text(pd.Timestamp(f"{left}-05-01"), 1.52, f"κ {k[period]:.2f}", va="center")
    export(fig, "state_overlap")


def contrasts():
    return result("distributions/transition_effect_stability").query(
        "benchmark == 'Brent' and spec == 'M5' and family == 'Gaussian' and fit_window == @ARCHIVE"
    ).copy()


def contrast_figures():
    fig, axes = figure(1, 2, height=2.35)
    rows = contrasts()
    for ax, direction, label in zip(axes, DIRECTIONS, TRANSITIONS):
        data = rows.loc[rows.transition.eq(direction)].set_index("predictor").loc[["vix", "gpr"]]
        x = 100 * data[["probability_p10", "probability_p90"]].to_numpy()
        if direction == DIRECTIONS[0]:
            ax.set_xscale("log")
            ax.set_xlim(x.min() * 0.57, x.max() * 1.75)
            ax.xaxis.set_major_locator(FixedLocator([1, 2, 4, 8]))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
            ax.xaxis.set_minor_formatter(NullFormatter())
        else:
            ax.set_xlim(max(0, x.min() - 12), min(101, x.max() + 10))
        for j, ((start, end), pp) in enumerate(zip(x, data.effect_pp)):
            ax.annotate("", (end, j), (start, j),
                        arrowprops={"arrowstyle": "->", "color": BLUE, "lw": 1.1})
            ax.text(np.sqrt(start * end) if direction == DIRECTIONS[0] else (start + end) / 2,
                    j + 0.14, f"{pp:+.2f} pp", ha="center")
        ax.set(ylim=(-0.45, 1.45), xlabel=f"{label} (%)")
        ax.set_yticks([0, 1], ["VIX", "GPR"])
    export(fig, "m5_percentile_arrows")


    sources = []
    sensitivity = result("tables/06_transition_scenarios").query("model == 'M5'")
    for case, name in {
        "brent_original": "Brent",
        "wti_training": "WTI",
        "brent_2007_training": "Brent from 2007",
        "gpr_lag5_calendar_days": "GPR lag 5 days",
        "gpr_log1p": "Log GPR",
        "vix_lag5_observations": "VIX lag 5 observations",
    }.items():
        rows = sensitivity.loc[sensitivity.case.eq(case)].assign(name=name, family="Gaussian")
        rows[["point", "low", "high"]] = 100 * rows[["p90_minus_p10", "delta_ci95_low", "delta_ci95_high"]].to_numpy()
        sources.append(rows)
    sensitivity = result("tables/09_sensitivity_transition_contrasts").query("model == 'M5'")
    for case, name in (
        ("gpr_7day_proxy", "GPR lag 7 days"),
        ("vix_lag_only", "Prior VIX, original dates"),
        ("vix_lag_only", "Prior VIX, expanded dates"),
        ("gap_exposure", "Calendar gaps"),
    ):
        rows = sensitivity.loc[sensitivity.case.eq(case)].assign(name=name, family="Gaussian")
        rows[["point", "low", "high"]] = 100 * rows[["difference", "ci95_low", "ci95_high"]].to_numpy()
        sources.append(rows)
    order = ["Brent", "WTI", "Brent from 2007", "GPR lag 5 days", "GPR lag 7 days",
             "Log GPR", "Prior VIX, original dates", "Prior VIX, expanded dates",
             "Calendar gaps", "VIX lag 5 observations"]
    forest(entry_stay(pd.concat(sources)), order, "transition_robustness", ("GPR entry (pp)", "VIX stay (pp)"))

    markov = result("distributions/transition_effect_stability").query(
        "fit_window == @ARCHIVE and spec == 'M5'"
    ).copy()
    markov["name"] = markov.benchmark + " " + np.where(markov.family.eq("Gaussian"), "M5", "M5-t")
    markov = markov.rename(columns={"effect_pp": "point", "delta95_low": "low", "delta95_high": "high"})
    mg = result("ms_garch/bootstrap_effects_summary").copy()
    mg["name"] = mg.market + " MG5-" + mg.family
    mg["family"] = mg.family.map({"G": "Gaussian", "T": "Student-t"})
    mg["transition"] = mg.direction.map({"entry": DIRECTIONS[0], "persistence": DIRECTIONS[1]})
    mg = mg.rename(columns={"point_pp": "point", "conditional_percentile95_low": "low",
                            "conditional_percentile95_high": "high"})
    order = [f"{market} {model}" for market in MARKETS for model in ("M5", "M5-t", "MG5-G", "MG5-T")]
    forest(entry_stay(pd.concat([markov, mg])), order, "transition_primary", ("GPR entry (pp)", "VIX stay (pp)"))

    alternative = result("tables/07_transition_scenarios").rename(
        columns={"difference_pp": "point", "ci95_low_pp": "low", "ci95_high_pp": "high"})
    names = {"M4": "M4 VIX", "M5": "M5 original GPR", "E1": "E1 general AI-GPR",
             "E2": "E2 Oil GPR", "E3": "E3 keyword GPR"}
    alternative = alternative.assign(name=alternative.model.map(names), family="Gaussian")
    forest(alternative, list(names.values()), "transition_alternative_gpr",
           ("Risk index entry (pp)", "Risk index stay (pp)"))


def entry_stay(data):
    return data.loc[(data.predictor.eq("gpr") & data.transition.eq(DIRECTIONS[0])) |
                    (data.predictor.eq("vix") & data.transition.eq(DIRECTIONS[1]))]


def forest(data, order, name, xlabels):
    fig, axes = figure(1, 2, height=0.25 * len(order) + 1.05, sharey=True)
    y = {label: i for i, label in enumerate(order)}
    for ax, direction, xlabel in zip(axes, DIRECTIONS, xlabels):
        for family, color in (("Gaussian", BLUE), ("Student-t", ORANGE)):
            rows = data.loc[data.transition.eq(direction) & data.family.eq(family)]
            intervals(ax, rows.point, rows.low, rows.high, rows.name.map(y), color)
        ax.axvline(0, color=GRAY, ls=":")
        ax.set_xlabel(xlabel)
        ax.set_yticks(range(len(order)), order)
    axes[0].set_ylim(len(order) - 0.4, -0.6)
    export(fig, name)


def simulations():
    rows = result("comparisons/paired_estimator_summary").query("sample == 'paired vs Student-t estimated df'")
    order = ["A", "B", "B8", "D", "E"]
    fig, axes = figure(1, 3, height=2.45)
    x = np.arange(len(order))
    for est, color, shift in (("Gaussian", BLUE, -0.18), ("Student-t estimated df", ORANGE, 0.18)):
        d = rows.loc[rows.estimator.eq(est)].set_index("dgp").loc[order]
        for ax, metric, y in zip(axes, ("bias_pp", "rmse_pp", "coverage"),
                                 ("Bias (pp)", "RMSE (pp)", "Coverage (%)")):
            ax.bar(x + shift, d[metric] * (100 if metric == "coverage" else 1), 0.34,
                   label=est, color=color)
            ax.set_ylabel(y)
            ax.set_xticks(x, order)
            ax.set_xlabel("DGP")
    axes[-1].axhline(95, color=GRAY, ls=":")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, 1.2))
    export(fig, "monte_carlo_performance")

    rows = result("monte_carlo/outer_replications_400").query("valid and dgp != 'D'")
    fig, axes = figure(2, 2, height=4.1, sharex=True)
    bins = np.linspace(min(rows.estimate_pp.min(), -4), max(rows.estimate_pp.max(), 4), 35)
    for ax, dgp in zip(axes.flat, ("A", "B", "B8", "E")):
        values = rows.loc[rows.dgp.eq(dgp), "estimate_pp"].dropna()
        ax.hist(values, bins=bins, color=BLUE, alpha=0.8)
        ax.axvline(3.57, color=GRAY, ls="--")
        labels(ax, f"{dgp} · {(values > 3.57).sum()}/{len(values)} above 3.57 ({(values > 3.57).mean():.1%})")
    for ax in axes[-1]:
        ax.set_xlabel("Gaussian GPR entry estimate (pp)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Count")
    export(fig, "monte_carlo_null")


def appendix_data():
    d = result("correlations/correlation_full").query(
        "panel == 'market' and alignment == 'all_exact_interval' and transform == 'signed' and method == 'pearson'")
    names = list(dict.fromkeys(d.left))
    mat = d.pivot(index="left", columns="right", values="correlation").reindex(index=names, columns=names)
    lower = mat.where(np.tri(len(names), dtype=bool))
    fig, ax = figure(height=3.6)
    im = ax.imshow(lower, cmap="RdBu", norm=TwoSlopeNorm(0, -1, 1))
    ax.grid(False)
    ax.set_xticks(range(len(names)), names, rotation=28, ha="right")
    ax.set_yticks(range(len(names)), names)
    for i, j in zip(*np.where(lower.notna())):
        value = lower.iloc[i, j]
        ax.text(j, i, f"{value:.2f}", ha="center", va="center", color="white" if abs(value) > 0.65 else "#222")
    fig.colorbar(im, ax=ax, label="Pearson correlation")
    export(fig, "appendix_correlations")

    d = result("connectedness/monthly_connectedness_figure", ["month"]).query("market == 'Brent'")
    fig, ax = figure(height=2.4)
    ax.plot(d.month, d.s, color=BLUE)
    ax.set_ylabel("Total connectedness (%)")
    years(ax)
    export(fig, "appendix_connectedness")

    d = result("correlations/annual_extraction_figure")
    fig, ax = figure(height=2.65)
    for col, color in zip(("World", "Fixed OPEC basket", "US"), COLORS):
        ax.plot(d.year, d[col], label=col, color=color)
    ax.set_ylabel("Crude extraction (billion bbl)")
    ax.set_xticks(range(2000, 2021, 4))
    ax.legend(ncol=3, loc="upper left")
    export(fig, "appendix_extraction")

    d = panel("Brent", complete=True)
    fig, ax = figure(height=3.05)
    mesh = ax.hexbin(d.gpr_index, d.vix_index, gridsize=42, bins="log", mincnt=1, cmap="Blues")
    ax.set(xlabel="GPR index", ylabel="VIX index")
    fig.colorbar(mesh, ax=ax, label="Count per hexagon")
    export(fig, "appendix_gpr_vix")

    fig, ax = figure(height=2.45)
    design = [
        ("Primary oil", "2000", "2016", "2016", "2020", None),
        ("Historical oil refit", "2000", "2020", None, None, "2020"),
        ("Matched forecasts", "2010", "2016", "2016", "2020", "2020"),
    ]
    for y, (_, first, fit_end, val, val_end, test) in enumerate(design):
        for start, end, color in ((first, fit_end, GRAY), (val, val_end, BLUE),
                                  (test, "2026-10-27", ORANGE)):
            if start:
                ax.hlines(y, pd.Timestamp(start), pd.Timestamp(end), color=color, lw=10)
    for name, color in zip(("Fit", VALIDATION, TEST), (GRAY, BLUE, ORANGE)):
        ax.plot([], [], lw=3, color=color, label=name)
    ax.set(ylim=(2.65, -0.8))
    ax.set_yticks(range(len(design)), [row[0] for row in design])
    years(ax)
    ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1))
    export(fig, "appendix_timeline")


def report_score_figure():
    price = csv("data/raw/DCOILBRENTEU", ["observation_date"]).dropna()
    price = price[price.observation_date.ge("1997-01-01")]
    fig, axes = figure(3, height=4.3, sharex=True, height_ratios=(1.25, 1, 1))
    axes[0].plot(price.observation_date, price.DCOILBRENTEU, color=BLUE)
    axes[0].set(ylabel="Brent (USD per barrel)", ylim=(0, None))
    for ax, file, column, title in (
        (axes[1], "monthly_scores", "finbert", "FinBERT score"),
        (axes[2], "monthly_directions_blind", "oil_direction", "Oil-rule score"),
    ):
        data = csv(f"data/own_sentiment/{file}", ["release"])
        ax.axhline(0, color=GRAY, lw=0.65)
        ax.plot(data.release, data[column], color=GRAY, alpha=0.55, lw=0.6, label="Each report")
        ax.plot(data.release, data[column].rolling(12).mean(), color=ORANGE, lw=1.4,
                label="Mean of the last 12 reports")
        ax.set(ylabel=title, ylim=(-0.65, 0.65))
    axes[1].legend(loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=2, borderaxespad=0)
    years(axes[2], boundaries=False)
    axes[2].set_xlim(pd.Timestamp("1997-01-01"), pd.Timestamp("2026-12-31"))
    export(fig, "report_score")
