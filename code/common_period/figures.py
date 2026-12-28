"""Thesis figures on the common period: fit 2000 to 2019, test 2020 to 30 November 2026."""

import sys

import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from matplotlib.colors import SymLogNorm
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
from scipy import stats

from daily_volatility import load
from inputs import NEW, ROOT, new_gpr
from periods import TRAIN_END
from scoring import OUT

sys.path.insert(0, str(ROOT / "code/figures_and_tables"))
from style import BLUE, GRAY, ORANGE, figure, intervals, labels, plt

MARKETS = ("Brent", "WTI")
END = pd.Timestamp("2026-11-30")
TEST = pd.Timestamp("2020-01-01")


def read(name, dates=()):
    return pd.read_csv(OUT / f"{name}.csv", parse_dates=list(dates))


def export(fig, name):
    (OUT / "figures").mkdir(exist_ok=True)
    fig.savefig(OUT / f"figures/{name}.png", dpi=300)
    plt.close(fig)


def years(ax, step=4, mark=True, left=pd.Timestamp("2000-01-01")):
    ax.xaxis.set_major_locator(mdates.YearLocator(step))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_xlim(left, END)
    if mark:
        ax.axvline(TEST, color=GRAY, ls="--", lw=0.65)


def quotes(market):
    data = pd.read_csv(NEW / f"data/cross_market/{market.lower()}_price_returns.csv", parse_dates=["date"])
    return data[data.date.le(END)]


def data_figures():
    brent = quotes("Brent")
    fig, axes = figure(2, height=3.5, sharex=True)
    axes[0].plot(brent.date, brent.price, color=BLUE, lw=0.65)
    axes[0].set_ylabel("Brent price (USD/bbl)")
    axes[1].plot(brent.date, brent.return_pct, color=BLUE, lw=0.65)
    axes[1].set_ylabel("Brent return (%)")
    for ax in axes:
        years(ax)
    export(fig, "brent_price_returns")

    fig, axes = figure(2, height=3.5, sharex=True)
    for ax, market in zip(axes, MARKETS):
        data = quotes(market)
        ax.plot(data.date, data.return_pct.rolling(22).std(), color=BLUE)
        ax.set_ylabel("22-return SD (%)")
        labels(ax, market)
        years(ax)
    export(fig, "rolling_volatility")

    vix = pd.read_csv(NEW / "data/data_update/processed/observations.csv", low_memory=False,
                      parse_dates=["observation_date"])
    vix = vix[vix.variable.eq("vix")].set_index("observation_date").value.dropna()
    gpr = new_gpr().set_index("date").GPRD
    fig, axes = figure(2, height=3.5, sharex=True)
    for ax, name, series in zip(axes, ("VIX", "GPR"), (vix, gpr)):
        values = brent.date.map(series)
        ax.plot(brent.date, values, color=BLUE, lw=0.55)
        for which, value in values.quantile([0.1, 0.9]).items():
            ax.axhline(value, label=f"p{which * 100:.0f} = {value:.1f}", ls="--" if which < 0.5 else ":", color=GRAY)
        ax.set_ylabel(name)
        ax.legend(loc="upper left", ncol=2)
        years(ax)
    export(fig, "vix_gpr")


def training_returns():
    parameters = read("daily_volatility_parameters")
    nu = parameters.query("model == 'B1-t' and parameter == 'nu'").drop_duplicates("market").set_index("market").estimate
    fig, axes = figure(2, 2, height=4.6)
    acf_fig, acf_axes = figure(2, 2, height=4.2, sharex=True, sharey=True)
    for i, market in enumerate(MARKETS):
        data = load(market)
        returns = data.loc[data.date.le(TRAIN_END), "brent_return_pct"].to_numpy()
        mean, sd, df = returns.mean(), returns.std(), nu[market]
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


def percentile_arrows():
    effects = read("markov_effects").query("case == 'Brent' and model == 'M5'")
    # The two effects of the hypothesis table come from its own fit, which differs in the last digits.
    stated = read("hypotheses_transition_changes").query("market == 'Brent' and family == 'Gaussian'")
    stated = {("gpr", "low_to_high"): stated.effect_pp.iloc[0], ("vix", "high_to_high"): stated.effect_pp.iloc[1]}
    fig, axes = figure(1, 2, height=2.35)
    for ax, direction, label in zip(axes, ("low_to_high", "high_to_high"), ("P(low → high)", "P(high → high)")):
        d = effects[effects.transition.eq(direction)].set_index("predictor").loc[["vix", "gpr"]]
        x = 100 * d[["probability_p10", "probability_p90"]].to_numpy()
        entry = direction == "low_to_high"
        if entry:
            ax.set_xscale("log")
            ax.set_xlim(x.min() * 0.57, x.max() * 1.75)
            ax.xaxis.set_major_locator(FixedLocator([1, 2, 4, 8]))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.xaxis.set_minor_formatter(NullFormatter())
        else:
            ax.set_xlim(max(0, x.min() - 12), min(101, x.max() + 10))
        for j, (start, end) in enumerate(x):
            change = stated.get((d.index[j], direction), end - start)
            ax.annotate("", (end, j), (start, j), arrowprops={"arrowstyle": "->", "color": BLUE, "lw": 1.1})
            ax.text(np.sqrt(start * end) if entry else (start + end) / 2, j + 0.14, f"{change:+.2f} pp", ha="center")
        ax.set(ylim=(-0.45, 1.45), xlabel=f"{label} (%)")
        ax.set_yticks([0, 1], ["VIX", "GPR"])
    export(fig, "m5_percentile_arrows")


def test_paths():
    paths = read("daily_volatility_paths", ["date"]).query("refit == 'once'")
    looks = (("B1-t", GRAY, ":"), ("M1", "#337d70", "--"), ("M4", ORANGE, "-"), ("M5", BLUE, "-"))
    fig, axes = figure(2, height=4.2, sharex=True)
    cum_fig, cum_axes = figure(2, height=4.2, sharex=True)
    for ax, cum, market in zip(axes, cum_axes, MARKETS):
        d = paths[paths.market.eq(market)]
        loss = d.pivot(index="date", columns="model", values="loss")
        for model, color, ls in looks:
            one = d[d.model.eq(model)]
            ax.plot(one.date, one.predicted_second_moment_pct2**0.5, color=color, ls=ls, lw=0.7, label=model)
            if model != "B1-t":
                cum.plot(loss.index, (loss[model] - loss["B1-t"]).cumsum(), color=color, ls=ls, label=model)
        cum.axhline(0, color=GRAY, ls=":", lw=0.65)
        ax.set_ylabel("Predicted SD (%)")
        cum.set_ylabel("Cumulative ΔQLIKE")
        for a in (ax, cum):
            labels(a, market)
            years(a, 1, mark=False, left=TEST)
    for f, a in ((fig, axes), (cum_fig, cum_axes)):
        f.legend(*a[0].get_legend_handles_labels(), ncol=4, loc="outside upper center")
    export(fig, "predicted_volatility")
    export(cum_fig, "cumulative_qlike")


def forest(rows, order, name, xlabels, height=0.25):
    fig, axes = figure(1, 2, height=height * len(order) + 1.05, sharey=True)
    y = {label: i for i, label in enumerate(order)}
    for ax, column, xlabel in zip(axes, rows.panel.unique(), xlabels):
        d = rows[rows.panel.eq(column)]
        for color in d.color.unique():
            u = d[d.color.eq(color)]
            intervals(ax, u.point, u.low, u.high, u.name_.map(y), color)
        ax.axvline(0, color=GRAY, ls=":")
        ax.set_xlabel(xlabel)
        ax.set_yticks(range(len(order)), order)
    axes[0].set_ylim(len(order) - 0.4, -0.6)
    export(fig, name)


def effect_figures():
    e = read("markov_effects").query("model == 'M5'")
    e = e[(e.predictor.eq("gpr") & e.transition.eq("low_to_high")) | (e.predictor.eq("vix") & e.transition.eq("high_to_high"))]
    rows = pd.DataFrame(dict(name_=e.case, panel=e.predictor, point=100 * e.p90_minus_p10,
                             low=100 * e.delta_ci95_low, high=100 * e.delta_ci95_high, color=BLUE)).sort_values("panel")
    order = ["Brent", "WTI", "Brent from 2007", "GPR lag 5 days", "GPR lag 7 days", "Log GPR",
             "VIX lag 5 observations", "All return dates"]
    forest(rows, order, "transition_robustness", ("GPR entry (pp)", "VIX stay (pp)"))

    h = read("hypotheses_transition_changes")
    student = h.family.eq("Student-t")
    rows = pd.DataFrame(dict(name_=h.market + np.where(student, " M5-t", " M5"), panel=h.change, point=h.effect_pp,
                             low=h.low_pp, high=h.high_pp, color=np.where(student, ORANGE, BLUE))).sort_values("panel")
    forest(rows, [f"{m} {s}" for m in MARKETS for s in ("M5", "M5-t")], "transition_primary",
           ("GPR entry (pp)", "VIX stay (pp)"))


def switching_figures():
    paths = read("state_paths", ["date"]).query("model == 'MG5-T' and period == 'test'")
    fig, axes = figure(2, height=3.7, sharex=True)
    for ax, market in zip(axes, MARKETS):
        d = paths[paths.market.eq(market)]
        ax.plot(d.date, d.filtered_high_probability, color=BLUE)
        labels(ax, market)
        ax.set_ylabel("MG5-T filtered P(high)")
        years(ax, 1, mark=False, left=TEST)
    export(fig, "ms_garch_states")

    d = read("daily_volatility_supporting").query("benchmark == 'B1-t'")
    models = ["MG0-G", "MG0-T", "MG4-G", "MG4-T", "MG5-G", "MG5-T"]
    rows = pd.DataFrame(dict(name_=d.extended, panel=d.market, point=d.difference, low=d.low95, high=d.high95,
                             color=np.where(d.extended.str.endswith("T"), ORANGE, BLUE))).sort_values("panel")
    forest(rows, models, "ms_garch_against_garch", ("Brent · ΔQLIKE", "WTI · ΔQLIKE"), 0.3)


def news_figures():
    d = read("conflict_news_supporting").query("test == 'tone' and model == 'Ridge'")
    main = read("conflict_news_main")
    d = pd.concat([d, main])
    fig, axes = figure(1, 2, height=2.4, sharex=True, sharey=True)
    for ax, market in zip(axes, MARKETS):
        u = d[d.market.eq(market)].set_index("horizon").loc[[1, 5, 20]]
        intervals(ax, u.difference, u.low95, u.high95, range(3), BLUE)
        ax.axvline(0, color=GRAY, ls=":")
        ax.set_yticks(range(3), ["1", "5", "20"])
        ax.set_xlabel(f"{market} · ΔQLIKE (S3 − S2)")
    axes[0].set_ylabel("Horizon (observations)")
    axes[0].set_ylim(2.5, -0.5)
    export(fig, "incremental_tone")

    scores = read("conflict_prices_scores")
    walk = scores.query("model == 'Random walk'").set_index(["market", "horizon"]).mspe
    scores["relative"] = np.sqrt(scores.mspe / scores.set_index(["market", "horizon"]).index.map(walk))
    series = (("Historical drift", "benchmark", "Drift", GRAY, "x"),
              ("AR price change", "benchmark", "AR price change", "#337d70", "^"),
              ("MS-GARCH mean", "benchmark", "MS-GARCH mean", "#825b9b", "D"),
              ("Ridge", "P5", "Ridge P5", BLUE, "o"), ("XGBoost", "P5", "XGBoost P5", ORANGE, "s"))
    fig, axes = figure(1, 2, height=2.9, sharey=True)
    for ax, market in zip(axes, MARKETS):
        for model, group, title, color, marker in series:
            u = scores[scores.market.eq(market) & scores.model.eq(model) & scores.group.eq(group)].set_index("horizon")
            ax.plot(range(3), u.loc[[1, 5, 20]].relative, color=color, marker=marker, markersize=3, label=title)
        ax.axhline(1, color=GRAY, ls="--", lw=0.7)
        labels(ax, market)
        ax.set_xticks(range(3), ["1", "5", "20"])
        ax.set_xlabel("Forecast horizon (observations)")
    axes[0].set_ylabel("RMSE / random walk RMSE")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=5)
    export(fig, "relative_rmse")


def appendix():
    d = pd.read_csv(NEW / "data/connectedness/connectedness_predictors.csv", usecols=["date", "market", "s"],
                    parse_dates=["date"])
    d = d[d.market.eq("Brent") & d.date.le(END)].dropna()
    monthly = d.groupby(d.date.dt.to_period("M").dt.to_timestamp()).s.mean()
    fig, ax = figure(height=2.4)
    ax.plot(monthly.index, monthly, color=BLUE)
    ax.set_ylabel("Total connectedness (%)")
    years(ax, left=pd.Timestamp("2008-01-01"))
    export(fig, "connectedness")

    d = read("hybrid_scores")
    names = {"Historical": "Historical volatility", "GARCH-G": "Gaussian GARCH", "MS-T": "Student-t Markov",
             "MS-GARCH-T": "Student-t MS-GARCH", "MS-GARCH-VO-T": "Student-t MS-GARCH, VIX + OVX",
             "HAR-X2-B": "HAR with Brent", "HAR-X2-W": "HAR with WTI",
             "HAR-X3-B": "HAR with Brent and state", "HAR-X3-W": "HAR with WTI and state"}
    keys = ["asset", "horizon"]
    base = d.query("model == 'GARCH-T'").set_index(keys).qlike
    d["delta"] = d.qlike - d.set_index(keys).index.map(base)
    d["label"] = np.where(d.group.eq("benchmark"), d.model.replace(names), d.model + " " + d.group)
    d = d[~d.model.eq("GARCH-T")]
    cols = pd.MultiIndex.from_product([["Brent", "WTI", "XLE"], [1, 5, 20]], names=keys)
    order = list(dict.fromkeys(d.label))
    mat = d.pivot(index="label", columns=keys, values="delta").reindex(index=order, columns=cols)
    fig, ax = figure(height=0.235 * len(order) + 0.9)
    scale = d.delta.abs().max()
    im = ax.imshow(mat, cmap="RdBu_r", norm=SymLogNorm(linthresh=0.025, vmin=-scale, vmax=scale), aspect="auto")
    ax.grid(False)
    ax.set_xticks(range(len(cols)), cols.get_level_values("horizon"))
    ax.set_yticks(range(len(order)), order)
    for j in range(len(cols)):
        ax.add_patch(Rectangle((j - 0.49, order.index(mat.iloc[:, j].idxmin()) - 0.48), 0.98, 0.96, fill=False,
                               lw=0.8, color="#242629"))
        for i in range(len(order)):
            v = mat.iloc[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=8.5,
                        color="white" if abs(v) > 0.13 else "#222")
    for k, asset in enumerate(("Brent", "WTI", "XLE")):
        ax.text(3 * k + 1, -0.045, asset, ha="center", va="top", transform=ax.get_xaxis_transform())
        if k:
            ax.axvline(3 * k - 0.5, color=GRAY, lw=0.9)
    fig.colorbar(im, ax=ax, label="ΔQLIKE against Student-t GARCH", fraction=0.035)
    export(fig, "model_heatmap")

    d = read("xle_supporting")
    tests = {"X2-W against X1": "Add WTI to XLE HAR", "X2-B against X1": "Add Brent to XLE HAR",
             "X3-W against X3-B": "WTI against Brent, with state"}
    rows = d[d.test.isin(tests)]
    fig, axes = figure(1, 3, height=2.0, sharey=True)
    for ax, horizon in zip(axes, (1, 5, 20)):
        u = rows[rows.horizon.eq(horizon)].set_index("test").loc[list(tests)]
        intervals(ax, u.difference, u.low95, u.high95, range(3), BLUE)
        ax.axvline(0, color=GRAY, ls=":")
        ax.set_yticks(range(3), tests.values())
        ax.set_xlabel(f"ΔQLIKE, horizon {horizon}")
        ax.locator_params(axis="x", nbins=4)
    axes[0].set_ylim(2.5, -0.5)
    export(fig, "xle_forecasts")

    states = read("state_paths", ["date"])
    kappa = read("state_agreement").set_index(["market", "period"]).kappa
    fig, axes = figure(2, height=2.85, sharex=True)
    for ax, market in zip(axes, MARKETS):
        for y, (model, color) in enumerate((("M5", BLUE), ("M5-t", ORANGE))):
            d = states[states.market.eq(market) & states.model.eq(model)].set_index("date").filtered_high_probability.gt(0.5)
            changes = d[d.ne(d.shift())]
            edges = mdates.date2num(changes.index.append(pd.DatetimeIndex([d.index[-1] + pd.Timedelta(days=1)])))
            ax.broken_barh([(edges[0], edges[-1] - edges[0])], (y - 0.34, 0.68), facecolors="#e6eaee")
            ax.broken_barh(list(zip(edges[:-1][changes], np.diff(edges)[changes])), (y - 0.34, 0.68), facecolors=color)
        ax.set_yticks([0, 1], ["M5", "M5-t"])
        ax.set_ylim(1.95, -0.55)
        years(ax)
        ax.set_ylabel(market)
        for left, period in (("2000", "training"), ("2020", "test")):
            ax.text(pd.Timestamp(f"{left}-05-01"), 1.65, f"{period}: κ {kappa[market, period]:.2f}", va="center")
    export(fig, "state_overlap")

    d = read("qlike_by_year")
    fig, axes = figure(1, 2, height=2.7, sharey=True)
    order = ["B0", "B1", "B1-t", "M1", "M3", "M4", "M5"]
    for ax, market in zip(axes, MARKETS):
        mat = d[d.market.eq(market)].pivot(index="model", columns="year", values="qlike").loc[order]
        im = ax.imshow(mat, aspect="auto", cmap="YlOrBr", vmin=d.qlike.min(), vmax=8)
        ax.grid(False)
        ax.set_xticks(range(len(mat.columns)), mat.columns, rotation=45)
        ax.set_yticks(range(len(order)), order)
        ax.set_xlabel(market)
        for i in range(len(mat)):
            for j in range(len(mat.columns)):
                v = mat.iloc[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if v > 6 else "#222")
    fig.colorbar(im, ax=axes, label="Test QLIKE", extend="max")
    export(fig, "annual_qlike")


if __name__ == "__main__":
    data_figures()
    training_returns()
    percentile_arrows()
    test_paths()
    effect_figures()
    switching_figures()
    news_figures()
    appendix()
