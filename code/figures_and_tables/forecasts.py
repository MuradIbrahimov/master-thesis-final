import numpy as np
import pandas as pd
import matplotlib.dates as mdates
from matplotlib.colors import SymLogNorm
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator
from scipy.stats import kstwo, spearmanr

from style import (
    BLUE, ORANGE, GRAY, MARKETS, export, family_color, figure,
    intervals, labels, result, years,
)

VALIDATION, TEST = "Validation 2016 to 2019", "Test 2020 to 2026"
PERIODS = {"validation": VALIDATION, "test": TEST, "later": TEST}
SCENARIOS = {
    "original": "Full test",
    "exclude_apr20_22": "20–22 Apr 2020",
    "exclude_mar_may": "Mar–May 2020",
    "exclude_2020": "All of 2020",
}
SHOW = ["B1-t", "M5", "M5-t", "MG5-G", "MG5-T"]


def paths():
    mg = result("ms_garch/forecast_paths", ["date"]).query(
        "(window == 'primary' and period == 'validation') or (window == 'through2019' and period == 'test')")
    others = result("ms_garch/benchmark_forecast_paths", ["date"])
    data = pd.concat([mg, others], ignore_index=True).sort_values("date")
    if data.duplicated(["market", "model", "period", "date"]).any():
        raise ValueError("Duplicate forecast dates")
    return data


def annual(data):
    test = data.query("period == 'test'").assign(year=lambda d: d.date.dt.year)
    return test.groupby(["market", "year", "model"], as_index=False).agg(
        n=("qlike", "size"), qlike=("qlike", "mean"))


def path_figures(data):
    model_style = {"B1-t": ":", "M5": "-", "M5-t": "-", "MG5-G": "--", "MG5-T": "--"}
    fig, axes = figure(2, 2, height=4.2, sharex="col")
    cum_fig, cum_axes = figure(2, 2, height=4.2, sharex="col")
    for i, market in enumerate(MARKETS):
        for j, period in enumerate(("validation", "test")):
            ax, cx = axes[i, j], cum_axes[i, j]
            subset = data.query("market == @market and period == @period and model in @SHOW")
            pivot = subset.pivot(index="date", columns="model", values="qlike").dropna()
            np.testing.assert_equal(len(pivot), subset.groupby("model").size().min())
            for model in SHOW:
                d = subset.loc[subset.model.eq(model)]
                color = family_color(model)
                ax.plot(d.date, d.predicted_variance_pct2.pow(0.5), color=color,
                        ls=model_style[model], lw=0.7, label=model)
                if model != "B1-t":
                    cx.plot(pivot.index, (pivot[model] - pivot["B1-t"]).cumsum(),
                            color=color, ls=model_style[model], label=model)
            cx.axhline(0, color=GRAY, ls=":", lw=0.65)
            for axis in (ax, cx):
                axis.set_title(f"{market} · {PERIODS[period]}", loc="left")
                axis.xaxis.set_major_locator(mdates.YearLocator(1 if j == 0 else 2))
                axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
                axis.set_xlim(pd.Timestamp("2016" if j == 0 else "2020"),
                              pd.Timestamp("2019-12-31" if j == 0 else "2026-10-27"))
            if not j:
                ax.set_ylabel("Predicted SD (%)")
                cx.set_ylabel("Cumulative ΔQLIKE")
    for current, grid, count in ((fig, axes, 5), (cum_fig, cum_axes, 4)):
        handles, names = grid[0, 0].get_legend_handles_labels()
        current.legend(handles, names, ncol=count, loc="outside upper center")
    export(fig, "predicted_volatility")
    export(cum_fig, "cumulative_qlike")

    fig, axes = figure(2, height=3.7, sharex=True)
    for ax, market in zip(axes, MARKETS):
        for period, color in (("validation", BLUE), ("test", ORANGE)):
            d = data.query("market == @market and period == @period and model == 'MG5-T'")
            ax.plot(d.date, d.filtered_high, color=color, label=PERIODS[period])
        labels(ax, market)
        ax.set_ylabel("MG5-T filtered P(high)")
        years(ax)
    axes[0].legend(ncol=2, loc="lower left", bbox_to_anchor=(0, 1))
    export(fig, "ms_garch_states")


def fit_forecast():
    scores = result("ms_garch/forecast_and_residual_diagnostics").query(
        "(window == 'primary' and period == 'validation') or (window == 'through2019' and scenario == 'original')")
    primary = result("ms_garch/primary_training_model_comparison").assign(window="primary")
    mg = result("ms_garch/model_fits").query("window == 'through2019'")
    garch = result("ms_garch/garch_benchmark_fits").query("window == 'through2019'")
    ms = result("distributions/conditional_fit").query("fit_window == '2000–2019'").rename(columns={"benchmark": "market"})
    ms["model"] = ms.spec + np.where(ms.family.eq("Student-t"), "-t", "")
    fits = pd.concat([primary, mg, garch, ms.assign(window="through2019")])
    keys = ["market", "window", "model"]
    return scores.merge(fits[keys + ["bic"]], on=keys, validate="one_to_one")


def fit_figure():
    fig, axes = figure(2, 2, height=4.5)
    rows = fit_forecast()
    for i, market in enumerate(MARKETS):
        for j, period in enumerate(("validation", "test")):
            ax = axes[i, j]
            d = rows.query("market == @market and period == @period").sort_values("bic")
            x = d.bic - d.bic.min()
            ax.scatter(x, d.qlike, color=BLUE if not j else ORANGE, s=14)
            for model, offset in ((d.loc[d.qlike.idxmin(), "model"], (5, -12)),
                                  (d.iloc[0].model, (5, 6))):
                row = d.set_index("model").loc[model]
                ax.annotate(model, (row.bic - d.bic.min(), row.qlike),
                            xytext=offset, textcoords="offset points", zorder=4)
            rho = spearmanr(d.bic, d.qlike).statistic
            labels(ax, f"{market} · {PERIODS[period]}\nρ = {rho:+.2f}, n = {len(d)}")
            ax.margins(x=0.13, y=0.28)
            ax.set(xlabel="Training BIC above minimum", ylabel="QLIKE")
    export(fig, "bic_forecast_loss")


def paired_figures():
    pairs = result("ms_garch/validation_paired_losses").query(
        "window == 'primary' and block == 10 and metric == 'qlike'").copy()
    questions = [
        ("MS-GARCH vs GARCH", pairs.right.isin(["B1", "B1-t"])),
        ("MS-GARCH vs Markov", pairs.right.str.startswith("M") & ~pairs.right.str.startswith("MG")),
        ("Within MS-GARCH", pairs.right.str.startswith("MG")),
    ]
    fig, axes = figure(1, 2, height=6.9, sharey=True)
    names = []
    for title, keep in questions:
        rows = pairs.loc[keep]
        names.append(title)
        for left, right in rows[["left", "right"]].drop_duplicates().itertuples(index=False):
            names.append(f"{left} − {right}")
    pairs["label"] = pairs.left + " − " + pairs.right
    for ax, market in zip(axes, MARKETS):
        d = pairs.query("market == @market")
        for is_t in (False, True):
            u = d.loc[d.left.str.endswith("-T").eq(is_t)]
            intervals(ax, u.left_minus_right, u.basic95_low, u.basic95_high,
                      u.label.map(names.index), ORANGE if is_t else BLUE)
        ax.axvline(0, color=GRAY, ls=":")
        ax.set_xlabel(f"{market} · ΔQLIKE")
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.set_yticks(range(len(names)), names)
    axes[0].set_ylim(len(names) - 0.3, -0.75)
    for tick in axes[0].get_yticklabels():
        if tick.get_text() in {title for title, _ in questions}:
            tick.set_weight("bold")
    export(fig, "paired_validation")

    d = result("machine_learning/paired_loss_intervals").query(
        "asset == 'XLE' and horizon == 5 and block == 20 and profile == 'extended' "
        "and comparison in ['wti_vs_brent_har', 'wti_vs_brent'] and period in ['validation', 'later']").copy()
    xle = d.loc[d.comparison.eq("wti_vs_brent_har") | d.model.isin(["Ridge", "XGBoost", "RNN", "LSTM"])]
    names = list(dict.fromkeys(xle.model.replace({"HAR-X3-W": "HAR-X3-W − HAR-X3-B"})))
    fig, ax = figure(height=2.8)
    for period, color, shift in (("validation", BLUE, -0.14), ("later", ORANGE, 0.14)):
        u = xle.query("period == @period")
        y = u.model.replace({"HAR-X3-W": "HAR-X3-W − HAR-X3-B"}).map(names.index) + shift
        intervals(ax, u.qlike_delta, u.lo, u.hi, y, color)
        ax.plot([], [], "o", ms=3, color=color, label=PERIODS[period])
    ax.axvline(0, color=GRAY, ls=":")
    ax.set_yticks(range(len(names)), names)
    ax.invert_yaxis()
    ax.set_xlabel("XLE, five observations · ΔQLIKE (WTI − Brent)")
    ax.legend(ncol=2, loc="lower left", bbox_to_anchor=(0, 1))
    export(fig, "appendix_xle_h5")

    d = result("events/paired_forecasts").query("horizon == 5 and period in ['validation', 'later']")
    fig, axes = figure(1, 2, height=4.1, sharey=True)
    d = d.loc[d.model.eq("Ridge")].copy()
    d["name"] = d.asset + " · " + d.case.str.replace("_", " ").str.capitalize()
    names = list(dict.fromkeys(d.name))
    for ax, (period, color) in zip(axes, (("validation", BLUE), ("later", ORANGE))):
        u = d.query("period == @period")
        intervals(ax, u.delta, u.lo, u.hi, u.name.map(names.index), color)
        ax.axvline(0, color=GRAY, ls=":")
        ax.set_xscale("symlog", linthresh=0.02)
        ticks = [-10, -0.1, 0, 0.1, 10, 1000]
        ax.xaxis.set_major_locator(FixedLocator([x for x in ticks if ax.get_xlim()[0] < x < ax.get_xlim()[1]]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        ax.set_xlabel(f"{PERIODS[period]} · ΔQLIKE")
        ax.set_yticks(range(len(names)), names)
    axes[0].invert_yaxis()
    export(fig, "appendix_news_inventory_forecasts")


def pit_figure(data):
    fig, axes = figure(2, 2, height=4.7)
    tail = result("ms_garch/tail_calibration").query(
        "window == 'primary' and scenario == 'validation' and alpha_each == 0.01 and model in @SHOW")
    d = data.query("period == 'validation' and model in @SHOW")
    for i, market in enumerate(MARKETS):
        ax, tx = axes[i]
        n = len(d.query("market == @market and model == 'B1-t'"))
        grid = np.linspace(0, 1, 251)
        band = kstwo.ppf(0.95, n)
        ax.fill_between(grid, np.maximum(0, grid - band), np.minimum(1, grid + band),
                        color="#e2e8ee", label="95% KS band")
        ax.plot(grid, grid, color=GRAY, ls=":", lw=0.7)
        for model, linestyle in zip(SHOW, (":", "-", "-", "--", "--")):
            u = np.sort(d.query("market == @market and model == @model").pit.dropna())
            ax.step(np.r_[0, u, 1], np.r_[0, np.arange(1, len(u) + 1) / len(u), 1],
                    where="post", label=model, color=family_color(model), ls=linestyle)
        ax.set(xlabel="PIT", ylabel=f"{market} · ECDF", xlim=(0, 1), ylim=(0, 1))
        if not i:
            ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=3)
        t = tail.query("market == @market")
        for name, shift, marker in (("lower", -0.13, "o"), ("upper", 0.13, "^")):
            u = t.query("tail == @name").set_index("model").loc[SHOW]
            y = np.arange(len(SHOW)) + shift
            tx.hlines(y, 100 * u.wilson95_low, 100 * u.wilson95_high, color=GRAY, lw=0.65)
            tx.scatter(100 * u.rate, y, marker=marker, s=13,
                       color=[family_color(m) for m in SHOW], label=name.capitalize())
        tx.axvline(1, color=GRAY, ls=":")
        tx.set_yticks(range(len(SHOW)), SHOW)
        tx.invert_yaxis()
        tx.set_xlabel("Tail rate (%)")
        if not i:
            tx.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=2)
    export(fig, "pit_and_tails")


def exclusion_figure():
    rows = result("ms_garch/test_sensitivity").query("model in @SHOW")
    fig, axes = figure(2, 3, height=4.9)
    for i, market in enumerate(MARKETS):
        for j, (metric, label) in enumerate(zip(("qlike", "mae", "log_score"), ("QLIKE", "MAE", "NLL"))):
            ax = axes[i, j]
            d = rows.query("benchmark == @market").pivot(index="scenario", columns="model", values=metric)
            d = d.loc[list(SCENARIOS)]
            for model, ls in zip(SHOW, (":", "-", "-", "--", "--")):
                ax.plot(range(4), d[model], marker="o", ms=2.5, color=family_color(model), ls=ls, label=model)
            ax.set_ylabel(f"{market} · {label}")
            ax.set_xticks(range(4), list(SCENARIOS.values()) if i else [""] * 4, rotation=34, ha="right")
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside upper center", ncol=5)
    export(fig, "test_exclusions")


def matched_scores():
    data = result("comparisons/harmonized_scores")
    return data.query("profile == 'extended' and split in ['validation', 'later']").copy()


def heatmaps(data):
    d = annual(data)
    fig, axes = figure(1, 2, height=4.55, sharey=True)
    for ax, market in zip(axes, MARKETS):
        mat = d.query("market == @market").pivot(index="model", columns="year", values="qlike")
        im = ax.imshow(mat, aspect="auto", cmap="YlOrBr", vmin=d.qlike.min(), vmax=d.qlike.max())
        ax.grid(False)
        ax.set_xticks(range(len(mat.columns)), mat.columns, rotation=45)
        ax.set_yticks(range(len(mat.index)), mat.index)
        ax.set_xlabel(market)
        for i in range(len(mat)):
            for j in range(len(mat.columns)):
                val = mat.iloc[i, j]
                ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                        color="white" if im.norm(val) > 0.69 else "#222")
    fig.colorbar(im, ax=axes, label="Test QLIKE")
    export(fig, "annual_qlike")

    d = matched_scores()
    benchmark_names = {
        "Constant": "Constant variance", "Historical": "Historical volatility", "EWMA": "EWMA",
        "HAR": "HAR", "HAR-X3-B": "Brent-based HAR", "HAR-X3-W": "WTI-based HAR",
        "GARCH-G": "Gaussian GARCH", "GARCH-T": "Student-t GARCH", "MS-G": "Gaussian Markov",
        "MS-T": "Student-t Markov", "MS-GARCH-G": "Gaussian MS-GARCH", "MS-GARCH-T": "Student-t MS-GARCH",
    }
    ridge = d.model.eq("Ridge") & d.group.isin(["F1", "F4", "F5"])
    learners = d.model.isin(["XGBoost", "RNN", "LSTM"]) & d.group.eq("F1")
    benchmark = d.group.eq("benchmark") & d.model.isin(benchmark_names)
    d = d.loc[ridge | learners | benchmark].copy()
    d["label"] = np.where(d.group.eq("benchmark"), d.model.map(benchmark_names), d.model + " " + d.group)
    keys = ["asset", "horizon", "split"]
    base = d.query("model == 'GARCH-T' and group == 'benchmark'").set_index(keys).qlike
    d["delta"] = d.qlike - d.set_index(keys).index.map(base)
    names = sorted(d.label.unique())
    periods = ["validation", "later"]
    markets = ["Brent", "WTI", "XLE", "XLE NAV"]
    cols = pd.MultiIndex.from_product([periods, markets, [1, 5, 20]], names=["split", "asset", "horizon"])
    cols = cols[cols.isin(d.set_index(["split", "asset", "horizon"]).index)]
    mat = d.pivot(index="label", columns=["split", "asset", "horizon"], values="delta").reindex(
        index=names, columns=cols)
    fig, ax = figure(height=0.175 * len(names) + 1.45)
    scale = max(abs(d.delta.min()), abs(d.delta.max()))
    norm = SymLogNorm(linthresh=0.025, vmin=-scale, vmax=scale)
    im = ax.imshow(mat, cmap="RdBu_r", norm=norm, aspect="auto")
    ax.grid(False)
    ax.set_xticks(range(len(cols)), cols.get_level_values("horizon"))
    ax.set_yticks(range(len(names)), names)
    ax.tick_params(axis="x", length=0, pad=2)
    for j in range(len(cols)):
        winner = names.index(mat.iloc[:, j].idxmin())
        ax.add_patch(Rectangle((j - 0.49, winner - 0.48), 0.98, 0.96, fill=False, lw=0.65, color="#242629"))
    offset = 0
    for period, color in zip(periods, (BLUE, ORANGE)):
        first = offset
        for market in markets:
            count = ((cols.get_level_values("split") == period)
                     & (cols.get_level_values("asset") == market)).sum()
            ax.text(offset + (count - 1) / 2, -0.035, market, ha="center", va="top",
                    transform=ax.get_xaxis_transform())
            if offset:
                ax.axvline(offset - 0.5, color="white" if offset != first else GRAY, lw=0.9)
            offset += count
        ax.text((first + offset - 1) / 2, -0.065, PERIODS[period], ha="center", va="top",
                color=color, transform=ax.get_xaxis_transform())
    fig.colorbar(im, ax=ax, label="ΔQLIKE vs Student-t GARCH", fraction=0.035)
    export(fig, "matched_model_heatmap")


def inventory_figure():
    rows = result("events/inventory_groups").query("period != '2020' and sign != 'all'")
    fig, axes = figure(1, 2, height=3.5, sharey=True)
    labels_y = []
    for ax, period in zip(axes, ("all", "excluding 2020")):
        d = rows.query("period == @period").sort_values(["asset", "sign"])
        y = np.arange(len(d))
        ax.hlines(y, d.pre, d.post, color=GRAY)
        ax.scatter(d.pre, y, color=BLUE, s=16, label="Before")
        ax.scatter(d.post, y, color=ORANGE, s=16, label="After")
        xmax = max(d.pre.max(), d.post.max())
        ax.set_xlim(0, xmax * 1.4)
        for i, row in enumerate(d.itertuples()):
            ax.text(max(row.pre, row.post) + xmax * 0.035, i, f"n={row.n}", va="center")
        ax.set_xlabel("All first prints" if period == "all" else "Excluding 2020")
        labels_y = [f"{r.asset} {'withdrawal' if r.sign == '-1' else 'build'}" for r in d.itertuples()]
    axes[0].set_yticks(range(len(labels_y)), labels_y)
    axes[0].invert_yaxis()
    axes[0].legend(ncol=2, loc="lower left", bbox_to_anchor=(0, 1))
    fig.supxlabel("Mean squared return (%²), five observations")
    export(fig, "appendix_inventory_windows")
