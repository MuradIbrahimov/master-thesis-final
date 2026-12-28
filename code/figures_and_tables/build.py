import data_and_states as states
import forecasts
import short_tables
from style import OUT


FIGURES = [
    ('brent_price_returns', 'Fig. 1', 'Brent spot price and observed-to-observed returns. Dashed lines mark 2016 and 2020.'),
    ('rolling_volatility', 'Fig. 2', 'Standard deviation of the last 22 Brent and WTI returns.'),
    ('vix_gpr', 'Fig. 3', 'VIX and GPR on Brent observation dates, with their 10th and 90th percentiles.'),
    ('return_distributions', 'Fig. 4', 'Training return distributions and Q–Q plots. The reference distributions match the sample mean and variance. Student-t degrees of freedom come from B1-t.'),
    ('return_acf', 'Fig. 5', 'Autocorrelation of training returns and squared returns. Shading gives the approximate 95% white-noise limits.'),
    ('brent_high_state', 'Fig. 6', 'Brent spot price shaded when M5 filtered high-state probability exceeds 0.5. The training fit through 2015 supplies training and validation probabilities. The refit through 2019 supplies test probabilities.'),
    ('daily_transitions', 'New companion to Fig. 7', 'Daily transition probabilities for M5 and M5-t with absolute returns and standardized predictors. The test period uses the fit through 2019.'),
    ('m5_percentile_arrows', 'Fig. 7', 'Brent M5 probabilities when one predictor moves from training p10 to p90 with the other at its median. Labels give percentage-point changes. The entry axis is logarithmic.'),
    ('predicted_volatility', 'Fig. 8', 'One-step forecast standard deviations on common dates. Validation uses fits through 2015 and test uses fits through 2019.'),
    ('cumulative_qlike', 'Fig. 9', 'Cumulative QLIKE differences relative to B1-t on common dates, reset at each evaluation window. Negative values favor the comparison model.'),
    ('transition_robustness', 'Fig. 10 and Table 7', 'GPR entry and VIX stay effects for the ten specifications in Table 7. Lines show 95% delta intervals.'),
    ('transition_primary', 'Fig. 15', 'GPR entry and VIX stay effects for M5, M5-t, MG5-G and MG5-T in Brent and WTI. Lines show 95% delta intervals for M5 and M5-t and bootstrap intervals for MG5.'),
    ('transition_alternative_gpr', 'Fig. 24 and Table 14', 'Changes in entry and stay probabilities from p10 to p90 for VIX and the alternative GPR measures, with 95% delta intervals.'),
    ('ms_garch_states', 'Fig. 11', 'MG5-T filtered high-state probabilities on the Brent and WTI evaluation paths. States are ordered by fitted reference variance.'),
    ('state_overlap', 'New companion to Fig. 11', 'High-state agreement between M5 and M5-t, with Cohen’s κ by period. The last state is carried across days without observations.'),
    ('bic_forecast_loss', 'Fig. 12 and companion to Table 10', 'Training BIC above the lowest value and QLIKE in validation and test. Labels mark the models with the lowest BIC and QLIKE. Spearman ρ measures rank association.'),
    ('paired_validation', 'Fig. 13', 'Validation QLIKE differences grouped by comparison question. Basic 95% intervals use 4,000 ten-observation moving-block draws.'),
    ('pit_and_tails', 'Fig. 14', 'Validation PIT empirical distributions with a nominal two-sided 95% KS band under independent uniforms. Tail rates at nominal 1% in each tail have pointwise Wilson intervals.'),
    ('test_exclusions', 'Fig. 16', 'Matched one-step test losses after excluding 20–22 Apr 2020, March–May 2020 or all of 2020. Exclusions change which dates are scored. The forecast paths are kept fixed.'),
    ('monte_carlo_performance', 'New companion to Table 8', 'Bias, RMSE and interval coverage of Gaussian and estimated Student-t M5 across 400 paired paths per DGP.'),
    ('monte_carlo_null', 'New companion to Table 8', 'Gaussian M5 GPR entry estimates under the four null DGPs. The vertical line gives 3.57 pp and labels give the share of valid estimates strictly above it.'),
    ('annual_qlike', 'New companion to Fig. 16', 'Test QLIKE by calendar year and model. The same color scale covers Brent and WTI. The 2026 column ends on 26 October.'),
    ('matched_model_heatmap', 'Fig. 20 and Table 13', 'QLIKE differences from Student-t GARCH for the models named in the thesis. Each comparison uses the same dates for its market and horizon. Outlines mark the lowest scores shown.'),
    ('appendix_m2_states', 'Former Fig. 6', 'Smoothed training probabilities for the low, medium and high states of Brent M2.'),
    ('appendix_xle_h5', 'Fig. 21', 'XLE five-observation WTI-versus-Brent feature comparisons from the matched forecast study only. Intervals use block length 20. The learners compare F5 with F5-Brent.'),
    ('appendix_inventory_windows', 'Fig. 22', 'Mean squared returns over five observations before and after inventory builds and withdrawals, with event counts.'),
    ('appendix_news_inventory_forecasts', 'Fig. 23', 'Ridge five-observation QLIKE differences for inventory, release timing and news, with paired intervals.'),
    ('appendix_correlations', 'Fig. 18', 'Lower triangle of Pearson correlations for market returns measured over identical intervals.'),
    ('appendix_connectedness', 'Fig. 19', 'Monthly total connectedness for Brent and the other markets.'),
    ('appendix_extraction', 'Fig. 17', 'Annual crude extraction including lease condensate for the world, US and fixed OPEC basket.'),
    ('appendix_gpr_vix', 'New data appendix figure', 'GPR versus VIX in the stored Brent complete-case panel. Color gives the hexagon count on a logarithmic scale.'),
    ('appendix_timeline', 'New methods appendix figure', 'Training, validation and test years for the oil models and the matched forecast comparisons.'),
    ('report_score', 'Thesis Fig. 18', 'Brent spot price and the two sentiment scores of the monthly EIA reports, February 1997 to December 2026, with 12-report means.'),
]

TABLES = {
    'split_moments': ('Return moments', 'Return moments for Brent and WTI by period.'),
    'ms_garch_states_wti': ('Table C.1', 'WTI MS-GARCH state parameters.'),
    'ms_garch_transition_logits_wti': ('Table C.2', 'WTI MS-GARCH transition logits and Student-t degrees of freedom.'),
    'descriptive_statistics': ('Table 1', 'Brent return counts, mean spot prices and return standard deviations for six selected years.'),
    'predictor_percentiles': ('New data table', 'Training p10, median and p90 of lagged GPR and VIX for Brent and WTI.'),
    'diagnostic_tests': ('New diagnostics table', 'Tests for stationarity, serial dependence, conditional heteroskedasticity and normality.'),
    'garch_estimates': ('New estimates table', 'Gaussian and Student-t GARCH estimates by market and training end year.'),
    'markov_estimates': ('Table 3', 'Brent M1, M4 and M5 estimates with standard errors in parentheses.'),
    'hypothesis_tests': ('Hypotheses H1–H5', 'BIC comparisons, likelihood-ratio tests, transition contrasts and the Holm-adjusted validation family.'),
    'models_compared': ('New methods table', 'Model codes and specifications used in the thesis.'),
    'data_sources': ('New data table', 'Series used in Chapters 3–4, with providers, series IDs, frequency and dates.'),
    'estimation_windows': ('New methods table', 'Training, validation and test dates and sample sizes for Brent and WTI.'),
    'm5_contrasts': ('Table 2', 'Brent M5 probability changes from p10 to p90 with delta intervals and bootstrap intervals for GPR entry and VIX stay.'),
    'brent_wti_forecasts': ('Tables 5–6', 'One-step QLIKE and test NLL for the Brent and WTI models shown in the thesis.'),
    'fit_vs_forecast': ('Table 10', 'Training BIC and validation QLIKE and NLL for Brent and WTI.'),
    'ms_garch_states': ('Table C.1', 'Brent MS-GARCH state parameters.'),
    'ms_garch_transition_logits': ('Table C.2', 'Brent MS-GARCH transition logits and Student-t degrees of freedom.'),
    'state_overlap': ('New regime table', 'Matched Gaussian and Student-t M5 high shares, agreement and Cohen’s κ.'),
    'april_2020_influence': ('Companion to Fig. 16', 'Test QLIKE for four models in each market before and after excluding selected 2020 dates.'),
    'monte_carlo': ('Table 8', 'Paired 400-path Gaussian and Student-t Monte Carlo results with bias, RMSE and coverage.'),
    'appendix_ovx': ('New appendix table', 'Nominal LR tests and validation and test QLIKE for M4–M7 with OVX.'),
    'appendix_alternative_gpr': ('Tables 14–15', 'Probability contrasts and forecast QLIKE for VIX and the alternative GPR measures.'),
    'appendix_economic_factors': ('New appendix table', 'Six primary LR tests for inventory, production and the futures spread, with Holm-adjusted p-values.'),
    'appendix_allocation': ('New appendix table', 'Test returns, volatility, drawdown and turnover for the three model-based allocation rules at five basis points.'),
    'appendix_connectedness': ('New appendix table', 'Four primary LR tests for adding connectedness to the oil models.'),
    'appendix_learners': ('New appendix table', 'Principal QLIKE comparisons and Holm-adjusted p-values for XGBoost, RNN and LSTM.'),
}


def write_tables(exhibits):
    assert set(exhibits) == set(TABLES)
    for name, table in exhibits.items():
        if len(table) > 15 or len(table.columns) > 7:
            raise ValueError(f"{name} exceeds the short table limits: {table.shape}")
        table.to_csv(OUT / f"table_{name}.csv", index=False, lineterminator="\n")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    daily = states.state_paths()
    forecast_data = forecasts.paths()
    states.data_figures()
    states.regime_figures(daily)
    states.contrast_figures()
    states.simulations()
    states.appendix_data()
    states.report_score_figure()
    forecasts.path_figures(forecast_data)
    forecasts.fit_figure()
    forecasts.paired_figures()
    forecasts.pit_figure(forecast_data)
    forecasts.exclusion_figure()
    forecasts.heatmaps(forecast_data)
    forecasts.inventory_figure()
    write_tables(short_tables.all_tables(daily, forecast_data))


if __name__ == "__main__":
    main()
