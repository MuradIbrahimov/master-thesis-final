# Application of regime-switching models and sentiments for commodity price prediction

This thesis tests whether regime-switching models and news sentiment improve forecasts of Brent and West Texas Intermediate oil prices and volatility.

## Folders

- `notebooks/` prepares data, fits the baseline models and evaluates forecasts.
- `code/` contains the baseline scripts, model extensions and the script that builds the thesis figures and tables.
- `data/` contains the available input snapshots and processed panels.
- `results/` contains stored estimates, forecast paths and thesis exhibits.
- `results/diagrams/` contains three diagrams from Chapter 2 as editable draw.io files and PNG pictures.
- `archives/` contains simulation and fitted-model checkpoints.

## Use of AI

I used OpenAI Codex and Anthropic's Claude Code for coding assistance. They wrote and edited code for the models, tests, experiments, figures and tables. I decided what to test and reviewed the code and results.

## Install

```text
python -m pip install -r requirements.txt
git lfs pull
```

## Run order

Use Python 3.12 from the repository root. The notebooks below use the original data vintages. Run the final command on its own to build the exhibits from the stored results.

```text
jupyter execute notebooks/01_data_preparation.ipynb
jupyter execute notebooks/02_statistical_diagnostics.ipynb
jupyter execute notebooks/03_baseline_models.ipynb
jupyter execute notebooks/04_time_varying_transitions.ipynb
jupyter execute notebooks/05_forecast_evaluation.ipynb
jupyter execute notebooks/06_robustness_analysis.ipynb
jupyter execute notebooks/07_oil_specific_gpr.ipynb
jupyter execute notebooks/08_lr_bootstrap.ipynb
python code/figures_and_tables/build.py
```

The news scripts start with `python code/gdelt/download_gdelt.py` and `python code/gdelt/build_features.py`.
The extended news scripts use `python code/gdelt2/acquire_months.py` and `python code/gdelt2/eight_window_features.py`.
The Clark-West tests for monthly sentiment use `python code/sentiment_quote_anchor/clark_west.py`. The test-period comparison of MS-GARCH with GARCH uses `python code/ms_garch/compare_garch.py`.
The checks of the GARCH benchmarks with an AR(1) mean and with GJR-GARCH use `python code/distributions/garch_mean_asymmetry.py`.
The XGBoost forecast of the next regime uses `python code/regime_forecast/regime_forecast.py`, and its results are in `results/regime_forecast/`.
The Student-t tests of H2 to H4b use `python code/student_t/nested_transition_tests.py` and then `python code/student_t/nested_model_scores.py`.

The own sentiment score uses the monthly reports of the U.S. Energy Information Administration. Its packages are in `code/own_sentiment/requirements.txt`.

```text
python code/own_sentiment/reports.py
python code/own_sentiment/score_text.py
python code/own_sentiment/check_scores.py
python code/own_sentiment/forecast.py
python code/own_sentiment/check_scores.py --labels
python code/own_sentiment/oil_direction.py
python code/own_sentiment/followup.py labels
python code/own_sentiment/followup.py forecasts
python code/own_sentiment/blind_check.py
python code/own_sentiment/oil_news.py collect
python code/own_sentiment/oil_news.py score
python code/own_sentiment/news_forecast.py
```

The `collect` step reads 34,144 files from the [GDELT Project](https://www.gdeltproject.org/) and takes about 40 minutes. Its list of article addresses is too large for this repository, but the daily counts are in `data/own_sentiment/news_days.csv`. In `news_direction_check.csv`, Claude read 60 headlines with a direction score and judged the sign right in 44.

The final comparisons use one estimation and test period. The results are in `results/common_period/` and the figures in `results/common_period/figures/`. The older figures in `results/figures_and_tables/` use fits through 2015. The hybrid and regime-predictor scripts need the private panels described below.

```text
cd code/common_period
python collect_november.py events
python collect_november.py oil
python extend_inputs.py
python daily_volatility.py
python hypotheses.py --draws 499 --workers 3
python oil_states.py
python conflict_news.py
python conflict_prices.py
python oil_news.py
python report_score.py
python hybrid.py --prepare
python regime_predictors.py
for year in $(seq 2015 2026); do python estimated_tosi.py collect --year $year; done
python estimated_tosi.py score
python estimated_tosi.py check
python monthly_sentiment.py
python summary.py
python same_end.py
python fresh_check.py
python -m pytest test_common_period.py
python side_checks.py
python state_models.py
python figures.py
python review_checks.py
python risk_alert.py
python negative_wti_price.py
```

## Data

VIX and OVX snapshots come from FRED series [VIXCLS](https://fred.stlouisfed.org/series/VIXCLS) and [OVXCLS](https://fred.stlouisfed.org/series/OVXCLS). XLE adjusted prices come from [Yahoo Finance](https://finance.yahoo.com/quote/XLE/history/). The OPEC event workbooks come from [Riccardo Degasperi’s data repository](https://github.com/riccardo-degasperi/OPEC-surprises). These inputs and some aligned panels are kept outside the repository. Use the same vintage as the archived analysis to reproduce the original estimates.

Put VIX in `data/raw/VIXCLS.csv`, OVX in `results/ovx/11a_ovx_fred_download.csv`, XLE files in `data/cross_market/` and the OPEC workbooks in `data/opec/`. Keep the aligned private panels in their matching folders under `data/`.

`extend_inputs.py` adds 27 October to 30 November 2026 to every input. It reads downloads from the EIA, FRED, Caldara and Iacoviello, and Yahoo Finance in `data/common_period/november/`. The new oil quotes and GPR values are in `data/raw/`. The older scripts still end on 26 October. The tables with that end date are in `results/common_period/to_26_october/`.

`monthly_sentiment.py` needs three public files in `data/common_period/`: `TOSI.xlsx` from the [research page of Luigi Gifuni](https://sites.google.com/view/luigigifuni/research), `wip.xlsx` (world industrial production) from the [data page of Christiane Baumeister](https://sites.google.com/site/cjsbaumeister/datasets) and `us_crude_stocks.xls` from the [EIA](https://www.eia.gov/dnav/pet/hist/LeafHandler.ashx?n=PET&s=WCESTUS1&f=W). It also uses the EIA world crude production in the private panels. `estimated_tosi.py` downloads GDELT news files for April to September 2026 and for the earlier months that check the estimate. `python monthly_sentiment.py --check` only repeats the published period.

The included oil prices come from EIA via FRED, and daily GPR comes from [Caldara and Iacoviello](https://www.matteoiacoviello.com/gpr.htm).
