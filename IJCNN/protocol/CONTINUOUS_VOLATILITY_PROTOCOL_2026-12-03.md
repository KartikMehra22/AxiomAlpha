# Continuous volatility development protocol

Working exploratory protocol, drafted after the binary-label development results and before this continuous baseline run. It is not a preregistration, model-selection freeze or independent test. No final data or target choice is implied. The 2019–2024 AxiomAlpha history has already been examined.

## Aim and dataset

Assess whether continuous volatility forecasting is an informative task for subsequent controlled graph comparisons. Use the frozen French 30-industry **value-weighted daily return** archive, SHA-256 `e9278f00793c8b6d59f2ef6fd813af97d02ec601bfe8a835b111c6b65c1b24c6`. Read 1990–2018 only. The equal-weight average across industry returns is a hypothetical, overlapping-universe market proxy, not the S&P 500. The data are reconstructed historical series, not verified point-in-time vintages; industry portfolios are not individual stocks.

## Task and timing

At each close t, form the proxy's log return as `log1p(mean(industry simple returns))`. Forecast the root mean square of returns for the next 20 trading dates, t+1 through t+20, in nonannualized daily log-return units. This is a realized future volatility proxy, not intraday realized volatility. All features use only data through t. Retain feature-eligible observations with fully observed labels. Reject nonpositive volatility values rather than silently clipping or changing the target.

Use expanding annual development folds, 2000–2018, with history beginning in 1990. A training label must finish before the evaluation year; evaluation labels must finish within their year. All models predict the same dates, fit only on training rows, and are refit once per year. These folds are development data, not an independent holdout.

## Comparators

1. **Persistence:** forecast future volatility as trailing 20-day RMS.
2. **Training mean:** constant arithmetic mean of eligible training future RMS values.
3. **Multiscale ridge:** fit ridge regression with alpha 1 to log future RMS using standardized log trailing 5-, 20- and 60-day RMS plus 20-day cumulative log return. Fit scaler and ridge on training only. Exponentiation produces a positive forecast of the log-scale fitted quantity; it is not an unbiased forecast of conditional mean volatility. This is HAR-inspired, not an exact HAR-RV model.

Report per-fold sample size, MAE and RMSE in daily log-return units, and MAE in log-volatility units. These diagnostics measure different error concepts. No tuning, correction for exponentiation bias, uncertainty intervals, graph or neural models in this run. Evaluation windows overlap; daily errors and annual folds must not be assumed independent. Do not select a final method or claim generalization from these results.

## Decision

Compare periods and baselines to understand feasibility and data-quality problems, rather than optimize against this inspected history. Later define a reproducible final target, matched graph and non-graph comparisons, uncertainty appropriate to overlapping outcomes, and an independently justified final evaluation. A separate stock-level dataset is needed for stock-specific claims.
