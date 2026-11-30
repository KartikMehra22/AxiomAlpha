# Continuous volatility development protocol

Working exploratory protocol, drafted after the binary-label development results and before this continuous baseline run. It is not a preregistration, model-selection freeze or independent test. No final data or target choice is implied. The 2019–2024 AxiomAlpha history has already been examined.

## Aim and dataset

Assess whether continuous volatility forecasting is an informative task for subsequent controlled graph comparisons. Use the frozen French 30-industry **value-weighted daily return** archive, SHA-256 `e9278f00793c8b6d59f2ef6fd813af97d02ec601bfe8a835b111c6b65c1b24c6`. Read 1990–2018 only. The equal-weight average across industry returns is a hypothetical, overlapping-universe market proxy, not the S&P 500. The data are reconstructed historical series, not verified point-in-time vintages; industry portfolios are not individual stocks.

## Task and timing

At each close t, form the proxy's log return as `log1p(mean(industry simple returns))`. Forecast the root mean square of returns for the next 20 trading dates, t+1 through t+20, in nonannualized daily log-return units. This is a realized future volatility proxy, not intraday realized volatility. All features use only data through t. Retain feature-eligible observations with fully observed labels. Reject nonpositive volatility values rather than silently clipping or changing the target.

Use expanding annual development folds, 2000–2018, with history beginning in 1990. A training label must finish before the evaluation year; evaluation labels must finish within their year. All models predict the same dates, fit only on training rows, and are refit once per year. These folds are development data, not an independent holdout.

