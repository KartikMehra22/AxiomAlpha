# Continuous volatility: correlation baseline development protocol

Written after inspecting the previous continuous baseline results and before this correlation run. It is an exploratory development comparison, not a preregistration, independent test or paper result. The already-inspected annual development period is 2000–2018. Follow the target, source, feature timing, folds and limitations in `CONTINUOUS_VOLATILITY_PROTOCOL_2026-12-03.md`.

## Question and features

Does a simple summary of cross-industry co-movement add predictive information beyond multiscale proxy volatility and return? At each close t, calculate the signed Pearson correlation of each unique pair of the 30 value-weighted industry simple-return series in the trailing 60 trading observations through t, then average the 435 correlations. Require a full window and nonzero variance for every industry; do not replace undefined correlations with zero. A single summary is not a graph topology and cannot establish the value of graph neural networks.

## Matched comparison

Using exactly the same eligible dates and folds, compare (1) the previous fixed ridge model with log-volatility features and cumulative return and (2) the same ridge model with trailing mean correlation added. Standardization is fitted on the training fold, target is log future RMS and forecasts are exponentiated without bias adjustment. Hyperparameters remain fixed. Report per-year MAE, RMSE and log MAE, with paired year-level differences defined as correlation model minus base model. Differences below zero indicate lower error; this is descriptive only, not a significance claim. Do not pool raw errors as if overlapping target windows were independent.

The source vintage and hash, feature eligibility, number of dates, last training label, prediction dates, metrics and versions must be recorded. A future-mutation test must show earlier features and predictions do not change when inputs after the cutoff change. Never use 2019 onward. Same-universe proxy/feature overlap is disclosed and point-in-time availability is not verified.

## Next decision

Use results to understand whether broad correlation is a necessary competitor, not to claim a stable correlation benefit. A graph comparison must beat matched simple summaries and a non-graph neural model, under independently justified testing. An external market target and independent stock-level dataset remain open. Report null or adverse results.
