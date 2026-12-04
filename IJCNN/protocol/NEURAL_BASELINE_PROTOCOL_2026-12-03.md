# Non-graph neural baseline: development protocol

Written after inspecting the earlier binary, continuous and correlation development results and before the neural run. This is an exploratory protocol, not preregistration or an independent evaluation. The 2000–2018 folds have been inspected and cannot be treated as an untouched holdout.

## Question and matched data

How does a small nonlinear non-graph model compare with the established multiscale ridge baseline on the same continuous-volatility forecasting task? Use the 1990–2018 French industry-return snapshot and its fixed SHA-256, same proxy, trailing features, annual folds and fully matured 20-day target as in `CORRELATION_BASELINE_PROTOCOL_2026-12-03.md`. The market proxy overlaps with the 30 industry inputs, and the source consists of revised historical returns with unverified point-in-time availability. This study forecasts a daily close-based volatility proxy, not intraday realized volatility.

## Models

Use the same eligible dates and information as the comparison ridge models. Features are log 5-, 20- and 60-day RMS proxy returns, cumulative 20-day proxy log return, and trailing 60-day mean signed pairwise industry correlation. Compare:

1. Ridge (`alpha=1`) trained to predict log future RMS with all five features.
2. MLP regressor trained on the same five features and log target, with one 16-unit ReLU hidden layer, Adam, alpha 0.0001, batch size 128, learning rate 0.001, exactly 150 iterations maximum, no early stopping, and seeds 17, 31 and 47. Standardize both features and target using training rows only; invert target scaling before exponentiating. Record the iteration count and convergence warnings for each run. The ridge and MLP use different target scaling and optimization; this is a practical baseline comparison, not a parameter- or compute-matched graph experiment.

This MLP uses engineered historical summaries, not raw sequences. It is a non-graph neural reference, not the planned matched temporal backbone for graph experiments. No hyperparameter selection occurs in this run; the chosen setup is an initial fixed development specification. Multiple seeds are optimization repeats, not independent markets or crises.

## Evaluation and safeguards

For each 2000–2018 annual fold, fit only on feature-eligible labels that finish before the evaluation year; score forecast origins whose labels finish within that year. Report fold-level raw MAE, RMSE, log MAE and predictions from each seed separately. Report training/evaluation sample sizes, cutoffs, feature names, source hash and software versions. Overlapping 20-day targets make errors dependent. Exponentiated log predictions are not generally conditional means on the original scale. Results are exploratory: no statistical significance, calibration, graph contribution or independent generalization claim.

Tests must check matching fold dates, training-only preprocessing and that perturbing future returns cannot change earlier features or forecasts. The independent data and economic target, full prior-work review, matched temporal/graph architecture, graph nulls, dependence-aware uncertainty and untouched final evaluation remain open.
