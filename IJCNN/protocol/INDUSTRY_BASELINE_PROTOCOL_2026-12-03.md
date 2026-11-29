# Development baseline protocol — 3 December 2026

This is a **working development protocol**, drafted after inspecting the industry event-count results. It is not preregistration, an independent test, or the final paper specification. The 2019–2024 market history was previously explored in AxiomAlpha, so no later dates are claimed as an untouched holdout. Subsequent changes must be recorded, and final evaluation requires an independently justified dataset or period.

## Question

How do simple volatility-based forecasts behave across historical market conditions for the proposed future high-volatility task? This is a feasibility baseline; it does not measure graph value.

## Data and cutoff

The frozen, locally stored French daily 30-industry value-weighted portfolio archive described in `INDUSTRY_DEVELOPMENT_AUDIT_2026-12-03.md`; SHA-256 `e9278f00793c8b6d59f2ef6fd813af97d02ec601bfe8a835b111c6b65c1b24c6`. Load 1990–2018 only. Industry series are nodes, not stocks. The equal-weight daily average of their simple returns is a hypothetical proxy, not a stock index; use `log1p` on this average. This snapshot may have been historically revised and its point-in-time availability is not verified. No missing data imputation.

## Target, features and folds

At close t, target the root mean square of market-proxy log returns over the next 20 trading dates. Threshold is the 80th percentile of outcomes fully matured before each evaluation year, fitted to the feature-eligible training sample and frozen for that year. This is a relative event definition, not a fixed economic threshold. It intentionally follows the prior pilot for comparison, subject to later development-stage revision. All features use returns through t: RMS over 5, 20 and 60 days, and 20-day cumulative log return.

Use expanding training data from 1990, with annual development folds 2000–2018. A training origin is eligible only if its label finishes before the evaluation year; evaluation labels must finish inside that year. No cross-boundary labels or future dates enter fits. The first 60 days are unavailable for feature construction. Each fold requires two training classes; no hyperparameter tuning, calibration, or graph features.

## Models and measures

1. Constant probability equal to training event prevalence.
2. Logistic regression using 20-day trailing RMS volatility.
3. Logistic regression using 5-, 20- and 60-day RMS volatility and 20-day return. These are multiscale/HAR-inspired features, not exact HAR-RV.

Standardize features using training data only; use scikit-learn logistic regression `C=1`, `max_iter=2000`, `random_state=17`. All models predict identical evaluation dates. Report per-fold sample count, threshold, event prevalence, average precision, ROC-AUC, Brier score and log loss. Average precision and ROC-AUC are null in single-class evaluation folds; do not pool labels across different thresholds or compare AP without considering prevalence. The 20-day target windows overlap, so neither daily labels nor consecutive positive runs represent independent crises. No uncertainty or model-selection claims from this exploratory run.

## Gate after this run

Inspect whether simple baselines and data are fit for the research question. Predefine a separate, economically interpretable stress-event policy and evaluation accounting for sparse years and dependent outcomes. Seek an independent stock-level dataset or justified external evaluation before final claims. Only then add a matched non-graph neural model and graph controls; graph-stability gating remains unproven.
