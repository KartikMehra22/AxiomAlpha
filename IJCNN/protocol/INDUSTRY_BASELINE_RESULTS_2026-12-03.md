# Exploratory industry baselines — 3 December 2026

## Status and reproduction

Working development analysis under `INDUSTRY_BASELINE_PROTOCOL_2026-12-03.md`, written after the preceding event-count check and before this model run. It is not a preregistration, independent test or paper result. Input SHA-256 and software versions are recorded in `../results/industry_development/baseline_2026-12-03.json`. From the project root, using the recorded local frozen archive:

```sh
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python IJCNN/src/industry_baselines.py IJCNN/data/raw/30_Industry_Portfolios_daily_CSV_2026-12-03.zip --output /tmp/industry-baselines-new-run.json
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python -m pytest -p no:cacheprovider IJCNN/tests -q
```

The runner refuses an existing output filename. Comparisons use the same dates within each fold. Target thresholds use feature-eligible training rows, so event counts can differ slightly from the previous feasibility inventory that used all available training outcomes.

## Observations

There are 19 annual folds, three of which have no positive events (2004, 2013, 2017). Ranking metrics are null for these years. Selected examples show the dependence on historical conditions; Brier is lower-is-better and AP higher-is-better, but AP depends on prevalence.

| Year | Positives / dates | Constant Brier | Logistic vol-20 Brier | Logistic multiscale Brier | Constant AP | Multiscale AP |
|---|---:|---:|---:|---:|---:|---:|
| 2002 | 178 / 232 | 0.500 | 0.227 | 0.171 | 0.767 | 0.982 |
| 2008 | 208 / 233 | 0.576 | 0.204 | 0.141 | 0.893 | 0.974 |
| 2014 | 4 / 232 | 0.050 | 0.028 | 0.023 | 0.017 | 0.028 |
| 2018 | 79 / 231 | 0.245 | 0.279 | 0.294 | 0.342 | 0.327 |

These examples were selected to illustrate varying event rates and mixed model behavior; see JSON for all folds, AP, ROC-AUC, Brier and log loss. The multiscale model has lower Brier than the constant in the 2002 and 2008 examples but not in 2018. This descriptive observation does not establish generalization, statistical significance or calibrated probabilities. Folds use separately estimated thresholds, and overlapping 20-day targets generate strongly dependent labels. The unusually high event prevalence in 2008 means AP must be read alongside its high constant-score baseline.

No graph model, independent test, point-in-time dataset validation or dependent-data uncertainty estimate is present. Industry portfolios are not individual stocks, and their average is an overlapping hypothetical market proxy. The snapshot is revised historical data and not proof of when each original observation was available.

## Decision

The simple baseline is viable as a reproducible developmental comparator, not evidence that graph features will improve it. Sparse/single-class years and prevalence variation remain substantive obstacles. Before choosing a final target or model, define an economically interpretable event, metric and dependent-data evaluation that can handle sparse years, document any changes and their rationale, and secure an independent evaluation. In parallel review graph uncertainty/gating literature; no novelty has been established.
