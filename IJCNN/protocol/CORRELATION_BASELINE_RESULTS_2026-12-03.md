# Correlation baseline: development results

Exploratory development run under `CORRELATION_BASELINE_PROTOCOL_2026-12-03.md`, written before this comparison but after the earlier continuous baseline and binary results were inspected. This is not preregistered or independent evaluation. Full 19-fold metrics, matched sample sizes, cutoff dates, input hash and software versions are in `../results/industry_development/correlation_baseline_2026-12-03.json`.

The mean signed trailing 60-day correlation of industry returns was added to the multiscale ridge model. The model with correlation had lower raw-scale MAE in 10 of 19 development years, and higher MAE in nine; these annual folds are not independent trials and this count is not evidence of statistical significance. Selected examples in nonannualized daily log-return RMS units:

| Year | Base MAE | With correlation MAE |
|---|---:|---:|
| 2000 | 0.002846 | 0.002694 |
| 2007 | 0.002371 | 0.002597 |
| 2008 | 0.007081 | 0.007100 |
| 2018 | 0.003438 | 0.003410 |

The selected examples illustrate both directions and include an important stress period; consult the JSON for every fold, RMSE and log-MAE. Differences are small in some periods, relative size varies, and no paired dependence-aware interval or final evaluation is computed. The target and correlation are calculated from the same industry universe, whose current snapshot is revised historical data with unverified historical publication timing. Average correlation does not represent a graph topology, and the study does not evaluate a GNN.

The matched samples and comparable fixed ridge specifications make average correlation an appropriate candidate baseline for a later graph comparison. They do not demonstrate the feature is reliably helpful or useless. Retain simple correlation as a control, compare a non-graph neural model on matched dates, and seek a separate market target and independent evaluation before any claim.

Reproduce without overwriting existing outputs:

```sh
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python IJCNN/src/correlation_baseline.py IJCNN/data/raw/30_Industry_Portfolios_daily_CSV_2026-12-03.zip --output /tmp/correlation-baseline-new.json
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python -m pytest -p no:cacheprovider IJCNN/tests -q
```
