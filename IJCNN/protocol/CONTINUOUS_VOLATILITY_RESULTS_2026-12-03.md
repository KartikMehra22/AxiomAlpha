# Continuous-volatility development results

Exploratory run of `CONTINUOUS_VOLATILITY_PROTOCOL_2026-12-03.md`, which was written after inspecting binary-label results and before this run. This is not a preregistration or independent test. The saved JSON contains all 19 annual folds, three error metrics, data hash and package versions: `../results/industry_development/continuous_baselines_2026-12-03.json`.

For the 19 annual development folds, the log-scale multiscale ridge model had a lower raw-scale mean absolute error (MAE) than the trailing-20-day persistence forecast in 14 folds; this count is descriptive and the folds are not independent trials. Selected observations, in nonannualized daily log-return RMS units:

| Year | Persistence MAE | Training-mean MAE | Multiscale ridge MAE |
|---|---:|---:|---:|
| 2002 | 0.004086 | 0.006166 | 0.003029 |
| 2008 | 0.006212 | 0.014376 | 0.007081 |
| 2014 | 0.002942 | 0.002917 | 0.002198 |
| 2018 | 0.003369 | 0.003555 | 0.003438 |

Examples illustrate variation, not cherry-picked evidence of superiority. A continuous target yields an error for every fold, including binary single-class years, but this alone does not establish economic relevance or superior validity. RMS targets overlap for 20 days, creating dependence; errors and folds are not independent. Ridge is fit on log volatility and exponentiated without a retransformation-bias correction, so it is not necessarily the conditional mean minimizing squared raw-scale error. Reported performance is not calibrated uncertainty or a graph/neural result. Target and inputs share the same hypothetical industry universe; revised historic values and data availability remain unresolved.

Reproduce from the repository root with a fresh output name:

```sh
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python IJCNN/src/continuous_baselines.py IJCNN/data/raw/30_Industry_Portfolios_daily_CSV_2026-12-03.zip --output /tmp/continuous-volatility-new.json
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python -m pytest -p no:cacheprovider IJCNN/tests -q
```

Next: define an externally meaningful market target and justify a loss before deciding the primary task. Compare non-graph models with simple past-only aggregate cross-industry correlation and matched non-graph neural models, then test actual graphs with null controls. Keep final evaluation separate and do not describe these inspected folds as a holdout.
