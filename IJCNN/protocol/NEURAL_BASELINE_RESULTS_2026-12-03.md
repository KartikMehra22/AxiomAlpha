# Non-graph neural baseline: exploratory development results

Run under `NEURAL_BASELINE_PROTOCOL_2026-12-03.md`, drafted after prior baseline results and before this run. This is development data, not an independent test or preregistration. The JSON at `../results/industry_development/neural_baseline_2026-12-03.json` records source hash, runtime versions, annual cutoffs, per-seed metrics and daily predictions.

The MLP and ridge used the same five input summaries and matched dates in all 19 folds. The ridge MAE exactly matches the earlier correlation experiment's ridge MAE at the recorded numeric precision. For seeds 17, 31 and 47, the MLP had lower MAE than ridge in 8, 6 and 8 of 19 years, respectively. This count is descriptive: folds are not independent trials, seeds are not independent markets, and no uncertainty interval or model-selection inference has been calculated.

Selected examples in nonannualized daily log-return RMS units:

| Year | Ridge MAE | MLP seed 17 | MLP seed 31 | MLP seed 47 |
|---|---:|---:|---:|---:|
| 2002 | 0.003038 | 0.003519 | 0.003103 | 0.003248 |
| 2008 | 0.007100 | 0.007641 | 0.009094 | 0.007365 |
| 2014 | 0.002169 | 0.002002 | 0.002030 | 0.002054 |
| 2018 | 0.003410 | 0.003175 | 0.003391 | 0.003433 |

Examples illustrate variation, not a representative or statistically significant estimate. All 57 MLP fits reached the prespecified 150-iteration budget and emitted a convergence warning; convergence is not established. No hyperparameter tuning or early stopping was attempted. The MLP uses engineered summaries rather than a raw temporal sequence, and it was not parameter- or compute-matched to ridge. Exponentiating predicted log volatility is not an unbiased raw-scale conditional-mean estimate. Overlapping future target windows make errors dependent.

This result does not demonstrate a graph advantage or show that neural models are generally unsuitable. Historical market data are revised, the target overlaps the industry inputs, and no independently justified final evaluation exists. The next experiment should develop a genuinely temporal non-graph reference with a documented validation strategy, then match its input information and training budget in graph comparisons; review convergence and seed sensitivity rather than selecting a favorable result from these development folds.

Reproduce without overwriting existing results:

```sh
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python IJCNN/src/neural_baseline.py IJCNN/data/raw/30_Industry_Portfolios_daily_CSV_2026-12-03.zip --output /tmp/neural-baseline-new.json
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest -p no:cacheprovider IJCNN/tests -q
```
