# Temporal neural baseline: exploratory results

Development-only experiment under `TEMPORAL_BASELINE_PROTOCOL_2026-12-04.md`; the protocol was written after earlier results had been inspected but before this run. This is not preregistration or an independent test. Full per-date predictions, fold metrics, validation histories, input hash and runtime versions are recorded in `../results/industry_development/temporal_baseline_2026-12-04.json`.

Two GRU seeds were evaluated on 19 annual folds. Seed 17 had lower raw-scale MAE than the ridge-with-correlation baseline in 3 years; seed 31 did so in 2 years. These are descriptive fold counts, not independent statistical trials or evidence that neural methods generally fail. Mean of annual MAEs: persistence 0.002983, ridge 0.002634, GRU seed 17 0.003426, GRU seed 31 0.003532 in daily log-return RMS units; this weights years equally, not days, and has no uncertainty interval.

| Evaluation year | Persistence MAE | Ridge MAE | GRU seed 17 | GRU seed 31 |
|---|---:|---:|---:|---:|
| 2002 | 0.004086 | 0.003066 | 0.004438 | 0.006190 |
| 2008 | 0.006212 | 0.007209 | 0.012804 | 0.012669 |
| 2014 | 0.002942 | 0.002184 | 0.001836 | 0.002432 |
| 2018 | 0.003369 | 0.003406 | 0.003210 | 0.003103 |

Examples illustrate differences, not a representative significance test. In three of 19 folds per seed the selected checkpoint was epoch 1; no selected checkpoint was at the maximum epoch. Validation-based early stopping avoids declaring every fixed-epoch run converged, but these patterns do not prove good optimization or generalization. One validation year can itself be unrepresentative, and a chronological validation strategy and hyperparameters have not been systematically developed.

The GRU sees 20 days of industry-level returns, whereas ridge sees up to 60 days of proxy volatility and average correlation; therefore this is not a matched-information comparison and does not isolate architecture. Ridge and GRU fit the same training dates; one validation year is reserved for GRU checkpoint selection and not refitted into ridge or GRU. The overlapping target, revised historical data, same-universe proxy and lack of independent stock data remain limitations. No graph model or stability gate is assessed.

Reproduce with a new output filename:

```sh
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python IJCNN/src/temporal_baseline.py IJCNN/data/raw/30_Industry_Portfolios_daily_CSV_2026-12-03.zip --output /tmp/temporal-baseline-new.json
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest -p no:cacheprovider IJCNN/tests -q
```

Next, examine a separately constructed market target and work toward matched 60-day input histories before comparing graph and non-graph sequence architectures. Target construction and evaluation must remain independent of the evaluation outcomes and final performance claims need an independently justified dataset or period.
