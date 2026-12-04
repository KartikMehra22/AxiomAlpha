# Matched-history GRU: exploratory development results

The `MATCHED_HISTORY_PROTOCOL_2026-12-04.md` was written after prior temporal model results were inspected, before this follow-up. The 2000–2018 development years were previously examined. This is not preregistration, an independent test or a final architecture choice. Complete metrics, per-day predictions and validation histories are in `../results/industry_development/matched_history_2026-12-04.json`.

The 60-day GRU receives 30 industry-return channels and the reconstructed market return; ridge receives engineered market and correlation summaries. Both use the same training, validation and evaluation dates and the same 60-day information horizon. GRU does not receive the precomputed correlation statistic and model architecture, capacity and optimization differ, so this aligns history but does not fully match representation or compute.

Across 19 annual development folds, equal-year mean MAEs in nonannualized daily log-return RMS units are: persistence 0.003071; ridge 0.002583; GRU seed 17 0.003588; GRU seed 31 0.003764. GRU had lower annual MAE than ridge in 0 and 3 folds for seeds 17 and 31. These counts and equal-year means are descriptive, not independent trials, and selection was informed by previous results.

| Evaluation year | Persistence MAE | Ridge MAE | GRU seed 17 | GRU seed 31 |
|---|---:|---:|---:|---:|
| 2002 | 0.004454 | 0.003117 | 0.004828 | 0.006743 |
| 2008 | 0.006345 | 0.006931 | 0.011266 | 0.011565 |
| 2014 | 0.003084 | 0.002297 | 0.002474 | 0.002345 |
| 2018 | 0.003702 | 0.003818 | 0.004003 | 0.003619 |

Examples illustrate differences; consult the JSON for all folds. Seed 17's best validation checkpoint was epoch 1 in one fold and epoch 30 in three folds; seed 31 selected epoch 1 in four folds and never epoch 30. Boundary selections suggest the fixed training setup or validation may be inadequate in some periods; they are not proof of convergence. An annual validation window may be unrepresentative, and seeds are not independent market histories.

The accompanying `PAIRED_UNCERTAINTY_PROTOCOL_2026-12-04.md` and `../results/industry_development/paired_uncertainty_2026-12-04.json` report exploratory moving-block intervals conditional on fixed predictions. For example, 2018 GRU-minus-ridge MAE for seed 31 is approximately -0.000199, with a 20-day-block interval [-0.000641, 0.000123] and a 40-day-block interval [-0.000727, 0.000148]. These are sensitivity summaries, not confirmatory tests; repeated comparisons, block choices, dependence, model selection and fit uncertainty limit interpretation.

These observations favor retaining the simple ridge baseline as a serious competitor. They do not establish that GRUs generally fail, that graphs cannot help, or that any model will generalize independently. The stock universe and target share underlying market history; source files are revised historical data with unverified original publication timing. The next research decision should address target selection, graph/null experiment design, training validation and an independent evaluation, rather than selecting a favorable development configuration.

Reproduce with new output names:

```sh
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python IJCNN/src/matched_history.py IJCNN/data/raw/30_Industry_Portfolios_daily_CSV_2026-12-03.zip IJCNN/data/raw/F-F_Research_Data_Factors_daily_CSV_2026-12-04.zip --output /tmp/matched-history-new.json
python IJCNN/src/paired_uncertainty.py /tmp/matched-history-new.json --output /tmp/paired-sensitivity-new.json
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest -p no:cacheprovider IJCNN/tests -q
```
