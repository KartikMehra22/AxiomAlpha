# Alternative broad-market target: exploratory results

Development-only run under `MARKET_TARGET_PROTOCOL_2026-12-04.md`, written after earlier industry-proxy results were examined and before this run. Full metrics, dates, predictions, training histories, source hashes and versions are in `../results/industry_development/market_target_2026-12-04.json`. The data and periods have already been inspected and are not an independent test.

The two input archives align exactly across 7,307 dates in 1990–2018. Forecasting future broad-market RMS yields the following equal-year means of the 19 annual MAEs: persistence 0.003071, ridge with correlation 0.002583, GRU seed 17 0.003563 and GRU seed 31 0.003684, in nonannualized daily log-return RMS units. The GRU scores lower MAE than ridge in 3 and 2 years for the two seeds. These are descriptive summaries; overlapping outcomes and historical regimes mean folds and seeds are not independent trials.

| Year | Persistence MAE | Ridge MAE | GRU seed 17 | GRU seed 31 |
|---|---:|---:|---:|---:|
| 2002 | 0.004454 | 0.003117 | 0.004570 | 0.006914 |
| 2008 | 0.006345 | 0.006931 | 0.011400 | 0.011999 |
| 2014 | 0.003084 | 0.002297 | 0.002014 | 0.002534 |
| 2018 | 0.003702 | 0.003818 | 0.003552 | 0.003631 |

Selected examples illustrate variation; consult the JSON for every year and metric. The GRU checkpoint was selected at epoch 1 in 7 and 4 folds for seeds 17 and 31. Seed 17 selected the last allowed epoch in 2 folds, so the 30-epoch budget may have truncated optimization. These choices were based on the preceding validation year, not the evaluation year, but a single year can itself be unrepresentative.

The GRU has 20 days of industry returns while ridge uses 60 days of broad-market features and correlation. This is not a matched-information comparison. The market target is reconstructed from `Mkt-RF + RF` with original factor rounding; the inputs and target derive from overlapping CRSP-related US data. This is an alternative target construction, **not independent external validation**, a GNN comparison, or evidence the final paper target should be selected based on the results.

Reproduce using a new output filename:

```sh
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python IJCNN/src/market_target.py IJCNN/data/raw/30_Industry_Portfolios_daily_CSV_2026-12-03.zip IJCNN/data/raw/F-F_Research_Data_Factors_daily_CSV_2026-12-04.zip --output /tmp/market-target-new.json
```

Next, match the available 60-day market history more closely, investigate temporal validation/optimization and maintain strong simple baselines. An independently justified data source or evaluation period, point-in-time availability, and graph control experiments remain necessary.
