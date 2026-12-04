# Matched graph-control pilot: development results

The first experiment followed `GRAPH_CONTROL_PROTOCOL_2026-12-04.md`, written before its run but after prior development analyses. The nonlinear follow-up protocol was written after inspecting the first experiment and its pooling diagnostic. The five selected evaluation years and both target sources were previously examined. Neither study is preregistered or an independent test.

## Original linear message mixing

The no-graph, rolling-graph and node-relabeled graph variants had very similar errors across the five folds. For the real graph relative to no graph, MAE was lower in 1 of 5 years for seed 17 and 3 of 5 years for seed 31. Against the fixed relabeled-graph null, the real graph had lower MAE in 2 of 5 years for seed 17 and 3 of 5 years for seed 31. The sample is small, the years are not independent experiments and differences are descriptive; do not infer that topology helps or does not help in general.

| Year | Ridge | No graph, seed 17 | Graph, seed 17 | Relabeled graph, seed 17 |
|---|---:|---:|---:|---:|
| 2000 | 0.004057 | 0.004412 | 0.004415 | 0.004405 |
| 2004 | 0.000962 | 0.001014 | 0.001015 | 0.001013 |
| 2008 | 0.006931 | 0.007009 | 0.007012 | 0.007020 |
| 2012 | 0.001821 | 0.001654 | 0.001654 | 0.001656 |
| 2016 | 0.002414 | 0.002365 | 0.002365 | 0.002364 |

Values are MAE in nonannualized daily log-return RMS units; consult the JSON for seed 31, all metrics, saved predictions and training histories. Several best checkpoints are at the 30-epoch cap; the chosen budget may limit optimization.

### Post-hoc design diagnostic

The architecture applies a linear graph mixture directly before averaging nodes. For a regular normalized graph, this collapses exactly to the same pooled mean as the identity control, regardless of connections; a regression test demonstrates this. For the five evaluation folds, the mean L1 difference between the graph's effective pooling weights and uniform pooling was approximately 0.056–0.085. The relabeled graph remains materially different as a matrix, but this aggregation can suppress topology's effect. These descriptive diagnostics do **not** prove that pooling alone caused the observed similarity or that all graph architectures lack value.

## Nonlinear follow-up

After observing the design limitation, the follow-up adds a learned shared neighbor transform and ReLU before pooling. The real-graph model had lower MAE than the matched identity model in 1 of 5 years for seed 17 and 2 of 5 for seed 31. It had lower MAE than the single relabeled control in 3 of 5 years for each seed. Counts are descriptive, not independent significance tests; the follow-up was motivated by inspected results and is vulnerable to model-selection bias.

| Year | Ridge | No graph, seed 17 | Graph, seed 17 | Relabeled graph, seed 17 |
|---|---:|---:|---:|---:|
| 2000 | 0.004057 | 0.007423 | 0.007425 | 0.007428 |
| 2004 | 0.000962 | 0.001466 | 0.001637 | 0.001625 |
| 2008 | 0.006931 | 0.008828 | 0.008831 | 0.008807 |
| 2012 | 0.001821 | 0.001992 | 0.001831 | 0.001833 |
| 2016 | 0.002414 | 0.002384 | 0.002393 | 0.002402 |

Training seeds, selected epochs, per-date predictions and seed 31 scores are saved in `../results/industry_development/nonlinear_graph_2026-12-04.json`. The original output and diagnostic are `graph_control_2026-12-04.json` and `graph_diagnostics_2026-12-04.json` in that folder. The follow-up can mathematically distinguish a regular graph from identity, but the empirical differences remain mostly small and mixed. One fixed node permutation is not an exhaustive graph placebo. The simple ridge baseline remains competitive.

## Decision and limits

This pilot does not provide a clear basis for claiming real topology adds reliable forecasting value, and it does not establish that all GNNs are ineffective. The market target and inputs share underlying US market data; the industry snapshot is revised and not proven historically point-in-time. The five selected periods, two seeds, one null permutation, model choices and evaluation years are exploratory; overlapping target windows create dependent errors. An independent stock-level dataset, multiple matched nulls, justified model validation, dependence-aware uncertainty and a genuinely independent evaluation remain open. Do not claim novelty or proceed to a stability gate as if graph benefit were established.

Reproduce with fresh output paths:

```sh
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python IJCNN/src/graph_control.py IJCNN/data/raw/30_Industry_Portfolios_daily_CSV_2026-12-03.zip IJCNN/data/raw/F-F_Research_Data_Factors_daily_CSV_2026-12-04.zip --output /tmp/graph-control-new.json
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python IJCNN/src/graph_diagnostics.py IJCNN/data/raw/30_Industry_Portfolios_daily_CSV_2026-12-03.zip /tmp/graph-control-new.json --output /tmp/graph-diagnostics-new.json
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python IJCNN/src/nonlinear_graph.py IJCNN/data/raw/30_Industry_Portfolios_daily_CSV_2026-12-03.zip IJCNN/data/raw/F-F_Research_Data_Factors_daily_CSV_2026-12-04.zip --output /tmp/nonlinear-graph-new.json
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest -p no:cacheprovider IJCNN/tests -q
```
