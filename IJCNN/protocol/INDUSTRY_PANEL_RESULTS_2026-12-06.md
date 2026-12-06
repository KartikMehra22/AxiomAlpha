# Industry-panel benchmark results — 6 December 2026

## Decision

The prescribed development work package is complete: 32 synthetic settings and all 19 annual industry-panel folds, with 1,045 neural fits in the real-data benchmark. The rolling correlation graph does not improve on its matched identity/no-graph model on the primary aggregate score. Do not proceed to a reliability gate on the assumption that graph benefit is established. This is evidence about this specified task, graph construction and small architecture, not a general rejection of financial GNNs.

The [protocol](INDUSTRY_PANEL_PROTOCOL_2026-12-06.md) was recorded before these runs, after previous market-target results were inspected. The changed target and design are development choices. These are retrospective results on a revised historical snapshot, not independent confirmation, a finished manuscript, evidence of profitability or an established novelty claim.

## Completed work and verification

- Thirty value-weighted industry portfolios; annual evaluation 2000–2018; 4,399 forecast dates after feature and matured-label restrictions. Each year uses five training years, the preceding validation year and a separate evaluation year. Targets are average squared log returns over the next 20 trading sessions.
- Eleven matched neural conditions, five fixed initializations each, nineteen folds: 1,045 neural fits. Three conventional baselines yield 69 saved forecast variants per fold including ensembles. All conditions receive the same own-history, market and average-correlation information; the neural conditions differ in neighbor aggregation.
- 59 research tests passed, including future-feature perturbation, target boundaries, independent versus vectorized training, evaluation-label isolation, degree preservation and structural sensitivity.
- The [independent artifact verifier](../results/industry_development/panel_benchmark_2026-12-06/verification.json) checked all full forecast arrays, metrics, ensembles, validation checkpoint choices, time boundaries and code/protocol hashes. Largest absolute metric recomputation difference was approximately 2.22e-16. This checks consistency, not scientific generalization.
- Full industry-level predictions and targets occupy approximately 70 MB under ignored `data/local_artifacts/panel_benchmark_2026-12-06/`. Tracked artifacts contain aggregate losses, metrics, diagnostics and source hashes. No raw archive was published.

## Primary result

QLIKE is a variance-oriented score; lower is better. Neural rows use arithmetic-mean variance forecasts across the five seeds. Values below weight each evaluation year equally, then each date and industry within a year.

| Model | Mean QLIKE | RMS-scale MAE |
| --- | ---: | ---: |
| persistence | 0.321137 | 0.003721 |
| ewma | 0.255461 | 0.003465 |
| ridge | 0.277459 | 0.004001 |
| identity_ensemble | 0.251100 | 0.003757 |
| complete_ensemble | 0.255854 | 0.003763 |
| fixed_ensemble | 0.257296 | 0.003795 |
| rolling_ensemble | 0.254882 | 0.003780 |
| residual_ensemble | 0.255585 | 0.003780 |
| relabeled_907_ensemble | 0.261998 | 0.003842 |
| relabeled_1201_ensemble | 0.257097 | 0.003806 |
| relabeled_2027_ensemble | 0.258860 | 0.003799 |
| rewired_907_ensemble | 0.265072 | 0.003874 |
| rewired_1201_ensemble | 0.265115 | 0.003857 |
| rewired_2027_ensemble | 0.261142 | 0.003842 |

The primary rolling-minus-identity QLIKE difference is **+0.003782**, approximately **1.51% worse** relative to identity. Rolling has lower annual QLIKE in 6/19 folds. These folds share training history and market regimes and are not independent experiments. Pooled-date weighting gives the same direction.

The real rolling graph scores better than the six randomized graph controls on average. That does not establish an incremental benefit over a model without graph aggregation. The no-graph model also has lower aggregate QLIKE than the fixed and market-residual graph variants.

EWMA remains a strong comparator: its primary QLIKE is close to the neural results, and its RMS-scale MAE is lower than every neural ensemble reported here. Model ranking depends on the forecasting target and loss. The weaker ridge result here does not contradict its previous market-target results: the target, sample, fitting window and evaluation loss changed.

![Primary benchmark comparison](../results/industry_development/panel_benchmark_2026-12-06/comparison.png)

### Paired sensitivity and initialization

Conditional 95% moving-block intervals for the primary QLIKE difference:

| Block length | Interval |
| --- | --- |
| 20 sessions | [+0.000963, +0.006581] |
| 40 sessions | [+0.000576, +0.006554] |
| 60 sessions | [+0.000067, +0.006236] |

The nonoverlapping-origin phase-zero difference is +0.003767. These intervals resample fixed date losses within each year, keeping industries together. They omit fitting and research-selection uncertainty and between-fold dependence; the long-block intervals have few effective blocks. Do not call these confirmatory significance tests. No multiple-testing claims are made for secondary controls.

| Initialization seed | Rolling minus identity, equal-year QLIKE |
| --- | ---: |
| 17 | +0.005614 |
| 31 | +0.006587 |
| 47 | -0.006639 |
| 73 | +0.005918 |
| 101 | +0.009021 |

Seed 47 favors the graph; four other seeds favor identity. Selecting seed 47 would conceal instability. All seeds remain in the saved results and the primary ensemble.

### Every evaluation year

| Year | No graph | Rolling graph | EWMA | Ridge | Rolling minus no graph |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2000 | 0.208308 | 0.217125 | 0.239155 | 0.282532 | +0.008816 |
| 2001 | 0.305016 | 0.303723 | 0.411012 | 0.365585 | -0.001294 |
| 2002 | 0.291436 | 0.304080 | 0.296116 | 0.360617 | +0.012644 |
| 2003 | 0.163394 | 0.172793 | 0.119498 | 0.140357 | +0.009398 |
| 2004 | 0.176954 | 0.185269 | 0.161218 | 0.210367 | +0.008316 |
| 2005 | 0.124657 | 0.129502 | 0.162887 | 0.164253 | +0.004846 |
| 2006 | 0.175305 | 0.184894 | 0.137445 | 0.136839 | +0.009589 |
| 2007 | 0.240698 | 0.245965 | 0.264207 | 0.245181 | +0.005267 |
| 2008 | 0.338134 | 0.331824 | 0.362772 | 0.815008 | -0.006310 |
| 2009 | 0.116031 | 0.124008 | 0.116310 | 0.251275 | +0.007978 |
| 2010 | 0.271580 | 0.265011 | 0.311811 | 0.268608 | -0.006569 |
| 2011 | 0.416753 | 0.405517 | 0.477924 | 0.450558 | -0.011236 |
| 2012 | 0.174552 | 0.171958 | 0.157619 | 0.137856 | -0.002593 |
| 2013 | 0.208996 | 0.209760 | 0.161445 | 0.193588 | +0.000764 |
| 2014 | 0.236036 | 0.258940 | 0.288279 | 0.263772 | +0.022904 |
| 2015 | 0.210321 | 0.218905 | 0.239765 | 0.225349 | +0.008584 |
| 2016 | 0.257610 | 0.260304 | 0.305202 | 0.246332 | +0.002693 |
| 2017 | 0.398076 | 0.390048 | 0.127579 | 0.224419 | -0.008028 |
| 2018 | 0.457034 | 0.463123 | 0.513509 | 0.289229 | +0.006089 |

## Synthetic mechanism diagnostics

All 32 prescribed setting runs completed. There are 24 distinct simulated panels: null settings repeat at both coupling labels by design. Even the distinct settings share generator seeds for paired comparisons; do not count them as independent discoveries. The table below excludes the duplicate null coupling labels. Known connections are an oracle only in the transmission mechanisms; they are arbitrary graphs in the null mechanisms.

| Mechanism | Observation noise | Settings summarized | No graph | Known/arbitrary pairing | Wrong pairing | Estimated correlation graph |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| independent | signed | 2 | 0.166154 | 0.166034 | 0.167677 | 0.171439 |
| independent | gaussian | 2 | 0.271651 | 0.279344 | 0.277356 | 0.278579 |
| common | signed | 2 | 0.359402 | 0.381054 | 0.388093 | 0.434880 |
| common | gaussian | 2 | 0.245883 | 0.246827 | 0.247907 | 0.240853 |
| stable | signed | 4 | 0.109214 | 0.102044 | 0.111900 | 0.109928 |
| stable | gaussian | 4 | 0.202578 | 0.196652 | 0.205890 | 0.204882 |
| changing | signed | 4 | 0.101176 | 0.094070 | 0.103933 | 0.102836 |
| changing | gaussian | 4 | 0.186997 | 0.185197 | 0.190284 | 0.190461 |

In signed-return transmission cases, squared returns reveal simulated variance without magnitude noise. The known-connection model improves over identity in all four stable settings. This passes the stated representation diagnostic. Gaussian return magnitudes make the task noisier; in one stable setting the known-graph ensemble is slightly worse than identity. The changing-network oracle supplies the current true pairing and is not an implementable real-market estimator.

Estimated return-correlation graphs generally fail to recover the benefit of known variance-transmission links. The simulator deliberately allows predictable variance transmission without strong signed-return correlation. This demonstrates a possible mismatch between the graph estimator and the forecasting target; it does not prove that the same mechanism explains real-market outcomes.

In the common-factor Gaussian condition, correlation aggregation can help without any direct cross-industry variance transmission. Therefore a graph improvement alone would not establish contagion or causal relationships. Null outcomes are mixed and only two generator seeds were used; this experiment does not calibrate a statistical false-positive rate.

## Diagnostics and limitations

- All 1,086 recorded degree-preserving rewiring snapshots achieved the requested swap count and changed the graph. Weighted degrees and temporal graph continuity are not preserved; these are binary-degree controls.
- 960 feature values in the full eligible development panel required the numerical floor, mainly reflecting zero rounded daily returns. No target was floored. Persistence and EWMA denominators use the same 1e-12 safeguard.
- Each matched neural model has 121 learned parameters. Ridge uses 300 coefficients/intercepts across industries; comparisons with ridge are practical baseline comparisons, not capacity-matched neural ablations.
- 276/1,045 neural fits selected epoch 1. Sixteen reached the 80-epoch training budget; none selected epoch 80, but the latest selected checkpoint was epoch 79. This does not prove convergence or adequate validation in every regime. No evaluation prediction saturated the +/-6 log-correction boundary under the recorded >5.9 diagnostic.
- Every neural model optimizes QLIKE; ridge fits a log-target regression with a training-only retransformation correction and selects alpha by validation QLIKE. This is a specified baseline, not an exhaustive econometric comparison.
- Graphs use 60-session return correlations with four positive neighbors per node, updated every 20 sessions. A different target-aligned estimator, window, architecture or training protocol could yield different results.
- No historically original data vintages or live publication timestamps were established. Raw-data redistribution rights remain unresolved. All 1990–2018 experiments are development work, and prior 2019–2024 project exposure remains disclosed.
- No new international benchmark, five-session horizon, 49-industry variant, prospective validation or reliability gate was run. These require separate specifications and audits.

## Research decision and next justified work

The immediate milestone is now a reproducible controlled benchmark with a clear negative primary result, rather than another untested model proposal. It strengthens the evidence base but is not, alone, an IJCNN-ready contribution.

The next defensible investigation is whether the graph estimator targets the dependence needed for variance forecasting, together with a development-only audit of the frequent epoch-one checkpoints. A follow-up could contrast return-correlation edges with past-only relationships in squared returns or volatility innovations, including the same no-graph and randomized controls. Such choices would be explicitly post-hoc, require a new written protocol and fresh synthetic generator seeds, and must be compared with existing volatility-network literature. Do not search the current evaluation years for a winning graph and rebrand it as independent validation.

## Reproduce and inspect

Use new output directories; runners refuse to replace existing results. The observed environment was Python 3.13.5, NumPy 1.26.4, pandas 2.2.3, scikit-learn 1.6.1 and PyTorch 2.15.0. It differs from some root dependency pins; manifests preserve the actual run versions. Single-thread CPU execution was used.

```sh
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest -p no:cacheprovider IJCNN/tests -q
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python IJCNN/src/synthetic_panel.py --output-dir /tmp/industry-synthetic-new
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python IJCNN/src/run_industry_panel.py IJCNN/data/raw/30_Industry_Portfolios_daily_CSV_2026-12-03.zip IJCNN/data/raw/F-F_Research_Data_Factors_daily_CSV_2026-12-04.zip --output-dir /tmp/industry-panel-new --local-dir IJCNN/data/local_artifacts/industry-panel-new
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python IJCNN/src/verify_industry_panel.py /tmp/industry-panel-new IJCNN/data/local_artifacts/industry-panel-new --output /tmp/industry-panel-new/verification.json
```

- [Real-data manifest](../results/industry_development/panel_benchmark_2026-12-06/manifest.json), [aggregate summary](../results/industry_development/panel_benchmark_2026-12-06/summary.json), and `fold_2000.json` through `fold_2018.json` preserve every model score and training trace.
- [Synthetic manifest](../results/industry_development/panel_synthetic_2026-12-06/manifest.json) and [all-setting summary](../results/industry_development/panel_synthetic_2026-12-06/summary.json) preserve the diagnostic comparisons.
