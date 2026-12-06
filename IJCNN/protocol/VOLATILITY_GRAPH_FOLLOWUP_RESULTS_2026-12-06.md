# Volatility graph and training follow-up — 6 December 2026

## Decision

The specified follow-up is complete. Neither changing the graph to squared-return/variation-surprise relationships nor the two training changes establishes added graph forecasting value. Preserve the original negative finding and do not add a reliability gate on this evidence. Stop extending this architecture merely to obtain a favorable result.

This study was specified after the previous benchmark was inspected. Its [protocol](VOLATILITY_GRAPH_FOLLOWUP_PROTOCOL_2026-12-06.md) fixes the follow-up before these runs, but does not undo earlier research selection. All real-data results remain retrospective development on the same revised historical snapshot. There is no independent confirmation, causal contagion claim or established paper contribution.

## Completed work

- Training audit: 19 annual folds, two graph conditions, five seeds and three settings = **570 neural fits**.
- Fresh synthetic diagnostics: 24 panels, 11 conditions and two neural seeds = **528 fits**, using generator seeds 307 and 401 rather than the previous 101 and 211.
- Real-data graph comparison: 19 annual folds, nine conditions and five seeds = **855 fits**. Total follow-up fits: **1,953**; some intentionally reproduce earlier configurations.
- **65 tests passed.** The new tests cover exact frozen-fitter reproduction on a small fixture, future-data isolation, lagged EWMA construction, graph degree preservation and independent versus grouped optimization.
- Full saved predictions, all losses and ensembles, selected checkpoints, dates and hashes were independently recomputed for all three runs. Largest absolute metric discrepancies were at floating-point rounding scale. Full forecast arrays remain locally ignored; prior benchmark files and code were preserved.

![Follow-up comparison](../results/industry_development/volatility_graphs_2026-12-06/followup.png)

## Check A: early training checkpoints

The instrumented original fitter reproduced all 190 original identity/rolling fits and selected epochs. Maximum absolute forecast difference was 3.19e-09, within the prespecified numerical comparison tolerance. The original five-seed identity and rolling scores were reproduced.

| Training setting | No-graph QLIKE | Return-graph QLIKE | Graph minus no graph |
| --- | ---: | ---: | ---: |
| original | 0.251100 | 0.254882 | +0.003782 |
| initial | 0.260623 | 0.263997 | +0.003374 |
| slower | 0.266910 | 0.271183 | +0.004273 |

`original` uses Adam .01, maximum 80 epochs, with epoch zero ineligible. `initial` allows epoch zero with the same optimizer. `slower` uses Adam .001, a 240-epoch cap and epoch-zero eligibility. The last setting changes both rate and cap and is not a pure rate experiment. Epoch zero is a small randomly initialized correction to persistence, not exactly persistence.

| Setting | Fits | Epoch zero selected | Epoch one selected | Median selected epoch | Training hit cap | Best checkpoint at cap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| original | 190 | 0 | 45 | 9.0 | 2 | 0 |
| initial | 190 | 18 | 38 | 8.0 | 2 | 0 |
| slower | 190 | 14 | 1 | 19.5 | 12 | 4 |

The slower setting reduced epoch-one selection from 45/190 to 1/190, yet worsened mean evaluation QLIKE. Therefore fewer early checkpoints do not by themselves establish better forecasting. Four slower fits selected their maximum epoch, so convergence is not established either.

For 17/190 original fits, the untrained validation score was better than the selected trained checkpoint; only seven of those belonged to the 45 epoch-one selections. Permitting the initial network is a reasonable diagnostic, but it worsened aggregate evaluation here. Validation-year selection did not generalize uniformly to the following year. Initial selection also changes the stopping path, explaining why it is not simply a retrospective replacement of those 17 forecasts.

In 20/190 original fits, the first epoch lowered full training loss while raising validation loss. This is consistent with generalization or distribution mismatch, not proof of its cause. Full train/validation traces and target-to-persistence ratios are retained. Do not infer a software failure or universal neural-model failure from these counts.

## Check B: volatility-based graphs

All graph variants below use the original fitting procedure, identical node information, annual splits and five initialization seeds. The new candidates use correlations of squared log returns or normalized surprises computed from squared returns and one-session-lagged EWMA. No forecast target is used to estimate a graph. Each new graph has one relabeling and one degree-preserving rewire; these are limited controls, not a sampled null distribution.

| Model | Mean QLIKE | RMS-scale MAE |
| --- | ---: | ---: |
| persistence | 0.321137 | 0.003721 |
| ewma | 0.255461 | 0.003465 |
| ridge | 0.277459 | 0.004001 |
| identity_ensemble | 0.251100 | 0.003757 |
| complete_ensemble | 0.255854 | 0.003763 |
| rolling_ensemble | 0.254882 | 0.003780 |
| squared_ensemble | 0.256452 | 0.003814 |
| surprise_ensemble | 0.255957 | 0.003802 |
| squared_relabeled_ensemble | 0.260521 | 0.003829 |
| squared_rewired_ensemble | 0.264224 | 0.003868 |
| surprise_relabeled_ensemble | 0.260458 | 0.003824 |
| surprise_rewired_ensemble | 0.261762 | 0.003847 |

The prespecified squared-minus-identity primary difference is **+0.005352**, or **2.13% worse** relative to identity. Squared-return graphs improve annual QLIKE in **4/19 years**. The surprise graph is **1.93% worse** on average. Both new graphs beat their randomized controls on the aggregate score but fail to beat no graph.

| Block length | Conditional 95% interval: squared minus identity |
| --- | --- |
| 20 | [+0.002096, +0.008363] |
| 40 | [+0.001565, +0.008268] |
| 60 | [+0.001124, +0.007908] |

The nonoverlapping phase-zero difference is +0.004985. These are exploratory fixed-forecast block summaries; they omit fitting/research-selection uncertainty and cross-year dependence. Positive intervals are not claimed as confirmatory significance. No significance claims are made for the other comparisons.

| Seed | Squared graph minus identity QLIKE |
| --- | ---: |
| 17 | +0.011512 |
| 31 | +0.007245 |
| 47 | -0.006173 |
| 73 | +0.014258 |
| 101 | +0.003345 |

Seed 47 again favors a graph while the other four do not. All five remain included; no favorable-seed selection is permitted.

| Year | No graph | Return graph | Squared graph | Surprise graph |
| --- | ---: | ---: | ---: | ---: |
| 2000 | 0.208308 | 0.217125 | 0.214978 | 0.216671 |
| 2001 | 0.305016 | 0.303723 | 0.325262 | 0.307887 |
| 2002 | 0.291436 | 0.304080 | 0.291625 | 0.298488 |
| 2003 | 0.163394 | 0.172793 | 0.176328 | 0.176576 |
| 2004 | 0.176954 | 0.185269 | 0.175918 | 0.176721 |
| 2005 | 0.124657 | 0.129502 | 0.125900 | 0.128267 |
| 2006 | 0.175305 | 0.184894 | 0.181087 | 0.178876 |
| 2007 | 0.240698 | 0.245965 | 0.246169 | 0.245861 |
| 2008 | 0.338134 | 0.331824 | 0.329788 | 0.331718 |
| 2009 | 0.116031 | 0.124008 | 0.123908 | 0.123933 |
| 2010 | 0.271580 | 0.265011 | 0.274093 | 0.274212 |
| 2011 | 0.416753 | 0.405517 | 0.399653 | 0.396628 |
| 2012 | 0.174552 | 0.171958 | 0.172883 | 0.172213 |
| 2013 | 0.208996 | 0.209760 | 0.210116 | 0.209972 |
| 2014 | 0.236036 | 0.258940 | 0.252532 | 0.254696 |
| 2015 | 0.210321 | 0.218905 | 0.223194 | 0.220600 |
| 2016 | 0.257610 | 0.260304 | 0.262216 | 0.261701 |
| 2017 | 0.398076 | 0.390048 | 0.423663 | 0.424572 |
| 2018 | 0.457034 | 0.463123 | 0.463273 | 0.463585 |

## Fresh synthetic diagnostics

Each row averages the fixed new generator seeds and, for transmission cases, both coupling strengths. Settings are paired and dependent, not independent discoveries. Known pairing is structural oracle information only in stable/changing cases; in null mechanisms it is an arbitrary graph.

| Mechanism | Noise | No graph | Return graph | Squared graph | Surprise graph | Known/arbitrary pairing |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| independent | signed | 0.144550 | 0.146715 | 0.148032 | 0.150314 | 0.146930 |
| independent | gaussian | 0.254225 | 0.258486 | 0.259689 | 0.259496 | 0.260969 |
| common | signed | 0.259853 | 0.250835 | 0.255897 | 0.248202 | 0.260991 |
| common | gaussian | 0.155922 | 0.153934 | 0.154518 | 0.154785 | 0.157073 |
| stable | signed | 0.092867 | 0.093370 | 0.092485 | 0.093734 | 0.089192 |
| stable | gaussian | 0.186511 | 0.189920 | 0.190633 | 0.189587 | 0.180000 |
| changing | signed | 0.098046 | 0.099380 | 0.098717 | 0.098567 | 0.093771 |
| changing | gaussian | 0.175013 | 0.175184 | 0.176683 | 0.175055 | 0.170373 |

| Transmission setting | Return recall / precision | Squared recall / precision | Surprise recall / precision |
| --- | --- | --- | --- |
| stable, signed | 0.458 / 0.099 | 0.933 / 0.206 | 0.924 / 0.203 |
| stable, gaussian | 0.414 / 0.091 | 0.593 / 0.139 | 0.567 / 0.139 |
| changing, signed | 0.365 / 0.079 | 0.953 / 0.211 | 0.947 / 0.207 |
| changing, gaussian | 0.481 / 0.107 | 0.513 / 0.118 | 0.438 / 0.104 |

In low-noise stable transmission, squared-return graphs recover roughly 93% of true edges versus 46% for return graphs, but their precision is only about 21%. With four nominated neighbors and only one true partner, many irrelevant edges are expected. The forecast improvement is small in that setting and does not carry through to the noisy stable or changing cases. This is consistent with dilution by extra neighbors, but the experiment does not isolate dilution as the cause.

The known-pairing oracle retains a clearer forecasting advantage in transmission cases. Conversely, graph aggregation sometimes helps in common-factor cases with no direct cross-node variance transmission. Structural recovery, forecasting accuracy and causal interpretation are separate questions. None of these results establishes a real-market contagion mechanism.

## Research decision and remaining limits

The evidence now supports ending this round of graph and optimizer tuning. It does not support a claimed graph improvement, a reliability gate, or selecting a favorable seed. The code and negative results remain useful as a reproducible benchmark, but a publishable contribution and venue readiness are still unproven.

A justified next work package is to audit the separately identified international volatility benchmark, including provenance, reuse conditions, date alignment and original preprocessing, before evaluating a fixed model specification there. That dataset would test a different measurement setting; overlapping market history still limits independence. If the dataset cannot be used credibly, reassess the paper question rather than continue searching these years for a favorable result.

All existing limitations remain: daily squared-return proxies, revised data vintages, one graph window/neighbor rule, a small architecture, limited graph nulls, two fresh simulation seeds, overlapping outcomes, training selection and no prospective validation. The optimizer audit includes cap-selected fits. No new data acquisition, external publication, product modification or reliability gate was performed.

## Reproduce and inspect

Run from the repository root using new output directories. The code rejects overwrites; full predictions must remain under the ignored local artifact directory.

```sh
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest -p no:cacheprovider IJCNN/tests -q
# Repeat with mode audit, synthetic, or real and a distinct directory for each:
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python IJCNN/src/run_volatility_followup.py real --output-dir /tmp/volatility-followup-new --local-dir IJCNN/data/local_artifacts/volatility-followup-new
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python IJCNN/src/verify_volatility_followup.py /tmp/volatility-followup-new IJCNN/data/local_artifacts/volatility-followup-new --output /tmp/volatility-followup-new/verification.json
```

The audit mode additionally requires the preserved original benchmark reports and local prediction archives. Manifests record protocol, dependency-source and input hashes. The report/figure renderer is `src/report_volatility_followup.py`; it reads the three dated verified runs and refuses to overwrite this report.

- audit: [summary](../results/industry_development/training_audit_2026-12-06/summary.json) · [manifest](../results/industry_development/training_audit_2026-12-06/manifest.json) · [verification](../results/industry_development/training_audit_2026-12-06/verification.json). Individual fold/setting files retain every training trace and score.
- synthetic: [summary](../results/industry_development/volatility_synthetic_2026-12-06/summary.json) · [manifest](../results/industry_development/volatility_synthetic_2026-12-06/manifest.json) · [verification](../results/industry_development/volatility_synthetic_2026-12-06/verification.json). Individual fold/setting files retain every training trace and score.
- real: [summary](../results/industry_development/volatility_graphs_2026-12-06/summary.json) · [manifest](../results/industry_development/volatility_graphs_2026-12-06/manifest.json) · [verification](../results/industry_development/volatility_graphs_2026-12-06/verification.json). Individual fold/setting files retain every training trace and score.
