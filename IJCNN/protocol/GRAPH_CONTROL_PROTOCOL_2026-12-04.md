# Matched graph-control pilot: development protocol

Written after observing prior baseline and GRU development results and before this pilot. No 2000–2018 period is an untouched test; this is not preregistration or confirmation. The 2026-09 source snapshots are revised historical data, not proven historical data vintages. The market and industry returns share CRSP-related market history and are not independent.

## Research question

Holding the neural node encoder, market summaries, training dates, optimization and model size fixed, does a past-only industry-correlation topology change broad-market volatility forecast errors compared with (a) no edge mixing and (b) the same graph relabeled independently of the industry features? This pilot tests a particular architecture and graph, not all GNNs or causal effects. The question is developmental and no novelty or expected improvement is assumed.

## Data, target and folds

Use the hash-checked French value-weighted 30-industry daily returns and daily factor archive. Follow the broad-market target construction, exact daily alignment and 20-trading-day future RMS of market log return in `MARKET_TARGET_PROTOCOL_2026-12-04.md`. Use 60 daily past industry-return observations through the forecast cutoff as node input. Every model additionally receives the same five baseline summaries: log 5/20/60-day market RMS, 20-day cumulative market log return, and 60-day mean signed industry correlation. Align all models on identical fully eligible origins; avoid missing data and require positive target/volatility.

Use systematically spaced years 2000, 2004, 2008, 2012 and 2016 as an initial computational pilot, chosen before this experiment but after these periods were examined in earlier baselines. For each evaluation year reserve the preceding year for validation and only use training labels that mature before validation begins; validation labels mature before evaluation, and evaluation labels finish within that year. Training-only input/side/target standardization; validation chooses each model's checkpoint. Test set is development-only. Record sample counts and exact boundaries.

## Graphs and controls

At each forecast close use the trailing 60 dates of industry simple returns to compute 30×30 Pearson correlations. Clip negative values to zero; exclude self edges while selecting each node's four highest positive neighbors with deterministic ties. Symmetrize by union using the correlation weight, add unit self loops, and use symmetric degree normalization. Return a zero weight for an undefined correlation; reject nonfinite inputs. Density can vary when correlations are zero. This is a predictive co-movement graph, not direct economic exposure or causality.

The control uses a single fixed, seeded permutation of node labels applied to every normalized adjacency matrix; this preserves each graph's weighted topology, spectrum and degree distribution as a multiset but breaks alignment with industry return histories, sector identity and node-associated degrees. It is one null realization, not an exhaustive placebo or a degree-preserving rewiring study. The non-graph control uses identity adjacency. Future graph observations must not enter any earlier graph or forecast.

## Architecture and evaluation

All three neural variants share identical node-wise linear encoder (60 lags → 8 ReLU units), pooling, five baseline-summary inputs and linear prediction head. Each node is encoded with shared weights. Apply a fixed 50:50 mixture of node state and normalized-neighbor aggregation before mean pooling; identity adjacency reduces to the non-graph encoder. Use the actual rolling graph, its permuted counterpart, or identity. This simple graph message-passing model does not contain learned edge weights or stability gating. Feature/target transforms are training-only; predict log target, exponentiate without bias correction, and compare MAE, RMSE and log MAE with a ridge model using the same five summaries.

Train each neural model with Adam, learning rate 0.001, batch size 256, 30 epochs maximum, patience 5 and seeds 17 and 31; minimum validation log-target standardized MSE selects a checkpoint. Record per-year predictions, errors, loss history, epoch and data/graph configuration. Fixed permutation seed 907 and random training seeds are recorded. An all-zero cross-industry adjacency becomes identity after self-loops. Do not select a best seed based on evaluation outcomes.

Tests must check past-only graph construction, graph permutation preservation, no-graph independence from supplied edges, sequence/label boundaries and model reproducibility. Overlapping 20-day targets, shared training histories, single validation years, small sample of market regimes, one permutation and multiple inspected experiments preclude confirmatory inference. Use a separately justified dataset and evaluation for final claims.
