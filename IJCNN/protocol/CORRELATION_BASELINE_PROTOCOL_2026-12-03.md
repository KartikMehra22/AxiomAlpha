# Continuous volatility: correlation baseline development protocol

Written after inspecting the previous continuous baseline results and before this correlation run. It is an exploratory development comparison, not a preregistration, independent test or paper result. The already-inspected annual development period is 2000–2018. Follow the target, source, feature timing, folds and limitations in `CONTINUOUS_VOLATILITY_PROTOCOL_2026-12-03.md`.

## Question and features

Does a simple summary of cross-industry co-movement add predictive information beyond multiscale proxy volatility and return? At each close t, calculate the signed Pearson correlation of each unique pair of the 30 value-weighted industry simple-return series in the trailing 60 trading observations through t, then average the 435 correlations. Require a full window and nonzero variance for every industry; do not replace undefined correlations with zero. A single summary is not a graph topology and cannot establish the value of graph neural networks.

