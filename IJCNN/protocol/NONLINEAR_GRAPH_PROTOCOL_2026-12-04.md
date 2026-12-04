# Nonlinear message-passing follow-up: development protocol

This follow-up was designed after examining the original graph-control forecasts and post-hoc pooling diagnostics. The previously inspected 2000–2018 period is development data; this is not preregistered or an independent test. No novelty, causal or generalization claim follows.

## Motivation

The first pilot uses a linear mixture of node embeddings and normalized neighbors immediately before mean pooling. For a regular normalized graph, mean aggregation exactly collapses to the same global mean as the identity control; near-regular graphs can make topology weakly expressed. The observed close results motivated this change, so any follow-up is explicitly development-driven.

## Matched experiment

Follow `GRAPH_CONTROL_PROTOCOL_2026-12-04.md` for the same frozen data hashes, broad-market 20-day volatility target, five systematically spaced development folds, 60-day industry windows, side features, graph construction, permutation, seed values, train/validation/evaluation boundaries, 30-epoch budget and saved metrics. Change only the matched neural architecture: shared node encoding `h=ReLU(encoder(history))`, followed by `z=ReLU(h + message(Ah))` where `message` is a shared learned 8×8 linear layer, and mean-pool z before the same side-feature prediction head. The no-graph comparator supplies identity A and has the exact same parameters and optimization as graph and relabeled-graph variants. The nonlinear step before pooling allows interactions to affect a pooled outcome even when a normalized graph is regular. It does not prove that the model learns meaningful topology.

Compare the real graph, fixed node-relabeled graph and identity adjacency with identical node histories and side features, plus persistence and ridge baselines. Model selection uses the prior validation year only; do not select random seeds on evaluation results. The change was motivated by previously inspected outputs, so neither this result nor prior development years provide an untouched evaluation. A single graph relabeling is not an exhaustive null, and use of a common source, overlapping target windows, fixed training budget and numerous experimental choices constrain interpretation.

Tests must show the architecture can distinguish a nontrivial regular graph from identity, that no-graph predictions remain independent of actual graph inputs, and that topology, permutation and future-mutation checks from the original pilot still pass.
