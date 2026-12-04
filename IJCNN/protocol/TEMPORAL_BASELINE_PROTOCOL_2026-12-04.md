# Temporal neural baseline: development protocol

This working protocol is written after prior development analyses and before this experiment. All 2000–2018 periods have been inspected in earlier work. It is neither preregistration nor an independent evaluation. It evaluates a small non-graph sequence model, not a graph model or evidence of a novel architecture.

## Data and target

Use the frozen, hash-checked French value-weighted 30-industry daily return archive. Read 1990–2018, with no imputation, in the exact column order recorded in the source. The forecast origin is after close t. The target is the future 20-trading-day RMS of `log1p` of the equal-weight average across industry simple returns, matching prior continuous experiments. It is an overlapping-universe industry proxy, not an independent market index or individual-stock dataset; the revised source snapshot is not proven point-in-time.

## Inputs and models

- **Persistence:** trailing 20-day RMS proxy volatility.
- **Ridge plus correlation:** the prior log-volatility ridge with log 5-, 20-, 60-day proxy RMS, 20-day cumulative proxy return and average signed pairwise 60-day industry correlation.
- **GRU:** one 8-unit gated recurrent layer reads the past 20 observations of 30 industry returns, followed by a linear head predicting standardized log future RMS. This is a non-graph temporal baseline. Its inputs differ from ridge and the models are not architecture- or compute-matched; the comparison is exploratory. A future graph model must have explicitly matched node histories and information.

Feature standardization for the GRU uses individual daily return rows observed at or before the last training origin (never validation or evaluation observations). Target scaling for the GRU and feature scaling for ridge are fitted on training examples only. Do not compute scalers, model-selection choices or graph features on evaluation data. Predictions are exponentiated without log-retransformation correction; they need not estimate raw-scale conditional means.

## Temporal splits and selection

Evaluate calendar years 2000–2018 separately. For each evaluation year, reserve the immediately preceding year for validation; validation origins must have labels mature before evaluation begins. Training labels must mature before the validation year begins. Validation labels need not finish inside validation's calendar year, but must finish before evaluation. At evaluation, score only labels that finish within that evaluation year. Training includes historical input lookback, and all models use identical eligible forecast origins, with complete 60-day correlation history and 20-day input sequences.

For each fold, fit ridge on training data only. Train GRU with Adam, learning rate 0.001, batch size 256, 30 maximum epochs, patience 5, and seeds 17 and 31. Choose the epoch with minimum validation mean squared error in log-target scale; restore that checkpoint before evaluation, without refitting on validation. Training minibatches are shuffled among fully matured training examples with a seeded generator. Validation is used for checkpoint selection and is not independent performance evidence. Use one CPU thread and record software versions, input hash, cutoffs, epoch count and predictions. Fixed hyperparameters and two seeds are an initial feasibility design, not evidence of optimal performance.

## Reporting and tests

Report annual raw MAE/RMSE and log MAE per model and seed, plus selected epochs and training histories. Inspect results as exploratory development only; overlapping targets create dependence, seeds are not independent market histories, and annual win counts are descriptive. Test date purging at each split, training-only normalization, sequence/target alignment, future-mutation invariance and checkpoint reproducibility. Record failures or boundary optima rather than claiming convergence. No final model choice, uncertainty claim, graph contribution or independent generalization follows from this study.
