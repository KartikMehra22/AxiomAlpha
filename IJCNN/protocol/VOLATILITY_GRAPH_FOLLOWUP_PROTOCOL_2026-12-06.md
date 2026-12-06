# Volatility graph and training follow-up

Recorded before the follow-up runs on 6 December 2026. This is explicitly post-hoc development after the industry-panel benchmark. Preserve that experiment's code, protocol and artifacts. Do not select a favorable new specification on evaluation scores or describe these years as untouched.

## Check A: early checkpoints

Audit every annual fold 2000–2018, identity and rolling-return graph, and all five original seeds. Record the untrained (epoch-zero) validation score, full training and validation curves, and mean target/persistence ratios on training and validation partitions. Compare three predefined settings:

1. Original: Adam .01, 80 epochs, patience 12, epoch zero recorded but ineligible for selection. Reproduce saved identity/rolling predictions within numeric tolerance before interpreting diagnostics.
2. Epoch-zero selection: identical optimization with the initial network eligible for selection. This is a near-persistence randomly initialized network, not exactly persistence.
3. Slower optimization: Adam .001, maximum 240 epochs, patience 12, initial network eligible. This changes rate and maximum compute together; it is a diagnostic, not a controlled attribution of a learning-rate effect alone. Early stopping can still limit training.

Use the same initialization, date minibatches, scaling, architecture, independent gradient clipping and annual partitions as the prior benchmark. Do not use evaluation labels to select configurations. Report all settings including per-seed losses, saturation, train/validation histories, and cap/initial-checkpoint counts. A drop in training loss alongside worse validation loss is consistent with generalization or regime mismatch; it does not prove the cause. Improved evaluation after a post-hoc optimization change is not independent confirmation.

## Check B: graph estimators aligned with variation

Keep the original fitter and architecture unchanged to isolate graph changes. The primary follow-up contrast is a squared-return-correlation graph versus the matched identity model, with the five-seed variance-prediction ensemble and equal-year QLIKE. Other comparisons remain descriptive.

- Signed-return graph: original 60-session positive top-four correlation union, rebuilt on the original 20-session grid.
- Squared-return graph: same construction applied to squared daily log returns.
- Surprise graph: same construction applied to `squared_return / lagged_EWMA - 1`, where EWMA uses decay .94, is initialized on the first observation, and is lagged by one session. Numerical denominator floor 1e-12; set the first unavailable surprise to zero before the 60-session warmup. No full-sample scaling or future labels enter graph estimation. This is a normalized variation-surprise proxy, not an identified structural innovation.
- Include identity and complete-averaging controls, and one fixed node relabeling plus one degree-preserving rewire (seed 907) for each new graph. One realization of each null is a limited diagnostic, not a null distribution. Binary degrees are preserved before self loops and normalization; temporal evolution need not be preserved.

The same node inputs, target, data hashes, annual splits, five seeds, training loss, 80-epoch cap and early stopping as the prior panel experiment apply. Nine graph conditions x five seeds x nineteen years = 855 fits. No stability gate or new forecast horizon. Report all 19 folds, all seeds, all controls and all metrics. Apply the earlier 20/40/60-session fixed-prediction block sensitivity only to the primary squared-versus-identity comparison; acknowledge dependence and omitted selection uncertainty.

## Synthetic mechanism checks

Use fresh generator seeds 307 and 401, retaining the original generator and 2,400-observation length. Null mechanisms (independent, common factor) use coupling label .15 only; transmission mechanisms (stable, changing) use .15 and .35. Both signed and Gaussian observation noise remain. This yields 24 panels. Model seeds 17 and 31 are fixed. Include the nine graph conditions plus known-current and wrong-pairing controls: 11 conditions x two model seeds x 24 panels = 528 fits.

Besides forecast losses, measure estimated-edge recall and precision against the true pairing, only in transmission mechanisms. Report both on evaluation dates; do not use them to select the graph rule. With four nominated neighbors and only one true partner, precision is structurally limited. Measure how frequently a graph changes between rebuilds and its edge count. Better structural recovery is not sufficient evidence of better forecasting. Common-factor cases have no direct transmission graph and must not be assigned a causal recovery score.

## Evidence and decision

These graph ideas are diagnostic candidates, not novelty claims. Existing work already models volatility and correlation networks: [GNN-HAR](https://arxiv.org/html/2308.01419v1) and [graph-based realized covariance forecasting](https://academic.oup.com/jfec/article/23/2/nbae026/7889003). Neither is reproduced exactly by our daily squared-return proxy experiment.

Run tests, the training audit and fresh synthetic checks, then the specified real-data graph comparison. Preserve full prediction arrays locally and ignored; store aggregate metrics, histories, hashes and verification reports. No current benchmark is promoted to final paper evidence. If the stronger controls still fail to support graph value, stop adding graph complexity and record that outcome. A new study direction then requires a specific evidence-based question, not selecting a favorable seed, year or metric from these runs.
