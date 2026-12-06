# Zero-budget research direction: evidence and next decisions

Reviewed 6 December 2026. This is a targeted literature and project review, not a systematic review, preregistration, new empirical result, or acceptance prediction. All work remains separate from the product. No new model was trained for this review.

## Recommendation

Continue with a small, reproducible study of **whether industry relationships add forecasting information beyond each industry's own history and common market movements**. Use the existing free French industry returns for the primary retrospective experiment. Add controlled synthetic experiments to distinguish genuine cross-series predictability from estimation noise and common-factor correlation. Treat a reliability-aware neural mechanism as conditional follow-up, not an established contribution.

The proposed main target is each industry's future return variation, rather than pooling every industry into one market prediction. This is an explicit task revision suggested after observing the previous market-target experiments; it cannot be presented as a design chosen independently of those results. Keep the old market-target experiments intact as development evidence. Industry-level prediction preserves the cross-sectional output on which a graph could plausibly help, but does not guarantee improvement or create independent market histories.

The research is feasible without buying data. Its novelty and IJCNN readiness are not established. A controlled empirical paper can be valuable without a new architecture, but the present pilot is too small and inconclusive to support a strong negative-results paper.

## Check 1: what our project actually supports

- The [industry audit](INDUSTRY_DEVELOPMENT_AUDIT_2026-12-03.md) reports 7,307 development dates and 30 value-weighted industry portfolios for 1990–2018, with no missing cells in that extracted sample. These are correlated observations, not 219,210 independent examples.
- The [matched-history comparison](MATCHED_HISTORY_RESULTS_2026-12-04.md) reports equal-year MAE of 0.002583 for ridge and 0.003588 / 0.003764 for two GRU seeds. This favors retaining ridge as a serious comparator; it does not establish that neural models cannot work.
- The [graph comparison](GRAPH_CONTROL_RESULTS_2026-12-04.md) identified a pooling limitation: linear graph mixing followed by a mean can suppress topology differences. Its nonlinear follow-up remained mixed.
- The [paired sensitivity analysis](INDUSTRY_GRAPH_SENSITIVITY_2026-12-06.md) found lower graph MAE than identity in 4/10 linear and 3/10 nonlinear fold/seed combinations. These are descriptive, dependent comparisons, not independent successes or failures.
- Five selected evaluation years, two seeds, one graph relabeling, and some training runs selecting the maximum epoch are insufficient for a general claim about graph value. Training adequacy must be checked for every competitor before interpreting failures.

## Check 2: nearest research and novelty constraints

| Source and access | Relevant evidence | Consequence for our design |
| --- | --- | --- |
| Zhang et al., [GNN-HAR preprint, full HTML](https://arxiv.org/html/2308.01419v1) | Models nonlinear cross-stock volatility relationships; multi-hop information alone did not consistently help. Uses intraday-derived targets and rolling evaluation. | A GNN plus multiscale volatility features is established. Our daily-return target requires an explicitly adapted comparison, not a claimed reproduction. |
| Gorduza et al., [EPJ Data Science 2025, full article](https://link.springer.com/article/10.1140/epjds/s13688-025-00523-3) | Graph-autoencoder indicators feed volatility models; node-information and rewired-edge ablations appear in the study. | Graph-derived instability and randomized-edge controls alone are not new. |
| Kumar et al., [Mathematics 2026, full article](https://www.mdpi.com/2227-7390/14/2/289) | Combines temporal encoding and graph layers; its stricter expanding-window check reports no systematic advantage from dynamic versus fixed graphs. | A dynamic graph is a hypothesis to test, not an automatic improvement. |
| Ibrahim et al., [KDD MLF workshop 2021, author-hosted paper](https://www.mit.edu/~rahulmaz/Knowledge%20Graph%20Guided%20Simultaneous%20Forecasting%20and%20Network%20Learning.pdf) | Joint forecasting and network estimation, residual dependence and knowledge-guided regularization. | Residual relationships and financial graph regularization already have precedent. |
| Guo et al., [Applied Intelligence 2026, full article](https://link.springer.com/article/10.1007/s10489-026-07445-1) | Combines signature features and a learned feature gate with graph-spectral HAR; includes stability analysis and 29-market evaluation. | Adding a gate or stability plot is insufficient novelty. Its gate is shared over time and markets; that is not identical to a time-varying graph-reliability gate. |
| Shao et al., [GLIDE preprint, full HTML](https://arxiv.org/html/2608.07333v1) | Studies temporal correlation changes, separates static/dynamic propagation and includes synthetic and graph ablations. | Graph drift, synthetic tests and adaptation are occupied territory. Treat as relevant prior art; numerical claims have not been independently reproduced. |
| Bracht et al., [SSRN working paper](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7154273) | Search-indexed abstract describes equity forecasting and randomized placebo controls. Direct full-text retrieval failed during this review. | Retain as a candidate requiring full-text verification; do not infer detailed methodological omissions. |

This search does not establish that the proposed combination is novel. A defensible contribution would need to explain a specific failure mechanism and demonstrate a useful remedy or robust empirical boundary beyond these studies. Calling it the first reliable graph model would be unsupported.

## Check 3: free data and what each source can establish

**Primary: French 30 industries.** The [official construction](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library/det_30_ind_port.html) assigns stocks annually using SIC classifications and computes subsequent July–June portfolio returns. It supports an industry-portfolio study, not our own reconstruction of a complete historical stock universe. Preserve local archive hashes, percent-to-decimal conversion and missing-value checks.

The [Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) explicitly says histories are reconstructed and can change. Therefore frame the experiment as forecasting on a fixed revised historical snapshot. Feature cutoffs alone do not establish that the same values were obtainable at the historical forecast time. A publication lag sensitivity is useful but cannot repair missing vintage information. Academic analysis, raw-data redistribution and product use are separate questions; this review did not establish a blanket redistribution license. Release original code, source links, hashes and permitted summaries rather than assuming raw files can be republished.

**Robustness: another French industry aggregation.** The library also supplies 49-industry daily portfolios. A predeclared comparison could test sensitivity to aggregation, after a separate data audit. It uses overlapping underlying US assets and dates, so it is not independent external validation and should not be selected because it gives better results.

**Promising additional benchmark: Sig-GSPHAR processed data.** The paper links its [public repository](https://github.com/star061704/SigGsphar-Data), whose listing contains five rescaled CSV files and an `rv1.pkl` file. No README or LICENSE appeared in the inspected root listing. The paper describes scaling estimated on its first 70% of observations. For an earlier rolling cutoff, that fixed preprocessing may use observations later than the cutoff: audit or reconstruct it before using these files in a new evaluation. Verify dates, missingness, market definitions, original-source rights and timing across time zones. Public access is confirmed; fitness and reuse rights are not. Do not deserialize an untrusted pickle to inspect this candidate.

**Oxford-Man is not a live fallback.** Its [official page](https://oxford-man.ox.ac.uk/research/realized-library/) says the Realized Library is no longer available and has no planned replacement. An unofficial mirror needs its own provenance and rights check.

**Quantiacs remains secondary.** Existing [membership and availability findings](QUANTIACS_DATA_READINESS_2026-12-06.md) still prevent a complete historical S&P 500 claim. More stock downloads will not resolve the main study's contribution question.

## Proposed experiment, to specify before implementation

1. **State one estimand.** Forecast the average of squared daily log returns over the next 20 trading sessions for each industry. Keep 20 as the proposed primary horizon to limit choices informed by previous runs; a five-session comparison can be declared secondary. This is a daily-return variation proxy, not an intraday realized-volatility measure or a crash probability. An extension from market RMS to per-industry variance is a new experiment, and previous MAEs are not directly comparable.
2. **Build a compact baseline ladder.** Persistence, EWMA, a HAR-inspired multiscale ridge model, a small shared non-graph neural model, and a small graph model with comparable features and training opportunities. Include an industry-plus-market baseline so graph gains cannot simply reflect extra market information. Diagnose optimization and report parameter counts and runtime.
3. **Separate graph hypotheses.** Compare identity, training-only fixed correlation, trailing correlation and correlations after removing a trailing estimated market factor. Estimate all factor loadings and preprocessing with past information only. Residualizing can also remove useful signal, so retain the raw graph and provide identical market inputs to matched comparators.
4. **Use several matched controls.** Prespecified node relabelings and degree-preserving rewiring test different hypotheses. Preserve node features when perturbing edges; describe what happens to edge weights, normalization and temporal graph evolution. A complete-graph averaging control can test whether generic pooling accounts for gains. Random controls do not establish causal contagion.
5. **Verify the pipeline on known synthetic mechanisms.** Include independent persistent volatility, a shared market factor without direct cross-node volatility dependence, and stable/changing cross-node volatility dependence. Use held-out simulation seeds and multiple parameter settings. Confirm the estimator can detect informative graphs and does not reliably invent gains under null mechanisms. Design these cases before looking at their relative results. Simulation validates mechanisms and code, not real-market profitability.
6. **Evaluate chronologically.** Use all eligible prespecified annual development folds, not only the five previously selected years. Fit transformations and tune models inside past-only inner validation; labels must mature before the next selection boundary. Match dates, information horizons, refit schedules and tuning budgets. Five fixed neural seeds and multiple fixed graph nulls are proposed sensitivity settings, not five independent datasets. Benchmark runtime before scaling the full matrix.
7. **Match the metric to the target.** Use a positive variance forecast and a variance-oriented primary score such as QLIKE, with MSE and volatility-scale MAE as secondary diagnostics. [Patton (2011)](https://public.econ.duke.edu/~ap172/Patton_vol_proxies_JoE_2011.pdf) establishes proxy-robust loss comparisons under assumptions including conditional unbiasedness; it does not make arbitrary proxies unbiased. Clearly define whether the estimand is expected squared variation or latent conditional variance, and do not apply variance QLIKE directly to RMS predictions.
8. **Respect dependence.** Aggregate prespecified industry losses by date, then compare models using time blocks that retain all industries jointly. Include dependence beyond the overlapping target horizon in sensitivity choices and a nonoverlapping-origin check. Fixed-prediction bootstrap intervals omit model selection and fitting uncertainty. Report full fold/seed results; neither daily labels nor industries are independent crises. Predeclare the primary comparison and account for multiple secondary comparisons.

The existing 1990–2018 experiments and previously examined 2019–2024 product history remain disclosed development exposure. Nested validation reduces within-run selection leakage but cannot undo previous research choices. A carefully documented retrospective paper remains possible; a wholly untouched dataset is not a universal publication requirement. A frozen later evaluation or a separately justified benchmark would strengthen the evidence. Merely switching vendor or portfolio aggregation does not restore independence.

## Decision rules

- If informative synthetic cases fail, fix the representation or training before interpreting real-data failures.
- If the graph does not reliably improve on the strong non-graph and market-factor baselines, do not add a gate just to seek a favorable result. Document the boundary and assess whether the empirical contribution is broad enough for a paper.
- If graph gains are material and reproducible, test whether past-only graph stability predicts those gains beyond recent volatility and correlation. Only then compare a reliability gate with a constant mixture and a generic learned gate. This would still require differentiation from prior work.
- If results depend on one favorable seed, regime, graph rule or metric, the success claim fails. Keep the full record and revise the question transparently.

## Check 4: venue fit and the zero-budget constraint

The [IJCNN call](https://ijcnn.org/2027/authors/call-for-papers) includes neural time-series analysis and finance, so the subject fits. Scope fit does not establish novelty or likely acceptance.

The [current registration page](https://ijcnn.org/2027/registration/registration-information) lists early full member registration at USD 950 and nonmember registration at USD 1,100, inclusive of VAT, and says student registration cannot cover publication. These figures differ from the older totals in `RESEARCH_PLAN.md`; use the current official page and recheck before any decision. A research-data budget of zero is feasible. A total publication budget of zero requires confirmed external support or a different dissemination route. No applicable guaranteed waiver was verified in this search. A preprint is distinct from peer-reviewed conference publication.

## Next concrete work package

Prepare the industry-level target and evaluation specification, implement the compact baseline and synthetic diagnostic harness, validate all cutoff/label/graph-control invariants, then run the frozen development comparison and produce one complete results report. Audit the international processed-data candidate separately before admitting it as a benchmark. Keep all work inside `IJCNN`; no product changes or deadline schedule are proposed.
