# Industry graph sensitivity — 6 December 2026

## Scope and decision

This is a **post-hoc exploration** of existing saved development forecasts, not a new independent experiment or preregistration. The user has chosen a zero-budget industry-portfolio direction, and stock-level claims are out of scope for the main study. The saved 1990–2018 periods and 2019–2024 product history have already been inspected; neither can be presented as an untouched test. This analysis does not establish a graph advantage, novelty, publication rights, or conference readiness.

The prior nonlinear and original linear graph comparisons found mixed results. Before designing another model, this note checks paired error differences using existing forecasts. This check was selected after prior results were known, so intervals should be interpreted as exploratory sensitivity summaries, not valid confirmatory significance tests.

## Method

For each of five selected evaluation years and each of two training seeds (17 and 31), calculate graph absolute error minus matched identity/no-graph, fixed node-relabeled graph, and ridge absolute errors on identical dates. Negative favors the graph. For each fold and seed, use paired moving-block resampling with blocks of 20 and 40 trading observations and 1,000 replicates, fixed deterministic seeds, and percentile 95% intervals. The bootstrap is applied to saved predictions; there is no model refit. Inputs are hashed in the resulting files. Twenty-day future outcomes overlap; moving blocks only partly address dependence, and the training sets overlap across years. Seeds are not independent market histories. There is one fixed relabeling and no multiple-comparisons correction; intervals omit model-fitting, selection and data-revision uncertainty and may be unreliable for rare crises. Report ranges and direction without interpreting the number of excluding-zero intervals as independent discoveries.

## Findings

Across the ten fold/seed combinations in the original linear pilot, graph point MAE was lower than identity in 4/10 and lower than the fixed relabeling in 5/10. Graph-minus-identity point differences ranged from approximately -0.0000091 to +0.0000037 daily volatility units. These small values are consistent with the architectural pooling limitation discussed in [the prior graph results](GRAPH_CONTROL_RESULTS_2026-12-04.md), but do not prove that limitation caused the outcome.

In the nonlinear pilot, graph point MAE was lower than identity in 3/10 and lower than the fixed relabeling in 6/10. Graph-minus-ridge point differences ranged from approximately -0.000406 to +0.003368 daily volatility units. These are descriptive ranges across non-independent fold/seed combinations; do not aggregate them into a win probability. Results vary by seed and year, and the pilot offers no consistent evidence of added topology value. It is not evidence that a different architecture cannot help.

Full 20- and 40-observation summaries and source hashes are saved in [linear sensitivity](../results/industry_development/graph_paired_sensitivity_2026-12-06.json) and [nonlinear sensitivity](../results/industry_development/nonlinear_paired_sensitivity_2026-12-06.json). The analysis script is [graph_paired_sensitivity.py](../src/graph_paired_sensitivity.py); it refuses to overwrite an output and validates input status and date order.

## Data and research gate

The [30 industry portfolios source](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library/det_30_ind_port.html) assigns stocks to portfolios using industry classifications and calculates July-to-June returns. The Data Library displays a copyright notice, and its [main page](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) documents a change in source-file formats and return construction; openly downloadable does not by itself establish unrestricted redistribution or real-time vintages. Confirm applicable paper-use and artifact-sharing rights and retain the pinned local archive hashes. Industry portfolios and the market target share underlying market information; they are not independent stock-level evidence.

The next justified step is not to claim improvement or optimize on these years. Establish the data-use and availability assumptions, review nearest prior work, and design matched controls and an independently justified evaluation with the inspected-period limitations explicit. Only after that should a new graph model be run. If a fair comparison does not support the proposed graph mechanism, revise the research question or report the negative finding rather than selecting favorable seeds.
