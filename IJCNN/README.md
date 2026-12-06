# IJCNN research workspace

This directory contains a standalone research study on **when financial-network information improves forecasts of future market volatility**. It is separate from the AxiomAlpha dashboard, portfolio simulation and synthetic-text demonstrations.

**Status:** exploratory development. The study has baseline experiments and data audits, but no independently validated graph-neural result, completed paper or established novelty claim. Research decisions may change as evidence develops.

**Current priority:** a zero-budget industry-portfolio study, with the data and evaluation gate still open. The [graph sensitivity review](protocol/INDUSTRY_GRAPH_SENSITIVITY_2026-12-06.md) evaluates existing development forecasts; it does not establish a graph advantage. The wider product is background context, not automatically paper evidence.

**Latest completed benchmark:** [Industry-level results](protocol/INDUSTRY_PANEL_RESULTS_2026-12-06.md) cover 19 annual folds, 1,045 neural fits and 32 synthetic diagnostic settings. The rolling graph ensemble scored about 1.5% worse than its matched no-graph model on the primary development measure. All 59 research tests and independent saved-metric verification passed. This supports investigating graph construction and training adequacy; it does not support claiming a graph advantage or adding a reliability gate yet.

**Follow-up completed:** [Volatility graphs and training diagnostics](protocol/VOLATILITY_GRAPH_FOLLOWUP_RESULTS_2026-12-06.md) add 1,953 fits and fresh synthetic panels. Squared-return graphs recover more known synthetic links but score about 2.1% worse than no graph on the real-data primary measure; the slower training setting also fails to improve aggregate forecasting. All 65 research tests and three artifact-verification runs passed. Stop this round of graph tuning; a separately audited benchmark and a clearer contribution are needed before advancing the paper claim.

**External-data audit completed:** The [international realized-volatility audit](protocol/INTERNATIONAL_VOLATILITY_AUDIT_2026-12-06.md) pins five 29-market CSVs and independently verifies their counts. Each has 4,253 missing cells; no complete 22-row window across all markets survives. Original-data provenance, session timing, scaling and reuse documentation remain unresolved. All 74 research tests pass. The next task is original-data reconstruction and calendar reconciliation before a masked-data adapter or new model evaluation; the candidate is not yet admitted as paper evidence.

**Storage checkpoint:** Six large CSV working copies now have verified, compressed local Parquet caches. The largest is 59.77% smaller; all raw snapshots remain intact and outside Git. See the [storage guide](data/README.md#parquet-working-copies) and [ordered next steps](protocol/NEXT_STEPS_2026-12-06.md). The research suite now includes Parquet round-trip checks.

## Navigate the workspace

```text
IJCNN/
├── RESEARCH_PLAN.md       Working questions, design and literature context
├── data/                  Local research data; raw snapshots are Git-ignored
├── protocol/              Data audits, experiment protocols and result notes
├── results/               Saved development metrics and predictions
├── src/                   Research data and experiment scripts
└── tests/                 Timing, ingestion and baseline checks
```

Start with the [research plan](RESEARCH_PLAN.md), then use the [protocol index](protocol/README.md) and [results index](results/README.md) to find the latest work. The plan and dated notes record decisions at the time they were written; they are not a frozen final protocol.

## Current research flow

1. Audit data provenance and availability, and define the forecast cutoff and target.
2. Establish simple volatility and correlation baselines on historical development data.
3. Compare matched non-graph neural and graph models, including controls for graph structure.
4. Investigate graph stability only if the earlier comparisons justify it.
5. Evaluate on an independently justified dataset or period and report limitations and uncertainty.

The original pilot uses a selected 30-stock universe. A separate development study uses 30 **industry portfolios**, not individual stocks. Its local frozen source archive, provenance limitations and development cutoff are described in the [data guide](data/README.md) and [industry audit](protocol/INDUSTRY_DEVELOPMENT_AUDIT_2026-12-03.md). The 2019–2024 AxiomAlpha history has been examined previously and must not be presented as an untouched holdout.

## Run research checks

From the repository root, after installing compatible dependencies:

```bash
python -m pip install -r IJCNN/requirements-storage.txt
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python -m pytest -p no:cacheprovider IJCNN/tests -q
```

Individual experiment commands and their input requirements are recorded alongside their protocols and results. The recent industry baseline scripts require the local, hash-checked dataset archive and a **new output filename**; they refuse to overwrite an existing report. The older `pilot.py` and `walk_forward.py` runners overwrite their default output directories, so use `--output` to preserve saved results.

## Interpretation

Saved results are development observations, not final evidence. Overlapping forecast windows create dependent errors; industry portfolios do not establish stock-level generalization; and current snapshots may contain revisions to historical data. The proposed graph-stability mechanism remains a hypothesis, not a demonstrated contribution.
