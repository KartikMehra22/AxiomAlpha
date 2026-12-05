# IJCNN research workspace

This directory contains a standalone research study on **when financial-network information improves forecasts of future market volatility**. It is separate from the AxiomAlpha dashboard, portfolio simulation and synthetic-text demonstrations.

**Status:** exploratory development. The study has baseline experiments and data audits, but no independently validated graph-neural result, completed paper or established novelty claim. Research decisions may change as evidence develops.

**Current priority:** the [data-first research gate](protocol/DATA_FIRST_RESEARCH_GATE_2026-12-04.md). See the [stock-data source review and initial screen](protocol/STOCK_DATA_SOURCE_REVIEW_2026-12-04.md). The [Quantiacs development audit](protocol/QUANTIACS_DEVELOPMENT_AUDIT_2026-12-04.md) identified a historical membership discrepancy. Establish suitable data and evaluation before further paper-model experiments. The wider product is background context, not automatically paper evidence.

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
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python -m pytest -p no:cacheprovider IJCNN/tests -q
```

Individual experiment commands and their input requirements are recorded alongside their protocols and results. The recent industry baseline scripts require the local, hash-checked dataset archive and a **new output filename**; they refuse to overwrite an existing report. The older `pilot.py` and `walk_forward.py` runners overwrite their default output directories, so use `--output` to preserve saved results.

## Interpretation

Saved results are development observations, not final evidence. Overlapping forecast windows create dependent errors; industry portfolios do not establish stock-level generalization; and current snapshots may contain revisions to historical data. The proposed graph-stability mechanism remains a hypothesis, not a demonstrated contribution.
