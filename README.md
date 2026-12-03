# AxiomAlpha

**An experimental research project for studying US equity markets with quantitative analysis, financial networks and machine learning.**

AxiomAlpha brings historical market data, risk features, correlation networks, predictive models and portfolio simulations into a notebook-driven workflow. A Streamlit dashboard presents saved artifacts, while a separate research workspace investigates whether network information can help forecast market volatility.

> This is research software, not a live trading system or evidence of future investment performance. Backtests and model outputs are exploratory and require independent validation.

[Explore the workflow](#research-workflow) · [Browse the research workspace](IJCNN/README.md) · [Get started](#getting-started) · [Understand the limitations](#research-limitations)

## At a glance

| Area | What it does |
| --- | --- |
| **Market data and quantitative analysis** | Ingests historical prices and macro indicators; builds returns, volatility, risk and regime features. |
| **Financial networks** | Explores correlation networks, communities and network-derived features. |
| **Machine learning** | Evaluates direction, volatility and regime models using time-ordered data. |
| **Portfolio research** | Constructs portfolios and compares historical results with baseline strategies. |
| **Dashboard and reporting** | Displays saved analysis through a Streamlit app and deterministic reporting workflows. |
| **IJCNN research** | Separately studies whether financial-network information improves volatility forecasts beyond simpler baselines. |

The NLP and retrieval notebooks use **synthetic news**; some text is generated using same-day returns. Their outputs are demonstrations, not independent news evidence, and are excluded from the described portfolio construction. The agent workflow is deterministic reporting with guardrails, not an autonomous LLM trading system.

## Project structure

```text
AxiomAlpha/
├── IJCNN/                 Separate paper research, protocols, code and results
├── notebooks/             Numbered stages of the research pipeline
├── src/                   Shared data, portfolio, model and reporting components
├── pages/                 Streamlit dashboard pages
├── configs/               Project settings
├── data/                  Local inputs, generated artifacts and figures
├── docs/                  Supporting documentation and selected figures
├── scripts/               Pipeline checks and utility scripts
├── tests/                 Automated checks
├── streamlit_app.py       Dashboard entry point
├── run_all.py             Notebook pipeline runner
└── PROJECT_HANDOFF.md     Detailed project history and continuation notes
```

Research datasets and generated artifacts may be local-only or ignored by Git. `local-archives/`, when present, contains local snapshots and is not a canonical source of research results. See the [IJCNN workspace guide](IJCNN/README.md) for its layout and reproducibility notes.

## Research workflow

1. **Data and features** — Notebooks 01–03 ingest market data and compute returns, risk features and volatility/regime analyses.
2. **Networks and signals** — Notebooks 04–07 explore stock networks and evaluate models, including out-of-sample direction signals.
3. **Synthetic text experiments** — Notebooks 08–10 demonstrate sentiment and retrieval using synthetic material.
4. **Portfolio and simulation** — Notebooks 11–12 use the shared portfolio-construction function and run an exploratory historical backtest.
5. **Reporting** — Notebooks 13–15 and the dashboard summarize saved artifacts.

The portfolio workflow uses trailing returns, dated signals, a network penalty and a volatility-regime cash overlay. Signals must be dated at or before rebalance, be no more than ten trading days old, and have a five-trading-day gap between training and prediction. Models are refitted at walk-forward fold boundaries, not at every monthly rebalance. Baselines use the same evaluation window; estimated costs and cash yield are included, but initial allocation costs are not charged. The probability tilt is an uncalibrated assumption, and there is no CVaR constraint.

## Selected figures

These figures are generated from saved historical artifacts and may reflect earlier runs. They illustrate the workflow, not independently validated findings.

| Stock correlation network | Historical portfolio value |
| --- | --- |
| ![Stock correlation network](docs/figures/stock_network.png) | ![Historical portfolio value](docs/figures/backtest_equity.png) |

Additional figures show [rolling network correlation](docs/figures/network_correlation.png), [model probabilities](docs/figures/ml_probabilities.png), [backtest drawdown](docs/figures/backtest_drawdown.png) and a [synthetic sentiment diagnostic](docs/figures/synthetic_sentiment.png). Older exploratory figures are in `data/outputs/`.

## Getting started

Python 3.11 or later and a compatible environment are required. Dependencies include numerical, machine-learning and NLP libraries; installation and full pipeline execution can be resource-intensive.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest
streamlit run streamlit_app.py
```

The dashboard reads saved artifacts. A fresh clone may not contain ignored raw data or generated CSV and model files; some pages may therefore require artifacts generated locally.

### Running the pipeline

**Check project-root discovery and preserve existing artifacts before running.** Several notebooks search for a parent folder literally named `AxiomAlpha`; a differently named checkout can resolve the wrong path. Full runs download external data, may require model access, and write under `data/`. The normal runner also rewrites executed notebooks. Cached outputs can be stale until their producing and downstream stages are rerun.

```bash
python run_all.py                         # Jupyter/papermill; rewrites notebooks
python run_all.py --direct                # isolated processes; no saved cell outputs
python run_all.py --from 11 --through 15 --direct
```

Notebook 01 currently requests stock and macro data through yfinance; it does not fetch FRED series. To refresh selected README figures after an appropriate pipeline run, use `python scripts/render_github_figures.py`.

## Research limitations

- The historical equity universe is a fixed selection of 30 stocks, not a verified point-in-time constituents dataset. Selection and survivorship bias remain.
- Saved backtests and model artifacts may be stale. The reported historical Sharpe ratios for equal-weight and Markowitz baselines exceed the AxiomAlpha result in the saved report; no outperformance claim follows.
- Returns, model signals, cash exposure, costs and network construction all affect results. Model probabilities are not calibrated return forecasts.
- Synthetic text is not real-news alpha. Correlation networks describe co-movement, not proven causation or contagion.
- Before making research or investment claims, use documented data, strong matched baselines, an independently justified evaluation and uncertainty estimates.

The saved [results report](data/processed/RESULTS.md) is a starting point for the last completed run. Daily attribution includes cash and transaction costs and sums to net daily return; summing daily contributions over time does not provide compounded attribution. Earlier notebook prose and plots may describe legacy experiments.
