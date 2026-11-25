# AxiomAlpha — Complete Project Overview and Continuation Handoff

**Snapshot date:** 25 November 2026. This is a technical handoff for Kartik Mehra and a future researcher or AI assistant. It documents observed state, limitations, research plans and next actions. Treat it as a starting point and verify the current files, Git state, data and conference rules before relying on any dated claim.

**Primary detailed paper plan:** [`IJCNN/RESEARCH_PLAN.md`](IJCNN/RESEARCH_PLAN.md).  
**Current project root on Kartik's Mac:** `/Users/kartikmehra/Documents/Codex/2026-11-19/new-chat/axiom-publish`. The older Desktop and workspace copies were moved to Trash per user; this is the project to use. Archives of their differing working files are in `local-archives/` inside this checkout, locally excluded from Git. Do not assume those archives exist on GitHub or in a new clone. The desktop snapshot excludes its `.git` directory; the retained checkout has its own repacked Git history. Do not delete archives without user instruction.  
**GitHub:** [KartikMehra22/AxiomAlpha](https://github.com/KartikMehra22/AxiomAlpha). The last observed local branch is `main`, commit `6810b7e` tracking `origin/main`. A remote `fix/pipeline-data-flow` reference existed at last check; remote state may have changed. Run `git status`, `git branch -avv`, and inspect the user's work before editing; never reset, force-push, delete a branch, create duplicate projects or overwrite user work without clear authorization. The user has asked for one working folder and one local branch. Do not create new branches or duplicate checkouts as a routine step.

## 1. Copy-paste prompt to continue in any AI

```text
Read PROJECT_HANDOFF.md and IJCNN/RESEARCH_PLAN.md completely in the AxiomAlpha
project, then inspect the actual repository, git status, IJCNN/protocol files,
research code, tests and current conference instructions. Summarize the verified
state and continue with the first incomplete IJCNN work package, starting with
point-in-time data provenance and obtaining/documenting longer data. Address the
known project-root discovery bug safely before full notebook runs. Work in the
existing project folder and current local main branch. Preserve all user work,
archives and existing artifacts. Do not invent data, results, citations or
novelty; do not claim any explored dates are untouched. Implement reproducible,
tested steps and clearly report outcomes and blockers. Kartik Mehra is the
intended sole author. Do not submit, contact people, make payments, commit or
push unless I explicitly ask. Check current IJCNN policies before submission.
```

A future AI cannot recover missing conversation history merely from this document. It must inspect the referenced source files and report what is verified versus unknown. A ready-to-submit or accepted paper is not guaranteed by a plan.

## 2. Project purpose

AxiomAlpha is an experimental quantitative-research pipeline for historical US equities. Its intended flow combines adjusted price and macro data, quantitative risk and volatility features, stock-correlation networks, machine learning, exploratory synthetic-text components, portfolio construction, backtesting, agent-like reporting and a Streamlit dashboard.

The most important current research objective is **not** simply to demonstrate a profitable trading system. The user wants a sole-author paper for IJCNN 2027 asking whether financial-network information improves reliable prediction of future market stress beyond simpler volatility, correlation and non-graph neural baselines. This is a candidate research direction; neither novelty nor predictive benefit has been established.

### What the project must not be described as

- A validated live trading system or evidence of future performance.
- A causal financial contagion model: a correlation network represents statistical co-movement, not observed interbank exposures or proven causation.
- A real-news forecasting system: current sentiment/RAG data is synthetic, some news is generated with same-day returns, and its performance must not be treated as independent news alpha.
- A fully autonomous LLM trading agent: the current orchestration is deterministic artifact reporting with guardrails; notebook 13 is an exploratory demonstration.
- A completed IJCNN paper, proven novel neural architecture or fully validated historical backtest.

## 3. End-to-end project flow

```mermaid
flowchart TD
    A["01: Historical market data"] --> B["02–03: Returns and risk features"]
    B --> C["04–05: Financial networks"]
    B --> D["06–07: ML models and signals"]
    C --> D
    D --> E["11: Portfolio construction"]
    C --> E
    E --> F["12: Historical backtest"]
    B --> F
    F --> G["13–15: Reporting and dashboard"]
    H["08–10: Synthetic text and RAG"] -.-> G
```

The dashed text path is an exploratory demonstration. Synthetic sentiment is excluded from the described portfolio construction; verify actual code if future edits change this. Dashboard pages consume saved artifacts, which can become stale when upstream data or code changes.

### Notebook map

| Phase | Folder / notebook | Function / caution |
|---|---|---|
| 01 | `notebooks/01_data_pipeline/` | Downloads price and macro indicators using yfinance; README says FRED is not currently fetched. Network access and historical availability matter. |
| 02 | `notebooks/02_data_processing/` | Return computation, features and per-date normalization; inspect code before assuming data is point-in-time. |
| 03 | `notebooks/03_quant_core/` | Distribution, risk, volatility/regime and statistical analysis. |
| 04 | `notebooks/04_graph_engine/` | Correlations, network/MST and relationship exploration; distinguish full-sample visualization from time-valid model features. |
| 05 | `notebooks/05_graph_analysis/` | Communities, centrality, market risk and rolling network features; some illustrative visualizations were disabled. |
| 06 | `notebooks/06_ml_models/` | Direction/volatility/regime modeling and date-ordered evaluation. |
| 07 | `notebooks/07_ml_analysis/` | Out-of-sample direction signals and signal analysis. |
| 08 | `notebooks/08_nlp_sentiment/` | Synthetic-news and sentiment demonstration. |
| 09 | `notebooks/09_rag_setup/` | Retrieval/index setup on synthetic documents. |
| 10 | `notebooks/10_nlp_analysis/` | Sentiment diagnostic analysis; not proof of independent news signal. |
| 11 | `notebooks/11_portfolio_optimization/` | Calls shared portfolio construction on historical data and signals. |
| 12 | `notebooks/12_backtesting/` | Historical simulation; inspect signal cutoffs, costs, cash and baselines. |
| 13 | `notebooks/13_agent_system/` | Exploratory artifact summary / agent demonstration. |
| 14 | `notebooks/14_agent_orchestration/` | Deterministic guarded orchestration of saved artifacts. |
| 15 | `notebooks/15_agent_demo/` | Reporting/demo of prior outputs. |

Source packages: `src/data_layer/`, `src/quant_core/`, `src/graph_engine/`, `src/ml_layer/`, `src/nlp_layer/`, `src/portfolio/`, `src/agents/`, `src/io/`; entry points `run_all.py`, `streamlit_app.py`, and `pages/`. `configs/settings.py` stores project configuration; inspect actual contents before changing it. Notebook implementations and saved outputs may contain old assumptions; executable code plus freshly verified data take precedence over narrative.

## 4. Data and artifact inventory

- `data/raw/prices.csv`: saved 30-stock price matrix. Audit snapshot: 1,509 dates from 2019-01-02 to 2024-12-30; no missing, duplicate dates or nonpositive values in that check. Actual historical source availability and adjustment versions have not been proven.
- `data/raw/macro.csv`: saved market/macro indicators. Confirm timestamp and provider availability before using any signal.
- `data/raw/synthetic_news.csv`: synthetic demonstrations, not independent news.
- `data/processed/log_returns.csv`: 1,508 dates by 30 stocks; recomputation from the saved prices matched to numerical precision in the prior audit. Numerical agreement does not prove point-in-time correctness.
- `data/processed/dynamic_graph_metrics.csv`: 73 dated observations in the prior audit; `centrality_scores_daily.csv`: 43,470 rows. Their frequencies differ; do not fill or join with future values. Reconstruct research features from validated source data at each forecast cutoff.
- `data/processed/features_with_graph.csv`, `ml_eval.json`, `ml_signals.csv`, `performance_metrics.csv`, `backtest_results.csv`, `attribution_results.csv`, model pickle files and index files: generated artifacts, potentially stale or dependent on the code/data version that produced them. Do not load untrusted pickle files.
- `data/outputs/`: prior graphs; some may reflect legacy experiments or older runs. `docs/figures/` and notebook embedded previews contain generated visuals. They are not independent validation of results.
- `IJCNN/results/`: exploratory pilot predictions and metrics; not independent test results.
- `local-archives/`: local-only archived older project versions, not canonical code or sources for paper results. They are ignored via `.git/info/exclude`; that exclusion is local to this Git checkout and does not transfer to a clone. Archives may contain private material, so never upload or commit them without reviewing content and user authorization.

For any research run, record source URL/access date, license, hashes, universe formation, time zone, return units, corporate actions, availability dates, calendar, missingness, software versions, configuration and code revision. Data re-downloads can be revised and will not necessarily match old figures.

## 5. Existing backtest: what is and is not known

`data/processed/RESULTS.md` is a saved report generated on 19 November 2026. It reports a 2020-07-01 to 2024-12-30 backtest of 1,132 days:

| Saved metric | Reported value |
|---|---:|
| AxiomAlpha Sharpe | 1.0123 |
| Equal-weight Sharpe | 1.119 |
| Markowitz Sharpe | 1.129 |
| AxiomAlpha annualized return | 0.1799 |
| AxiomAlpha maximum drawdown | -0.1090 |
| Prior ML direction AUC | 0.509 |
| Synthetic-sentiment lagged IC | -0.0424 |

These are **reported artifacts, not independently revalidated findings**. Do not claim outperformance: both reported baseline Sharpes are higher. README describes a monthly backtest, dated signals, a five-trading-day train/prediction gap, a ten-trading-day signal-age limit, cash exposure, and estimated costs, but says initial allocation costs are not charged. The probability tilt is an uncalibrated assumption, not a proven expected-return model. Re-run and independently audit every relevant upstream step and benchmark before using numbers in a paper. Saved 2019–2024 data and prior validation periods have been examined; do not retroactively call them untouched holdouts.

## 6. IJCNN study: current status and blockers

**Intended sole author:** Kartik Mehra. **Target:** [IJCNN 2027](https://ijcnn.org/2027/authors/call-for-papers), regular paper. **Working question:** when, if ever, do stock-network structure and graph stability improve market-stress forecasting beyond volatility, correlation and non-graph neural models?

The detailed, provisional execution design is in [`IJCNN/RESEARCH_PLAN.md`](IJCNN/RESEARCH_PLAN.md). It proposes a 20-trading-day high-volatility classification task, rigorous timing, baseline models, graph nulls, fixed/dynamic comparisons and a candidate graph-stability-aware gating mechanism. These are hypotheses; do not report them as established novelty or results.

### What has actually been done

- Literature notes: [`IJCNN/protocol/LITERATURE_MATRIX.md`](IJCNN/protocol/LITERATURE_MATRIX.md). Four papers were discussed in detail; Wang et al. and Song et al. were not available in full during earlier review. Some newer references require closer reading. Similar graph placebo and uncertainty work exists.
- Initial audit and pilot: [`IJCNN/protocol/PILOT_AUDIT.md`](IJCNN/protocol/PILOT_AUDIT.md); code `IJCNN/src/pilot.py`; outputs `IJCNN/results/pilot/`.
- Walk-forward development: [`IJCNN/protocol/WALK_FORWARD_AUDIT.md`](IJCNN/protocol/WALK_FORWARD_AUDIT.md); code `IJCNN/src/walk_forward.py`; outputs `IJCNN/results/walk_forward/`.
- The pilot uses an equal-weight, daily-rebalanced stock-return proxy, converted with `log1p`. This overlaps with its model input universe and is not the S&P 500 or a validated tradable index.
- Its primary target is future 20-day RMS proxy log returns versus an 80th percentile threshold fit on matured training labels. The 2022/2023/2024 annual folds use changing training-derived thresholds.
- In the 2022 development fold, there were 91 positive labels in 231 dates. The logistic volatility-only average precision was approximately 0.463; adding average correlation yielded 0.415. Boosted models behaved differently. These are exploratory, uncalibrated, highly dependent and do not establish the value or lack of value of any graph.
- The 2023 and 2024 folds had **zero positive events** under their respective thresholds, so AP and ROC-AUC are undefined; Brier score alone cannot measure stress detection. Do not tune the event definition on a final test or manufacture positive labels.
- Research timing/split tests exist. Last observed 22 relevant tests passed on 21 November 2026. This is a historical check; rerun before claiming current success.

### What has not been done

- A longer validated stock-level dataset with documented point-in-time universe, delistings and source/adjustment history.
- A genuine independent final test or external validation dataset.
- Frozen, fully specified stress target and evaluation plan for the publication study.
- Non-graph neural model, GNN, fixed versus dynamic graph experiments, graph-null ablations or graph-stability-aware gate for this study.
- Training-only calibration, robust dependence-aware inference across multiple crises, complete reproducibility package, manuscript or submission.
- Demonstrated novelty, statistical superiority, profitability or acceptance.

## 7. Critical issue before running notebooks

Many notebooks search for a project parent directory literally named `AxiomAlpha`, but the surviving checkout is named `axiom-publish`. This mismatch was confirmed in phases 01–09 and 12 and 14 at this snapshot. In particular, `notebooks/05_graph_analysis/05_graph_analysis.ipynb` walks up the path until it finds `AxiomAlpha` or reaches the root. In this checkout it can resolve to `/` and try to create or access `/data`.

**Priority:** Audit and correct project-root discovery using a stable marker or module location; add a meaningful regression test in a temporary path with a different folder name. Check every affected notebook. Preserve outputs and test in an isolated temporary copy before executing the full pipeline. This handoff does not claim the bug has been fixed.

Additional operational cautions:

- `run_all.py` normally executes notebooks in place, updating outputs; downstream stages can overwrite `data/` artifacts. Notebook 01 calls external services; a full run also may require model access.
- `python run_all.py --direct` executes Python cells but **does not save notebook cell outputs**. GitHub displays saved notebook outputs, so blank outputs must be regenerated and persisted before they appear there. `plt.show()` followed by `plt.close()` is not itself a reason saved outputs vanish.
- Research tests should use generated temporary paths, avoid writes to tracked artifacts, and prove future data cannot change earlier features, graph, labels, scalers or thresholds.
- Existing notebooks may contain stale absolute path metadata referencing the deleted Desktop project; do not use it as the actual source of truth.
- Current locally observed interpreter was `/opt/anaconda3/bin/python`; use the user's actual compatible interpreter if this path is unavailable. The earlier environment had PyTorch but no `torch_geometric`. Do not silently alter the environment or assume a GPU.

## 8. Research execution: what to do next

The separate IJCNN plan contains the full methodology. Immediate sequence:

1. Inspect `git status`, local changes, `IJCNN/` code, audit documents and the project-root bug. Preserve everything.
2. Fix and test path discovery before any in-place notebook execution; run checks in a temporary directory.
3. Audit pilot data lineage and point-in-time timing; request or obtain longer, properly licensed data. A public option is the [Kenneth French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) daily industry portfolios, which are industry nodes, **not** individual stocks. Record snapshot/hash and reconstruction caveats. Investigate university WRDS/CRSP access if available; do not purchase data without authorization.
4. Establish target validity and event frequency on development data. If revising thresholds or target, state the changed research question, avoid fitting choices to the final test, and reserve an independent final period or dataset.
5. Specify forecast cutoff, target, threshold, baseline models, time splits, purged label boundaries, primary/secondary metrics, uncertainty and event-episode counts before the final experiment.
6. Run persistence, historical-volatility/HAR-inspired, logistic and boosted-tree baselines, then a matched non-graph temporal neural model. Use train-only scaling and time-separated validation/calibration.
7. Build past-only fixed and rolling graphs, and repeated graph-control experiments. Test whether graph benefits remain beyond average correlation/density and matched non-graph inputs.
8. Only if warranted, test the candidate stability-aware gate against fixed weighting, a generic learned gate and all prior baselines. Hypothesis != established innovation.
9. Evaluate once on an actually untouched test or independent dataset. Report AP with prevalence, Brier/log loss, calibration, block-bootstrap uncertainty and separate stress episodes; report negative outcomes.
10. Prepare the paper only when claims are supported by reproducible data, literature and experiments. Ask the user before submission, correspondence, payment, commits or pushing newly created work unless explicitly instructed.

### Feasible work now

Data and code audits; leakage tests; corrected path discovery; reproducible baseline improvements; permitted longer-data ingestion and documentation; literature comparison; explicit preliminary evaluation. These can begin without pretending the final architecture or results exist.

### What is not feasible to claim now

A proven publishable discovery; validated GNN or calibration results; causal market contagion; real-news forecasting; generalizable performance from one selected 30-stock sample; genuinely independent test performance; guaranteed IJCNN acceptance or trading profit. These depend on future evidence and venue review.

## 9. Conference targets and constraints

Details below were checked 25 November 2026; revisit official calls before spending or submitting. Conference rankings describe the series, not acceptance or a particular paper's quality.

| Venue | Fit and current status | Source |
|---|---|---|
| **IEEE IJCNN 2027** | Primary target; regular papers due **31 January 2027** per official call; opens 1 December 2026; six standard pages, double-blind, sole author intended. Initial cutoff time not verified. | [Call](https://ijcnn.org/2027/authors/call-for-papers), [author instructions](https://ijcnn.org/2027/authors/initial-author-instructions), [ICORE 2026 B](https://portal.core.edu.au/conf-ranks/685/) |
| **IEEE ICDM 2027** | Ambitious alternative for a substantially stronger/general data-mining contribution. A 2027 date page lists **6 June 2027**, but describes dates as tentative; verify on official call. Never submit the same manuscript concurrently against venue rules. | [Dates](https://icdm2027.org/dates/), [ICORE 2026 A*](https://portal.core.edu.au/conf-ranks/642/) |
| **IEEE DSAA** | Potential alternative for rigorous applied data science; 2027 submission deadline not verified. | [Conference](https://dsaa.co/), [ICORE 2026 B](https://portal.core.edu.au/conf-ranks/2237/) |
| **IEEE BigData** | Potential alternative for scalable data mining/analytics; 2027 call and deadline not verified. | [2026 call for context only](https://bigdataieee.org/BigData2026/calls/papers/), [ICORE 2026 B](https://portal.core.edu.au/conf-ranks/2274/) |
| **IEEE CEC 2027** | Only if there is a real evolutionary-optimization contribution; this is a different focus from the current main forecasting question. | [Call](https://ieeecec.org/2027/authors/call-for-papers), [ICORE 2026 B](https://portal.core.edu.au/conf-ranks/2061/) |
| **ACM ICAIF 2027** | Relevant AI-finance alternative, but ACM rather than the user's prioritized IEEE venue; 2027 timeline not confirmed here. | [2027 location announcement](https://icaif2026.org/news/) |

IJCNN author instructions state that submissions should be original and not currently under review elsewhere. The instructions also require disclosure and citation of AI-generated text; verify application of these requirements under double-blind review. A preprint's acceptability is not the same question as permission for overlapping published or concurrently reviewed work.

**Cost and presentation:** As of the 25 November registration page, early author-covering totals including 15% VAT were USD 1,092.50 for IEEE/INNS members and USD 1,265.00 for non-members; student rates cannot cover publication. Verify current prices and funding before committing. The [registration page](https://ijcnn.org/2027/registration/registration-information) says the author must attend and present, while [initial instructions](https://ijcnn.org/2027/authors/initial-author-instructions) describe remote prerecorded presentation. Confirm with organizers how remote presentation affects proceedings before relying on it. Do not send emails or make payments without user instruction.

## 10. Practical commands and safety

Run in the project root after checking the environment and reading the scripts:

```bash
git status --short --branch
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 /opt/anaconda3/bin/python -m pytest IJCNN/tests tests/test_pipeline_static.py -q
```

Pilot commands and overwrite warnings are in the audit documents. Do not execute `python run_all.py` merely to check status: it can modify notebooks and data, requires dependencies/network, and is currently affected by the root-directory mismatch. For new experiments, save outputs separately and do not present one-off development scores as final results.

Last observed local branch `main` was synchronized with `origin/main` at `6810b7e` before this handoff; this document and the updated IJCNN plan are new working changes until the user chooses otherwise. GitHub also had a remote `fix/pipeline-data-flow` branch at last check; it was not removed due to connectivity limits. Recheck remote state rather than assuming.
