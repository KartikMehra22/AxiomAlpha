# Research results

All current outputs are **exploratory development artifacts**, not independent paper results.

| Folder | Contents | Context |
| --- | --- | --- |
| `data_audits/parquet_storage_2026-12-06.json` | Six verified CSV-to-Parquet conversions with sizes, schemas and source/cache hashes | [Local storage guide](../data/README.md#parquet-working-copies); caches are ignored, admission unchanged |
| `data_audits/international_volatility_2026-12-06.json` | Pinned six-file inventory, five-proxy quality diagnostics and non-executing pickle inspection | [Admission audit](../protocol/INTERNATIONAL_VOLATILITY_AUDIT_2026-12-06.md); no forecasts or model results |
| `data_audits/international_volatility_verification_2026-12-06.json` | Independent file-hash, calendar, missingness and usable-window checks | All checked diagnostics verified; provenance and research-use terms remain unresolved |
| `pilot/` | Original stock-pilot predictions and metrics | [Pilot audit](../protocol/PILOT_AUDIT.md) |
| `walk_forward/` | Stock-pilot annual development predictions and metrics | [Walk-forward audit](../protocol/WALK_FORWARD_AUDIT.md) |
| `industry_development/` | Industry classification, volatility, non-graph neural and controlled graph development results | [Protocol index](../protocol/README.md) |
| `industry_development/panel_benchmark_2026-12-06/` | Nineteen annual industry-panel folds; all seed/control scores, training traces, paired summaries, graph audit and independent verification | [Panel results](../protocol/INDUSTRY_PANEL_RESULTS_2026-12-06.md) |
| `industry_development/panel_synthetic_2026-12-06/` | Thirty-two prescribed known-mechanism settings, including intentionally repeated null controls | [Panel protocol](../protocol/INDUSTRY_PANEL_PROTOCOL_2026-12-06.md) |
| `industry_development/training_audit_2026-12-06/` | Original fitter reproduction, initial-checkpoint eligibility and slower optimization on all nineteen years | [Follow-up results](../protocol/VOLATILITY_GRAPH_FOLLOWUP_RESULTS_2026-12-06.md) |
| `industry_development/volatility_synthetic_2026-12-06/` | Twenty-four fresh synthetic panels, forecast comparisons and known-edge recovery | [Follow-up protocol](../protocol/VOLATILITY_GRAPH_FOLLOWUP_PROTOCOL_2026-12-06.md) |
| `industry_development/volatility_graphs_2026-12-06/` | Squared-return and variation-surprise graphs with matched controls, nineteen annual folds and independent score verification | [Follow-up results](../protocol/VOLATILITY_GRAPH_FOLLOWUP_RESULTS_2026-12-06.md) |

Input availability, data revisions, metric limitations and evaluation boundaries are documented in the linked notes. The original stock-pilot runners overwrite their default outputs; use an alternate output directory when reproducing them. Recent industry runners require a new output filename and refuse to overwrite an existing report.

Full panel forecasts and targets are stored locally in ignored `IJCNN/data/local_artifacts/`; their hashes are recorded in each fold report. Aggregate result files do not grant redistribution rights for the underlying data. The panel's primary score is QLIKE on future squared-return variation and is not directly comparable to earlier market-RMS MAEs.
