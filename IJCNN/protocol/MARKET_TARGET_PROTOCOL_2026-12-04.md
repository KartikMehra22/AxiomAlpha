# Alternative market-target development protocol

Written after the industry-proxy temporal baseline was run and before the alternative-target experiment. This is an exploratory development comparison, not preregistration, independent validation or a final choice of outcome. All 2000–2018 evaluation years have been inspected previously.

## Market series and provenance

Use the frozen [Fama/French daily research factors](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) archive acquired 4 December 2026, `F-F_Research_Data_Factors_daily_CSV_2026-12-04.zip`, SHA-256 `96c23b88e651cbfff3740a53f8225e59ee39893371e96385a1d8125ec2cd9c89`. Header identifies the 202609 CRSP database. Reconstruct the source market total simple return as `(Mkt-RF + RF) / 100`; original factor values are reported to two decimal places in percent, so reconstruction inherits rounding. Convert to log return with `log1p`. Confirm the library's market and risk-free definitions and document source revisions and terms before any paper claim.

This broad-market series has a different construction from the equal-weight average of 30 value-weighted industries. They are **not independent sources**: both derive from US CRSP-related data with overlapping stocks and market history. The snapshot is current reconstructed history, not a verified historical data vintage. Licensing and redistribution terms remain unresolved; keep raw files ignored.

## Target and evaluation

Align market and industry dates exactly for 1990–2018; fail on missing, duplicate, unordered or nonfinite data and do not fill missing observations. At close t, target RMS of market log returns t+1 through t+20. Labels must finish inside the relevant train/validation/evaluation boundary. Keep inputs, scalers, two-seed GRU configuration, ridge and split policy identical to `TEMPORAL_BASELINE_PROTOCOL_2026-12-04.md`, except compute trailing market volatility and return summaries from the market series and average pairwise correlation and GRU input sequences from industry returns. Persistence uses the target market's trailing 20-day RMS. The GRU therefore receives node histories while the ridge receives direct market summaries and correlation; model information differs. This is exploratory, not a matched graph comparison.

Record source hashes, rounding, date range and exact aligned row counts, fold metrics, validation histories and predictions. Test correct percentage conversion, date alignment, future target and split timing. No later dates may be parsed into the development frame. The same US market history is already explored, so this does not create an untouched final holdout. Do not choose the target based solely on these results or claim that alternative construction is independent external validation.
