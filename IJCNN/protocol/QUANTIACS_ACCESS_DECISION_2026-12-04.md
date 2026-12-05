# Quantiacs access and next decision — 4 December 2026

The user has created a Quantiacs account; the signed-in account and profile were visible in the browser. No API key was copied or recorded. The account profile states that use of the key entails agreement not to distribute data obtained through the platform. This does not establish permission to publish derived academic results, upload data to outside services, or share a reproducible dataset; those questions remain open. No Quantiacs stock data has yet been retrieved or audited.

## Recommended direction

Prioritize a bounded Quantiacs Nasdaq-100 feasibility audit for the stock-network study. Provider documentation for [`load_ndx_data`](https://quantiacs.com/documentation/en/user_guide/data.html) describes an `is_liquid` field as Nasdaq-100 membership, historical membership from 2001, and some delisted stocks. These are provider claims, not independent verification. Do not confuse this with the broader [`stocks.load_data`](https://quantiacs.com/documentation/en/user_guide/data_stocks.html), whose `is_liquid` is described as a top-500 dollar-volume rule. The documented S&P 500 loader is another possible candidate, but its historical membership definition and coverage have not been verified.

Quantiacs support reported historical OHLC gaps and temporary Nasdaq-100 availability issues in [October 2024](https://quantiacs.com/community/category/4/support?lang=en-GB&page=4). That old report is a reason to check the current data, not evidence that the issue persists today.

## Required feasibility audit

- First identify the applicable market-data terms for the intended independent academic analysis, derived tables/figures, local processing, use with an AI assistant, and code/data reproducibility. Seek clarification from the provider where necessary; no provider message has been sent.
- Use an explicitly dated, development-only sample (no later than 2018), with no model evaluation. Record package version, retrieval timestamp, dataset type, fields, coverage, and reproducible checks without exposing credentials or redistributing raw data.
- Check date-wise eligible counts and eligibility changes; compare sampled documented index entry/exit events with independent evidence, and assess effective-date timing. Verify whether security identifiers survive symbol changes.
- Quantify missing prices for eligible names, zero volume, adjusted and unadjusted prices, splits, dividends, and available treatment of delistings or terminal proceeds. Investigate reported historical gaps and review revisions/point-in-time vintages.
- Compare sample observations with an independently authorized source only when definitions and adjustment vintages can be aligned. Do not treat FINSABER's price file as an index-membership ground truth.
- Only after the data gate, finalize forecasts, baselines, graph controls, chronological evaluation and uncertainty; neither 2019–2024 nor an overlapping alternative vendor is automatically an independent untouched holdout.

The FINSABER file remains a secondary candidate, with the limitations in [the source review](STOCK_DATA_SOURCE_REVIEW_2026-12-04.md). Industry portfolio experiments remain development evidence, not stock-level validation. No submission or publication readiness is established.
