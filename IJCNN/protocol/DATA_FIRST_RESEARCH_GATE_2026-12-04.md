# Data-first research gate

Status: working assessment, 4 December 2026. The paper is developed within `IJCNN/`. The product repository is background context; its outputs are exploratory evidence and are not automatically paper data or validation. Do not modify the product pipeline as part of paper-data acquisition.

## Decision

Prioritize obtaining, documenting and auditing appropriate data before additional forecasting experiments or a final paper claim. Retain existing pilot results as development work. No existing 2019–2024 AxiomAlpha period is an untouched holdout; the 1990–2018 industry development periods have also been analyzed. Do not select or inspect a proposed final dataset's evaluation outcomes during source feasibility checks. A different source is not automatically independent if its assets, market history, provider or previous inspection overlap.

## Data requirements for a stock-network paper

- Individual-stock daily returns across multiple market conditions, with stable historical security identifiers and documented exchange calendar, timestamps, data vintages and units.
- A universe determined using information available at each date, including listing and delisting handling, identifier changes and a documented historical membership or selection rule. A present-day stock list projected backwards is not point-in-time.
- Explicit corporate-action, dividend, adjustment, delisting-return and missing-data policies; no silent filling or deletion of failed stocks. Examine revisions and the availability lag, and distinguish reconstructed history from an archived original publication vintage.
- A documented market-level target and forecast cutoff, with training, validation and independently justified evaluation periods that respect 20-day outcome maturation. Record what has been inspected before assigning a holdout.
- Sufficient distinct stress episodes and coverage for dependent-data inference, not only a large number of overlapping daily observations.
- Documented acquisition, snapshot hashes, source version, license and permitted academic publication, derived-output release and redistribution. Unverified rights are not approval.

## Candidate sources

| Candidate | Evidence from provider documentation | Access and outstanding checks |
|---|---|---|
| [Quantiacs Nasdaq-100 stocks](https://quantiacs.com/documentation/en/data/stocks.html) | Provider describes split-adjusted daily prices, historical membership from 2001, and inclusion of some delisted stocks. Its [data guide](https://quantiacs.com/documentation/en/user_guide/data.html) describes an `is_liquid` membership field. | Previously investigated: the hosted 2001–2018 sample failed a membership cross-check; see [development audit](QUANTIACS_DEVELOPMENT_AUDIT_2026-12-04.md). Provider's [local development guide](https://quantiacs.com/documentation/en/user_guide/local_development.html) specifies an account API key. Verify actual price/delisting completeness, effective dates, revisions, dividends, survivorship and terms for publication/redistribution. Availability and pricing not independently confirmed. |
| [Sharadar Equity Prices](https://data.nasdaq.com/databases/SEP/documentation?anchor=sample-data) | Provider describes daily adjusted and unadjusted prices, corporate actions and active/delisted coverage dating to 1998. | Premium; pricing requires login. Historical membership coverage, point-in-time availability, delisting return handling and research/redistribution terms require confirmation. No payment, account creation or access assumed. |
| [French 30 industries](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library/det_30_ind_port.html) | Long, publicly documented industry-portfolio returns and annual portfolio formation. | Already available and useful for industry-node development; not individual-stock data. [Source](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) says histories are reconstructed when updated. Rights, real-time vintages and independent validation remain open. |
| [WRDS/CRSP](https://wrds-www.wharton.upenn.edu/demo/crsp/form/) | Provider materials describe historical identifiers and delisting data; WRDS also offers an [S&P 500 historical-constituents tool](https://wrds-www.wharton.upenn.edu/pages/classroom/the-sp-500/). | User reports no institutional access. Do not treat as available; access, data products and terms would need separate verification. |

## Gate before another paper-model experiment

1. Verify access and terms for a candidate without asking for credentials to be placed in the repository. Keep source archives locally ignored and never commit keys or restricted data.
2. Snapshot source metadata and a small, explicitly development-only sample; do not inspect or designate an untouched final period from outcomes. Record hashes, acquisition date, schema, units and library versions.
3. Audit historical membership, identifier changes, missingness, corporate actions and delistings; cross-check representative entries with independent provider records where possible. Do not infer that a vendor's marketing claim proves completeness.
4. Write a data manifest and report unresolved issues; if data cannot support the stock-network claim, narrow the question to the available evidence or seek a different source.
5. Only after the gate, define target, train/validation/test windows, baselines and graph nulls before final evaluation. Do not turn prior pilot results into a new untouched test.
