# Quantiacs data readiness — 6 December 2026

## Decision

**Not approved as the sole data source for a paper claiming a complete, survivorship-free historical S&P 500 stock universe.** Quantiacs staff explicitly [confirm historical constituent coverage is incomplete](https://quantiacs.com/community/topic/781/how-to-get-stocks-in-sp500-index-at-a-given-time), particularly further in the past when companies no longer exist. This matters even in periods where individual observed prices appear complete. Its S&P dataset remains useful for exploratory feasibility studies if limitations and permissions are resolved, and may support a narrower explicitly incomplete-universe question after careful design. There is not yet a validated continuous full-universe period, academic publication authorization, independent held-out evaluation or evidence of a publishable result.

## Audit performed

Used the user's existing Quantiacs API and official client revision `9e5274c5ce102a66debc799fd2a2300969fb90f6`. All requests were limited to development years ending 2018. Raw responses stay in a private temporary cache; the API key remains outside the repository. Provider data/derived output publication rights are still unverified; this private note is not authorization to publish.

### Continuous sample, 2014–2018

A 60-ID sample selected by the first 30 sorted NAS and 30 sorted NYS IDs from the provider's 2014–2018 list was loaded across all returned dates. This is a non-random, hindsight-selected sample, and provider prefixes are not independently verified exchange labels. The method and exact limitations are in [the script](../src/audit_quantiacs_continuous.py). For each calendar year:

| Year | Returned sessions | Provider-flagged asset-days | Missing close on flagged asset-days | Isolated missing closes with prices on adjacent returned sessions |
| --- | ---: | ---: | ---: | ---: |
| 2014 | 252 | 7,940 | 0 | 0 |
| 2015 | 252 | 8,467 | 0 | 0 |
| 2016 | 252 | 9,006 | 0 | 0 |
| 2017 | 251 | 9,758 | 0 | 0 |
| 2018 | 251 | 10,019 | 0 | 0 |

This is **not** proof of continuous full-universe data: flag and price missingness may occur together, the method misses consecutive gaps and entirely absent sessions, the calendar was not independently checked, and non-surviving companies may not be listed. The earlier [full-list spot checks](QUANTIACS_SP500_BATCHED_COVERAGE_2026-12-05.md) found serious missingness on one 2013 session but much less on selected 2014 and 2018 sessions. No break date can be inferred.

### Historical membership and identifiers

Four 2013 S&P addition/removal transitions agreed with the S&P Dow Jones announcement in the [targeted audit](QUANTIACS_SP500_TARGETED_AUDIT_2026-12-05.md), but this was a selected set. The provider's admission of missing historical companies precludes calling the dataset a complete point-in-time S&P 500 membership history. The same provider says suffixes such as `~1` can refer to a reused ticker with a different ISIN, and warns that overlapping membership may indicate a data problem; labels must not be joined by ticker alone. The Nasdaq-100 Tesla membership discrepancy documented in the [previous audit](QUANTIACS_DEVELOPMENT_AUDIT_2026-12-04.md) is unresolved.

### Price adjustments and dividends

The provider [says](https://quantiacs.com/community/topic/540/fundamental-data-incomplete) its prices are split adjusted but not dividend adjusted, and that dividends are handled separately in its evaluation. [Apple's SEC filing](https://www.sec.gov/Archives/edgar/data/320193/000119312514154883/d715379dex991.htm) and [Nasdaq's notice](https://www.nasdaqtrader.com/TraderNews.aspx?id=dtn2014-16) document Apple's 7-for-1 split effective 9 June 2014. In a limited local sample of `NAS:AAPL`, the split cumulative factor on 6 June was 0.03571425 and on 9 June was 0.25, a ratio of approximately seven. This is consistent with the split; it does not validate every historical price or point-in-time adjustment vintage.

A nonzero dividend field appeared on 8 May 2014, while the provider field was zero on 7 and 15 May. The source code and field definitions need further unit and timing verification before constructing total returns. Apple's announcement states a $3.29 pre-split distribution payable 15 May, and provider support describes split-adjusted dividends: the observed 0.1174998825 is consistent numerically with $3.29 divided by 28 (including later splits), but the normalization and ex-date must be independently validated. Do not silently treat split-adjusted price returns as total returns.

### Delisting case

The provider SPX asset list returned `NAS:LEHMQ`, named Lehman Brothers Holdings, for a 2008 lookup; no matching Lehman result appeared in the Nasdaq-100 list. This is one case, not a completeness test. For that SPX ID, there were finite closes through October 31 within the requested September–October window; its membership flag changed to zero by 17 September. An [SEC 8-K](https://www.sec.gov/Archives/edgar/data/806085/000110465908059900/a08-22764_68k.htm) reports an immediate NYSE suspension announced 17 September and a $0.14 common-share close that day; the provider returned 0.13 with a split factor of 1.0. The ticker/exchange mapping, price source and timing conventions may differ; this is a discrepancy for investigation, not proof that the provider is wrong. The later finite closes must not be interpreted as evidence of continued NYSE listing. Terminal proceeds, delisting returns and the complete economic path were not verified.

### Data availability at prediction time

In a [November 2026 support answer](https://quantiacs.com/community/topic/873/daily-data-availability-before-the-us-open-and-overlapping-ceg-asset-ids/2?lang=en-GB), provider staff say final daily stock OHLC for session D becomes available between 12:00 and 13:00 UTC on business day D+2. This is a current provider statement, not evidence of historical availability. A hypothetical forecast that relies on these provider data must respect that lag and market-time conversions; a same-close or next-open feature cutoff cannot be assumed. Revised snapshots are not automatically point-in-time vintages. Verify availability for membership flags, dividends and any other fields separately.

### Publication rights

The account's API-key notice says not to distribute platform data. The publicly available documentation reviewed did not clearly authorize independent academic publication of derived metrics, figures, released predictions or AI-assisted processing. There is no verified written permission or legal determination. Research code and results should remain local until terms are clarified. The user has not instructed us to contact the provider, and no message was sent.

## Recommended decision and next steps

1. Do not describe this SPX dataset as complete or survivorship-free; do not repair gaps using FINSABER without validated security mappings, compatible adjustments and rights.
2. Find a source that explicitly supports historical constituent membership, delistings/terminal events, licensed academic publication and documented timing. If that is unavailable, consider a clearly scoped historical subset as an exploratory design only, with explicit selection bias, matched baselines and independent verification. A different question and constrained claims require a revised protocol.
3. Specify a data-availability-aware forecast cutoff and total-return versus price-return target. Require a validated trading calendar, security identity map, missingness policy and disclosure of coverage.
4. Secure suitable terms or written clarification before paper use and sharing. Define an independently justified final evaluation without relabeling previously inspected periods as untouched. Only then proceed with matched baseline and graph comparisons.
