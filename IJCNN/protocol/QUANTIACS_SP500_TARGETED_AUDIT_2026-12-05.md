# Quantiacs S&P 500 targeted audit — 5 December 2026

**Decision: promising event agreement, but not accepted as a paper dataset.** Four hand-selected event transitions match an official index announcement. A small additional sample reveals missing prices on 24 December 2013. Neither test proves complete coverage or data rights. No forecasting model was run.

## Access and method

The user explicitly authorized account and API-key use and saved the key outside the repository with mode 0600. The local data client used the [official Quantiacs toolbox](https://github.com/quantiacs/toolbox) revision `9e5274c5ce102a66debc799fd2a2300969fb90f6` in an isolated temporary environment. `qnt.data.stocks.load_spx_data` was called for development dates in December 2013, with explicit asset IDs. Raw data cache stayed under `/tmp/ijcnn-qnt-cache`; no API key or raw data was written to the project. The official Quantiacs data-use and derived-publication terms remain unresolved. This note is a local research record, not permission to redistribute provider data or outputs.

A broader all-asset December request retrieved metadata but did not complete within approximately 30 seconds and was manually interrupted while awaiting an HTTP data response. This is not evidence of invalid credentials, a provider outage, or missing data. The subsequent small requests succeeded. The full universe, entire period, exchange calendar and independent evaluation remain untested.

## Official index event

[S&P Dow Jones Indices announced](https://press.spglobal.com/2013-12-11-Facebook-Set-to-Join-the-S-P-100-500-Alliance-Data-Systems-and-Mohawk-to-Join-the-S-P-500-Changes-to-the-S-P-MidCap-400-and-the-S-P-SmallCap-600) that after the close on 20 December 2013 Facebook and Mohawk would join and Teradyne and Abercrombie & Fitch would leave the S&P 500. The respective Quantiacs `is_liquid` observations on 20 and 23 December were:

| Provider ID | Before → after | Expected |
| --- | --- | --- |
| `NAS:FB` | 0 → 1 | 0 → 1 |
| `NAS:TER` | 1 → 0 | 1 → 0 |
| `NYS:MHK` | 0 → 1 | 0 → 1 |
| `NYS:ANF` | 1 → 0 | 1 → 0 |

All four agree with this event boundary. The metadata included `NAS:FB` and `NAS:META` with the name Meta Platforms, and an unrelated `NYS:FB` labelled ProShares S&P 500 Dynamic Buffer ETF. `NAS:FB` was chosen for this event based on the NASD ticker in the original S&P announcement and matching provider metadata. A general mapping across ticker changes remains unresolved: ticker suffix alone is not a safe security identifier. `NAS:META` returned 0 on both dates; that identifier must not automatically be combined with `NAS:FB`.

## Missing values on a sampled date

A deliberately small, hand-selected request included `NAS:FB`, `NAS:TER`, `NYS:ANF`, `NYS:MHK`, `NAS:AAPL`, `NAS:MSFT`, `NYS:IBM`, `NYS:GE`, `NAS:AMZN` and `NYS:WMT`. Across those 10 requested IDs, the numbers with finite close and finite flag respectively were 9/9 on December 20, 9/9 on December 23, **4/4 on December 24**, and 9/9 on December 26. On the 24th the six missing closes were TER, ANF, GE, IBM, MHK and WMT with the listed provider IDs. WMT was missing on the other dates too; a bad provider-ID mapping is a possible explanation and has not been ruled out. TER, ANF, GE, IBM and MHK had finite closes on December 23 and 26 but not the 24th. Flag values were also missing in those five observations.

The separately downloaded FINSABER price snapshot contains a positive close for each of TER, ANF, GE, IBM and MHK on each of December 23, 24 and 26. Thus the files disagree about the presence of a December 24 close for those ticker labels. Upstream provider independence and security-level identifier mapping have not been established, so this does not prove which price is authoritative or why Quantiacs is missing.

December 24 is often a shortened trading session; the relevant historical exchange calendar and independent prices should be checked before assigning a cause. The five-name pattern aligns with the class of issue described in Quantiacs' [2024 support discussion](https://quantiacs.com/community/topic/618/nan-rows-observed-in-is_liquid-data/2), but the cause and current prevalence are unknown. This small targeted test cannot measure market-wide missingness or show which series are correct.

## Next checks

- Retry full-universe December 2013 with bounded timeouts, then 2006–2018; report counts of missing data conditional on independently established membership and calendar dates, not on the potentially missing flag alone.
- Validate additional additions/removals, ticker/issuer mappings and delisting terminal returns. Missing `is_liquid` is not evidence of nonmembership and must not silently become zero.
- Check 24 December against a documented exchange calendar and appropriately licensed independent prices; inspect other early-close days. Investigate loader version and whether historical corrections are revised in place.
- Establish permission for academic analysis and release of derived results and reproducibility artifacts before external publication. No paper-ready or independently validated test claim is made.
