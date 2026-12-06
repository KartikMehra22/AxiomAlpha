# Quantiacs early-close screen — 5 December 2026

**Decision: stock-price quality gate remains open.** A limited non-random S&P loader sample shows repeated missing closes on three shortened 2013 trading sessions, while adjacent-session checks did not show the same pattern on other returned dates. This is evidence to investigate, not a market-wide error rate or proof of cause.

## Method

Used the authenticated local Quantiacs `stocks.load_spx_list` and `stocks.load_spx_data`, client revision `9e5274c5ce102a66debc799fd2a2300969fb90f6`. Data stays in the temporary local cache; credentials remain outside the repository. We selected the first 30 alphabetically sorted `NAS:` IDs and the first 30 `NYS:` IDs in the returned 2013 list, regardless of true membership. For each target date, the denominator is sampled IDs with finite close on both immediately adjacent **returned** trading sessions. The numerator is those IDs whose close is missing on the target date. This denominator does not prove that those securities traded, were members, or were correctly mapped. Returned sessions have not been formally checked against an exchange calendar. Prefixes are provider identifier prefixes, not independently verified exchange classifications.

[An SEC-filed schedule](https://www.sec.gov/Archives/edgar/data/1540305/000089418913003720/ess_485a.htm) confirms that US markets closed early on July 3, November 29 and December 24, 2013.

| 2013 date | NAS-prefix: missing / finite on neighboring sessions | NYS-prefix: missing / finite on neighboring sessions |
| --- | ---: | ---: |
| July 3 | 2 / 21 | 20 / 23 |
| November 29 | 2 / 21 | 21 / 24 |
| December 24 | 2 / 22 | 21 / 24 |

Across the three dates, **22 IDs were missing on all three** despite finite neighboring observations on each occasion. Among 121 other returned interior dates between July 1 and December 27, the same adjacent-session comparison found zero isolated missing closes in this sample. This does not rule out other types of gaps, such as consecutive missing days or dates absent from the entire dataset. No price values or constituent membership were independently validated by this screening calculation.

A ticker-label comparison with the local FINSABER snapshot found a positive close for **22 of 22**, **23 of 23**, and **23 of 23** labels missing in the Quantiacs sample on the three dates respectively. This establishes file-level differences by ticker string; security identity and upstream source independence remain unverified, and it does not establish that merging or redistribution is permitted.

A separate earlier 60-ID sample using the first alphabetical NAS/NYS combined IDs was overwhelmingly NAS-prefixed: 7/43, 7/42 and 7/43 missing on the respective dates; the same seven IDs recurred, and the 121 other returned interior dates had zero isolated gaps. The samples overlap and must not be treated as independent replications. The early-close association is strong in these samples; the underlying reason is unknown and must not be asserted as an identified platform defect.

The code used to reproduce the second screen is [audit_quantiacs_early_close.py](../src/audit_quantiacs_early_close.py). Provider responses and metadata can change over time, so future results may differ. Applicable rights to publish derived outputs remain unverified; do not push or publish new provider-derived findings until clarified.

## Implications and next work

Missingness cannot silently become zero return, and deleting a day may change all rolling-window features. Investigate whether a separately licensed source can fill these dates consistently, check ordinary and consecutive missing sessions across a wider point-in-time universe, verify per-security membership and corporate actions, and run sensitivity tests for an explicit missing-data policy only after the data gate passes. Avoid forward-looking imputation. The evidence does not tell us whether the Nasdaq membership issue, the S&P missing closes, and any historical vendor gaps share a cause.
