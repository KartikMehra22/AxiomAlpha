# Quantiacs S&P 500 batched coverage screen — 5 December 2026

**Data gate: not passed.** A broad screen of the provider-returned S&P asset list confirms extensive missing observations on 24 December 2013, whereas the checked 2014 and 2018 early closes show few or no comparable missing observations. The cause, complete history and suitability of potential remediation remain unknown. This is a private research note; publication and redistribution rights for derived outputs remain to be established.

## Method

Using the user's authenticated local API, official Quantiacs client revision `9e5274c5ce102a66debc799fd2a2300969fb90f6`, and `stocks.load_spx_list`/`stocks.load_spx_data`, we requested every distinct provider ID returned for each interval in batches of 60. Each list contained 867 IDs; all requested batches returned successfully, with 867 asset coordinates total and no failed batches. This list is a provider asset list, not an independently validated point-in-time index. An ID may be an alias or share class; no claim of 867 unique companies or complete historical index coverage follows.

For each target date the adjacent-session denominator is the number of returned IDs with finite closes on both chosen neighboring sessions. We also count those for which the provider's membership flag equals one on **both** neighbors. This is a proxy for likely eligibility, not proof of membership on the target date; additions, removals, ticker changes, suspended trading, provider flag errors and identical instruments represented by aliases can affect interpretation. The audit never treats missing target flags as zero. [SEC-filed 2013 schedule](https://www.sec.gov/Archives/edgar/data/1540305/000089418913003720/ess_485a.htm) and [SEC-filed 2014 schedule](https://www.sec.gov/Archives/edgar/data/1540305/000089418914004916/ess-vbnd_485b.htm) and [SEC-filed 2018 schedule](https://www.sec.gov/Archives/edgar/data/1467831/000089418918000450/etfmg_485bpos.htm) identify the target days as early-close sessions. Historical prices, releases and point-in-time provider versions were not independently validated.

## Results

| Target | Neighbors | IDs with closes on both neighbors | Missing target close among those | Provider flag = 1 and prices on both neighbors | Missing target close within this flagged group |
| --- | --- | ---: | ---: | ---: | ---: |
| 2013-12-24 | 2013-12-23 and 2013-12-26 | 703 | 471 | 448 | 301 |
| 2014-11-28 | 2014-11-26 and 2014-12-01 | 708 | 1 | 452 | 0 |
| 2018-11-23 | 2018-11-21 and 2018-11-26 | 697 | 0 | 469 | 0 |

The one missing 2014 target close was not in the group flagged on both neighboring dates; its cause is unverified. In the 2013 flagged-neighbor group, all 301 missing target closes also had missing target membership flags. In 2018, target flags were not missing among IDs flagged on both neighbors. Grouping by **provider ID prefix** on 2013-12-24, 61 of 219 NAS-prefixed and 410 of 484 NYS-prefixed IDs with both neighboring prices lacked a target close. For the 2018 date, zero of 214 NAS-prefixed and zero of 483 NYS-prefixed IDs with neighboring prices had missing target closes. These prefixes are not verified exchange membership, and denominators are not population proportions of actual historical constituents.

The earlier [small-sample screen](QUANTIACS_EARLY_CLOSE_AUDIT_2026-12-05.md) found similarly patterned 2013 early-close gaps and cross-file ticker-label discrepancies with FINSABER. It does not establish independent provenance, that file's legal usability, corporate action alignment or safe imputation. The 2014 and 2018 observations show only that the severe 2013 pattern was not observed on those particular dates; they do not validate either year in general.

## Intermediate-year sample and ordinary-session control

A separate non-random 60-ID sample, selected as the first 30 NAS and first 30 NYS IDs returned for 2013–2018, produced zero missing target closes among IDs with finite prices on both neighbors on an ordinary 2013 control session (2013-12-20, 0/46) and on the Thanksgiving early-close sessions of 2014 (0/46), 2015 (0/47), 2016 (0/46) and 2017 (0/44). This sample does not establish full-universe coverage or the first date a historical issue changed. The sample overlaps earlier work and was selected using a later historical asset list; it is descriptive, not a point-in-time universe.

## Reproduction and safeguards

The [batch audit script](../src/audit_quantiacs_batched.py) accepts explicit previous/target/next dates and restricts requests to the 2006–2018 development period. It reports failures, counts both-neighbor availability, and produces aggregates only. Private raw provider responses remain in a temporary cache. Command lines must not include keys. The script's synthetic tests cover missing flags, missing prices, prefix counts and batch aggregation. Official client calls can create `id-translation.csv` in the working directory; run from a private location outside Git and check the client's behavior before sharing output.

Next work: compare additional 2014–2017 sessions and ordinary-day controls; investigate historical calendar completeness and consecutive missing days; validate individual issuer identifiers, additions, removals and terminal returns against primary records; determine whether independently licensed data can repair gaps without look-ahead or mismatched corporate actions; and secure appropriate publication rights. No paper-model experiment or untouched evaluation claim follows from this screen.
