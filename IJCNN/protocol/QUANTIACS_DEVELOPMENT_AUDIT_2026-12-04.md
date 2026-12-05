# Quantiacs development audit — 4 December 2026

## Decision: membership gate failed for the tested Nasdaq-100 loader

Do not use the observed `is_liquid` flag as historical Nasdaq-100 membership for this paper without resolution and an independent re-audit. This is a finding about a particular account, loader, request interval and snapshot, not proof that every Quantiacs dataset or date is defective. An alternative loader/universe may work, but has not passed the gate.

## Environment and scope

The user authorized account and API-key use. We used the signed-in hosted Jupyter environment instead; no API key was exposed or copied. A dedicated notebook named **IJCNN data quality audit** was created and saved in the user's Quantiacs account. No competition submission was made. The screen requested 2001-01-01 through 2018-12-31 only, with `qndata.stocks.load_ndx_data(..., dims=('time','field','asset'))`; no forecasting model or final-period evaluation was run. Raw provider data remains in the Quantiacs environment. The local [reproduction script](../src/audit_quantiacs_membership.py) contains no provider data or credentials and requires the authorized `qnt` environment. Its output is subject to provider terms. The script reproduces the main aggregate checks, not all notebook cross-checks; it was syntax checked locally, not re-run in the hosted environment.

The signed-in account profile says not to distribute data obtained using its API key. Applicable rights for academic use, derived tables, figures, publication, cloud/AI processing and independent reproducibility remain unconfirmed. This report is a private working note; do not publish or redistribute provider data or outputs without establishing the applicable terms.

## Observed results

The returned array had 4,529 dates, 304 asset labels and eight fields: open, low, high, close, vol, divs, split_cumprod and is_liquid. The observed dates ran from 2001-01-02 to 2018-12-31. Asset labels are not confirmed stable identifiers. The loader function source observed in the hosted environment dispatches to `load_data(..., stocks_type='NDX100')`.

- `is_liquid == 1` gave a daily minimum/median/maximum of 0/77/192; 1,007 dates had no flagged assets. Each date in 2001–2004 had zero flagged assets, despite 201 assets with finite closes on 2004-12-31. The maximum, 192, occurred on 2005-01-04.
- Counts were below 90 on every sampled trading date in 2006–2014, and on 206 of 252 dates in 2015. The 2018 minimum/median/maximum was 92/94/96. These counts motivate investigation; some variation from 100 can reflect share classes or coverage, and counts alone do not identify the cause.
- On the 286,177 flagged asset-days, close and volume were nonmissing, all closes were positive, and seven had zero volume. These statistics are **conditional on the suspect flag** and do not prove price completeness for the true universe.
- Tesla (`NAS:TSLA`) was flagged 1 on 2010-12-17 and 2013-07-12, before Nasdaq's announced effective date of **2013-07-15** for its addition. [Nasdaq announcement](https://ir.nasdaq.com/static-files/ce1c1755-34c2-49ba-81ff-29b63a795b1b) documents the effective date. A separate request restricted to December 2010 returned the same flag for 2010-12-17 and 2010-12-20, with 80 flagged assets on each date. Thus, simply moving the query end date earlier did not remove this mismatch. The reason is unknown; investigate whether flags have changed meaning, there is an upstream defect, or another implementation detail applies.
- A brief separate `load_spx_data` request for December 2010 returned 865 asset labels and 440 flagged assets on both 2010-12-17 and 2010-12-20; Tesla's flag was zero. This is a preliminary coverage signal, not an independent S&P 500 membership validation, and no broad conclusion about the SPX loader follows from two dates.

The [provider documentation](https://quantiacs.com/documentation/en/user_guide/data.html) describes the Nasdaq-100 flag as membership. The separate [general-stocks guide](https://quantiacs.com/documentation/en/user_guide/data_stocks.html) describes a distinct top-500 dollar-volume liquidity definition; do not conflate them. Older [support discussion](https://quantiacs.com/community/category/4/support?lang=en-GB&page=4) reported historical OHLC and availability issues in 2024, but does not establish the cause or current status of this finding.

## Remaining work

1. Verify exact loader/client revision and retrieve provider clarification about the flag semantics, Tesla discrepancy, anomalous 2005 date and historical coverage. Do not send a provider message without user instruction. Written terms on academic publication, derived outputs and permitted processing also remain necessary.
2. Independently investigate the S&P loader using documented historical addition/removal events, security coverage and delisting treatments, keeping the same development cutoff. A plausible count by itself is insufficient.
3. Investigate point-in-time identifiers, data revisions, corporate actions and terminal returns once an eligible universe has passed the membership gate.
4. If no accessible data clears the gate, either obtain independently licensed historical constituents and join them to suitable stock prices, or explicitly narrow the study to available industry-portfolio data. The FINSABER candidate is not approved merely because Quantiacs failed this check.

A complete public-data and paper-use audit is not yet complete; no publication-readiness claim follows from this initial screen.
