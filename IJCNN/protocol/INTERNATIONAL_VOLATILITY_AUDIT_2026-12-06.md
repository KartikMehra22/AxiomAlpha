# International realized-volatility dataset admission audit

Prepared 6 December 2026. Scope: a separate, zero-cost benchmark candidate for the IJCNN research workspace. No model was fitted, selected or scored on this candidate.

**Decision: retain as a promising candidate, but do not admit the processed CSVs to the current dense-panel experiment yet.** Shape and file integrity pass. Missing observations, date semantics, source provenance, scaling reconstruction and research-use documentation remain open. These findings do not establish that the published study is incorrect or that this data cannot support research.

## Source and reproducibility

The [published article](https://link.springer.com/article/10.1007/s10489-026-07445-1) links the [authors' data repository](https://github.com/star061704/SigGsphar-Data) in its Data Availability section. Sections 3.1 and 4.1 describe 29 indices, 3,395 observations, a 2,376/1,019 chronological split, five realized-variance proxies and rescaling using the first 70% of observations. Its prediction target is a future point value at horizon 1 or 22, unlike our industry's future-20-session average squared-return target. The article's Creative Commons notice includes a third-party-material caveat; it is not sufficient evidence of the separate data files' reuse terms.

Pinned release: [`25d2fc9c50c303372ccb5c35a1c48ad04b74a214`](https://github.com/star061704/SigGsphar-Data/tree/25d2fc9c50c303372ccb5c35a1c48ad04b74a214), source commit timestamp `2026-03-18T18:25:39+08:00`. The committed tree contains five CSVs and one pickle, with no README, license file, preprocessing script or data dictionary. This is an inventory fact, not a conclusion that research use is prohibited.

Local source snapshot: `IJCNN/data/raw/siggsphar_source_2026-12-06/`, Git-ignored. Exact Git object IDs, byte lengths and SHA-256 hashes of all six files are recorded in the [machine-readable audit](../results/data_audits/international_volatility_2026-12-06.json). RV5 SHA-256: `0086e519ea79d52e8aaa0b7f455907aaa041b12ec27b7f41021f5447b4e9fc2f`. Source objects were read at the pinned commit rather than trusting editable working copies.

## Measured properties of the CSVs

All five have identical date axes, market order and missing-value masks. Each contains **3,395 rows × 29 markets = 98,455 numeric cells**, plus a timestamp column. Dates are strictly increasing and unique. There are no infinite or negative values and no duplicate whole value rows.

| Measure | Missing cells | Zero cells | Adjacent exact-repeat pairs |
| --- | ---: | ---: | ---: |
| RV5 | 4,253 | 0 | 143 |
| BV | 4,253 | 22 | 162 |
| MedRV | 4,253 | 76 | 242 |
| RK-Parzen | 4,253 | 22 | 102 |
| RSV | 4,253 | 23 | 175 |

Missingness is **4.3197%** of cells in each proxy. Only **2,142/3,395 rows (63.09%)** are complete across all markets; 1,253 rows have at least one missing market. No row is entirely missing. The first 2,376 rows contain 2,848 missing cells and 1,543 complete rows; the final 1,019 contain 1,405 missing cells and 599 complete rows. Per-market missingness ranges from 76 (`.FCHI`) to 249 (`.SSEC`). The full per-market inventory is in the JSON.

Exact repeats are flags, not proof of forward filling or stale data. Their longest finite consecutive runs are at most three rows. NaNs were not converted to zero or counted as identical observations. Zero values in the four secondary measures require estimator-specific interpretation; they were not silently floored. RV5 has no observed nonpositive values, making it the cleaner candidate primary target.

### Calendar and availability

The first and last timestamps are `2009-06-01T23:00:00+00:00` and `2022-05-17T23:00:00+00:00`. There are 1,983 rows stamped at 23:00 UTC and 1,412 at 00:00 UTC. **All 3,395 become exactly midnight when converted to Europe/London.** Under that interpretation, the endpoints are 2 June 2009 and 18 May 2022.

Taking the UTC date literally produces 405 weekend labels. London conversion reduces that to 14, on which observations exist only for one or both Indian indices (`.BSESN`, `.NSEI`). Those may reflect special sessions; do not erase them merely because they fall on weekends. This is evidence for investigating date-label conversion, not proof of each market's trading calendar or of a universal London trading clock.

The 70% boundary is row 2,376 at `2018-06-25T23:00:00+00:00`; row 2,377 is `2018-06-26T23:00:00+00:00`. Do not infer that a midnight label tells us when intraday-derived variance was actually available. Cross-market information sets need market-session dates, close times, timezone conventions and an explicit availability assumption. Simply shifting all timestamps or using a one-row lag does not establish this.

### Why complete-case deletion cannot be our automatic fix

We counted targets with strictly positive finite values and 22 preceding **consecutive original rows** of strictly positive finite inputs. For an individual market this retains between 746 and 2,332 examples, depending on market/proxy. Requiring the same window and target to be valid for **every market retains zero examples**, both overall and in the final 30%.

This is a row-clock diagnostic, not a forecasting result. Deleting incomplete rows first would compress heterogeneous market calendars and change what a 22-row horizon means. Forward-filling targets would invent evaluation observations. A viable alternative needs a documented market-specific session clock or explicitly masked asynchronous panel, with the same availability rules for graph and non-graph models.

## Original data and scaling: what is and is not known

The additional `rv1.pkl` is 13,987,141 bytes. We inspected its pickle opcodes and literal strings **without deserializing it or invoking embedded constructors**. Literals include `close_price`, `open_price`, `close_time`, `open_time`, `rv5`, `bv`, `medrv` and other measures, along with 31 market labels. It may therefore contain information needed for reconstruction. These labels do not verify its numeric values, axes, session-time interpretation or relationship to the CSVs. We must not claim that original prices/times are absent from the entire release.

The original first-70% scaling can use observations later than an early inner-validation cutoff. This is a protocol question, not automatic proof of harmful leakage: QLIKE is unchanged if target and forecast are multiplied by the same positive constant, and some normalization schemes can cancel constant per-market scaling. Our complete feature/model pipeline has not been proved invariant. Recover original measures and recompute transformations within each fitting window, or demonstrate exact end-to-end invariance before using earlier validation splits. QLIKE's invariance alone is insufficient, especially with cross-market averages, fixed floors or pooled losses.

Reference 32 identifies a realized-measure methodology; it does not identify the exact original download/version or prove rights for this snapshot. Oxford-Man is a plausible upstream source from the schema, but that chain has not been authenticated. Its [official library page](https://oxford-man.ox.ac.uk/research/realized-library/) states that the service is no longer available and no replacement is planned. Other researchers' mirrors or general statements of academic availability are leads, not a substitute for a version-specific provenance and terms record. No paid data service is needed for this audit.

## Admission gates and next work

| Gate | Current evidence | Required next action |
| --- | --- | --- |
| Public access, pin and integrity | Passed for this release | Retain hashes and local raw snapshot |
| Shape and cross-proxy alignment | Passed | Preserve market order and original missingness |
| Original provider and research-use basis | Unresolved | Identify original download/version and applicable terms; distinguish analysis, publishing aggregate results and redistributing raw data |
| Raw reconstruction | Possible from pickle labels, unverified | Safely extract inert numeric buffers/metadata without arbitrary pickle execution, or obtain a plain-text author export; reconcile CSVs against originals |
| Time and availability | London-midnight pattern, not market availability | Verify session labels, timezone meanings, close timestamps and forecast information cutoffs |
| Missing/zero policy | Current dense complete-window design has no samples | Design and test an explicit calendar-aware/masked adapter; preserve unobserved targets as unobserved |
| Scaling and validation | First70 scaling described, constants/code absent | Reconstruct train-only transforms or verify complete pipeline invariance |
| External evaluation | No candidate model results inspected | Freeze adapter, splits and comparison before fitting; call it an external panel, not a statistically independent market history |

The next technical task is **original-data reconstruction and calendar reconciliation**, followed by the missing-data adapter. Freeze a runnable evaluation protocol only when these gates are resolved. Keep the intended comparison modest: RV5 as the primary measure, a matched no-graph neural baseline, one prespecified graph model, structural controls and standard volatility baselines. Secondary proxies are robustness checks on the same markets, not five independent datasets. No reliability gate, broader model sweep or publication claim is justified by this audit.

The global panel shares US markets and historical stress events with industry development. It is a different measurement/universe, not an independent draw from a separate financial world. Data-quality diagnostics have now been inspected; any later evaluation must disclose this audit. No predictive losses or model ranking were examined here.

If source documentation cannot resolve the gaps, the exact questions for the data authors are: original provider/version and applicable terms; timezone/date and close-time meaning; missing/holiday/zero handling; CSV-generation code and scaling constants; and a safe CSV/Parquet export of the original prices and realized measures. **These questions are recorded only; no message has been sent.**

## Reproduce and verify

From the repository root, use the ignored clone at the pinned commit. A new installation can clone the public repository into `IJCNN/data/raw/` and check out the revision above; no API key is required. Audit scripts refuse existing output paths, so choose new filenames when rerunning.

```bash
PYTHONDONTWRITEBYTECODE=1 python IJCNN/src/audit_international_volatility.py \
  --source-repo IJCNN/data/raw/siggsphar_source_2026-12-06 \
  --output IJCNN/results/data_audits/international_volatility_2026-12-06.json

PYTHONDONTWRITEBYTECODE=1 python IJCNN/src/verify_international_volatility.py \
  --source-repo IJCNN/data/raw/siggsphar_source_2026-12-06 \
  --audit IJCNN/results/data_audits/international_volatility_2026-12-06.json \
  --output IJCNN/results/data_audits/international_volatility_verification_2026-12-06.json
```

Validation: **74 research tests passed**, including nine new cases covering malformed headers/dates, missing/zero/infinite distinctions, timezone handling, strict-window timing and non-executing pickle inspection. The [independent verifier](../results/data_audits/international_volatility_verification_2026-12-06.json), using standard-library CSV/math/timezone code instead of the audit's pandas/NumPy calculations, passed source hashes, dimensions, critical counts, dates and window eligibility. Verification establishes reproducibility of these measurements, not original-source correctness or research-use permission.
