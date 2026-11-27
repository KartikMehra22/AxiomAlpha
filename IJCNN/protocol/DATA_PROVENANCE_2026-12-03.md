# Data provenance and acquisition note — 3 December 2026

**Update:** A separate industry-return snapshot was subsequently acquired and audited. See `INDUSTRY_DEVELOPMENT_AUDIT_2026-12-03.md` for its hash, development cutoff, limitations and feasibility results. Statements below about acquisition describe the earlier state of this note.

## Existing pilot input

The read-only `src/audit_prices.py` audit of `../data/raw/prices.csv` found 1,509 rows, 30 assets, dates 2019-01-02 through 2024-12-30, no duplicate or out-of-order dates, no empty, non-finite or nonpositive price cells, no calendar gaps exceeding four days, and no adjacent-observation absolute simple return of 50% or more. The latter two checks are coarse flags, not exchange-calendar or corporate-action validation. SHA-256: `446483c93d9c590d2349b25714d212fc7e66d9d9e1d6d1e110499edc9475a321`, matching the existing pilot audit. Run from the repository root:

```sh
python IJCNN/src/audit_prices.py data/raw/prices.csv
```

The present notebook requests yfinance with `auto_adjust=True` and the configuration specifies 2019–2024. This is evidence about current code, not the acquisition history or adjustment methodology of this particular saved snapshot. Provider, exact acquisition timestamp, source version, license, corporate-action revision history, historical availability and point-in-time stock membership remain unverified. A matching hash identifies the snapshot; it does not establish its provenance. The current selected universe has potential survivorship and selection bias.

## Longer candidate: 30 industry portfolios

The [Kenneth R. French 30 Industry Portfolios description](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library/det_30_ind_port.html), viewed 3 December 2026, lists daily returns from 1 July 1926 through 30 September 2026. It describes annual assignments based on available SIC codes, with returns computed July through the following June. The [Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) describes a transition from CRSP FIZ to CIZ for US research returns starting with the January 2025 release. Check the source documentation, exact data file and terms before use; historical series may be revised.

These are industry portfolios, not individual stocks or point-in-time snapshots of data as originally published. They could support a separate industry-node experiment with a clearly identified return weighting and market proxy, but cannot alone validate stock-level claims. The source page is an inventory, not a local data acquisition: no dataset has been downloaded or analyzed, no license determination has been made, and no untouched holdout has been designated. Before analysis, save the original file and its hash, source URL, acquisition date, return units, missing-value conventions, weighting, revisions and use/redistribution terms. Define development and held-out periods before inspecting outcomes, while accounting for any periods already examined elsewhere.

## Immediate remaining work

1. Investigate the original price-file lineage and corporate-action adjustment history; record unknowns rather than infer them from the current notebook.
2. Establish access and terms for longer stock-level data including historical membership and delistings; document available alternatives.
3. If using the industry dataset, acquire a frozen source snapshot and implement a separate returns ingestion path with tests. Do not feed percentage returns into the price-based pilot or silently turn industry portfolios into stocks.
4. Define a development-only target and evaluation protocol before selecting models. An independent evaluation remains necessary.
