# Data provenance and acquisition note — 3 December 2026

**Update:** A separate industry-return snapshot was subsequently acquired and audited. See `INDUSTRY_DEVELOPMENT_AUDIT_2026-12-03.md` for its hash, development cutoff, limitations and feasibility results. Statements below about acquisition describe the earlier state of this note.

## Existing pilot input

The read-only `src/audit_prices.py` audit of `../data/raw/prices.csv` found 1,509 rows, 30 assets, dates 2019-01-02 through 2024-12-30, no duplicate or out-of-order dates, no empty, non-finite or nonpositive price cells, no calendar gaps exceeding four days, and no adjacent-observation absolute simple return of 50% or more. The latter two checks are coarse flags, not exchange-calendar or corporate-action validation. SHA-256: `446483c93d9c590d2349b25714d212fc7e66d9d9e1d6d1e110499edc9475a321`, matching the existing pilot audit. Run from the repository root:

```sh
python IJCNN/src/audit_prices.py data/raw/prices.csv
```

The present notebook requests yfinance with `auto_adjust=True` and the configuration specifies 2019–2024. This is evidence about current code, not the acquisition history or adjustment methodology of this particular saved snapshot. Provider, exact acquisition timestamp, source version, license, corporate-action revision history, historical availability and point-in-time stock membership remain unverified. A matching hash identifies the snapshot; it does not establish its provenance. The current selected universe has potential survivorship and selection bias.

