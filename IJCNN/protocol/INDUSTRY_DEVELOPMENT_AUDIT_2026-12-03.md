# Industry dataset: acquisition and development feasibility

Status: exploratory research data assessment, not a frozen paper protocol or independent test. Performed 3 December 2026. The paper workflow is separate from AxiomAlpha's product, portfolio and synthetic-news pipeline.

## Frozen input

- Source: [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html), [30 industry construction details](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library/det_30_ind_port.html), [daily CSV archive](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/30_Industry_Portfolios_daily_CSV.zip).
- Downloaded 3 December 2026 to `IJCNN/data/raw/30_Industry_Portfolios_daily_CSV_2026-12-03.zip`; SHA-256 `e9278f00793c8b6d59f2ef6fd813af97d02ec601bfe8a835b111c6b65c1b24c6`. Raw files are locally ignored by `IJCNN/data/.gitignore`. No redistribution permission or license conclusion has been established; confirm terms before publishing data. Downloading a new snapshot can change historical values.
- Archive header identifies the 202609 CRSP database and both value-weighted and equal-weighted industry returns. This study reads only **value-weighted** daily industry returns, converts percent to decimal, and treats -99.99 and -999 as missing. Industry portfolios are not individual stocks. Source says assignments are updated annually; historical series are reconstructed and may be revised. Snapshot vintage is not proof of historical point-in-time availability.
- Enforced development window 1990-01-01 through 2018-12-31. The reader refuses a later cutoff. Later observations are not evaluated by these scripts. This is an operational boundary, **not proof of an untouched final holdout**: prior project analyses covered 2019–2024 market history, and publication-grade independence and data-vintage availability remain unresolved.

## Inventory

The development reader yields 7,307 dates from 1990-01-02 to 2018-12-31 across 30 industries, zero missing cells and no return at or below -100%. No imputation is applied. This does not validate an exchange calendar or publication timing. Run:

```sh
python IJCNN/src/industry_data.py IJCNN/data/raw/30_Industry_Portfolios_daily_CSV_2026-12-03.zip
python IJCNN/src/industry_feasibility.py IJCNN/data/raw/30_Industry_Portfolios_daily_CSV_2026-12-03.zip
```

