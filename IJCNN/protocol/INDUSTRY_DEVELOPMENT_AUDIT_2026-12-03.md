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

## Exploratory event-count check

For comparability with the earlier pilot only, use a hypothetical daily equal-weight average of the 30 value-weighted **industry** returns, convert to log return, and label future 20-trading-day RMS volatility above the 80th percentile of fully matured training labels. The first training data begin in 1990; evaluation uses 2000–2018 annual folds, with outcome windows ending inside each year. Thresholds are fitted separately on expanding past history. The proxy overlaps the input universe and is not a separately observed market index. Days with overlapping 20-day outcomes are highly dependent; consecutive positive runs are not independent crisis counts.

This feasibility check yielded 0 positive days in 2004, 2013 and 2017; 5 in 2014; 208 of 233 in 2008; and 205 of 232 in 2009. It therefore provides more historical regimes but does **not** solve sparse events or make annual average precision comparable across years. Changing thresholds changes the event definition; the economic target, minimum-event policy, primary metric and independent dataset/test remain open. Do not tune the outcome rule on a final test. This check trains no models and cannot establish predictive value.

## Closest literature and implication

[Gorduza, Zohren and Dong (2025)](https://link.springer.com/article/10.1140/epjds/s13688-025-00523-3) use stock-correlation graphs and a graph-autoencoder reconstruction indicator in volatility forecasting; their task, intraday stock data and learned indicator differ from the proposed daily industry-node binary stress task. [Kumar et al. (2026)](https://www.mdpi.com/2227-7390/14/2/289) compare fixed and dynamic spillover graphs under an expanding-window protocol and report no systematic dynamic-graph advantage in that check. Both constrain novelty; neither observation establishes that our proposed stability gate is novel. Further review of graph-estimation uncertainty and gating is required.

## Next gate

Choose the economically meaningful target and development-only split protocol in writing; quantify event episodes and dependence without counting daily labels as independent crises. Build persistence and multiscale volatility baselines, a non-graph neural baseline and matched graph controls only once a suitable evaluation is specified. Seek a separately documented stock-level dataset and an independent evaluation; the industry snapshot does not prove stock-level generalization. Maintain gate and topology as hypotheses and report negative results.
