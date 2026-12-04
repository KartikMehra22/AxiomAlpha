# Research data

This directory separates paper data from the main AxiomAlpha pipeline. The `raw/` folder is ignored by Git, so a fresh clone does not include local snapshots. Confirm access and redistribution terms before sharing any dataset.

The industry development scripts expect a frozen Kenneth R. French daily 30-industry portfolio archive at `raw/30_Industry_Portfolios_daily_CSV_2026-12-03.zip`. They verify the archive's SHA-256 and read the value-weighted return series through the development cutoff. See the [industry data audit](../protocol/INDUSTRY_DEVELOPMENT_AUDIT_2026-12-03.md) for the original source link, hash, units, development window and known limitations. A newly downloaded archive may have a different hash because historical data can be revised; do not substitute it silently.

Industry portfolios are not individual stocks. The research also uses the separate, locally generated stock-price input under the main repository's `data/raw/` for its original pilot.

The broad-market target experiments additionally use the local daily Fama/French factors archive `raw/F-F_Research_Data_Factors_daily_CSV_2026-12-04.zip`. Its hash, reconstruction of the market return, data overlap and revision limitations are documented in the [market-target protocol](../protocol/MARKET_TARGET_PROTOCOL_2026-12-04.md). This is a different target construction, not an independent source of US market history.
