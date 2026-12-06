# Research data

This directory separates paper data from the main AxiomAlpha pipeline. The `raw/` folder is ignored by Git, so a fresh clone does not include local snapshots. Confirm access and redistribution terms before sharing any dataset.

The industry development scripts expect a frozen Kenneth R. French daily 30-industry portfolio archive at `raw/30_Industry_Portfolios_daily_CSV_2026-12-03.zip`. They verify the archive's SHA-256 and read the value-weighted return series through the development cutoff. See the [industry data audit](../protocol/INDUSTRY_DEVELOPMENT_AUDIT_2026-12-03.md) for the original source link, hash, units, development window and known limitations. A newly downloaded archive may have a different hash because historical data can be revised; do not substitute it silently.

Industry portfolios are not individual stocks. The research also uses the separate, locally generated stock-price input under the main repository's `data/raw/` for its original pilot.

The broad-market target experiments additionally use the local daily Fama/French factors archive `raw/F-F_Research_Data_Factors_daily_CSV_2026-12-04.zip`. Its hash, reconstruction of the market return, data overlap and revision limitations are documented in the [market-target protocol](../protocol/MARKET_TARGET_PROTOCOL_2026-12-04.md). This is a different target construction, not an independent source of US market history.

## Parquet working copies

Use **Zstandard-compressed Parquet** for large tabular working datasets. Keep exact source downloads in `raw/` for provenance; store derived caches in Git-ignored `processed/`. Existing compressed ZIP sources and NPZ experiment artifacts remain in their original formats so recorded hashes and reproduction commands remain valid. A Parquet cache is a storage conversion, not evidence that a dataset has passed the research gate.

The converter streams CSV input with explicit schemas, keeps measurement precision at float64 and volume at int64, preserves literal dates and identifiers, and verifies every row and column after reading Parquet back. It preserves numeric nulls without filling them, records source/output hashes and schema in a manifest, and refuses to overwrite an existing cache. Date strings deliberately remain strings until calendar semantics are verified. This preserves typed data values; Parquet is not a byte-for-byte representation of the CSV's formatting.

Install the optional research storage dependency and convert a local snapshot:

```bash
python -m pip install -r IJCNN/requirements-storage.txt
python IJCNN/src/parquet_storage.py \
  --source IJCNN/data/raw/finsaber_prices_2000_2024_snapshot_2026-12-04.csv \
  --output IJCNN/data/processed/finsaber_prices.parquet \
  --profile finsaber
```

Use `--profile international_volatility` for the authors' wide market CSVs. Read working data with `pandas.read_parquet(path, columns=[...])` or PyArrow. Existing hash-bound experiment runners still read their original inputs; future loaders should verify the cache manifest's source hash before using it. Do not substitute parser outputs in a frozen experiment without a new protocol/version.

Verified local conversions on 6 December 2026:

| Source | Rows | CSV bytes | Parquet bytes | Smaller working copy |
| --- | ---: | ---: | ---: | ---: |
| FINSABER snapshot | 4,736,109 | 265,180,873 | 106,688,417 | 59.77% |
| Five international volatility files combined | 16,975 | 9,398,054 | 2,169,522 | 76.92% |

All six caches and their individual manifests are local under `processed/parquet_2026-12-06/`. The [aggregate storage report](../results/data_audits/parquet_storage_2026-12-06.json) contains hashes, sizes, schemas, null counts and verification details. Original snapshots were retained, so these percentages describe compressed working-copy size, not disk space freed by deleting originals. Neither raw data nor Parquet caches are included in Git; changing format does not change redistribution terms.
