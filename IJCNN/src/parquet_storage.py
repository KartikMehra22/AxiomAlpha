"""Create verified, compressed local Parquet caches from research CSV snapshots.

Dates and identifiers remain strings; numeric measurements remain float64.
Conversion does not clean, fill, sort, rescale, admit or redistribute data.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile

import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def schema_for(source, profile):
    with source.open(newline="", encoding="utf-8-sig") as handle:
        header = next(csv.reader(handle))
    if len(header) != len(set(header)):
        raise ValueError("Duplicate column names")
    if profile == "finsaber":
        if header != ["date", "open", "high", "low", "close", "adjusted_close", "volume", "symbol"]:
            raise ValueError("Unexpected FINSABER schema")
        types = {name: pa.string() if name in ("date", "symbol") else
                 pa.int64() if name == "volume" else pa.float64() for name in header}
    elif profile == "international_volatility":
        if len(header) < 2 or header[0] != "date" or not all(name.startswith(".") for name in header[1:]):
            raise ValueError("Expected date and dot-prefixed market columns")
        types = {name: pa.string() if name == "date" else pa.float64() for name in header}
    else:
        raise ValueError("Unknown schema profile")
    return pa.schema([(name, types[name]) for name in header])


def csv_reader(source, schema, block_size):
    return pacsv.open_csv(source, read_options=pacsv.ReadOptions(block_size=block_size),
                         convert_options=pacsv.ConvertOptions(
                             column_types=schema, strings_can_be_null=False,
                             null_values=["", "NaN", "nan", "NA", "N/A", "NULL", "null"]))


def convert(source, output, profile, block_size=4 * 1024 * 1024):
    source, output = Path(source), Path(output)
    manifest_path = output.with_suffix(".manifest.json")
    if source.resolve() in (output.resolve(), manifest_path.resolve()):
        raise ValueError("Source and output must differ")
    if output.suffix != ".parquet":
        raise ValueError("Output must end in .parquet")
    if output.exists() or manifest_path.exists():
        raise FileExistsError("Refusing to overwrite a cache or manifest")
    if block_size <= 0:
        raise ValueError("Block size must be positive")
    schema = schema_for(source, profile)
    source_hash = sha256(source)
    code_hash = sha256(Path(__file__))
    metadata = {b"source_sha256": source_hash.encode(), b"source_name": source.name.encode(),
                b"schema_profile": profile.encode(), b"converter_sha256": code_hash.encode()}
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=".parquet-", suffix=".tmp", dir=output.parent)
    os.close(fd)
    temporary = Path(temp_name)
    rows, groups = 0, 0
    nulls = {name: 0 for name in schema.names}
    try:
        with csv_reader(source, schema, block_size) as reader:
            with pq.ParquetWriter(temporary, schema.with_metadata(metadata), compression="zstd",
                                  compression_level=9, use_dictionary=True, version="2.6") as writer:
                for batch in reader:
                    if batch.num_rows == 0:
                        continue
                    writer.write_batch(batch, row_group_size=batch.num_rows)
                    rows += batch.num_rows
                    groups += 1
                    for name, column in zip(schema.names, batch.columns):
                        nulls[name] += column.null_count
        if rows == 0:
            raise ValueError("No data rows")
        # Reparse the full source independently of the writing stream and compare
        # every value, null, type and row order against every Parquet row group.
        with pq.ParquetFile(temporary) as parquet:
            if parquet.metadata.num_rows != rows or parquet.num_row_groups != groups:
                raise ValueError("Parquet dimensions mismatch")
            if not parquet.schema_arrow.remove_metadata().equals(schema):
                raise ValueError("Parquet schema mismatch")
            if parquet.schema_arrow.metadata != metadata:
                raise ValueError("Provenance metadata mismatch")
            checked = 0
            with csv_reader(source, schema, block_size) as reader:
                for batch in reader:
                    if batch.num_rows == 0:
                        continue
                    actual = parquet.read_row_group(checked).replace_schema_metadata(None)
                    if not actual.equals(pa.Table.from_batches([batch])):
                        raise ValueError(f"Round-trip mismatch at row group {checked}")
                    checked += 1
            if checked != groups:
                raise ValueError("Verification row-group count mismatch")
        if sha256(source) != source_hash:
            raise ValueError("Source changed during conversion")
        before, after = source.stat().st_size, temporary.stat().st_size
        manifest = {
            "source_filename": source.name, "source_sha256": source_hash, "source_bytes": before,
            "parquet_filename": output.name, "parquet_sha256": sha256(temporary), "parquet_bytes": after,
            "reduction_fraction": 1 - after / before, "rows": rows, "row_groups": groups,
            "columns": [{"name": field.name, "type": str(field.type)} for field in schema],
            "null_counts": nulls, "schema_profile": profile, "compression": "zstd", "compression_level": 9,
            "pyarrow_version": pa.__version__, "converter_sha256": code_hash,
            "csv_block_bytes": block_size, "verification": "all rows and columns equal after typed CSV parsing",
            "source_preserved": True, "date_policy": "original text preserved; no timezone conversion",
            "numeric_null_tokens": ["", "NaN", "nan", "NA", "N/A", "NULL", "null"],
            "string_policy": "literal identifiers/dates including empty and NA strings preserved",
            "limitation": "Storage cache only; no dataset admission or redistribution permission implied",
        }
        # Hard-link promotion refuses a destination created concurrently.
        os.link(temporary, output)
        with manifest_path.open("x") as handle:
            json.dump(manifest, handle, indent=2, allow_nan=False)
            handle.write("\n")
        return manifest
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", choices=["finsaber", "international_volatility"], required=True)
    args = parser.parse_args()
    result = convert(args.source, args.output, args.profile)
    print(json.dumps({key: result[key] for key in
                      ("source_filename", "rows", "source_bytes", "parquet_bytes", "reduction_fraction", "verification")}))


if __name__ == "__main__":
    main()
