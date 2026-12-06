import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from parquet_storage import convert, sha256


def test_round_trip_preserves_nulls_precision_time_labels_and_order(tmp_path):
    source = tmp_path / "source.csv"
    source.write_text("date,.A,.B\n2017-07-02 23:00:00+00:00,0.12345678901234566,\n"
                      "2017-07-03 23:00:00+00:00,0,1.2345678901234567e-10\n"
                      "2017-07-04 23:00:00+00:00,NaN,-2\n")
    before = sha256(source)
    output = tmp_path / "cache.parquet"
    manifest = convert(source, output, "international_volatility", block_size=80)
    result = pq.read_table(output)
    assert result["date"].to_pylist()[0] == "2017-07-02 23:00:00+00:00"
    assert result[".A"].to_pylist() == [0.12345678901234566, 0., None]
    assert result[".B"].to_pylist() == [None, 1.2345678901234567e-10, -2.]
    assert result.schema.field(".A").type == pa.float64()
    assert manifest["rows"] == 3 and manifest["row_groups"] > 1
    assert manifest["null_counts"] == {"date": 0, ".A": 1, ".B": 1}
    assert sha256(source) == before
    with pytest.raises(FileExistsError):
        convert(source, output, "international_volatility")


def test_identifiers_and_integer_volume_are_not_lossily_inferred(tmp_path):
    source = tmp_path / "prices.csv"
    source.write_text("date,open,high,low,close,adjusted_close,volume,symbol\n"
                      "2020-01-01,1,2,1,2,2,9007199254740993,NA\n"
                      "2020-01-02,1,2,1,2,2,0,001\n")
    output = tmp_path / "prices.parquet"
    convert(source, output, "finsaber")
    result = pq.read_table(output)
    assert result["symbol"].to_pylist() == ["NA", "001"]
    assert result["volume"].to_pylist() == [9007199254740993, 0]


def test_malformed_numeric_value_does_not_publish_partial_cache(tmp_path):
    source = tmp_path / "bad.csv"
    source.write_text("date,.A\n2020-01-01,wrong\n")
    output = tmp_path / "bad.parquet"
    with pytest.raises(pa.ArrowInvalid):
        convert(source, output, "international_volatility")
    assert not output.exists()
    assert not output.with_suffix(".manifest.json").exists()
    assert not list(tmp_path.glob(".parquet-*.tmp"))


def test_duplicate_header_rejected(tmp_path):
    source = tmp_path / "bad.csv"
    source.write_text("date,.A,.A\n2020-01-01,1,2\n")
    with pytest.raises(ValueError, match="Duplicate"):
        convert(source, tmp_path / "bad.parquet", "international_volatility")
