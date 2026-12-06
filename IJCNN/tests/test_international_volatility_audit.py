import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from audit_international_volatility import (read_panel, panel_diagnostics,
                                           window_eligibility, inspect_pickle_literals)


def test_missing_zero_infinity_and_repeats_stay_distinct():
    dates = pd.Series(pd.date_range("2020-01-01", periods=6, tz="UTC"))
    values = pd.DataFrame({"A": [1, 1, np.nan, 0, -1, np.inf],
                           "B": [2, 2, 2, np.nan, np.nan, 3]})
    original = values.copy(deep=True)
    result = panel_diagnostics(dates, values, train_rows=3)
    assert result["missing_cells"] == 3
    assert result["infinite_cells"] == 1
    assert result["zero_cells"] == result["negative_cells"] == 1
    assert result["adjacent_exact_repeat_pairs"] == 3
    assert result["per_market"]["B"]["longest_missing_row_run"] == 2
    assert result["per_market"]["B"]["longest_equal_value_row_run"] == 3
    pd.testing.assert_frame_equal(values, original)


@pytest.mark.parametrize("data", [
    b"date,A,A\n2020-01-01,1,2\n",
    b"date,A\n2020-01-02,1\n2020-01-01,2\n",
    b"date,A\n2020-01-01,1\n2020-01-01,2\n",
    b"date,A\n2020-01-01,wrong\n",
    b"date,A\n,1\n",
])
def test_ambiguous_or_malformed_csv_rejected(data):
    with pytest.raises(ValueError):
        read_panel(data)


def test_timezone_conversion_is_diagnostic_and_preserves_source():
    dates, values = read_panel(b"date,A\n2017-07-02 23:00:00+00:00,1\n2017-07-03 23:00:00+00:00,\n")
    result = panel_diagnostics(dates, values, train_rows=1)
    assert result["utc_weekend_rows"] == 1
    assert result["london_weekend_rows"] == 0
    assert result["london_all_midnight"]
    assert dates.iloc[0].hour == 23
    assert result["missing_cells"] == 1


def test_strict_windows_exclude_gaps_without_bridging_or_future_inputs():
    values = pd.DataFrame({"A": [1, 2, 3, np.nan, 5, 6, 7], "B": [1, 2, 3, 4, 5, 6, 7]})
    eligible = window_eligibility(values, lookback=2)
    assert np.flatnonzero(eligible[:, 0]).tolist() == [2, 6]
    assert np.flatnonzero(eligible[:, 1]).tolist() == [2, 3, 4, 5, 6]
    changed = values.copy(); changed.loc[6, "B"] = np.nan
    np.testing.assert_array_equal(window_eligibility(changed, 2)[:6], eligible[:6])


def test_pickle_globals_are_inspected_without_execution(tmp_path):
    # A protocol-0 GLOBAL/REDUCE payload which would create a file if unpickled.
    marker = tmp_path / "should_not_exist"
    payload = (f"cbuiltins\nopen\n(S'{marker}'\nS'w'\ntR.").encode()
    result = inspect_pickle_literals(payload)
    assert result["opcode_counts"]["REDUCE"] == 1
    assert result["deserialized"] is False
    assert not marker.exists()
