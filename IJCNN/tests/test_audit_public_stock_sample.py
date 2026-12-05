import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / 'src'))
from audit_public_stock_sample import audit


def test_audit_cutoff_duplicate_and_invalid_values(tmp_path):
    path = tmp_path / 'sample.csv'
    path.write_text('date,open,high,low,close,adjusted_close,volume,symbol\n'
                    '2018-01-02,1,1,1,1,1,10,A\n'
                    '2018-01-02,1,1,1,0,1,0,A\n'
                    '2019-01-02,0,0,0,0,0,-1,B\n')
    result = audit(path, chunksize=1)
    assert result['checks']['rows'] == 2
    assert result['checks']['duplicate_key_hash_flags'] == 1
    assert result['checks']['close_nonpositive'] == 1
    assert result['checks']['zero_volume'] == 1
    assert result['symbols_with_zero_volume'] == 1
    assert result['checks']['ohlc_inconsistent'] == 1
    assert result['checks']['negative_volume'] == 0
    with pytest.raises(ValueError, match='cutoff'):
        audit(path, end='2019-01-01')
