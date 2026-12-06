import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / 'src'))
from audit_quantiacs_batched import add_counts, count_batch


def test_missing_close_and_flag_do_not_count_as_zero_or_observed_membership():
    values = np.array([
        [[10, 20], [np.nan, 21], [12, 22]],
        [[1, 1], [np.nan, 1], [1, 0]],
    ], dtype=float)
    data = xr.DataArray(values, dims=('field', 'time', 'asset'),
        coords={'field':['close','is_liquid'],
                'time':pd.to_datetime(['2013-12-23','2013-12-24','2013-12-26']),
                'asset':['NYS:A','NAS:B']})
    result = count_batch(data, '2013-12-23', '2013-12-24', '2013-12-26')
    assert result['prices_on_both_neighbor_dates'] == 2
    assert result['missing_target_close'] == 1
    assert result['flagged_both_neighbors_with_prices'] == 1
    assert result['flagged_neighbors_missing_target_close'] == 1
    assert result['flagged_both_neighbors_target_flag_missing'] == 1
    assert result['NYS:']['missing_target_close'] == 1
    assert result['NAS:']['missing_target_close'] == 0
    with pytest.raises(ValueError, match='comparison dates'):
        count_batch(data, '2013-12-23','2013-12-25','2013-12-26')


def test_combining_batches_is_additive():
    assert add_counts({'a': 2, 'nested': {'x': 1}}, {'a': 3, 'nested': {'x': 4}}) == {'a': 5, 'nested': {'x': 5}}
