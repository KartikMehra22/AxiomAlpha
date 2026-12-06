import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

sys.path.insert(0, str(Path(__file__).parents[1] / 'src'))
from audit_quantiacs_spx import EVENTS, event_check, valid_interval


def flags(ids, values):
    return xr.DataArray(np.array(values, dtype=float), dims=('time', 'asset'),
                        coords={'time': np.array(['2013-12-20', '2013-12-23'], dtype='datetime64[D]'),
                                'asset': ids})


def test_addition_and_mismatch():
    assert event_check(flags(['NAS:FB'], [[0], [1]]), EVENTS[0])['status'] == 'matches'
    assert event_check(flags(['NAS:FB'], [[1], [1]]), EVENTS[0])['status'] == 'mismatch'


def test_ambiguous_or_missing_is_not_a_match():
    assert event_check(flags(['NAS:FB', 'NAS:META'], [[0, 0], [1, 1]]), EVENTS[0])['status'] == 'unresolved'
    assert event_check(flags(['NAS:FB'], [[np.nan], [1]]), EVENTS[0])['status'] == 'unresolved'
    assert event_check(flags(['NAS:OTHER'], [[0], [1]]), EVENTS[0])['status'] == 'unresolved'


def test_cutoff_and_dates():
    valid_interval('2013-01-01', '2018-12-31')
    for pair in [('2005-01-01', '2018-12-31'), ('2018-01-01', '2019-01-01'),
                 ('2018-01-01', '2017-01-01'), ('2018-02-30', '2018-12-31')]:
        with pytest.raises(ValueError):
            valid_interval(*pair)
