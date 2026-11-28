import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / 'src'))
from industry_feasibility import event_counts


def test_cutoff_and_missing_data_are_rejected():
    dates = pd.bdate_range('2017-01-01', '2019-01-02')
    returns = pd.DataFrame({'a': np.full(len(dates), .01)}, index=dates)
    with pytest.raises(ValueError, match='cutoff'):
        event_counts(returns, years=[2018])
    returns = returns.loc[:'2018-12-31'].copy()
    returns.iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match='Complete'):
        event_counts(returns, years=[2018])


def test_year_boundary_targets_are_purged():
    dates = pd.bdate_range('2016-01-01', '2018-12-31')
    rng = np.random.default_rng(9)
    returns = pd.DataFrame({'a': rng.normal(0, .01, len(dates))}, index=dates)
    result = event_counts(returns, years=[2018])[0]
    assert result['training_origins'] == int((dates < '2018-01-01').sum()) - 20
    assert result['evaluation_origins'] == int((dates >= '2018-01-01').sum()) - 20
