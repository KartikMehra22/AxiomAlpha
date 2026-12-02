import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / 'src'))
from correlation_baseline import compare, trailing_mean_correlation
from industry_baselines import build_dataset


def test_trailing_correlation_and_future_mutation():
    rng = np.random.default_rng(21)
    dates = pd.bdate_range('2015-01-01', '2018-12-31')
    returns = pd.DataFrame(rng.normal(0, .01, (len(dates), 4)), index=dates)
    correlation = trailing_mean_correlation(returns)
    idx = 300
    matrix = returns.iloc[idx-59:idx+1].corr().to_numpy()
    assert np.isclose(correlation.iloc[idx], matrix[np.triu_indices(4, 1)].mean())
    changed = returns.copy()
    changed.iloc[idx+1:] *= [1, 2, 3, 4]
    assert np.isclose(correlation.iloc[idx], trailing_mean_correlation(changed).iloc[idx])


def test_training_and_evaluation_ignore_later_data():
    rng = np.random.default_rng(22)
    dates = pd.bdate_range('2015-01-01', '2018-12-31')
    returns = pd.DataFrame(rng.normal(0, .01, (len(dates), 3)), index=dates)
    data = build_dataset(returns)
    data['mean_correlation_60'] = trailing_mean_correlation(returns)
    result = compare(data, years=[2017])[0]
    data.loc[data.index >= '2018-01-01', ['mean_correlation_60', 'future_rms']] = 100
    assert result == compare(data, years=[2017])[0]
    assert result['last_training_label'] < '2017-01-01'
    assert result['last_evaluation_label'] <= '2017-12-31'


def test_zero_variance_window_is_undefined():
    dates = pd.bdate_range('2018-01-01', periods=60)
    returns = pd.DataFrame({'a': np.ones(60), 'b': np.arange(60)}, index=dates)
    assert trailing_mean_correlation(returns).isna().all()
