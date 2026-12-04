import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / 'src'))
from correlation_baseline import trailing_mean_correlation
from industry_baselines import build_dataset
from neural_baseline import predict_fold


def test_predictions_ignore_future_data_and_fold_is_purged():
    rng = np.random.default_rng(42)
    dates = pd.bdate_range('2014-01-01', '2018-12-31')
    returns = pd.DataFrame(rng.normal(0, .01, (len(dates), 4)), index=dates)
    dataset = build_dataset(returns)
    dataset['mean_correlation_60'] = trailing_mean_correlation(returns)
    train, valid, first, _ = predict_fold(dataset, 2017, seeds=(17,), max_iter=3)
    altered = returns.copy()
    altered.loc[altered.index >= '2018-01-01'] *= [1, 2, 3, 4]
    changed = build_dataset(altered)
    changed['mean_correlation_60'] = trailing_mean_correlation(altered)
    _, other_valid, second, _ = predict_fold(changed, 2017, seeds=(17,), max_iter=3)
    assert train.label_end.max() < pd.Timestamp('2017-01-01')
    assert valid.label_end.max() <= pd.Timestamp('2017-12-31')
    assert valid.index.equals(other_valid.index)
    for name in first:
        np.testing.assert_allclose(first[name], second[name], rtol=1e-12, atol=1e-15)


def test_scalers_and_predictions_ignore_evaluation_outcomes():
    rng = np.random.default_rng(5)
    dates = pd.bdate_range('2014-01-01', '2018-12-31')
    returns = pd.DataFrame(rng.normal(0, .01, (len(dates), 3)), index=dates)
    data = build_dataset(returns)
    data['mean_correlation_60'] = trailing_mean_correlation(returns)
    _, _, first, _ = predict_fold(data, 2017, seeds=(17,), max_iter=3)
    changed = data.copy()
    changed.loc[changed.index >= '2017-01-01', 'future_rms'] *= 50
    _, _, second, _ = predict_fold(changed, 2017, seeds=(17,), max_iter=3)
    for name in first:
        np.testing.assert_allclose(first[name], second[name], rtol=0, atol=0)
