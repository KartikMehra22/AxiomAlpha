import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / 'src'))
from industry_baselines import build_dataset, split_fold


def test_features_are_past_only_and_target_is_next_twenty():
    rng = np.random.default_rng(4)
    dates = pd.bdate_range('2016-01-01', '2018-12-31')
    returns = pd.DataFrame(rng.normal(0, .01, (len(dates), 3)), index=dates)
    data = build_dataset(returns)
    i = 200
    market = np.log1p(returns.mean(axis=1))
    assert np.isclose(data.future_rms.iloc[i], np.sqrt((market.iloc[i+1:i+21] ** 2).mean()))
    changed = returns.copy()
    changed.iloc[i+1:] += .05
    altered = build_dataset(changed)
    np.testing.assert_allclose(data.iloc[i][['vol_5', 'vol_20', 'vol_60', 'return_20']].astype(float), altered.iloc[i][['vol_5', 'vol_20', 'vol_60', 'return_20']].astype(float))


def test_fold_purges_and_threshold_ignores_future():
    rng = np.random.default_rng(5)
    dates = pd.bdate_range('2015-01-01', '2018-12-31')
    data = build_dataset(pd.DataFrame(rng.normal(0, .01, (len(dates), 3)), index=dates))
    train, valid, threshold = split_fold(data, 2018)
    assert train.label_end.max() < pd.Timestamp('2018-01-01')
    assert valid.label_end.max() <= pd.Timestamp('2018-12-31')
    altered = data.copy()
    altered.loc[altered.index >= '2018-01-01', 'future_rms'] *= 100
    assert split_fold(altered, 2018)[2] == threshold
