import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / 'src'))
from industry_baselines import build_dataset
from continuous_baselines import evaluate, features


def test_predictions_and_metrics_ignore_future_evaluation_data():
    rng = np.random.default_rng(19)
    dates = pd.bdate_range('2015-01-01', '2018-12-31')
    returns = pd.DataFrame(rng.normal(0, .01, (len(dates), 3)), index=dates)
    data = build_dataset(returns)
    first = evaluate(data, years=[2017])[0]
    modified = data.copy()
    modified.loc[modified.index >= '2018-01-01', 'future_rms'] = 100
    second = evaluate(modified, years=[2017])[0]
    assert first == second
    assert first['last_training_label'] < '2017-01-01'
    assert first['last_evaluation_label'] <= '2017-12-31'
    assert all(np.isfinite(v) for m in first['metrics'].values() for v in m.values())


def test_nonpositive_feature_is_rejected():
    data = pd.DataFrame({'vol_5': [0.0], 'vol_20': [.01], 'vol_60': [.01], 'return_20': [0]})
    with pytest.raises(ValueError, match='strictly positive'):
        features(data)
