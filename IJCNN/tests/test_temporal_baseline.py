import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / 'src'))
from temporal_baseline import LOOKBACK, make_sequences, prepare, run_fold, split


def sample():
    rng = np.random.default_rng(34)
    dates = pd.bdate_range('2013-01-01', '2018-12-31')
    return pd.DataFrame(rng.normal(0, .01, (len(dates), 3)), index=dates)


def test_sequence_alignment_and_temporal_purge():
    returns = sample()
    eligible = prepare(returns)
    train, validation, evaluation = split(eligible, 2017)
    assert train.label_end.max() < pd.Timestamp('2016-01-01')
    assert validation.index.min() >= pd.Timestamp('2016-01-01')
    assert validation.label_end.max() < pd.Timestamp('2017-01-01')
    assert evaluation.index.min() >= pd.Timestamp('2017-01-01')
    assert evaluation.label_end.max() <= pd.Timestamp('2017-12-31')
    sequence = make_sequences(returns.to_numpy(), evaluation.iloc[:1])[0]
    last = int(evaluation.sequence_end.iloc[0])
    np.testing.assert_array_equal(sequence, returns.to_numpy()[last-LOOKBACK+1:last+1])


def test_future_perturbation_cannot_change_predictions():
    torch.set_num_threads(1)
    returns = sample()
    result = run_fold(returns, prepare(returns), 2017, seeds=(17,), max_epochs=2, patience=1)
    changed = returns.copy()
    changed.loc[changed.index >= '2018-01-01'] *= [1, 2, 3]
    rerun = run_fold(changed, prepare(changed), 2017, seeds=(17,), max_epochs=2, patience=1)
    assert result['training'] == rerun['training']
    for name in ('persistence_20', 'ridge_correlation', 'gru_seed_17'):
        np.testing.assert_allclose([p[name] for p in result['predictions']],
                                   [p[name] for p in rerun['predictions']], rtol=1e-6, atol=1e-9)


def test_repeated_runs_are_deterministic():
    torch.set_num_threads(1)
    returns = sample()
    eligible = prepare(returns)
    a = run_fold(returns, eligible, 2017, seeds=(31,), max_epochs=2, patience=1)
    b = run_fold(returns, eligible, 2017, seeds=(31,), max_epochs=2, patience=1)
    assert a == b


def test_variable_lookback_requires_complete_history():
    returns = sample()
    eligible = prepare(returns)
    seq = make_sequences(returns.to_numpy(), eligible.iloc[:1], lookback=60)
    assert seq.shape == (1, 60, 3)
    with pytest.raises(ValueError, match='in-bounds'):
        make_sequences(returns.to_numpy(), eligible.iloc[:1], lookback=61)
