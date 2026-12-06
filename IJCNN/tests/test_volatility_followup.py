import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parents[1]/'src'))
from industry_panel import fit_neural, graph_bank, make_panel
from panel_training_audit import fit_audited
from volatility_graphs import graph_signals, make_graphs


def panel_sample():
    rng = np.random.default_rng(11)
    returns = pd.DataFrame(rng.normal(0, .01, (200, 8)), index=pd.bdate_range('1990-01-01', periods=200))
    return returns, returns.mean(axis=1)


def training_sample():
    rng = np.random.default_rng(11)
    x = rng.normal(size=(2, 72, 4, 13)).astype(np.float32)
    y = np.exp(rng.normal(size=(72, 4))-9)
    offset = np.full((72, 4), .0001)
    return x, y, offset, (np.arange(40), np.arange(40, 56), np.arange(56, 72))


def test_surprise_uses_lagged_not_current_variation():
    r = np.array([[1., 2.], [2., 3.], [3., 4.]])
    values = graph_signals(r)['surprise']
    np.testing.assert_array_equal(values[0], [0, 0])
    np.testing.assert_allclose(values[1], [3, 9/4-1])
    np.testing.assert_allclose(values[2], r[2]**2/(.94*r[0]**2+.06*r[1]**2)-1)


def test_graphs_cannot_read_future_and_raw_graph_matches_original():
    returns, market = panel_sample()
    panel = make_panel(returns, market)
    bank, _, _ = make_graphs(panel)
    old, _ = graph_bank(panel, nulls=False)
    np.testing.assert_array_equal(bank['rolling'], old['rolling'])
    changed, changed_market = returns.copy(), market.copy()
    changed.iloc[130:] *= 2
    changed_market.iloc[130:] *= 2
    second, _, _ = make_graphs(make_panel(changed, changed_market))
    for key in bank:
        np.testing.assert_array_equal(bank[key][panel.positions < 130], second[key][panel.positions < 130])


def test_new_rewired_graphs_preserve_binary_degrees():
    returns, market = panel_sample()
    panel = make_panel(returns, market)
    bank, _, _ = make_graphs(panel)
    for name in ('squared', 'surprise'):
        np.testing.assert_array_equal((bank[name] > 0).sum(2), (bank[name+'_rewired'] > 0).sum(2))


def test_audited_original_reproduces_frozen_fitter():
    torch.set_num_threads(1)
    args = training_sample()
    original, info, _ = fit_neural(*args, [17, 31], max_epochs=6, batch_dates=16)
    audited, audit_info, _ = fit_audited(*args, [17, 31], max_epochs=6, batch_dates=16)
    np.testing.assert_array_equal(original, audited)
    for before, after in zip(info, audit_info):
        assert before['best_epoch'] == after['best_epoch']
        assert before['validation_history'] == after['validation_history'][1:]
        assert len(after['training_history']) == len(after['validation_history'])


def test_initial_checkpoint_is_eligible_and_test_labels_are_ignored():
    torch.set_num_threads(1)
    x, y, offset, split = training_sample()
    p, info, _ = fit_audited(x, y, offset, split, [17, 31], allow_initial=True, max_epochs=5)
    for item in info:
        assert item['best_epoch'] == int(np.argmin(item['validation_history']))
    changed = y.copy()
    changed[split[2]] *= 1e3
    other, _, _ = fit_audited(x, changed, offset, split, [17, 31], allow_initial=True, max_epochs=5)
    np.testing.assert_array_equal(p, other)
    _, zero, _ = fit_audited(x, y, offset, split, [17, 31], allow_initial=True, max_epochs=0)
    assert all(item['best_epoch'] == 0 for item in zero)


def test_parallel_slow_audit_matches_individual():
    torch.set_num_threads(1)
    x, y, offset, split = training_sample()
    together, _, _ = fit_audited(x, y, offset, split, [17, 31], learning_rate=.001, allow_initial=True, max_epochs=5)
    for i, seed in enumerate((17, 31)):
        single, _, _ = fit_audited(x[i:i+1], y, offset, split, [seed], learning_rate=.001, allow_initial=True, max_epochs=5)
        np.testing.assert_allclose(single[0], together[i], rtol=2e-5)
