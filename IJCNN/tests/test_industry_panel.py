import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parents[1]/'src'))
from industry_panel import (ParallelMLP, adjacency, annual_split, fit_neural, graph_bank,
                            losses, make_panel, normalize, rewire, run_panel_fold, summarize)
from synthetic_panel import expected_variation, generate, pair_graph


def sample(n=6, periods=240):
    rng = np.random.default_rng(11)
    dates = pd.bdate_range('1990-01-01', periods=periods)
    returns = pd.DataFrame(rng.normal(0, .01, (periods, n)), index=dates)
    return returns, returns.mean(axis=1)


def test_target_and_features_are_aligned_and_past_only():
    returns, market = sample()
    panel = make_panel(returns, market)
    t, i = 120, 61
    expected = np.mean(np.log1p(returns.iloc[t+1:t+21].to_numpy())**2, axis=0)
    np.testing.assert_allclose(panel.y[i], expected, rtol=1e-12)
    assert panel.label_ends[i] == returns.index[t+20]
    changed, changed_market = returns.copy(), market.copy()
    changed.iloc[t+1:] *= 3
    changed_market.iloc[t+1:] *= 3
    other = make_panel(changed, changed_market)
    # A copied DataFrame can change BLAS memory layout and last-bit reductions.
    np.testing.assert_allclose(panel.x[:i+1], other.x[:i+1], rtol=1e-13, atol=1e-14)
    np.testing.assert_array_equal(panel.ewma[:i+1], other.ewma[:i+1])
    first, _ = graph_bank(panel, nulls=False)
    second, _ = graph_bank(other, nulls=False)
    for name in first:
        np.testing.assert_array_equal(first[name][:i+1], second[name][:i+1])


def test_annual_split_matures_labels_and_uses_five_years():
    returns, market = sample(periods=4000)
    panel = make_panel(returns, market)
    train, val, test = annual_split(panel, 2002)
    assert panel.dates[train].year.min() == 1996
    assert panel.dates[train].year.max() == 2000
    assert panel.label_ends[train].max() < panel.dates[val].min()
    assert panel.label_ends[val].max() < panel.dates[test].min()
    assert (panel.label_ends[test].year == 2002).all()


def test_invalid_inputs_rejected():
    returns, market = sample()
    returns.iloc[70, 0] = np.nan
    with pytest.raises(ValueError, match='no imputation'):
        make_panel(returns, market)
    returns, market = sample()
    with pytest.raises(ValueError, match='aligned'):
        make_panel(returns, market.iloc[:-1])


def test_rewire_preserves_degrees_and_reproducibility():
    graph = adjacency(np.random.default_rng(12).normal(size=(60, 30)))
    result, info = rewire(graph, 907)
    np.testing.assert_array_equal(result.sum(0), graph.sum(0))
    np.testing.assert_array_equal(result, result.T)
    assert np.diag(result).sum() == 0
    assert info['swaps'] > 0 and not info['unchanged']
    np.testing.assert_array_equal(result, rewire(graph, 907)[0])
    np.testing.assert_allclose(normalize(result).sum(1), 1, atol=1e-7)
    assert rewire(np.ones((4, 4))-np.eye(4), 1)[1]['unchanged']


def test_residual_graph_removes_market_loading():
    rng = np.random.default_rng(11)
    m, r = rng.normal(size=60), rng.normal(size=(60, 8))
    np.testing.assert_array_equal(adjacency(r, market=m), adjacency(r+m[:, None]*np.arange(8), market=m))


def test_qlike_is_scale_invariant_and_scores_variance():
    y, p = np.array([[.01, .04]]), np.array([[.02, .02]])
    np.testing.assert_allclose(losses(y, p)['qlike'], losses(y*100, p*100)['qlike'])
    np.testing.assert_array_equal(losses(y, y)['qlike'], np.zeros_like(y))
    np.testing.assert_allclose(losses(y, p)['rms_mae'], np.abs(np.sqrt(y)-np.sqrt(p)))


def test_parallel_matches_individual_and_ignores_test_labels():
    torch.set_num_threads(1)
    rng = np.random.default_rng(11)
    x = rng.normal(size=(2, 72, 4, 13)).astype(np.float32)
    y, offset = np.exp(rng.normal(size=(72, 4))-9), np.full((72, 4), .0001)
    split = (np.arange(40), np.arange(40, 56), np.arange(56, 72))
    p, info, _ = fit_neural(x, y, offset, split, [17, 31], max_epochs=5, batch_dates=16)
    for i, seed in enumerate((17, 31)):
        one, one_info, _ = fit_neural(x[i:i+1], y, offset, split, [seed], max_epochs=5, batch_dates=16)
        np.testing.assert_allclose(p[i], one[0], rtol=2e-5)
        assert info[i]['best_epoch'] == one_info[0]['best_epoch']
    changed = y.copy()
    changed[split[2]] *= 100
    other, _, _ = fit_neural(x, changed, offset, split, [17, 31], max_epochs=5, batch_dates=16)
    np.testing.assert_array_equal(p, other)


def test_node_outputs_distinguish_edges_and_are_equivariant():
    model = ParallelMLP([17])
    own = np.zeros((1, 4, 9), dtype=np.float32)
    own[0, :, 0] = np.arange(4)
    def design(graph):
        return torch.tensor(np.concatenate([own, graph @ own[:, :, :4]], axis=-1), dtype=torch.float32)
    offset = torch.zeros(1, 4)
    with torch.no_grad():
        identity = model(design(np.eye(4)), offset)
        graph = model(design(np.full((4, 4), .25)), offset)
        assert not torch.allclose(identity, graph)
        p = [3, 0, 1, 2]
        torch.testing.assert_close(model(design(np.eye(4))[:, p], offset), identity[:, p])


def test_oracle_expectation_and_null_generator():
    state = np.array([.0001, .0003])
    transition = np.array([[.6, .35], [.35, .6]])
    first = .000005+transition @ state
    second = .000005+transition @ first
    np.testing.assert_allclose(expected_variation(state, transition, .000005, horizon=2), (first+second)/2)
    p1, _, _ = generate('independent', .15, 'signed', 11, observations=300)
    p2, _, _ = generate('independent', .35, 'signed', 11, observations=300)
    np.testing.assert_array_equal(p1.y, p2.y)
    assert np.all(pair_graph().sum(axis=1) == 1)


def test_identity_forecast_is_unaffected_by_graph_controls():
    torch.set_num_threads(1)
    panel, _, _ = generate('stable', .35, 'signed', 11, observations=400)
    split = (np.arange(140), np.arange(160, 220), np.arange(240, len(panel.y)))
    banks, _ = graph_bank(panel, nulls=False)
    first, p1 = run_panel_fold(panel, split, banks, seeds=(17,), max_epochs=2, fixed=False)
    replacement = {k: np.broadcast_to(np.eye(12), v.shape).copy() for k, v in banks.items()}
    _, p2 = run_panel_fold(panel, split, replacement, seeds=(17,), max_epochs=2, fixed=False)
    np.testing.assert_allclose(p1['identity_seed_17'], p2['identity_seed_17'], rtol=1e-6)
    assert first['last_training_label'] < first['first_validation_origin']


def test_summary_pairs_dates_and_nonoverlap():
    metrics = {m: {'qlike': .5, 'mse': .01, 'rms_mae': .02} for m in ('rolling_ensemble', 'identity_ensemble')}
    fold = {'metrics': metrics, 'date_qlike': {'rolling_ensemble': [.4]*80, 'identity_ensemble': [.5]*80}}
    summary = summarize([fold, fold])['primary_rolling_minus_identity']
    assert summary['point'] == pytest.approx(-.1)
    assert summary['nonoverlapping_phase_zero'] == pytest.approx(-.1)
    for bounds in summary['conditional_block_intervals_95'].values():
        np.testing.assert_allclose(bounds, [-.1, -.1])
