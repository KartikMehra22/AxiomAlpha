import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / 'src'))
from graph_control import NodeForecaster, NonlinearNodeForecaster, permute_graphs, trailing_graphs, run_fold
from graph_diagnostics import pooling_weight_distance
from market_target import make_dataset


def sample():
    rng = np.random.default_rng(52)
    dates = pd.bdate_range('2013-01-01', '2018-12-31')
    return pd.DataFrame(rng.normal(0, .01, (len(dates), 5)), index=dates)


def test_graph_is_causal_symmetric_and_permutation_preserves_spectrum():
    returns = sample()
    graphs = trailing_graphs(returns, neighbors=2)
    idx = 400
    assert np.allclose(graphs[idx], graphs[idx].T)
    changed = returns.copy()
    changed.iloc[idx+1:] *= [1, 2, 3, 4, 5]
    np.testing.assert_array_equal(graphs[idx], trailing_graphs(changed, neighbors=2)[idx])
    perm = np.array([3, 0, 4, 1, 2])
    shuffled = permute_graphs(graphs[idx:idx+1], perm)[0]
    np.testing.assert_allclose(np.linalg.eigvalsh(shuffled), np.linalg.eigvalsh(graphs[idx]), atol=1e-6)
    np.testing.assert_allclose(shuffled, graphs[idx][perm][:, perm])


def test_identity_model_is_invariant_to_node_reordering():
    torch.manual_seed(17)
    model = NodeForecaster().eval()
    node = torch.randn(3, 5, 60)
    side = torch.randn(3, 5)
    identity = torch.eye(5).repeat(3, 1, 1)
    with torch.no_grad():
        original = model(node, side, identity)
        reordered = model(node[:, [4, 2, 0, 1, 3]], side, identity)
    torch.testing.assert_close(original, reordered)


@pytest.mark.parametrize('model_class', [NodeForecaster, NonlinearNodeForecaster])
def test_no_graph_predictions_ignore_actual_edges(model_class):
    torch.set_num_threads(1)
    returns = sample()
    market = returns.mean(axis=1)
    data = make_dataset(returns, market)
    graphs = trailing_graphs(returns, neighbors=2)
    perm = np.array([3, 0, 4, 1, 2])
    first = run_fold(returns, data, graphs, perm, 2017, seeds=(17,), max_epochs=2, patience=1, model_class=model_class)
    replacement = np.broadcast_to(np.eye(5, dtype=np.float32), graphs.shape).copy()
    second = run_fold(returns, data, replacement, perm, 2017, seeds=(17,), max_epochs=2, patience=1, model_class=model_class)
    assert first['last_training_label'] < '2016-01-01'
    assert first['last_validation_label'] < '2017-01-01'
    np.testing.assert_allclose([p['no_graph_seed_17'] for p in first['predictions']],
                               [p['no_graph_seed_17'] for p in second['predictions']], atol=0, rtol=0)


@pytest.mark.parametrize('model_class', [NodeForecaster, NonlinearNodeForecaster])
def test_future_returns_do_not_change_earlier_graph_predictions(model_class):
    torch.set_num_threads(1)
    returns = sample()
    perm = np.array([3, 0, 4, 1, 2])
    data = make_dataset(returns, returns.mean(axis=1))
    first = run_fold(returns, data, trailing_graphs(returns, neighbors=2), perm, 2017,
                     seeds=(17,), max_epochs=2, patience=1, model_class=model_class)
    changed = returns.copy()
    changed.loc[changed.index >= '2018-01-01'] *= [1, 2, 3, 4, 5]
    changed_data = make_dataset(changed, changed.mean(axis=1))
    second = run_fold(changed, changed_data, trailing_graphs(changed, neighbors=2), perm, 2017,
                      seeds=(17,), max_epochs=2, patience=1, model_class=model_class)
    for model in ('no_graph_seed_17', 'graph_seed_17', 'relabeled_graph_seed_17'):
        np.testing.assert_allclose([p[model] for p in first['predictions']],
                                   [p[model] for p in second['predictions']], rtol=1e-6, atol=1e-9)


def test_regular_graph_collapses_to_uniform_mean_pooling():
    n = 5
    regular = np.full((1, n, n), 1 / n)
    np.testing.assert_allclose(pooling_weight_distance(regular), [0], atol=1e-15)
    torch.manual_seed(17)
    model = NodeForecaster().eval()
    nodes, side = torch.randn(2, n, 60), torch.randn(2, 5)
    identity = torch.eye(n).repeat(2, 1, 1)
    average = torch.full((2, n, n), 1 / n)
    with torch.no_grad():
        torch.testing.assert_close(model(nodes, side, identity), model(nodes, side, average))


def test_nonlinear_model_can_distinguish_regular_graph_from_identity():
    model = NonlinearNodeForecaster().eval()
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
        model.encoder.weight[0, 0] = 1
        model.message.weight[0, 0] = -.5
        model.head.weight[0, 0] = 1
        nodes = torch.zeros(1, 2, 60)
        nodes[0, 1, 0] = 2
        side = torch.zeros(1, 5)
        identity = torch.eye(2).unsqueeze(0)
        average = torch.full((1, 2, 2), .5)
        assert not torch.isclose(model(nodes, side, identity), model(nodes, side, average)).item()
