"""Matched graph, relabeled-graph and no-graph development pilot."""
from __future__ import annotations

import argparse
import copy
from datetime import date
import hashlib
import json
import platform
from pathlib import Path
import random

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn

from continuous_baselines import EXPECTED_HASH, FEATURES, features
from industry_data import load_development
from market_target import FACTOR_HASH, load_market, make_dataset
from temporal_baseline import make_sequences, split

YEARS = (2000, 2004, 2008, 2012, 2016)
SEEDS = (17, 31)
COLS = FEATURES + ['mean_correlation_60']
LOOKBACK = 60
PERMUTATION_SEED = 907


def trailing_graphs(returns: pd.DataFrame, window=60, neighbors=4) -> np.ndarray:
    """Build causal, weighted, symmetric normalized correlation graphs."""
    if window < 2 or returns.shape[1] < 2 or not 1 <= neighbors < returns.shape[1]:
        raise ValueError('Invalid window or neighbor count')
    if not returns.index.is_monotonic_increasing or returns.index.has_duplicates:
        raise ValueError('Sorted unique dates required')
    if returns.index.max() > pd.Timestamp('2018-12-31'):
        raise ValueError('Development cutoff exceeded')
    values = returns.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError('Finite returns required')
    n = values.shape[1]
    graphs = np.full((len(values), n, n), np.nan, dtype=np.float32)
    for i in range(window-1, len(values)):
        sample = values[i-window+1:i+1]
        centered = sample - sample.mean(axis=0)
        norm = np.sqrt(np.sum(centered**2, axis=0))
        denominator = np.outer(norm, norm)
        corr = np.divide(centered.T @ centered, denominator,
                         out=np.zeros((n, n)), where=denominator > 1e-24)
        corr = np.maximum(corr, 0)
        np.fill_diagonal(corr, 0)
        chosen = np.zeros((n, n), dtype=float)
        for row in range(n):
            # Stable sort gives deterministic node-index tie breaking.
            order = np.argsort(-corr[row], kind='stable')[:neighbors]
            chosen[row, order] = corr[row, order]
        adjacency = np.maximum(chosen, chosen.T)
        adjacency += np.eye(n)
        degree = adjacency.sum(axis=1)
        graphs[i] = (adjacency / np.sqrt(np.outer(degree, degree))).astype(np.float32)
    return graphs


def permute_graphs(graphs: np.ndarray, permutation: np.ndarray) -> np.ndarray:
    n = graphs.shape[-1]
    if sorted(permutation.tolist()) != list(range(n)):
        raise ValueError('Expected node permutation')
    return graphs[:, permutation][:, :, permutation]


class NodeForecaster(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Linear(LOOKBACK, 8)
        self.head = nn.Linear(8 + len(COLS), 1)

    def forward(self, node_history, side_features, graph):
        h = torch.relu(self.encoder(node_history))
        mixed = .5 * h + .5 * torch.bmm(graph, h)
        pooled = mixed.mean(dim=1)
        return self.head(torch.cat([pooled, side_features], dim=1)).squeeze(-1)


class NonlinearNodeForecaster(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Linear(LOOKBACK, 8)
        self.message = nn.Linear(8, 8)
        self.head = nn.Linear(8 + len(COLS), 1)

    def forward(self, node_history, side_features, graph):
        h = torch.relu(self.encoder(node_history))
        mixed = torch.relu(h + self.message(torch.bmm(graph, h)))
        return self.head(torch.cat([mixed.mean(dim=1), side_features], dim=1)).squeeze(-1)


def fit_model(x_train, side_train, graph_train, y_train, x_val, side_val, graph_val, y_val,
              x_test, side_test, graph_test, seed, max_epochs=30, patience=5, model_class=NodeForecaster):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = model_class()
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    loss_fn = nn.MSELoss()
    def tensor(a):
        return torch.from_numpy(np.asarray(a, dtype=np.float32))
    tx, ts, tg, ty = map(tensor, (x_train, side_train, graph_train, y_train))
    vx, vs, vg, vy = map(tensor, (x_val, side_val, graph_val, y_val))
    ex, es, eg = map(tensor, (x_test, side_test, graph_test))
    generator = torch.Generator().manual_seed(seed)
    best, best_epoch, state, stale, history = float('inf'), 0, None, 0, []
    for epoch in range(1, max_epochs+1):
        model.train()
        for indices in torch.randperm(len(tx), generator=generator).split(256):
            optimizer.zero_grad()
            loss = loss_fn(model(tx[indices], ts[indices], tg[indices]), ty[indices])
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(vx, vs, vg), vy))
        if not np.isfinite(val_loss):
            raise ValueError('Nonfinite validation loss')
        history.append(val_loss)
        if val_loss < best:
            best, best_epoch, state, stale = val_loss, epoch, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        predictions = model(ex, es, eg).numpy().astype(float)
    return predictions, {'epochs_run': len(history), 'best_epoch': best_epoch,
                         'best_at_epoch_limit': best_epoch == max_epochs,
                         'validation_standardized_mse_history': history}


def run_fold(returns, data, graphs, permutation, year, seeds=SEEDS, max_epochs=30, patience=5, model_class=NodeForecaster):
    positions = data.sequence_end.to_numpy(dtype=int)
    if (positions < 0).any() or (positions >= len(returns)).any() or not returns.index.take(positions).equals(data.index):
        raise ValueError('Input dates must align')
    train, validation, evaluation = split(data, year)
    input_scaler = StandardScaler().fit(returns.loc[:train.index.max()].to_numpy())
    normalized = input_scaler.transform(returns.to_numpy())
    node = [make_sequences(normalized, part, lookback=LOOKBACK).transpose(0, 2, 1)
            for part in (train, validation, evaluation)]
    side = features(data)
    side['mean_correlation_60'] = data.mean_correlation_60
    side_scaler = StandardScaler().fit(side.loc[train.index, COLS])
    side_values = [side_scaler.transform(side.loc[part.index, COLS]) for part in (train, validation, evaluation)]
    target_scaler = StandardScaler().fit(np.log(train.future_rms.to_numpy()).reshape(-1, 1))
    targets = [target_scaler.transform(np.log(part.future_rms.to_numpy()).reshape(-1, 1)).ravel()
               for part in (train, validation)]
    indices = [part.sequence_end.to_numpy(dtype=int) for part in (train, validation, evaluation)]
    actual = [graphs[idx] for idx in indices]
    if not all(np.isfinite(a).all() for a in actual):
        raise ValueError('Graph unavailable for an eligible date')
    identity = [np.broadcast_to(np.eye(returns.shape[1], dtype=np.float32), a.shape).copy() for a in actual]
    shuffled = [permute_graphs(a, permutation) for a in actual]
    ridge = Ridge(alpha=1).fit(side_values[0], np.log(train.future_rms))
    predictions = {'persistence_20': evaluation.vol_20.to_numpy(),
                   'ridge_correlation': np.exp(ridge.predict(side_values[2]))}
    details = {}
    for condition, adjacency in [('no_graph', identity), ('graph', actual), ('relabeled_graph', shuffled)]:
        for seed in seeds:
            p, info = fit_model(node[0], side_values[0], adjacency[0], targets[0],
                                node[1], side_values[1], adjacency[1], targets[1],
                                node[2], side_values[2], adjacency[2], seed, max_epochs, patience, model_class)
            key = f'{condition}_seed_{seed}'
            predictions[key] = np.exp(target_scaler.inverse_transform(p.reshape(-1, 1)).ravel())
            details[key] = info
    y = evaluation.future_rms.to_numpy()
    if any(not np.isfinite(p).all() or (p <= 0).any() for p in predictions.values()):
        raise ValueError('Positive finite predictions required')
    metrics = {name: {'mae': float(np.mean(np.abs(y-p))), 'rmse': float(np.sqrt(np.mean((y-p)**2))),
                      'log_mae': float(np.mean(np.abs(np.log(y)-np.log(p))))} for name, p in predictions.items()}
    return {'year': year, 'train_n': len(train), 'validation_n': len(validation), 'evaluation_n': len(evaluation),
            'last_training_label': str(train.label_end.max().date()),
            'first_validation_origin': str(validation.index.min().date()),
            'last_validation_label': str(validation.label_end.max().date()),
            'first_evaluation_origin': str(evaluation.index.min().date()),
            'last_evaluation_label': str(evaluation.label_end.max().date()),
            'metrics': metrics, 'training': details,
            'predictions': [{'date': str(day.date()), 'target': float(actual_y),
                             **{name: float(p[i]) for name, p in predictions.items()}}
                            for i, (day, actual_y) in enumerate(zip(evaluation.index, y))]}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('industries', type=Path)
    parser.add_argument('factors', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    industry_hash = hashlib.sha256(args.industries.read_bytes()).hexdigest()
    factor_hash = hashlib.sha256(args.factors.read_bytes()).hexdigest()
    if industry_hash != EXPECTED_HASH or factor_hash != FACTOR_HASH:
        raise ValueError('Input snapshots do not match protocol hashes')
    industries = load_development(args.industries, date(1990, 1, 1), date(2018, 12, 31))
    market = load_market(args.factors, date(1990, 1, 1), date(2018, 12, 31))
    data = make_dataset(industries, market)
    graph = trailing_graphs(industries)
    permutation = np.random.default_rng(PERMUTATION_SEED).permutation(industries.shape[1])
    torch.set_num_threads(1)
    folds = []
    for year in YEARS:
        folds.append(run_fold(industries, data, graph, permutation, year))
        print(f'Completed graph-control development fold {year}', flush=True)
    result = {'status': 'exploratory_development_only', 'industry_sha256': industry_hash,
              'factor_sha256': factor_hash, 'protocol': 'GRAPH_CONTROL_PROTOCOL_2026-12-04.md',
              'industry_columns': list(industries.columns), 'permutation_seed': PERMUTATION_SEED,
              'permutation': permutation.tolist(), 'seeds': list(SEEDS), 'years': list(YEARS),
              'runtime': {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__,
                          'scikit_learn': sklearn.__version__, 'torch': torch.__version__}, 'folds': folds}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write('\n')
    print(f'Saved {len(folds)} folds to {args.output}', flush=True)
