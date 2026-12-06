"""Past-only industry-panel features, graph controls and matched small neural models.

This is a retrospective development benchmark, not a trading system.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn

HORIZON = 20
SCALES = (1, 5, 20, 60)
SEEDS = (17, 31, 47, 73, 101)
NULL_SEEDS = (907, 1201, 2027)
FLOOR = 1e-12
PROTOCOL = 'INDUSTRY_PANEL_PROTOCOL_2026-12-06.md'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


@dataclass
class Panel:
    dates: pd.DatetimeIndex
    label_ends: pd.DatetimeIndex
    positions: np.ndarray
    x: np.ndarray
    y: np.ndarray
    persistence: np.ndarray
    ewma: np.ndarray
    log_returns: np.ndarray
    market: np.ndarray
    names: list[str]
    feature_floor_cells: int


def correlation(values):
    z = values - values.mean(axis=0)
    norm = np.sqrt((z*z).sum(axis=0))
    denominator = np.outer(norm, norm)
    result = np.divide(z.T @ z, denominator, out=np.zeros_like(denominator), where=denominator > 1e-24)
    return np.clip(result, -1, 1)


def make_panel(returns, market, horizon=HORIZON):
    if horizon < 1 or not returns.index.equals(market.index):
        raise ValueError('Positive horizon and exactly aligned dates required')
    if returns.index.has_duplicates or not returns.index.is_monotonic_increasing or len(returns) < 60+horizon:
        raise ValueError('Sufficient sorted unique dates required')
    a, m = returns.to_numpy(dtype=float), market.to_numpy(dtype=float)
    if not np.isfinite(a).all() or not np.isfinite(m).all() or (a <= -1).any() or (m <= -1).any():
        raise ValueError('Finite valid simple returns required; no imputation')
    r, mr = np.log1p(a), np.log1p(m)
    sq = pd.DataFrame(r*r, index=returns.index)
    msq = pd.Series(mr*mr, index=returns.index)
    own = np.stack([sq.rolling(k, min_periods=k).mean().to_numpy() for k in SCALES], axis=-1)
    market_features = np.stack([msq.rolling(k, min_periods=k).mean().to_numpy() for k in SCALES], axis=-1)
    # Reversed rolling at t+1 is exactly the sum of t+1,...,t+horizon.
    y = sq.iloc[::-1].rolling(horizon, min_periods=horizon).mean().iloc[::-1].shift(-1).to_numpy()
    positions = np.arange(59, len(a)-horizon)
    n = a.shape[1]
    if n < 2:
        raise ValueError('At least two industries required')
    correlations = (correlation(r[t-59:t+1]) for t in positions)
    mean_corr = np.array([(c.sum()-np.trace(c)) / (n*(n-1)) for c in correlations])
    floors = int((own[positions] < FLOOR).sum() + (market_features[positions] < FLOOR).sum())
    own_log = np.log(np.maximum(own[positions], FLOOR))
    shared = np.broadcast_to(np.log(np.maximum(market_features[positions], FLOOR))[:, None, :], (len(positions), n, 4))
    x = np.concatenate([own_log, shared, np.broadcast_to(mean_corr[:, None, None], (len(positions), n, 1))], axis=-1)
    target = y[positions]
    if not np.isfinite(target).all() or (target <= 0).any():
        raise ValueError('QLIKE diagnostic requires strictly positive finite target variation')
    return Panel(returns.index[positions], returns.index[positions+horizon], positions, x, target,
                 np.maximum(own[positions, :, 2], FLOOR),
                 np.maximum(sq.ewm(alpha=.06, adjust=False).mean().to_numpy()[positions], FLOOR),
                 r, mr, list(returns.columns), floors)


def annual_split(panel, year):
    years, ends = panel.dates.year, panel.label_ends.year
    train = np.flatnonzero((years >= year-6) & (years <= year-2) & (ends <= year-2))
    val = np.flatnonzero((years == year-1) & (ends == year-1))
    test = np.flatnonzero((years == year) & (ends == year))
    check_split(panel, train, val, test)
    return train, val, test


def check_split(panel, train, val, test):
    if any(len(x) == 0 for x in (train, val, test)):
        raise ValueError('Empty partition')
    if not (panel.label_ends[train].max() < panel.dates[val].min() and
            panel.label_ends[val].max() < panel.dates[test].min()):
        raise ValueError('Unmatured labels cross a selection boundary')


def adjacency(sample, neighbors=4, market=None):
    if market is not None:
        design = np.column_stack([np.ones(len(market)), market])
        sample = sample - design @ np.linalg.lstsq(design, sample, rcond=None)[0]
    corr = correlation(sample)
    np.fill_diagonal(corr, 0)
    n = len(corr)
    result = np.zeros((n, n), dtype=float)
    for i in range(n):
        order = np.argsort(-corr[i], kind='stable')[:min(neighbors, n-1)]
        result[i, order] = corr[i, order] > 0
    return np.maximum(result, result.T)


def normalize(graph):
    graph = np.asarray(graph, dtype=float)
    if graph.ndim != 2 or graph.shape[0] != graph.shape[1] or not np.isfinite(graph).all() or (graph < 0).any():
        raise ValueError('Finite square nonnegative adjacency required')
    graph = graph.copy()
    np.fill_diagonal(graph, 1)
    return (graph / graph.sum(axis=1, keepdims=True)).astype(np.float32)


def rewire(graph, seed):
    """Undirected simple double-edge swaps; exact binary degree preservation."""
    if not np.array_equal(graph, graph.T) or np.diag(graph).any() or not np.isin(graph, [0, 1]).all():
        raise ValueError('Expected undirected loop-free binary graph')
    edges = [tuple(e) for e in np.argwhere(np.triu(graph, 1))]
    edge_set = set(edges)
    rng = np.random.default_rng(seed)
    goal, swaps = 5*len(edges), 0
    if len(edges) >= 2:
        for _ in range(max(1, goal*20)):
            i, j = rng.choice(len(edges), 2, replace=False)
            a, b = edges[i]
            c, d = edges[j]
            if rng.random() < .5:
                c, d = d, c
            if len({a, b, c, d}) != 4:
                continue
            first, second = tuple(sorted((a, d))), tuple(sorted((c, b)))
            if first in edge_set or second in edge_set:
                continue
            edge_set.remove(edges[i]); edge_set.remove(edges[j])
            edges[i], edges[j] = first, second
            edge_set.update((first, second))
            swaps += 1
            if swaps == goal:
                break
    result = np.zeros_like(graph)
    for a, b in edge_set:
        result[a, b] = result[b, a] = 1
    return result, {'swaps': swaps, 'requested': goal, 'unchanged': bool(np.array_equal(graph, result))}


def graph_bank(panel, nulls=True):
    """Twenty-session rebuild grid is fixed at raw position 59, independent of folds."""
    n = len(panel.names)
    permutations = {s: np.random.default_rng(s).permutation(n) for s in NULL_SEEDS}
    banks = {name: [] for name in ('rolling', 'residual')}
    if nulls:
        banks.update({f'{kind}_{s}': [] for kind in ('relabeled', 'rewired') for s in NULL_SEEDS})
    diagnostics = []
    for position in panel.positions:
        if (position-59) % 20 == 0:
            sample = panel.log_returns[position-59:position+1]
            raw = adjacency(sample)
            current = {'rolling': normalize(raw), 'residual': normalize(adjacency(sample, market=panel.market[position-59:position+1]))}
            if nulls:
                for seed, permutation in permutations.items():
                    current[f'relabeled_{seed}'] = normalize(raw[permutation][:, permutation])
                    shuffled, info = rewire(raw, np.random.SeedSequence([seed, int(position)]))
                    current[f'rewired_{seed}'] = normalize(shuffled)
                    diagnostics.append({'position': int(position), 'seed': seed, **info})
        for name in banks:
            banks[name].append(current[name])
    return {name: np.asarray(values) for name, values in banks.items()}, diagnostics


def losses(y, forecast):
    y, forecast = np.asarray(y), np.asarray(forecast)
    if y.shape != forecast.shape or not np.isfinite(forecast).all() or (forecast <= 0).any() or not np.isfinite(y).all() or (y <= 0).any():
        raise ValueError('Matched positive finite target and forecast required')
    log_ratio = np.log(y)-np.log(forecast)
    return {'qlike': np.expm1(log_ratio)-log_ratio,
            'mse': (y-forecast)**2, 'rms_mae': np.abs(np.sqrt(y)-np.sqrt(forecast))}


class ParallelMLP(nn.Module):
    """Independent parameter slices permit efficient matched training, no shared loss."""
    def __init__(self, seeds, features=13, hidden=8):
        super().__init__()
        weights, biases, heads = [], [], []
        for seed in seeds:
            generator = torch.Generator().manual_seed(seed)
            weights.append(torch.randn(features, hidden, generator=generator)/np.sqrt(features))
            biases.append(torch.zeros(1, hidden))
            heads.append(torch.randn(hidden, 1, generator=generator)*.01)
        self.w = nn.Parameter(torch.stack(weights))
        self.b = nn.Parameter(torch.stack(biases))
        self.head = nn.Parameter(torch.stack(heads))
        self.bias = nn.Parameter(torch.zeros(len(seeds), 1, 1))

    def forward(self, x, offset):
        raw = torch.bmm(torch.relu(torch.bmm(x, self.w)+self.b), self.head).squeeze(-1)+self.bias.squeeze(-1)
        return offset + 6*torch.tanh(raw/6)


def fit_neural(inputs, targets, offsets, split, seeds, max_epochs=80, patience=12, batch_dates=256):
    """inputs [models, dates, nodes, features]; checkpoint each model independently."""
    started = time.monotonic()
    train, val, test = split
    members, _, nodes, features = inputs.shape
    if members != len(seeds):
        raise ValueError('One seed per independent model required')
    model = ParallelMLP(seeds, features)
    optimizer = torch.optim.Adam(model.parameters(), lr=.01)
    tensor = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32)
    tx, vx = tensor(inputs[:, train]), tensor(inputs[:, val].reshape(members, -1, features))
    ty = tensor(np.log(targets[train]))
    vy = tensor(np.log(targets[val]).reshape(1, -1))
    to = tensor(np.log(offsets[train]))
    vo = tensor(np.log(offsets[val]).reshape(1, -1))
    best = np.full(members, np.inf)
    stale, epochs = np.zeros(members, dtype=int), np.zeros(members, dtype=int)
    active = np.ones(members, dtype=bool)
    histories = [[] for _ in seeds]
    states = {k: v.detach().clone() for k, v in model.state_dict().items()}
    rng = np.random.default_rng(62026)
    for epoch in range(1, max_epochs+1):
        for indices in np.array_split(rng.permutation(len(train)), int(np.ceil(len(train)/batch_dates))):
            optimizer.zero_grad()
            pred = model(tx[:, indices].reshape(members, -1, features), to[indices].reshape(1, -1))
            d = ty[indices].reshape(1, -1)-pred
            member_losses = (torch.expm1(d)-d).mean(dim=1)
            if not torch.isfinite(member_losses).all():
                raise ValueError('Nonfinite neural training loss')
            (member_losses * tensor(active)).sum().backward()
            # Per-member clipping preserves equivalence with independently trained models.
            norm = torch.sqrt(sum((p.grad.reshape(members, -1)**2).sum(1) for p in model.parameters()))
            multiplier = torch.clamp(10/(norm+1e-12), max=1)
            for p in model.parameters():
                p.grad.mul_(multiplier.reshape(members, *([1]*(p.ndim-1))))
            optimizer.step()
        with torch.no_grad():
            d = vy-model(vx, vo)
            values = (torch.expm1(d)-d).mean(1).numpy()
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite neural validation loss')
        for i in range(members):
            if not active[i]:
                continue
            histories[i].append(float(values[i]))
            if values[i] < best[i]:
                best[i], epochs[i], stale[i] = values[i], epoch, 0
                for key, value in model.state_dict().items():
                    states[key][i] = value[i]
            else:
                stale[i] += 1
                if stale[i] >= patience:
                    active[i] = False
        if not active.any():
            break
    model.load_state_dict(states)
    with torch.no_grad():
        p = model(tensor(inputs[:, test].reshape(members, -1, features)), tensor(np.log(offsets[test]).reshape(1, -1))).numpy().astype(float)
    correction = p-np.log(offsets[test]).reshape(1, -1)
    forecasts = np.exp(p).reshape(members, len(test), nodes)
    info = [{'seed': seed, 'best_epoch': int(epochs[i]), 'epochs_run': len(histories[i]),
             'best_at_epoch_limit': bool(epochs[i] == max_epochs),
             'validation_qlike': float(best[i]), 'validation_history': histories[i],
             'saturation_fraction': float((np.abs(correction[i]) > 5.9).mean())} for i, seed in enumerate(seeds)]
    return forecasts, info, {'seconds': time.monotonic()-started, 'parameters_per_model': sum(p.numel() for p in model.parameters())//members}


def ridge_predictions(panel, split):
    train, val, test = split
    candidates = []
    for alpha in (.1, 1., 10.):
        pv, pt = [], []
        for node in range(len(panel.names)):
            scaler = StandardScaler().fit(panel.x[train, node])
            xt = scaler.transform(panel.x[train, node])
            model = Ridge(alpha=alpha).fit(xt, np.log(panel.y[train, node]))
            smear = np.mean(panel.y[train, node]/np.exp(model.predict(xt)))
            pv.append(smear*np.exp(model.predict(scaler.transform(panel.x[val, node]))))
            pt.append(smear*np.exp(model.predict(scaler.transform(panel.x[test, node]))))
        score = float(losses(panel.y[val], np.array(pv).T)['qlike'].mean())
        candidates.append((score, alpha, np.array(pt).T))
    selected = min(candidates, key=lambda x: x[0])
    return selected[2], {'alpha': selected[1], 'validation_candidates': [{'alpha': a, 'qlike': s} for s, a, _ in candidates],
                         'coefficients_and_intercepts': len(panel.names)*(panel.x.shape[-1]+1)}


def run_panel_fold(panel, split, bank, seeds=SEEDS, max_epochs=80, patience=12, fixed=True):
    train, val, test = split
    check_split(panel, *split)
    started = time.monotonic()
    n = len(panel.names)
    all_indices = np.concatenate(split)
    # Train-only shared scaling; all graph variants see identical non-graph inputs.
    scaler = StandardScaler().fit(panel.x[train].reshape(-1, panel.x.shape[-1]))
    x = scaler.transform(panel.x[all_indices].reshape(-1, panel.x.shape[-1])).reshape(len(all_indices), n, -1)
    identity = np.eye(n, dtype=np.float32)
    graphs = {'identity': identity, 'complete': np.full((n, n), 1/n, dtype=np.float32)}
    if fixed:
        position = panel.positions[train[-1]]
        graphs['fixed'] = normalize(adjacency(panel.log_returns[position-59:position+1]))
    graphs.update({k: v[all_indices] for k, v in bank.items()})
    # Avoid copying irrelevant dates; each member receives a condition and initialization seed.
    inputs, names, init = [], [], []
    for name, graph in graphs.items():
        neighbor = np.matmul(graph, x[:, :, :4])
        design = np.concatenate([x, neighbor], axis=-1).astype(np.float32)
        for seed in seeds:
            names.append(f'{name}_seed_{seed}')
            init.append(seed)
            inputs.append(design)
    ends = np.cumsum([0, len(train), len(val), len(test)])
    local_split = tuple(np.arange(ends[i], ends[i+1]) for i in range(3))
    p, training, runtime = fit_neural(np.stack(inputs), panel.y[all_indices], panel.persistence[all_indices], local_split, init, max_epochs, patience)
    predictions = {name: value for name, value in zip(names, p)}
    predictions.update({'persistence': panel.persistence[test], 'ewma': panel.ewma[test]})
    ridge, ridge_info = ridge_predictions(panel, split)
    predictions['ridge'] = ridge
    for condition in graphs:
        predictions[f'{condition}_ensemble'] = np.mean([predictions[f'{condition}_seed_{s}'] for s in seeds], axis=0)
    metrics, date_losses = {}, {}
    for name, forecast in predictions.items():
        values = losses(panel.y[test], forecast)
        metrics[name] = {metric: float(value.mean()) for metric, value in values.items()}
        if name.endswith('_ensemble') or name in ('persistence', 'ewma', 'ridge'):
            date_losses[name] = values['qlike'].mean(axis=1).tolist()
    return {'train_n': len(train), 'validation_n': len(val), 'evaluation_n': len(test),
            'train_start': str(panel.dates[train[0]].date()), 'last_training_origin': str(panel.dates[train[-1]].date()),
            'last_training_label': str(panel.label_ends[train[-1]].date()),
            'first_validation_origin': str(panel.dates[val[0]].date()), 'last_validation_label': str(panel.label_ends[val[-1]].date()),
            'first_evaluation_origin': str(panel.dates[test[0]].date()), 'last_evaluation_label': str(panel.label_ends[test[-1]].date()),
            'dates': panel.dates[test].strftime('%Y-%m-%d').tolist(), 'metrics': metrics, 'date_qlike': date_losses,
            'training': dict(zip(names, training)), 'ridge': ridge_info,
            'runtime': {**runtime, 'fold_seconds': time.monotonic()-started}}, predictions


def summarize(folds, bootstrap=True):
    names = list(folds[0]['metrics'])
    if any(set(f['metrics']) != set(names) for f in folds):
        raise ValueError('Model set must be identical across folds')
    metrics = {name: {metric: float(np.mean([f['metrics'][name][metric] for f in folds]))
                      for metric in ('qlike', 'mse', 'rms_mae')} for name in names}
    date_names = list(folds[0]['date_qlike'])
    pooled = {name: float(np.mean(np.concatenate([f['date_qlike'][name] for f in folds]))) for name in date_names}
    result = {'equal_fold_metrics': metrics, 'pooled_date_qlike': pooled}
    if bootstrap and 'rolling_ensemble' in date_names:
        differences = [np.array(f['date_qlike']['rolling_ensemble'])-f['date_qlike']['identity_ensemble'] for f in folds]
        intervals = {}
        for width in (20, 40, 60):
            rng = np.random.default_rng(62026+width)
            draws = np.zeros(1000)
            for values in differences:
                n = len(values)
                w = min(n, width)
                starts = rng.integers(0, n-w+1, size=(1000, int(np.ceil(n/w))))
                indices = (starts[:, :, None]+np.arange(w)).reshape(1000, -1)[:, :n]
                draws += values[indices].mean(1)/len(folds)
            intervals[str(width)] = np.quantile(draws, [.025, .975]).tolist()
        result['primary_rolling_minus_identity'] = {
            'point': float(np.mean([v.mean() for v in differences])), 'conditional_block_intervals_95': intervals,
            'nonoverlapping_phase_zero': float(np.mean([v[::HORIZON].mean() for v in differences])),
            'lower_qlike_folds': int(sum(v.mean() < 0 for v in differences)),
            'warning': 'Exploratory fixed-forecast intervals; independent within-year resampling excludes fitting/selection uncertainty and between-fold dependence.'}
    return result
