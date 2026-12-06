"""Past-only variation graphs and matched controls for the post-hoc follow-up."""
from __future__ import annotations
import numpy as np
import pandas as pd
from industry_panel import FLOOR, adjacency, normalize, rewire

PROTOCOL = 'VOLATILITY_GRAPH_FOLLOWUP_PROTOCOL_2026-12-06.md'


def graph_signals(log_returns):
    values = np.asarray(log_returns, dtype=float)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError('Finite time-by-node log returns required')
    squared = values**2
    past = pd.DataFrame(squared).ewm(alpha=.06, adjust=False).mean().shift(1).to_numpy()
    surprise = squared/np.maximum(past, FLOOR)-1
    surprise[0] = 0
    return {'rolling': values, 'squared': squared, 'surprise': surprise}


def make_graphs(panel, controls=True, truth=None, evaluation=None):
    signals = graph_signals(panel.log_returns)
    n = len(panel.names)
    permutation = np.random.default_rng(907).permutation(n)
    bank = {name: [] for name in signals}
    if controls:
        bank.update({f'{name}_{kind}': [] for name in ('squared', 'surprise') for kind in ('relabeled', 'rewired')})
    previous, diagnostics, recovery = {}, [], {name: [] for name in signals}
    selected = set(evaluation) if evaluation is not None else set()
    for i, position in enumerate(panel.positions):
        if (position-59) % 20 == 0:
            current = {}
            for name, values in signals.items():
                graph = adjacency(values[position-59:position+1])
                info = {'position': int(position), 'graph': name, 'edges': int(graph.sum()/2)}
                if name in previous:
                    union = np.logical_or(graph, previous[name]).sum()
                    info['previous_edge_jaccard'] = float(np.logical_and(graph, previous[name]).sum()/union) if union else 1.
                previous[name] = graph
                current[name] = normalize(graph)
                if controls and name != 'rolling':
                    current[f'{name}_relabeled'] = normalize(graph[permutation][:, permutation])
                    changed, swaps = rewire(graph, np.random.SeedSequence([907, int(position)]))
                    current[f'{name}_rewired'] = normalize(changed)
                    info['rewiring'] = swaps
                diagnostics.append(info)
        for name in bank:
            bank[name].append(current[name])
        if truth is not None and i in selected:
            for name in signals:
                estimated = current[name] > 0
                np.fill_diagonal(estimated, False)
                actual = truth[i] > 0
                overlap = np.logical_and(estimated, actual).sum()
                recovery[name].append((float(overlap/actual.sum()), float(overlap/max(estimated.sum(), 1))))
    recovery_report = {name: {'recall': float(np.mean([v[0] for v in values])), 'precision': float(np.mean([v[1] for v in values]))}
                       for name, values in recovery.items() if values}
    return {name: np.asarray(values) for name, values in bank.items()}, diagnostics, recovery_report
