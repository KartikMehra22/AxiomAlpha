"""Diagnose graph pooling sensitivity for the completed development pilot."""
from __future__ import annotations

import argparse
from datetime import date
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from continuous_baselines import EXPECTED_HASH
from graph_control import PERMUTATION_SEED, permute_graphs, trailing_graphs
from industry_data import load_development


def pooling_weight_distance(graphs: np.ndarray) -> np.ndarray:
    """L1 distance between effective node pooling weights and uniform weights."""
    n = graphs.shape[-1]
    weights = .5 / n + .5 * graphs.sum(axis=1) / n
    return np.abs(weights - 1 / n).sum(axis=1)


def analyze(returns: pd.DataFrame, folds: list[dict]) -> list[dict]:
    graphs = trailing_graphs(returns)
    permutation = np.random.default_rng(PERMUTATION_SEED).permutation(returns.shape[1])
    out = []
    for fold in folds:
        dates = pd.to_datetime([p['date'] for p in fold['predictions']])
        indices = returns.index.get_indexer(dates)
        if (indices < 0).any() or len(set(dates)) != len(dates):
            raise ValueError('Invalid pilot prediction dates')
        g = graphs[indices]
        shuffled = permute_graphs(g, permutation)
        distance = pooling_weight_distance(g)
        out.append({'year': fold['year'], 'n': len(g),
                    'mean_pooling_weight_l1': float(distance.mean()),
                    'max_pooling_weight_l1': float(distance.max()),
                    'mean_graph_relabel_frobenius': float(np.linalg.norm(g-shuffled, axis=(1, 2)).mean())})
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('industries', type=Path)
    parser.add_argument('results', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    sha = hashlib.sha256(args.industries.read_bytes()).hexdigest()
    if sha != EXPECTED_HASH:
        raise ValueError('Input snapshot does not match protocol hash')
    raw = args.results.read_bytes()
    source = json.loads(raw)
    if source.get('protocol') != 'GRAPH_CONTROL_PROTOCOL_2026-12-04.md':
        raise ValueError('Expected graph-control pilot')
    returns = load_development(args.industries, date(1990, 1, 1), date(2018, 12, 31))
    report = {'status': 'posthoc_exploratory_model_diagnostic',
              'input_sha256': sha, 'results_sha256': hashlib.sha256(raw).hexdigest(),
              'interpretation': 'Pooling weights characterize this fixed linear aggregation, not all graph architectures.',
              'folds': analyze(returns, source['folds'])}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write('\n')
    print(f"Saved {len(report['folds'])} post-hoc diagnostics to {args.output}")
