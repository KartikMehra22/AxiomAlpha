"""Exploratory paired moving-block MAE differences on saved development forecasts."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def paired_interval(y, model, baseline, block_length, repetitions=1000, seed=93):
    y = np.asarray(y, dtype=float)
    model = np.asarray(model, dtype=float)
    baseline = np.asarray(baseline, dtype=float)
    n = len(y)
    if n == 0 or len(model) != n or len(baseline) != n or block_length < 1 or repetitions < 1:
        raise ValueError('Invalid paired bootstrap input')
    if not all(np.isfinite(x).all() for x in (y, model, baseline)):
        raise ValueError('Finite forecasts and outcomes required')
    diff = np.abs(y-model) - np.abs(y-baseline)
    width = min(n, block_length)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(repetitions):
        starts = rng.integers(0, n-width+1, size=int(np.ceil(n/width)))
        indices = (starts[:, None] + np.arange(width)).ravel()[:n]
        draws.append(float(diff[indices].mean()))
    return {'point': float(diff.mean()), 'interval_95': [float(x) for x in np.quantile(draws, [.025, .975])],
            'block_length': width, 'repetitions': repetitions, 'seed': seed}


def analyze(folds):
    results = []
    for fold in folds:
        rows = fold['predictions']
        dates = [p['date'] for p in rows]
        if not dates or dates != sorted(dates) or len(set(dates)) != len(dates):
            raise ValueError('Evaluation dates must be ordered and unique')
        y = [p['target'] for p in rows]
        baseline = [p['ridge_correlation'] for p in rows]
        models = {}
        for seed in (17, 31):
            predictions = [p[f'gru_seed_{seed}'] for p in rows]
            models[f'gru_seed_{seed}'] = {str(block): paired_interval(y, predictions, baseline, block, seed=93+seed)
                                         for block in (20, 40)}
        results.append({'year': fold['year'], 'n': len(rows), 'gru_minus_ridge': models})
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('predictions', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    raw = args.predictions.read_bytes()
    source = json.loads(raw)
    if source.get('protocol') != 'MATCHED_HISTORY_PROTOCOL_2026-12-04.md' or source.get('status') != 'exploratory_development_only':
        raise ValueError('Expected matched-history development results')
    result = {'status': 'exploratory_conditional_fixed_predictions',
              'source_sha256': hashlib.sha256(raw).hexdigest(),
              'protocol': 'PAIRED_UNCERTAINTY_PROTOCOL_2026-12-04.md', 'folds': analyze(source['folds'])}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write('\n')
    print(f"Saved {len(result['folds'])} paired sensitivity summaries to {args.output}")
