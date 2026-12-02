"""Matched development-only correlation comparison for continuous volatility."""
from __future__ import annotations

import argparse
from datetime import date
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from continuous_baselines import EXPECTED_HASH, FEATURES, features
from industry_baselines import build_dataset
from industry_data import load_development


def trailing_mean_correlation(returns: pd.DataFrame, window: int = 60) -> pd.Series:
    if window < 2 or returns.shape[1] < 2 or returns.empty:
        raise ValueError('At least two assets and a window of two are required')
    if not returns.index.is_monotonic_increasing or returns.index.has_duplicates:
        raise ValueError('Sorted unique dates required')
    if returns.index.max() > pd.Timestamp('2018-12-31'):
        raise ValueError('Development cutoff exceeded')
    values = returns.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError('Finite returns required')
    result = np.full(len(values), np.nan)
    for i in range(window - 1, len(values)):
        sample = values[i-window+1:i+1]
        if (sample.std(axis=0) <= 1e-12).any():
            continue
        correlation = np.corrcoef(sample, rowvar=False)
        result[i] = correlation[np.triu_indices(values.shape[1], 1)].mean()
    return pd.Series(result, index=returns.index, name='mean_correlation_60')


def compare(data: pd.DataFrame, years=range(2000, 2019)) -> list[dict]:
    eligible = data.dropna(subset=FEATURES + ['mean_correlation_60', 'future_rms', 'label_end'])
    if eligible.empty or (eligible.future_rms <= 0).any() or not np.isfinite(eligible.future_rms).all():
        raise ValueError('Complete positive target required')
    x = features(eligible)
    x['mean_correlation_60'] = eligible.mean_correlation_60
    if not np.isfinite(x.to_numpy()).all():
        raise ValueError('Finite features required')
    out = []
    for year in years:
        first = pd.Timestamp(year=year, month=1, day=1)
        last = pd.Timestamp(year=year, month=12, day=31)
        train = eligible[(eligible.index < first) & (eligible.label_end < first)]
        valid = eligible[(eligible.index >= first) & (eligible.label_end <= last)]
        if train.empty or valid.empty:
            raise ValueError(f'Empty fold {year}')
        y = valid.future_rms.to_numpy()
        scores = {}
        for name, columns in [('base', FEATURES), ('with_correlation', FEATURES + ['mean_correlation_60'])]:
            model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
            model.fit(x.loc[train.index, columns], np.log(train.future_rms))
            p = np.exp(model.predict(x.loc[valid.index, columns]))
            if not np.isfinite(p).all() or (p <= 0).any():
                raise ValueError('Positive finite prediction required')
            scores[name] = {'mae': float(np.mean(np.abs(y - p))),
                            'rmse': float(np.sqrt(np.mean((y-p)**2))),
                            'log_mae': float(np.mean(np.abs(np.log(y)-np.log(p))))}
        out.append({'year': year, 'train_n': len(train), 'evaluation_n': len(valid),
                    'last_training_label': str(train.label_end.max().date()),
                    'first_evaluation_origin': str(valid.index.min().date()),
                    'last_evaluation_label': str(valid.label_end.max().date()),
                    'metrics': scores,
                    'correlation_minus_base': {metric: scores['with_correlation'][metric]-scores['base'][metric] for metric in scores['base']}})
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    sha = hashlib.sha256(args.archive.read_bytes()).hexdigest()
    if sha != EXPECTED_HASH:
        raise ValueError('Input snapshot does not match protocol SHA-256')
    returns = load_development(args.archive, date(1990, 1, 1), date(2018, 12, 31))
    data = build_dataset(returns)
    data['mean_correlation_60'] = trailing_mean_correlation(returns)
    result = {'status': 'exploratory_development_only', 'input_sha256': sha,
              'protocol': 'CORRELATION_BASELINE_PROTOCOL_2026-12-03.md',
              'runtime': {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__, 'scikit_learn': sklearn.__version__},
              'folds': compare(data)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write('\n')
    print(f"Saved {len(result['folds'])} development folds to {args.output}")
