"""Matched non-graph neural reference for development-only volatility research."""
from __future__ import annotations

import argparse
from datetime import date
import hashlib
import json
import platform
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from continuous_baselines import EXPECTED_HASH, FEATURES, features
from correlation_baseline import trailing_mean_correlation
from industry_baselines import build_dataset
from industry_data import load_development

SEEDS = (17, 31, 47)
COLS = FEATURES + ['mean_correlation_60']


def predict_fold(data: pd.DataFrame, year: int, seeds=SEEDS, max_iter=150):
    eligible = data.dropna(subset=COLS + ['future_rms', 'label_end'])
    if eligible.empty or (eligible.future_rms <= 0).any() or not np.isfinite(eligible.future_rms).all():
        raise ValueError('Complete positive target required')
    x = features(eligible)
    x['mean_correlation_60'] = eligible.mean_correlation_60
    if not np.isfinite(x.to_numpy()).all():
        raise ValueError('Finite features required')
    first = pd.Timestamp(year=year, month=1, day=1)
    last = pd.Timestamp(year=year, month=12, day=31)
    train = eligible[(eligible.index < first) & (eligible.label_end < first)]
    valid = eligible[(eligible.index >= first) & (eligible.label_end <= last)]
    if train.empty or valid.empty:
        raise ValueError(f'Empty fold {year}')
    scaler = StandardScaler().fit(x.loc[train.index, COLS])
    x_train = scaler.transform(x.loc[train.index, COLS])
    x_valid = scaler.transform(x.loc[valid.index, COLS])
    log_y = np.log(train.future_rms.to_numpy())
    ridge = Ridge(alpha=1.0).fit(x_train, log_y)
    predictions = {'ridge_correlation': np.exp(ridge.predict(x_valid))}
    details = {}
    target_scaler = StandardScaler().fit(log_y.reshape(-1, 1))
    scaled_y = target_scaler.transform(log_y.reshape(-1, 1)).ravel()
    for seed in seeds:
        model = MLPRegressor(hidden_layer_sizes=(16,), activation='relu', solver='adam',
                             alpha=.0001, batch_size=128, learning_rate_init=.001,
                             max_iter=max_iter, tol=0, n_iter_no_change=max_iter + 1,
                             early_stopping=False, random_state=seed)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always', ConvergenceWarning)
            model.fit(x_train, scaled_y)
        predicted_log = target_scaler.inverse_transform(model.predict(x_valid).reshape(-1, 1)).ravel()
        predictions[f'mlp_seed_{seed}'] = np.exp(predicted_log)
        details[f'mlp_seed_{seed}'] = {'iterations': int(model.n_iter_),
                                    'convergence_warning': any(issubclass(w.category, ConvergenceWarning) for w in caught)}
    if any(not np.isfinite(p).all() or (p <= 0).any() for p in predictions.values()):
        raise ValueError('Forecasts must be positive and finite')
    return train, valid, predictions, details


def evaluate(data: pd.DataFrame, years=range(2000, 2019), seeds=SEEDS, max_iter=150):
    folds = []
    for year in years:
        train, valid, predictions, details = predict_fold(data, year, seeds, max_iter)
        y = valid.future_rms.to_numpy()
        metrics = {name: {'mae': float(np.mean(np.abs(y-p))),
                          'rmse': float(np.sqrt(np.mean((y-p)**2))),
                          'log_mae': float(np.mean(np.abs(np.log(y)-np.log(p))))}
                   for name, p in predictions.items()}
        folds.append({'year': year, 'train_n': len(train), 'evaluation_n': len(valid),
                      'last_training_label': str(train.label_end.max().date()),
                      'first_evaluation_origin': str(valid.index.min().date()),
                      'last_evaluation_label': str(valid.label_end.max().date()),
                      'metrics': metrics, 'training': details,
                      'predictions': [{'date': str(day.date()), 'target': float(actual),
                                       **{name: float(p[i]) for name, p in predictions.items()}}
                                      for i, (day, actual) in enumerate(zip(valid.index, y))]})
    return folds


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
              'protocol': 'NEURAL_BASELINE_PROTOCOL_2026-12-03.md', 'features': COLS,
              'runtime': {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__, 'scikit_learn': sklearn.__version__},
              'folds': evaluate(data)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write('\n')
    print(f"Saved {len(result['folds'])} development folds to {args.output}")
