"""Exploratory industry stress baselines; writes JSON only to a new output file."""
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from industry_data import load_development

FEATURES = ['vol_5', 'vol_20', 'vol_60', 'return_20']


def build_dataset(returns: pd.DataFrame) -> pd.DataFrame:
    if returns.empty or returns.isna().any().any() or (returns <= -1).any().any():
        raise ValueError('Complete valid simple returns required')
    if not returns.index.is_monotonic_increasing or returns.index.has_duplicates:
        raise ValueError('Sorted unique dates required')
    if returns.index.max() > pd.Timestamp('2018-12-31'):
        raise ValueError('Development cutoff exceeded')
    proxy = np.log1p(returns.mean(axis=1))
    data = pd.DataFrame(index=returns.index)
    for n in (5, 20, 60):
        data[f'vol_{n}'] = proxy.pow(2).rolling(n, min_periods=n).mean().pow(.5)
    data['return_20'] = proxy.rolling(20, min_periods=20).sum()
    data['future_rms'] = proxy.pow(2).iloc[::-1].rolling(20, min_periods=20).mean().iloc[::-1].shift(-1).pow(.5)
    data['label_end'] = pd.Series(data.index, index=data.index).shift(-20)
    return data


def split_fold(data: pd.DataFrame, year: int):
    first = pd.Timestamp(year=year, month=1, day=1)
    last = pd.Timestamp(year=year, month=12, day=31)
    eligible = data.dropna(subset=FEATURES + ['future_rms', 'label_end'])
    train = eligible[(eligible.index < first) & (eligible.label_end < first)]
    valid = eligible[(eligible.index >= first) & (eligible.label_end <= last)]
    if train.empty or valid.empty:
        raise ValueError(f'Insufficient data for {year}')
    threshold = float(train.future_rms.quantile(.8))
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError('Invalid threshold')
    return train, valid, threshold


def evaluate(data: pd.DataFrame, years=range(2000, 2019)) -> list[dict]:
    folds = []
    for year in years:
        train, valid, threshold = split_fold(data, year)
        y_train = (train.future_rms > threshold).astype(int)
        y = (valid.future_rms > threshold).astype(int)
        if y_train.nunique() != 2:
            raise ValueError(f'Training fold {year} requires both classes')
        predictions = {'training_prevalence': np.full(len(valid), y_train.mean())}
        for name, features in [('logistic_vol20', ['vol_20']), ('logistic_multiscale', FEATURES)]:
            model = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=2000, random_state=17))
            model.fit(train[features], y_train)
            predictions[name] = model.predict_proba(valid[features])[:, 1]
        metrics = {}
        for name, p in predictions.items():
            metrics[name] = {'average_precision': float(average_precision_score(y, p)) if y.nunique() == 2 else None,
                             'roc_auc': float(roc_auc_score(y, p)) if y.nunique() == 2 else None,
                             'brier': float(brier_score_loss(y, p)),
                             'log_loss': float(log_loss(y, p, labels=[0, 1]))}
        folds.append({'year': year, 'train_n': len(train), 'evaluation_n': len(valid),
                      'training_last_label_date': str(train.label_end.max().date()),
                      'evaluation_first_origin': str(valid.index.min().date()),
                      'evaluation_last_label_date': str(valid.label_end.max().date()),
                      'threshold_daily_log_rms': threshold, 'positive_days': int(y.sum()),
                      'prevalence': float(y.mean()), 'metrics': metrics})
    return folds


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--output', type=Path, required=True, help='New JSON path; existing files are never overwritten')
    args = parser.parse_args()
    archive_hash = hashlib.sha256(args.archive.read_bytes()).hexdigest()
    if archive_hash != 'e9278f00793c8b6d59f2ef6fd813af97d02ec601bfe8a835b111c6b65c1b24c6':
        raise ValueError('Input snapshot does not match protocol SHA-256')
    data = build_dataset(load_development(args.archive, date(1990, 1, 1), date(2018, 12, 31)))
    result = {'status': 'exploratory_development_only', 'input_sha256': archive_hash,
              'protocol': 'INDUSTRY_BASELINE_PROTOCOL_2026-12-03.md',
              'runtime': {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__, 'scikit_learn': sklearn.__version__},
              'folds': evaluate(data)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write('\n')
    print(f"Saved {len(result['folds'])} development folds to {args.output}")
