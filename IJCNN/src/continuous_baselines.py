"""Development-only continuous-volatility baselines; preserve all existing outputs."""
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

from industry_baselines import build_dataset
from industry_data import load_development

EXPECTED_HASH = 'e9278f00793c8b6d59f2ef6fd813af97d02ec601bfe8a835b111c6b65c1b24c6'
VOL_FEATURES = ['vol_5', 'vol_20', 'vol_60']
FEATURES = VOL_FEATURES + ['return_20']


def features(data: pd.DataFrame) -> pd.DataFrame:
    values = data[FEATURES].copy()
    if (values[VOL_FEATURES] <= 0).any().any() or not np.isfinite(values.to_numpy()).all():
        raise ValueError('Features must be finite and volatility strictly positive')
    values[VOL_FEATURES] = np.log(values[VOL_FEATURES])
    return values


def evaluate(data: pd.DataFrame, years=range(2000, 2019)) -> list[dict]:
    eligible = data.dropna(subset=FEATURES + ['future_rms', 'label_end'])
    if eligible.empty or (eligible.future_rms <= 0).any() or not np.isfinite(eligible.future_rms).all():
        raise ValueError('Complete positive target required')
    x = features(eligible)
    results = []
    for year in years:
        first = pd.Timestamp(year=year, month=1, day=1)
        last = pd.Timestamp(year=year, month=12, day=31)
        train = eligible[(eligible.index < first) & (eligible.label_end < first)]
        valid = eligible[(eligible.index >= first) & (eligible.label_end <= last)]
        if train.empty or valid.empty:
            raise ValueError(f'Empty fold {year}')
        model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        model.fit(x.loc[train.index], np.log(train.future_rms))
        forecasts = {'persistence_20': valid.vol_20.to_numpy(),
                     'training_mean': np.full(len(valid), train.future_rms.mean()),
                     'ridge_multiscale_log': np.exp(model.predict(x.loc[valid.index]))}
        y = valid.future_rms.to_numpy()
        metrics = {}
        for name, p in forecasts.items():
            if not np.isfinite(p).all() or (p <= 0).any():
                raise ValueError('Forecast must be finite and strictly positive')
            metrics[name] = {'mae': float(np.mean(np.abs(y - p))),
                             'rmse': float(np.sqrt(np.mean((y - p) ** 2))),
                             'log_mae': float(np.mean(np.abs(np.log(y) - np.log(p))))}
        results.append({'year': year, 'train_n': len(train), 'evaluation_n': len(valid),
                        'last_training_label': str(train.label_end.max().date()),
                        'first_evaluation_origin': str(valid.index.min().date()),
                        'last_evaluation_label': str(valid.label_end.max().date()), 'metrics': metrics})
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--output', type=Path, required=True, help='New output filename; never overwrites existing results')
    args = parser.parse_args()
    sha = hashlib.sha256(args.archive.read_bytes()).hexdigest()
    if sha != EXPECTED_HASH:
        raise ValueError('Input snapshot does not match protocol SHA-256')
    data = build_dataset(load_development(args.archive, date(1990, 1, 1), date(2018, 12, 31)))
    result = {'status': 'exploratory_development_only', 'input_sha256': sha,
              'protocol': 'CONTINUOUS_VOLATILITY_PROTOCOL_2026-12-03.md',
              'runtime': {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__, 'scikit_learn': sklearn.__version__},
              'folds': evaluate(data)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write('\n')
    print(f"Saved {len(result['folds'])} development folds to {args.output}")
