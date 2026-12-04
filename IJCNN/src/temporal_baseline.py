"""Time-valid development-only GRU and simple volatility baselines."""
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
from correlation_baseline import trailing_mean_correlation
from industry_baselines import build_dataset
from industry_data import load_development

LOOKBACK = 20
SEEDS = (17, 31)
COLS = FEATURES + ['mean_correlation_60']


def prepare(returns: pd.DataFrame):
    data = build_dataset(returns)
    data['mean_correlation_60'] = trailing_mean_correlation(returns)
    if not data.index.equals(returns.index) or not np.isfinite(returns.to_numpy()).all():
        raise ValueError('Finite returns and aligned dates required')
    positions = np.arange(len(returns))
    data['sequence_end'] = positions
    eligible = data.dropna(subset=COLS + ['future_rms', 'label_end'])
    eligible = eligible[eligible.sequence_end >= LOOKBACK - 1]
    if eligible.empty or (eligible.future_rms <= 0).any():
        raise ValueError('Positive fully observed target required')
    return eligible


def split(eligible: pd.DataFrame, year: int):
    val_start = pd.Timestamp(year=year-1, month=1, day=1)
    test_start = pd.Timestamp(year=year, month=1, day=1)
    test_end = pd.Timestamp(year=year, month=12, day=31)
    train = eligible[(eligible.index < val_start) & (eligible.label_end < val_start)]
    validation = eligible[(eligible.index >= val_start) & (eligible.index < test_start) & (eligible.label_end < test_start)]
    evaluation = eligible[(eligible.index >= test_start) & (eligible.label_end <= test_end)]
    if train.empty or validation.empty or evaluation.empty:
        raise ValueError(f'Empty split for {year}')
    return train, validation, evaluation


def make_sequences(standardized: np.ndarray, frame: pd.DataFrame, lookback: int = LOOKBACK):
    if lookback < 1 or (frame.sequence_end < lookback - 1).any() or (frame.sequence_end >= len(standardized)).any():
        raise ValueError('Complete in-bounds input sequences required')
    return np.stack([standardized[int(i)-lookback+1:int(i)+1] for i in frame.sequence_end])


class GRUForecast(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.gru = nn.GRU(input_size=input_size, hidden_size=8, batch_first=True)
        self.head = nn.Linear(8, 1)

    def forward(self, x):
        _, hidden = self.gru(x)
        return self.head(hidden[-1]).squeeze(-1)


def fit_gru(x_train, y_train, x_val, y_val, x_test, seed, max_epochs=30, patience=5):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = GRUForecast(x_train.shape[2])
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    loss_fn = nn.MSELoss()
    train_x = torch.from_numpy(x_train.astype(np.float32))
    train_y = torch.from_numpy(y_train.astype(np.float32))
    val_x = torch.from_numpy(x_val.astype(np.float32))
    val_y = torch.from_numpy(y_val.astype(np.float32))
    test_x = torch.from_numpy(x_test.astype(np.float32))
    generator = torch.Generator().manual_seed(seed)
    best, best_epoch, best_state, stale = float('inf'), 0, None, 0
    history = []
    for epoch in range(1, max_epochs + 1):
        model.train()
        for idx in torch.randperm(len(train_x), generator=generator).split(256):
            optimizer.zero_grad()
            loss = loss_fn(model(train_x[idx]), train_y[idx])
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(val_x), val_y))
        if not np.isfinite(val_loss):
            raise ValueError('Nonfinite validation loss')
        history.append(val_loss)
        if val_loss < best:
            best, best_epoch, best_state, stale = val_loss, epoch, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        predicted = model(test_x).numpy().astype(float)
    return predicted, {'epochs_run': len(history), 'best_epoch': best_epoch,
                       'best_validation_standardized_mse': best,
                       'best_at_epoch_limit': best_epoch == max_epochs,
                       'validation_standardized_mse_history': history}


def run_fold(returns, eligible, year, seeds=SEEDS, max_epochs=30, patience=5, lookback=LOOKBACK):
    train, validation, evaluation = split(eligible, year)
    input_scaler = StandardScaler().fit(returns.loc[:train.index.max()].to_numpy())
    standardized = input_scaler.transform(returns.to_numpy())
    x_train = make_sequences(standardized, train, lookback)
    x_val = make_sequences(standardized, validation, lookback)
    x_test = make_sequences(standardized, evaluation, lookback)
    target_scaler = StandardScaler().fit(np.log(train.future_rms.to_numpy()).reshape(-1, 1))
    y_train = target_scaler.transform(np.log(train.future_rms.to_numpy()).reshape(-1, 1)).ravel()
    y_val = target_scaler.transform(np.log(validation.future_rms.to_numpy()).reshape(-1, 1)).ravel()
    x = features(eligible)
    x['mean_correlation_60'] = eligible.mean_correlation_60
    ridge_scaler = StandardScaler().fit(x.loc[train.index, COLS])
    ridge = Ridge(alpha=1.0).fit(ridge_scaler.transform(x.loc[train.index, COLS]), np.log(train.future_rms))
    predictions = {'persistence_20': evaluation.vol_20.to_numpy(),
                   'ridge_correlation': np.exp(ridge.predict(ridge_scaler.transform(x.loc[evaluation.index, COLS])))}
    details = {}
    for seed in seeds:
        pred, info = fit_gru(x_train, y_train, x_val, y_val, x_test, seed, max_epochs, patience)
        log_pred = target_scaler.inverse_transform(pred.reshape(-1, 1)).ravel()
        predictions[f'gru_seed_{seed}'] = np.exp(log_pred)
        details[f'gru_seed_{seed}'] = info
    y = evaluation.future_rms.to_numpy()
    if any(not np.isfinite(p).all() or (p <= 0).any() for p in predictions.values()):
        raise ValueError('Positive finite predictions required')
    metrics = {name: {'mae': float(np.mean(np.abs(y-p))),
                      'rmse': float(np.sqrt(np.mean((y-p)**2))),
                      'log_mae': float(np.mean(np.abs(np.log(y)-np.log(p))))}
               for name, p in predictions.items()}
    return {'year': year, 'train_n': len(train), 'validation_n': len(validation), 'evaluation_n': len(evaluation),
            'last_training_origin': str(train.index.max().date()),
            'last_training_label': str(train.label_end.max().date()),
            'first_validation_origin': str(validation.index.min().date()),
            'last_validation_label': str(validation.label_end.max().date()),
            'first_evaluation_origin': str(evaluation.index.min().date()),
            'last_evaluation_label': str(evaluation.label_end.max().date()),
            'metrics': metrics, 'training': details,
            'predictions': [{'date': str(day.date()), 'target': float(actual),
                             **{name: float(p[i]) for name, p in predictions.items()}}
                            for i, (day, actual) in enumerate(zip(evaluation.index, y))]}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    sha = hashlib.sha256(args.archive.read_bytes()).hexdigest()
    if sha != EXPECTED_HASH:
        raise ValueError('Input snapshot does not match protocol SHA-256')
    torch.set_num_threads(1)
    returns = load_development(args.archive, date(1990, 1, 1), date(2018, 12, 31))
    eligible = prepare(returns)
    folds = []
    for year in range(2000, 2019):
        folds.append(run_fold(returns, eligible, year))
        print(f'Completed development fold {year}', flush=True)
    result = {'status': 'exploratory_development_only', 'input_sha256': sha,
              'protocol': 'TEMPORAL_BASELINE_PROTOCOL_2026-12-04.md',
              'asset_columns': list(returns.columns), 'seeds': list(SEEDS),
              'runtime': {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__, 'scikit_learn': sklearn.__version__, 'torch': torch.__version__},
              'folds': folds}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write('\n')
    print(f'Saved {len(folds)} folds to {args.output}', flush=True)
