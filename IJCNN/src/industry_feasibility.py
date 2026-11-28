"""Development-only annual stress-event counts; does not train or select a model."""
from __future__ import annotations

import argparse
from datetime import date
import json
from pathlib import Path

import numpy as np
import pandas as pd

from industry_data import load_development


def event_counts(returns: pd.DataFrame, years=range(2000, 2019)) -> list[dict]:
    if returns.isna().any().any() or (returns <= -1).any().any():
        raise ValueError('Complete valid simple returns required; no imputation')
    if returns.index.max() > pd.Timestamp('2018-12-31'):
        raise ValueError('Development cutoff exceeded')
    # A hypothetical daily equal-weight portfolio of industry returns, not an index.
    proxy = np.log1p(returns.mean(axis=1))
    future = proxy.pow(2).iloc[::-1].rolling(20, min_periods=20).mean().iloc[::-1].shift(-1).pow(.5)
    end = pd.Series(proxy.index, index=proxy.index).shift(-20)
    out = []
    for year in years:
        first = pd.Timestamp(year=year, month=1, day=1)
        last = pd.Timestamp(year=year, month=12, day=31)
        train = future[(end < first) & future.notna()]
        evaluation = future[(future.index >= first) & (end <= last) & future.notna()]
        if train.empty or evaluation.empty:
            raise ValueError(f'Insufficient data for year {year}')
        threshold = float(train.quantile(.8))
        labels = (evaluation > threshold).to_numpy()
        runs = int(((labels == 1) & np.r_[True, labels[:-1] == 0]).sum())
        out.append({'year': year, 'training_origins': len(train), 'evaluation_origins': len(evaluation),
                    'threshold_daily_log_rms': threshold, 'positive_days': int(labels.sum()),
                    'positive_runs_not_independent_episodes': runs})
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    args = parser.parse_args()
    data = load_development(args.archive, date(1990, 1, 1), date(2018, 12, 31))
    print(json.dumps({'status': 'exploratory_development_only', 'years': event_counts(data)}, indent=2))
