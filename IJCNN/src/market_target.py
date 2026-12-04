"""Development-only broad-market target based on a frozen daily factor archive."""
from __future__ import annotations

import argparse
import csv
from datetime import date
import hashlib
import io
import json
import platform
from pathlib import Path
import re
import zipfile

import numpy as np
import pandas as pd
import sklearn
import torch

from continuous_baselines import EXPECTED_HASH
from correlation_baseline import trailing_mean_correlation
from industry_data import MAX_DEVELOPMENT_DATE, load_development
from temporal_baseline import LOOKBACK, SEEDS, run_fold

FACTOR_HASH = '96c23b88e651cbfff3740a53f8225e59ee39893371e96385a1d8125ec2cd9c89'


def load_market(path: Path, start: date, end: date) -> pd.Series:
    if start > end or end > MAX_DEVELOPMENT_DATE:
        raise ValueError('Invalid dates or development cutoff after 2018-12-31')
    with zipfile.ZipFile(path) as archive:
        members = [n for n in archive.namelist() if n.lower().endswith('.csv')]
        if len(members) != 1:
            raise ValueError('Expected exactly one factor CSV')
        with archive.open(members[0]) as source:
            lines = io.TextIOWrapper(source, encoding='utf-8-sig', newline='')
            reader = csv.reader(lines)
            for row in reader:
                if [x.strip() for x in row] == ['', 'Mkt-RF', 'SMB', 'HML', 'RF']:
                    break
            else:
                raise ValueError('Factor header missing')
            records = []
            for row in reader:
                if not row or not re.fullmatch(r'\d{8}', row[0].strip()):
                    break
                day = date.fromisoformat(f'{row[0][:4]}-{row[0][4:6]}-{row[0][6:8]}')
                if day > end:
                    break
                if day < start:
                    continue
                if len(row) != 5:
                    raise ValueError('Unexpected factor columns')
                market_excess, rf = float(row[1]), float(row[4])
                if market_excess in {-99.99, -999.0} or rf in {-99.99, -999.0}:
                    raise ValueError('Missing factor value')
                total = (market_excess + rf) / 100
                if not np.isfinite(total) or total <= -1:
                    raise ValueError('Invalid market return')
                records.append((day, total))
    if not records:
        raise ValueError('No market observations')
    index = pd.to_datetime([r[0] for r in records])
    if index.has_duplicates or not index.is_monotonic_increasing:
        raise ValueError('Dates must be sorted and unique')
    return pd.Series([r[1] for r in records], index=index, name='market_return')


def make_dataset(industries: pd.DataFrame, market: pd.Series) -> pd.DataFrame:
    if not industries.index.equals(market.index):
        raise ValueError('Industry and market dates must match exactly')
    if industries.index.max() > pd.Timestamp('2018-12-31'):
        raise ValueError('Development cutoff exceeded')
    if not np.isfinite(industries.to_numpy()).all() or not np.isfinite(market.to_numpy()).all() or (market <= -1).any():
        raise ValueError('Finite valid inputs required')
    r = np.log1p(market)
    data = pd.DataFrame(index=industries.index)
    for n in (5, 20, 60):
        data[f'vol_{n}'] = r.pow(2).rolling(n, min_periods=n).mean().pow(.5)
    data['return_20'] = r.rolling(20, min_periods=20).sum()
    data['future_rms'] = r.pow(2).iloc[::-1].rolling(20, min_periods=20).mean().iloc[::-1].shift(-1).pow(.5)
    data['label_end'] = pd.Series(data.index, index=data.index).shift(-20)
    data['mean_correlation_60'] = trailing_mean_correlation(industries)
    data['sequence_end'] = np.arange(len(industries))
    data = data.dropna(subset=['vol_5', 'vol_20', 'vol_60', 'return_20', 'future_rms', 'label_end', 'mean_correlation_60'])
    return data[data.sequence_end >= LOOKBACK - 1]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('industries', type=Path)
    parser.add_argument('factors', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    industry_hash = hashlib.sha256(args.industries.read_bytes()).hexdigest()
    factor_hash = hashlib.sha256(args.factors.read_bytes()).hexdigest()
    if industry_hash != EXPECTED_HASH or factor_hash != FACTOR_HASH:
        raise ValueError('Input snapshots do not match protocol hashes')
    industries = load_development(args.industries, date(1990, 1, 1), date(2018, 12, 31))
    market = load_market(args.factors, date(1990, 1, 1), date(2018, 12, 31))
    data = make_dataset(industries, market)
    torch.set_num_threads(1)
    folds = []
    for year in range(2000, 2019):
        folds.append(run_fold(industries, data, year))
        print(f'Completed alternative-target development fold {year}', flush=True)
    result = {'status': 'exploratory_development_only', 'industry_sha256': industry_hash, 'factor_sha256': factor_hash,
              'protocol': 'MARKET_TARGET_PROTOCOL_2026-12-04.md', 'data_rows': len(industries),
              'data_start': str(industries.index.min().date()), 'data_end': str(industries.index.max().date()),
              'asset_columns': list(industries.columns), 'seeds': list(SEEDS),
              'runtime': {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__, 'scikit_learn': sklearn.__version__, 'torch': torch.__version__}, 'folds': folds}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write('\n')
    print(f'Saved {len(folds)} folds to {args.output}', flush=True)
