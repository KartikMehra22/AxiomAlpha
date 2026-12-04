"""Development-only 60-day market-plus-industry sequence baseline."""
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
import torch

from continuous_baselines import EXPECTED_HASH
from industry_data import load_development
from market_target import FACTOR_HASH, load_market, make_dataset
from temporal_baseline import SEEDS, run_fold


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
    dataset = make_dataset(industries, market)
    inputs = industries.assign(market_return=market)
    torch.set_num_threads(1)
    folds = []
    for year in range(2000, 2019):
        folds.append(run_fold(inputs, dataset, year, lookback=60))
        print(f'Completed matched-history development fold {year}', flush=True)
    result = {'status': 'exploratory_development_only', 'industry_sha256': industry_hash,
              'factor_sha256': factor_hash, 'protocol': 'MATCHED_HISTORY_PROTOCOL_2026-12-04.md',
              'lookback': 60, 'input_columns': list(inputs.columns), 'seeds': list(SEEDS),
              'runtime': {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__, 'scikit_learn': sklearn.__version__, 'torch': torch.__version__}, 'folds': folds}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write('\n')
    print(f'Saved {len(folds)} folds to {args.output}', flush=True)
