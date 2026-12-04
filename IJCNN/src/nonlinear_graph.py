"""Nonlinear message-passing follow-up using matched graph-control folds."""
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
from graph_control import NonlinearNodeForecaster, PERMUTATION_SEED, SEEDS, YEARS, run_fold, trailing_graphs
from industry_data import load_development
from market_target import FACTOR_HASH, load_market, make_dataset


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
    graphs = trailing_graphs(industries)
    permutation = np.random.default_rng(PERMUTATION_SEED).permutation(industries.shape[1])
    torch.set_num_threads(1)
    folds = []
    for year in YEARS:
        folds.append(run_fold(industries, data, graphs, permutation, year, model_class=NonlinearNodeForecaster))
        print(f'Completed nonlinear-graph development fold {year}', flush=True)
    result = {'status': 'exploratory_development_only', 'industry_sha256': industry_hash,
              'factor_sha256': factor_hash, 'protocol': 'NONLINEAR_GRAPH_PROTOCOL_2026-12-04.md',
              'industry_columns': list(industries.columns), 'permutation_seed': PERMUTATION_SEED,
              'permutation': permutation.tolist(), 'seeds': list(SEEDS), 'years': list(YEARS),
              'runtime': {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__,
                          'scikit_learn': sklearn.__version__, 'torch': torch.__version__}, 'folds': folds}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write('\n')
    print(f'Saved {len(folds)} folds to {args.output}', flush=True)
