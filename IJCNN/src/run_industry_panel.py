"""Run the frozen annual industry-panel development benchmark, preserving every fold."""
from __future__ import annotations

import argparse
from datetime import date
import platform
from pathlib import Path
import time

import numpy as np
import sklearn
import torch

from continuous_baselines import EXPECTED_HASH
from industry_data import load_development
from industry_panel import (PROTOCOL, SEEDS, annual_split, graph_bank, make_panel,
                            run_panel_fold, save_json, sha256, summarize)
from market_target import FACTOR_HASH, load_market


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('industries', type=Path)
    parser.add_argument('factors', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--local-dir', type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists() or args.local_dir.exists():
        raise FileExistsError('Use new report and local artifact directories')
    if sha256(args.industries) != EXPECTED_HASH or sha256(args.factors) != FACTOR_HASH:
        raise ValueError('Frozen input hashes differ from protocol')
    root = Path(__file__).resolve().parents[1]
    if not args.local_dir.resolve().is_relative_to(root/'data'/'local_artifacts'):
        raise ValueError('Full predictions must be stored in ignored IJCNN/data/local_artifacts')
    args.output_dir.mkdir(parents=True)
    args.local_dir.mkdir(parents=True)
    torch.set_num_threads(1)
    started = time.monotonic()
    manifest = {'status': 'exploratory_development_only', 'protocol': PROTOCOL,
                'protocol_sha256': sha256(root/'protocol'/PROTOCOL),
                'code_sha256': {p.name: sha256(p) for p in (Path(__file__), root/'src'/'industry_panel.py', root/'src'/'industry_data.py', root/'src'/'market_target.py')},
                'industry_sha256': EXPECTED_HASH, 'factor_sha256': FACTOR_HASH,
                'years': list(range(2000, 2019)), 'neural_seeds': list(SEEDS),
                'runtime': {'python': platform.python_version(), 'numpy': np.__version__, 'torch': torch.__version__, 'sklearn': sklearn.__version__}}
    save_json(args.output_dir/'manifest.json', manifest)
    returns = load_development(args.industries, date(1990, 1, 1), date(2018, 12, 31))
    market = load_market(args.factors, date(1990, 1, 1), date(2018, 12, 31))
    panel = make_panel(returns, market)
    bank, diagnostics = graph_bank(panel)
    save_json(args.output_dir/'graph_audit.json', {'names': panel.names, 'feature_floor_cells': panel.feature_floor_cells,
              'rewirings': diagnostics, 'unchanged_count': sum(d['unchanged'] for d in diagnostics)})
    print('Graph preparation complete; starting all 19 annual folds', flush=True)
    folds = []
    for year in range(2000, 2019):
        split = annual_split(panel, year)
        result, predictions = run_panel_fold(panel, split, bank)
        result['year'] = year
        path = args.local_dir/f'predictions_{year}.npz'
        with path.open('xb') as stream:
            np.savez_compressed(stream, target=panel.y[split[2]], dates=panel.dates[split[2]].strftime('%Y-%m-%d').to_numpy(dtype=str),
                                industries=np.array(panel.names), **predictions)
        result['local_predictions'] = {'filename': path.name, 'sha256': sha256(path)}
        save_json(args.output_dir/f'fold_{year}.json', result)
        folds.append(result)
        # Completion log does not drive any selection; all prescribed folds run.
        print(f'Completed {year}: {result["runtime"]["fold_seconds"]:.1f}s, {len(predictions)} forecasts', flush=True)
    save_json(args.output_dir/'summary.json', {'status': manifest['status'], 'protocol': PROTOCOL,
              'seconds': time.monotonic()-started, 'folds': len(folds), **summarize(folds)})
    print(f'Completed complete benchmark in {time.monotonic()-started:.1f}s', flush=True)


if __name__ == '__main__':
    main()
