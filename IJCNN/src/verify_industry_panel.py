"""Independently recompute saved forecast metrics and verify benchmark provenance."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from industry_panel import PROTOCOL, SEEDS, save_json, sha256, summarize


def verify(report_dir, local_dir):
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((report_dir/'manifest.json').read_text())
    if manifest['protocol'] != PROTOCOL or manifest['protocol_sha256'] != sha256(root/'protocol'/PROTOCOL):
        raise ValueError('Protocol changed since run')
    for name, digest in manifest['code_sha256'].items():
        if sha256(root/'src'/name) != digest:
            raise ValueError(f'Code changed since run: {name}')
    folds, worst_error = [], 0.
    for year in range(2000, 2019):
        result = json.loads((report_dir/f'fold_{year}.json').read_text())
        path = local_dir/result['local_predictions']['filename']
        if sha256(path) != result['local_predictions']['sha256']:
            raise ValueError('Prediction archive hash mismatch')
        if not (result['last_training_label'] < result['first_validation_origin'] and result['last_validation_label'] < result['first_evaluation_origin']):
            raise ValueError('Partition timing violation')
        with np.load(path, allow_pickle=False) as artifact:
            y = artifact['target']
            if artifact['dates'].tolist() != result['dates'] or y.shape != (result['evaluation_n'], 30):
                raise ValueError('Archive date or target dimensions mismatch')
            for name, expected in result['metrics'].items():
                p = artifact[name]
                ratio = y/p
                per_cell = ratio-np.log(ratio)-1
                actual = {'qlike': per_cell.mean(), 'mse': ((y-p)**2).mean(), 'rms_mae': np.abs(np.sqrt(y)-np.sqrt(p)).mean()}
                for metric in actual:
                    np.testing.assert_allclose(actual[metric], expected[metric], rtol=1e-10, atol=1e-14)
                    worst_error = max(worst_error, abs(actual[metric]-expected[metric]))
                if name in result['date_qlike']:
                    np.testing.assert_allclose(per_cell.mean(1), result['date_qlike'][name], rtol=1e-10, atol=1e-14)
                if name.endswith('_ensemble'):
                    base = name.removesuffix('_ensemble')
                    np.testing.assert_allclose(p, np.mean([artifact[f'{base}_seed_{s}'] for s in SEEDS], axis=0), rtol=1e-12)
        for info in result['training'].values():
            if info['best_epoch'] != int(np.argmin(info['validation_history']))+1:
                raise ValueError('Checkpoint not selected by minimum validation loss')
        folds.append(result)
    saved = json.loads((report_dir/'summary.json').read_text())
    recomputed = summarize(folds)
    if saved['primary_rolling_minus_identity'] != recomputed['primary_rolling_minus_identity']:
        raise ValueError('Primary paired summary mismatch')
    for name, value in recomputed['equal_fold_metrics'].items():
        for metric, number in value.items():
            np.testing.assert_allclose(number, saved['equal_fold_metrics'][name][metric], rtol=1e-12)
    return {'status': 'verified', 'folds': len(folds), 'forecast_variants_per_fold': len(folds[0]['metrics']),
            'neural_fits': sum(len(f['training']) for f in folds),
            'evaluation_dates': sum(f['evaluation_n'] for f in folds),
            'largest_absolute_metric_recomputation_error': worst_error,
            'checks': ['protocol and code hashes', 'all prediction archive hashes', 'date and industry dimensions',
                       'matured partition labels', 'all forecast metrics and date losses', 'all seed ensembles',
                       'all validation checkpoints', 'primary bootstrap summary'],
            'scope': 'Artifact and implementation consistency; not independent scientific validation.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report_dir', type=Path)
    parser.add_argument('local_dir', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.report_dir, args.local_dir)
    save_json(args.output, result)
    print(json.dumps(result, indent=2))
