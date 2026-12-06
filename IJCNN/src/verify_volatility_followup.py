"""Recompute each post-hoc forecast score and verify hashes and selection boundaries."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from industry_panel import save_json, sha256
from run_volatility_followup import primary_summary


def verify(report_dir, local_dir):
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((report_dir/'manifest.json').read_text())
    if sha256(root/'protocol'/manifest['protocol']) != manifest['protocol_sha256']:
        raise ValueError('Protocol hash mismatch')
    for name, expected in manifest['source_sha256'].items():
        if sha256(root/'src'/name) != expected:
            raise ValueError(f'Source hash mismatch: {name}')
    summary = json.loads((report_dir/'summary.json').read_text())
    paths = ([report_dir/row['file'] for row in summary['settings']] if manifest['mode'] == 'synthetic'
             else [report_dir/f'fold_{year}.json' for year in range(2000, 2019)])
    if len(paths) != (24 if manifest['mode'] == 'synthetic' else 19):
        raise ValueError('Incomplete experiment matrix')
    count, maximum_error, rows = 0, 0., []
    for path in paths:
        row = json.loads(path.read_text())
        if not (row['last_training_label'] < row['first_validation_origin'] and row['last_validation_label'] < row['first_evaluation_origin']):
            raise ValueError('Label overlap across selection partitions')
        artifact = local_dir/row['local_predictions']['filename']
        if sha256(artifact) != row['local_predictions']['sha256']:
            raise ValueError('Forecast archive hash mismatch')
        with np.load(artifact, allow_pickle=False) as arrays:
            target = arrays['target']
            if arrays['dates'].tolist() != row['dates']:
                raise ValueError('Forecast dates mismatch')
            for name, metrics in row['metrics'].items():
                prediction = arrays[name]
                if prediction.shape != target.shape or not np.isfinite(prediction).all() or (prediction <= 0).any():
                    raise ValueError('Invalid forecast dimensions or values')
                ratio = target/prediction
                q = ratio-np.log(ratio)-1
                actual = {'qlike': q.mean(), 'mse': np.mean((target-prediction)**2), 'rms_mae': np.mean(np.abs(np.sqrt(target)-np.sqrt(prediction)))}
                for metric, value in actual.items():
                    np.testing.assert_allclose(value, metrics[metric], rtol=1e-10, atol=1e-14)
                    maximum_error = max(maximum_error, abs(value-metrics[metric]))
                if name in row['date_qlike']:
                    np.testing.assert_allclose(q.mean(1), row['date_qlike'][name], rtol=1e-10, atol=1e-14)
                if name.endswith('_ensemble'):
                    base = name.removesuffix('_ensemble')
                    np.testing.assert_allclose(prediction, np.mean([arrays[f'{base}_seed_{s}'] for s in manifest['seeds']], axis=0), rtol=1e-12)
        for info in row['training'].values():
            history = info['validation_history']
            if 'initial_eligible' in info:
                expected = int(np.argmin(history)) if info['initial_eligible'] else int(np.argmin(history[1:]))+1
                if len(info['training_history']) != len(history):
                    raise ValueError('Missing training diagnostics')
            else:
                expected = int(np.argmin(history))+1
            if info['best_epoch'] != expected:
                raise ValueError('Checkpoint selection mismatch')
        count += len(row['training'])
        rows.append(row)
    if manifest['mode'] == 'real':
        recomputed = primary_summary(rows)
        if recomputed['primary_squared_minus_identity'] != summary['primary_squared_minus_identity']:
            raise ValueError('Primary comparison mismatch')
    if manifest['mode'] != 'synthetic':
        for name, metrics in summary['equal_fold_metrics'].items():
            for metric, number in metrics.items():
                np.testing.assert_allclose(number, np.mean([r['metrics'][name][metric] for r in rows]), rtol=1e-12)
    return {'status': 'verified', 'mode': manifest['mode'], 'settings_or_folds': len(rows), 'neural_fits': count,
            'maximum_absolute_metric_error': maximum_error,
            'checks': ['protocol and source hashes', 'all forecast archive hashes', 'all forecast metrics and date losses',
                       'all neural ensembles', 'checkpoint selection', 'matured labels', 'complete matrix'],
            'scope': 'Numerical and artifact consistency, not independent scientific confirmation.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report_dir', type=Path)
    parser.add_argument('local_dir', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.report_dir, args.local_dir)
    save_json(args.output, result)
    print(json.dumps(result, indent=2))
