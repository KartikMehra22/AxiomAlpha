"""Run separately specified training and variation-graph development diagnostics."""
from __future__ import annotations
import argparse
from datetime import date
import json
from pathlib import Path
import platform
import time

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch

from continuous_baselines import EXPECTED_HASH
from industry_data import load_development
from industry_panel import (SEEDS, annual_split, losses, make_panel, normalize, run_panel_fold,
                            save_json, sha256, summarize)
from market_target import FACTOR_HASH, load_market
from panel_training_audit import fit_audited
from synthetic_panel import generate, split_synthetic
from volatility_graphs import PROTOCOL, make_graphs


def audit_fold(panel, split, rolling, previous, previous_arrays):
    train, val, test = split
    all_indices = np.concatenate(split)
    n = len(panel.names)
    scaler = StandardScaler().fit(panel.x[train].reshape(-1, 9))
    x = scaler.transform(panel.x[all_indices].reshape(-1, 9)).reshape(len(all_indices), n, 9)
    inputs, names, seeds = [], [], []
    for name, graph in [('identity', np.eye(n)), ('rolling', rolling[all_indices])]:
        design = np.concatenate([x, np.matmul(graph, x[:, :, :4])], axis=-1).astype(np.float32)
        for seed in SEEDS:
            inputs.append(design); names.append(f'{name}_seed_{seed}'); seeds.append(seed)
    boundaries = np.cumsum([0, len(train), len(val), len(test)])
    local_split = tuple(np.arange(boundaries[i], boundaries[i+1]) for i in range(3))
    predictions, histories, runtimes, reproduction = {}, {}, {}, {}
    for setting, lr, epochs, initial in [('original', .01, 80, False), ('initial', .01, 80, True), ('slower', .001, 240, True)]:
        p, info, runtime = fit_audited(np.stack(inputs), panel.y[all_indices], panel.persistence[all_indices],
                                      local_split, seeds, max_epochs=epochs, learning_rate=lr, allow_initial=initial)
        runtimes[setting] = runtime
        for name, pred, detail in zip(names, p, info):
            if setting == 'original':
                np.testing.assert_allclose(pred, previous_arrays[name], rtol=2e-5, atol=1e-9)
                if detail['best_epoch'] != previous['training'][name]['best_epoch']:
                    raise ValueError('Original checkpoint not reproduced')
                reproduction[name] = float(np.max(np.abs(pred-previous_arrays[name])))
            predictions[f'{setting}_{name}'] = pred
            histories[f'{setting}_{name}'] = detail
        for condition in ('identity', 'rolling'):
            predictions[f'{setting}_{condition}_ensemble'] = np.mean([predictions[f'{setting}_{condition}_seed_{s}'] for s in SEEDS], axis=0)
    metrics, dates = score(panel.y[test], predictions)
    calibration = {part: float(np.mean(panel.y[idx]/panel.persistence[idx])) for part, idx in [('training', train), ('validation', val)]}
    return {'metrics': metrics, 'date_qlike': dates, 'training': histories, 'runtime': runtimes,
            'reproduction_max_absolute_errors': reproduction, 'target_to_persistence_mean_ratio': calibration,
            **split_metadata(panel, split)}, predictions


def score(y, predictions):
    metrics, date_losses = {}, {}
    for name, p in predictions.items():
        values = losses(y, p)
        metrics[name] = {key: float(value.mean()) for key, value in values.items()}
        if name.endswith('_ensemble'):
            date_losses[name] = values['qlike'].mean(1).tolist()
    return metrics, date_losses


def split_metadata(panel, split):
    train, val, test = split
    return {'train_n': len(train), 'validation_n': len(val), 'evaluation_n': len(test),
            'last_training_label': str(panel.label_ends[train[-1]].date()),
            'first_validation_origin': str(panel.dates[val[0]].date()),
            'last_validation_label': str(panel.label_ends[val[-1]].date()),
            'first_evaluation_origin': str(panel.dates[test[0]].date()),
            'dates': panel.dates[test].strftime('%Y-%m-%d').tolist()}


def store_predictions(directory, name, panel, test, result, predictions):
    path = directory/f'{name}.npz'
    with path.open('xb') as stream:
        np.savez_compressed(stream, target=panel.y[test], dates=panel.dates[test].strftime('%Y-%m-%d').to_numpy(dtype=str),
                            industries=np.array(panel.names), **predictions)
    result['local_predictions'] = {'filename': path.name, 'sha256': sha256(path)}


def primary_summary(folds):
    result = summarize(folds, bootstrap=False)
    # Reuse the fixed block scheme, relabeling only its input contrast explicitly.
    contrast = [{**f, 'date_qlike': {**f['date_qlike'], 'rolling_ensemble': f['date_qlike']['squared_ensemble']}} for f in folds]
    result['primary_squared_minus_identity'] = summarize(contrast)['primary_rolling_minus_identity']
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['synthetic', 'audit', 'real'])
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--local-dir', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.output_dir.exists() or args.local_dir.exists():
        raise FileExistsError('New output and local artifact directories required')
    if not args.local_dir.resolve().is_relative_to(root/'data'/'local_artifacts'):
        raise ValueError('Full forecasts must remain inside ignored local artifacts')
    args.output_dir.mkdir(parents=True); args.local_dir.mkdir(parents=True)
    torch.set_num_threads(1)
    source_names = ['run_volatility_followup.py', 'volatility_graphs.py', 'panel_training_audit.py', 'industry_panel.py',
                    'synthetic_panel.py', 'industry_data.py', 'market_target.py']
    manifest = {'status': 'post_hoc_development', 'mode': args.mode, 'protocol': PROTOCOL,
                'protocol_sha256': sha256(root/'protocol'/PROTOCOL),
                'source_sha256': {name: sha256(root/'src'/name) for name in source_names},
                'runtime': {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__, 'torch': torch.__version__}}
    started = time.monotonic()
    if args.mode != 'synthetic':
        industries = root/'data/raw/30_Industry_Portfolios_daily_CSV_2026-12-03.zip'
        factors = root/'data/raw/F-F_Research_Data_Factors_daily_CSV_2026-12-04.zip'
        if sha256(industries) != EXPECTED_HASH or sha256(factors) != FACTOR_HASH:
            raise ValueError('Input archive hash mismatch')
        manifest.update({'industry_sha256': EXPECTED_HASH, 'factor_sha256': FACTOR_HASH, 'seeds': list(SEEDS), 'years': list(range(2000, 2019))})
        save_json(args.output_dir/'manifest.json', manifest)
        panel = make_panel(load_development(industries, date(1990, 1, 1), date(2018, 12, 31)),
                           load_market(factors, date(1990, 1, 1), date(2018, 12, 31)))
        bank, diagnostics, _ = make_graphs(panel, controls=args.mode == 'real')
        save_json(args.output_dir/'graphs.json', diagnostics)
        folds = []
        for year in range(2000, 2019):
            split = annual_split(panel, year)
            if args.mode == 'audit':
                previous_path = root/f'results/industry_development/panel_benchmark_2026-12-06/fold_{year}.json'
                previous = json.loads(previous_path.read_text())
                archive = root/'data/local_artifacts/panel_benchmark_2026-12-06'/previous['local_predictions']['filename']
                if sha256(archive) != previous['local_predictions']['sha256']:
                    raise ValueError('Previous predictions changed')
                with np.load(archive, allow_pickle=False) as arrays:
                    result, predictions = audit_fold(panel, split, bank['rolling'], previous, arrays)
                result['previous_fold_sha256'] = sha256(previous_path)
            else:
                result, predictions = run_panel_fold(panel, split, bank, fixed=False)
            result['year'] = year
            store_predictions(args.local_dir, f'fold_{year}', panel, split[2], result, predictions)
            save_json(args.output_dir/f'fold_{year}.json', result)
            folds.append(result)
            print(f'Completed {args.mode} {year}', flush=True)
        summary = primary_summary(folds) if args.mode == 'real' else summarize(folds, bootstrap=False)
    else:
        manifest.update({'generator_seeds': [307, 401], 'seeds': [17, 31]})
        save_json(args.output_dir/'manifest.json', manifest)
        rows = []
        for mechanism in ('independent', 'common', 'stable', 'changing'):
            for coupling in ((.15,) if mechanism in ('independent', 'common') else (.15, .35)):
                for noise in ('signed', 'gaussian'):
                    for seed in (307, 401):
                        panel, truth, _ = generate(mechanism, coupling, noise, seed)
                        split = split_synthetic(panel)
                        bank, diagnostics, recovery = make_graphs(panel, truth=truth if mechanism in ('stable', 'changing') else None, evaluation=split[2])
                        bank['known'] = np.array([normalize(g) for g in truth])
                        permutation = np.random.default_rng(907).permutation(len(panel.names))
                        bank['wrong'] = bank['known'][:, permutation][:, :, permutation]
                        result, predictions = run_panel_fold(panel, split, bank, seeds=(17, 31), fixed=False)
                        result['setting'] = {'mechanism': mechanism, 'coupling': coupling, 'noise': noise, 'generator_seed': seed}
                        result['structural_recovery'] = recovery
                        result['graph_diagnostics'] = diagnostics
                        name = f'{mechanism}_{coupling}_{noise}_{seed}'
                        store_predictions(args.local_dir, name, panel, split[2], result, predictions)
                        save_json(args.output_dir/f'{name}.json', result)
                        rows.append({'file': name+'.json', 'setting': result['setting'], 'metrics': result['metrics'], 'structural_recovery': recovery})
                        print(f'Completed synthetic {name}', flush=True)
        summary = {'settings': rows}
    save_json(args.output_dir/'summary.json', {'status': 'post_hoc_development', 'mode': args.mode, 'seconds': time.monotonic()-started, **summary})
    print(f'Completed {args.mode} in {time.monotonic()-started:.1f}s', flush=True)


if __name__ == '__main__':
    main()
