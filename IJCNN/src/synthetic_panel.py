"""Known-mechanism panel diagnostics; structural oracles are never market evidence."""
from __future__ import annotations

import argparse
from pathlib import Path
import platform
import time

import numpy as np
import pandas as pd
import torch

from industry_panel import (HORIZON, PROTOCOL, check_split, graph_bank, make_panel, normalize,
                            run_panel_fold, save_json, sha256)


def pair_graph(nodes=12, shifted=False):
    if nodes % 2:
        raise ValueError('Even node count required')
    graph = np.zeros((nodes, nodes))
    order = np.roll(np.arange(nodes), 1 if shifted else 0)
    for a, b in order.reshape(-1, 2):
        graph[a, b] = graph[b, a] = 1
    return graph


def expected_variation(state, transition, intercept, horizon=HORIZON):
    """Exact conditional expectation for a fixed linear positive-variance recursion."""
    total = np.zeros_like(state)
    for _ in range(horizon):
        state = intercept + transition @ state
        total += state
    return total/horizon


def generate(mechanism, coupling, noise, seed, observations=2400, nodes=12, burn=400):
    if mechanism not in ('independent', 'common', 'stable', 'changing') or noise not in ('signed', 'gaussian'):
        raise ValueError('Unknown synthetic mechanism or observation noise')
    if not 0 <= coupling < .95:
        raise ValueError('Stable nonnegative coupling required')
    rng = np.random.default_rng(seed)
    graph = pair_graph(nodes)
    other = pair_graph(nodes, shifted=True)
    v = np.full(nodes, .0001)
    common_v = .0001
    intercept = .05*.0001
    returns, markets, states, oracles, matrices = [], [], [], [], []
    switch = int(observations*.6)
    for step in range(-burn, observations):
        current = other if mechanism == 'changing' and step >= switch else graph
        amount = coupling if mechanism in ('stable', 'changing') else 0
        transition = (.95-amount)*np.eye(nodes)+amount*current
        v = (intercept+transition @ v)*np.exp(.3*rng.standard_normal(nodes)-.045)
        common_v = (intercept+.95*common_v)*np.exp(.3*rng.standard_normal()-.045)
        eps = rng.choice([-1., 1.], size=nodes) if noise == 'signed' else rng.standard_normal(nodes)
        ceps = rng.choice([-1., 1.]) if noise == 'signed' else rng.standard_normal()
        if mechanism == 'common':
            r = np.sqrt(.6*common_v)*ceps+np.sqrt(.4*v)*eps
            m = np.sqrt(common_v)*ceps
        else:
            r = np.sqrt(v)*eps
            m = r.mean()
        if step >= 0:
            returns.append(r); markets.append(m); states.append(v.copy()); matrices.append(current.copy())
            if mechanism != 'changing':
                expectation = expected_variation(v, transition, intercept)
                if mechanism == 'common':
                    cv = expected_variation(np.array([common_v]), np.array([[.95]]), intercept)[0]
                    expectation = .4*expectation+.6*cv
                oracles.append(expectation)
    dates = pd.bdate_range('1990-01-01', periods=observations)
    panel = make_panel(pd.DataFrame(np.expm1(returns), index=dates, columns=[f'n{i}' for i in range(nodes)]),
                       pd.Series(np.expm1(markets), index=dates))
    oracle = np.array(oracles)[panel.positions] if oracles else None
    return panel, np.array(matrices)[panel.positions], oracle


def split_synthetic(panel, observations=2400):
    first, second = int(observations*.6), int(observations*.8)
    pos = panel.positions
    train = np.flatnonzero(pos+HORIZON < first)
    val = np.flatnonzero((pos >= first) & (pos+HORIZON < second))
    test = np.flatnonzero(pos >= second)
    check_split(panel, train, val, test)
    return train, val, test


def run_setting(mechanism, coupling, noise, seed, max_epochs=80):
    panel, true_graphs, oracle = generate(mechanism, coupling, noise, seed)
    bank, _ = graph_bank(panel, nulls=False)
    # Drop residual condition: diagnostic compares known structure, wrong structure, and estimated correlation.
    bank = {'rolling': bank['rolling']}
    bank['known'] = np.array([normalize(g) for g in true_graphs])
    permutation = np.random.default_rng(907).permutation(len(panel.names))
    bank['wrong'] = bank['known'][:, permutation][:, :, permutation]
    split = split_synthetic(panel)
    result, predictions = run_panel_fold(panel, split, bank, seeds=(17, 31), max_epochs=max_epochs, fixed=False)
    result['setting'] = {'mechanism': mechanism, 'coupling': coupling, 'noise': noise, 'generator_seed': seed}
    if oracle is not None:
        from industry_panel import losses
        result['oracle_latent_state_qlike'] = float(losses(panel.y[split[2]], oracle[split[2]])['qlike'].mean())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    root = Path(__file__).resolve().parents[1]
    save_json(args.output_dir/'manifest.json', {'status': 'synthetic_mechanism_diagnostics', 'protocol': PROTOCOL,
              'protocol_sha256': sha256(root/'protocol'/PROTOCOL),
              'code_sha256': {p.name: sha256(p) for p in (Path(__file__), root/'src'/'industry_panel.py')},
              'runtime': {'python': platform.python_version(), 'numpy': np.__version__, 'torch': torch.__version__},
              'evaluation_generator_seeds': [101, 211], 'neural_seeds': [17, 31]})
    started = time.monotonic()
    settings = []
    for mechanism in ('independent', 'common', 'stable', 'changing'):
        for coupling in (.15, .35):
            for noise in ('signed', 'gaussian'):
                for seed in (101, 211):
                    result = run_setting(mechanism, coupling, noise, seed)
                    name = f'{mechanism}_{coupling}_{noise}_{seed}.json'
                    save_json(args.output_dir/name, result)
                    settings.append({'file': name, 'setting': result['setting'], 'metrics': result['metrics'],
                                     'oracle_latent_state_qlike': result.get('oracle_latent_state_qlike')})
                    print(f'Completed synthetic {name}: {result["runtime"]["fold_seconds"]:.1f}s', flush=True)
    save_json(args.output_dir/'summary.json', {'status': 'synthetic_mechanism_diagnostics', 'settings': settings,
              'seconds': time.monotonic()-started,
              'note': 'Null coupling settings intentionally duplicate the same null DGP for paired contrasts; not independent replications.'})


if __name__ == '__main__':
    main()
