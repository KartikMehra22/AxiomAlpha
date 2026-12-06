"""Post-hoc moving-block sensitivity on existing matched graph predictions."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from paired_uncertainty import paired_interval


def analyze(source, reps=1000):
    if source.get('status') != 'exploratory_development_only':
        raise ValueError('Expected exploratory development predictions')
    if source.get('protocol') not in {'GRAPH_CONTROL_PROTOCOL_2026-12-04.md', 'NONLINEAR_GRAPH_PROTOCOL_2026-12-04.md'}:
        raise ValueError('Unexpected graph protocol')
    result = []
    for fold in source['folds']:
        rows = fold['predictions']
        dates = [r['date'] for r in rows]
        if not dates or dates != sorted(dates) or len(dates) != len(set(dates)):
            raise ValueError('Prediction dates must be nonempty, ordered and unique')
        target = [p['target'] for p in rows]
        comparisons = {}
        for seed in source['seeds']:
            graph = [p[f'graph_seed_{seed}'] for p in rows]
            for name in ('no_graph', 'relabeled_graph', 'ridge_correlation'):
                key = name if name == 'ridge_correlation' else f'{name}_seed_{seed}'
                baseline = [p[key] for p in rows]
                comparisons[f'graph_seed_{seed}_minus_{key}'] = {
                    str(block): paired_interval(target, graph, baseline, block,
                                                repetitions=reps, seed=9300 + seed + block)
                    for block in (20, 40)}
        result.append({'year': fold['year'], 'n': len(rows), 'comparisons': comparisons})
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    raw = args.source.read_bytes()
    source = json.loads(raw)
    output = {'status': 'post_hoc_exploratory_fixed_predictions',
              'source_protocol': source.get('protocol'),
              'source_sha256': hashlib.sha256(raw).hexdigest(),
              'interpretation': 'Paired graph-minus-baseline MAE; negative favors graph. Not confirmatory or multiplicity-adjusted.',
              'folds': analyze(source)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as f:
        json.dump(output, f, indent=2, allow_nan=False)
        f.write('\n')
    print('Saved', len(output['folds']), 'folds to', args.output)


if __name__ == '__main__':
    main()
