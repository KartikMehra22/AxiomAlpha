import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / 'src'))
from graph_paired_sensitivity import analyze


def example():
    rows = [{'date': f'2000-01-0{i}', 'target': 1., 'ridge_correlation': 1.2,
             'graph_seed_17': 1., 'no_graph_seed_17': 2., 'relabeled_graph_seed_17': 1.5}
            for i in range(1, 5)]
    return {'status':'exploratory_development_only', 'protocol':'GRAPH_CONTROL_PROTOCOL_2026-12-04.md',
            'seeds':[17], 'folds':[{'year':2000, 'predictions':rows}]}


def test_paired_difference_sign_and_blocks():
    result = analyze(example(), reps=20)[0]['comparisons']
    assert result['graph_seed_17_minus_no_graph_seed_17']['20']['point'] == pytest.approx(-1.)
    assert result['graph_seed_17_minus_ridge_correlation']['40']['interval_95'] == pytest.approx([-.2, -.2])


def test_reject_out_of_order_or_untrusted_source():
    value = example(); value['folds'][0]['predictions'].reverse()
    with pytest.raises(ValueError, match='ordered'):
        analyze(value, reps=2)
    value = example(); value['status'] = 'final'
    with pytest.raises(ValueError, match='exploratory'):
        analyze(value, reps=2)
