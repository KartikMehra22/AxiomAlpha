import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location('audit_prices', Path(__file__).parents[1] / 'src' / 'audit_prices.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_audit_flags_data_quality_and_large_return(tmp_path):
    path = tmp_path / 'prices.csv'
    path.write_text('Date,A,B\n2020-01-01,100,100\n2020-01-02,151,\n2020-01-02,0,nan\n')
    result = module.audit(path)
    assert result['duplicate_dates'] == 1
    assert not result['strictly_increasing_dates']
    assert result['missing_price_cells'] == 1
    assert result['invalid_or_nonpositive_price_cells'] == 2
    assert result['absolute_simple_returns_at_least_50_percent'][0]['asset'] == 'A'


def test_audit_rejects_duplicate_symbols(tmp_path):
    path = tmp_path / 'prices.csv'
    path.write_text('Date,A,A\n2020-01-01,1,2\n')
    with pytest.raises(ValueError, match='unique'):
        module.audit(path)
