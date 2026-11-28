import importlib.util
from datetime import date
from pathlib import Path
import zipfile

import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location('industry_data', Path(__file__).parents[1] / 'src' / 'industry_data.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def archive(tmp_path):
    path = tmp_path / 'data.zip'
    header = ',' + ','.join(f'S{i}' for i in range(30))
    row = lambda day, first: day + ',' + ','.join([first] + ['1.0'] * 29)
    content = '\n'.join([module.SECTION, header, row('20181228', '-99.99'), row('20181231', '2.0'), row('20190102', '9000'), '', 'Average Equal Weighted Returns -- Daily', header, row('20181231', '88')])
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr('data.csv', content)
    return path


def test_percent_missing_section_and_cutoff(tmp_path):
    data = module.load_development(archive(tmp_path), date(2018, 1, 1), date(2018, 12, 31))
    assert len(data) == 2
    assert pd.isna(data.iloc[0, 0])
    assert data.iloc[1, 0] == .02
    assert data.iloc[1, 1] == .01


def test_future_dates_blocked(tmp_path):
    with pytest.raises(ValueError, match='cutoff'):
        module.load_development(archive(tmp_path), date(2018, 1, 1), date(2019, 1, 1))
