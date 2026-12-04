import sys
from datetime import date
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / 'src'))
from market_target import load_market, make_dataset


def test_factor_conversion_and_development_cutoff(tmp_path):
    archive = tmp_path / 'factor.zip'
    with zipfile.ZipFile(archive, 'w') as z:
        z.writestr('factors.csv', 'source\n,Mkt-RF,SMB,HML,RF\n20181228,1.20,0,0,0.03\n20190102,5,0,0,0.01\n')
    market = load_market(archive, date(2018, 1, 1), date(2018, 12, 31))
    assert len(market) == 1
    assert np.isclose(market.iloc[0], .0123)
    with pytest.raises(ValueError, match='cutoff'):
        load_market(archive, date(2018, 1, 1), date(2019, 1, 1))


def test_market_target_alignment_and_mismatched_dates():
    rng = np.random.default_rng(8)
    dates = pd.bdate_range('2015-01-01', '2018-12-31')
    industries = pd.DataFrame(rng.normal(0, .01, (len(dates), 3)), index=dates)
    market = pd.Series(rng.normal(0, .01, len(dates)), index=dates)
    with pytest.raises(ValueError, match='dates'):
        make_dataset(industries, market.iloc[1:])
    dataset = make_dataset(industries, market)
    day = dataset.index[100]
    i = dates.get_loc(day)
    expected = np.sqrt((np.log1p(market.iloc[i+1:i+21]) ** 2).mean())
    assert np.isclose(dataset.loc[day, 'future_rms'], expected)
    assert dataset.loc[day, 'label_end'] == dates[i+20]
