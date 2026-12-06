import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / 'src'))
from strict_return_diagnostics import complete_rolling_volatility, strict_log_returns


def test_missing_session_cannot_be_bridged_and_roll_requires_complete_window():
    dates = pd.date_range('2013-12-19', periods=6, freq='B')
    # Omitted session is restored as missing, never forward-filled.
    prices = pd.DataFrame({'A':[10., 11., 12., 13., 14.]}, index=dates.delete(2))
    returns = strict_log_returns(prices, dates)
    assert returns.iloc[2:4, 0].isna().all()
    assert np.isfinite(returns.iloc[4:, 0]).all()
    volatility = complete_rolling_volatility(returns, 2)
    assert pd.isna(volatility.iloc[4, 0])
    assert np.isfinite(volatility.iloc[5, 0])


def test_nonpositive_missing_and_bad_calendar_are_rejected_or_missing():
    dates = pd.date_range('2018-01-01', periods=4)
    prices = pd.DataFrame({'A':[2., 0., np.inf, 4.]}, index=dates)
    assert strict_log_returns(prices, dates).isna().all().all()
    with pytest.raises(ValueError, match='unique'):
        strict_log_returns(prices, pd.DatetimeIndex([dates[0], dates[0]]))
    with pytest.raises(ValueError, match='outside'):
        strict_log_returns(prices, dates[:3])
    with pytest.raises(ValueError, match='window'):
        complete_rolling_volatility(prices, 1)
