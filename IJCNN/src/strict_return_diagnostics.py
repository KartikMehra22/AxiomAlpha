"""Causal missing-data diagnostics on a supplied, ordered price panel.

The caller must provide the complete expected session index. This module does not
fill prices, reconstruct historical universes, or make investment predictions.
"""
import numpy as np
import pandas as pd


def strict_log_returns(prices: pd.DataFrame, expected_sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """Return only consecutive-session log returns; missing values never bridge gaps."""
    expected = pd.DatetimeIndex(expected_sessions)
    actual = pd.DatetimeIndex(prices.index)
    if expected.has_duplicates or not expected.is_monotonic_increasing:
        raise ValueError('expected sessions must be unique and strictly increasing')
    if actual.has_duplicates or not actual.is_monotonic_increasing:
        raise ValueError('price dates must be unique and strictly increasing')
    if not actual.isin(expected).all():
        raise ValueError('price dates include dates outside expected sessions')
    frame = prices.reindex(expected).astype(float)
    valid = frame.where(np.isfinite(frame) & (frame > 0))
    return np.log(valid).diff()


def complete_rolling_volatility(returns: pd.DataFrame, window: int) -> pd.DataFrame:
    """Calculate sample volatility only when all returns in the trailing window exist."""
    if isinstance(window, bool) or not isinstance(window, int) or window < 2:
        raise ValueError('window must be an integer >= 2')
    return returns.rolling(window=window, min_periods=window).std(ddof=1)
