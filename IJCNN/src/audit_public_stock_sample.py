"""Read-only, cutoff-limited structural audit of the FINSABER price CSV."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

EXPECTED_COLUMNS = ['date', 'open', 'high', 'low', 'close', 'adjusted_close', 'volume', 'symbol']
MAX_DATE = '2018-12-31'
PRICE_COLUMNS = ['open', 'high', 'low', 'close', 'adjusted_close']


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def audit(path: Path, start='2000-01-01', end=MAX_DATE, chunksize=100_000) -> dict:
    if not (start <= end <= MAX_DATE):
        raise ValueError('Development cutoff after 2018-12-31 or invalid range')
    counts = {'rows': 0, 'missing_symbol': 0, 'missing_volume': 0,
              'negative_volume': 0, 'zero_volume': 0, 'zero_volume_flat_ohlc': 0,
              'ohlc_inconsistent': 0}
    for col in PRICE_COLUMNS:
        counts[f'{col}_missing_or_nonfinite'] = 0
        counts[f'{col}_nonpositive'] = 0
    symbols, zero_volume_symbols, keys, year_counts = set(), set(), [], {}
    zero_volume_years = {}
    first, last = None, None
    for chunk in pd.read_csv(path, dtype={'date': str, 'symbol': str}, chunksize=chunksize):
        if chunk.columns.tolist() != EXPECTED_COLUMNS:
            raise ValueError('Unexpected CSV schema')
        if chunk['date'].isna().any() or not chunk['date'].str.fullmatch(r'\d{4}-\d{2}-\d{2}').all():
            raise ValueError('Missing or non-ISO date')
        chunk = chunk.loc[chunk.date.between(start, end)].copy()
        if chunk.empty:
            continue
        pd.to_datetime(chunk.date, format='%Y-%m-%d', errors='raise')
        counts['rows'] += len(chunk)
        counts['missing_symbol'] += int((chunk.symbol.isna() | chunk.symbol.fillna('').str.strip().eq('')).sum())
        symbols.update(chunk.symbol.dropna().tolist())
        keys.append(pd.util.hash_pandas_object(chunk[['date', 'symbol']], index=False).to_numpy())
        for year, n in chunk.date.str.slice(0, 4).value_counts().items():
            year_counts[year] = year_counts.get(year, 0) + int(n)
        first = min(first, chunk.date.min()) if first else chunk.date.min()
        last = max(last, chunk.date.max()) if last else chunk.date.max()
        numeric_prices = {}
        for col in PRICE_COLUMNS:
            values = pd.to_numeric(chunk[col], errors='coerce').to_numpy(dtype=float)
            numeric_prices[col] = values
            counts[f'{col}_missing_or_nonfinite'] += int((~np.isfinite(values)).sum())
            counts[f'{col}_nonpositive'] += int((np.isfinite(values) & (values <= 0)).sum())
        volume = pd.to_numeric(chunk.volume, errors='coerce').to_numpy(dtype=float)
        counts['missing_volume'] += int((~np.isfinite(volume)).sum())
        counts['negative_volume'] += int((np.isfinite(volume) & (volume < 0)).sum())
        counts['zero_volume'] += int((np.isfinite(volume) & (volume == 0)).sum())
        zero = np.isfinite(volume) & (volume == 0)
        zero_volume_symbols.update(chunk.loc[zero, 'symbol'].dropna().tolist())
        for year, n in chunk.loc[zero, 'date'].str.slice(0, 4).value_counts().items():
            zero_volume_years[year] = zero_volume_years.get(year, 0) + int(n)
        o, h, l, c = (numeric_prices[name] for name in ('open', 'high', 'low', 'close'))
        counts['zero_volume_flat_ohlc'] += int((zero & (o == h) & (h == l) & (l == c)).sum())
        counts['ohlc_inconsistent'] += int(((h < np.maximum(o, c)) | (l > np.minimum(o, c)) | (h < l)).sum())
    if not keys:
        raise ValueError('No development observations')
    all_keys = np.concatenate(keys)
    # Hash collisions are extremely unlikely; verify exact keys before treating any flag as an error.
    counts['duplicate_key_hash_flags'] = int(len(all_keys) - len(np.unique(all_keys)))
    return {'status': 'structural_screen_only_not_validated', 'source_sha256': sha256(path),
            'development_start': start, 'development_end': end, 'first_observed_date': first,
            'last_observed_date': last, 'unique_symbol_labels': len(symbols),
            'symbols_with_zero_volume': len(zero_volume_symbols),
            'zero_volume_year_counts': dict(sorted(zero_volume_years.items())),
            'year_row_counts': dict(sorted(year_counts.items())), 'checks': counts,
            'limitations': ['Ticker labels are not stable security identifiers.',
                            'No constituent membership, delisting settlement, provider rights, adjustments or point-in-time vintages are verified.',
                            'Rows outside the development interval are excluded before analysis.']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.csv)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write('\n')
    print(f"Saved {result['checks']['rows']} development rows to {args.output}")
