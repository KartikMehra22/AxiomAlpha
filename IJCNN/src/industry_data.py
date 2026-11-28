"""Inspect a frozen French daily industry-return snapshot through a development cutoff."""
from __future__ import annotations

import argparse
import csv
from datetime import date
import hashlib
import io
import json
from pathlib import Path
import re
import zipfile

import numpy as np
import pandas as pd

SECTION = 'Average Value Weighted Returns -- Daily'
MISSING = {-99.99, -999.0}
MAX_DEVELOPMENT_DATE = date(2018, 12, 31)


def load_development(path: Path, start: date, end: date) -> pd.DataFrame:
    """Read only selected value-weighted daily observations, converting percent to decimal."""
    if start > end or end > MAX_DEVELOPMENT_DATE:
        raise ValueError('Invalid dates or development cutoff after 2018-12-31')
    with zipfile.ZipFile(path) as archive:
        members = [name for name in archive.namelist() if name.lower().endswith('.csv')]
        if len(members) != 1:
            raise ValueError('Expected exactly one CSV in source archive')
        with archive.open(members[0]) as source:
            lines = io.TextIOWrapper(source, encoding='utf-8-sig', newline='')
            for line in lines:
                if line.strip() == SECTION:
                    break
            else:
                raise ValueError('Value-weighted daily section not found')
            header = next(csv.reader([next(lines)]))
            names = [x.strip() for x in header[1:]]
            if len(names) != 30 or len(set(names)) != 30 or not all(names):
                raise ValueError('Expected 30 unique industry columns')
            records = []
            for row in csv.reader(lines):
                if not row or not re.fullmatch(r'\d{8}', row[0].strip()):
                    break
                day = date.fromisoformat(f'{row[0][:4]}-{row[0][4:6]}-{row[0][6:8]}')
                if day > end:
                    break
                if day < start:
                    continue
                if len(row) != 31:
                    raise ValueError(f'Unexpected number of fields on {day}')
                values = [float(x.strip()) for x in row[1:]]
                records.append([day] + [np.nan if x in MISSING else x / 100 for x in values])
    if not records:
        raise ValueError('No observations in requested interval')
    frame = pd.DataFrame(records, columns=['date', *names]).set_index('date')
    frame.index = pd.to_datetime(frame.index)
    if not frame.index.is_monotonic_increasing or frame.index.has_duplicates:
        raise ValueError('Dates must be sorted and unique')
    if not np.isfinite(frame.to_numpy()[~np.isnan(frame.to_numpy())]).all():
        raise ValueError('Non-finite return')
    return frame


def report(path: Path, start: date, end: date) -> dict:
    frame = load_development(path, start, end)
    return {'source_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'section': SECTION, 'source_units': 'percent', 'parsed_units': 'decimal simple return',
            'requested_start': start.isoformat(), 'requested_end': end.isoformat(),
            'observed_start': str(frame.index.min().date()), 'observed_end': str(frame.index.max().date()),
            'rows': len(frame), 'industry_count': len(frame.columns),
            'missing_cells': int(frame.isna().sum().sum()),
            'rows_with_missing': int(frame.isna().any(axis=1).sum()),
            'returns_at_or_below_minus_100_percent': int((frame <= -1).sum().sum()),
            'note': 'Development inventory only; no forecasts, holdout evaluation, or point-in-time vintage claim.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--start', type=date.fromisoformat, default=date(1990, 1, 1))
    parser.add_argument('--end', type=date.fromisoformat, default=MAX_DEVELOPMENT_DATE)
    args = parser.parse_args()
    print(json.dumps(report(args.archive, args.start, args.end), indent=2))
