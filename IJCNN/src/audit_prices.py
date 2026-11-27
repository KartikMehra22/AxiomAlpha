"""Read-only audit of the research price snapshot; emit a JSON report to stdout."""
from __future__ import annotations

import argparse
import csv
from datetime import date
import hashlib
import json
import math
from pathlib import Path


def audit(path: Path) -> dict:
    content = path.read_bytes()
    rows = list(csv.reader(content.decode('utf-8-sig').splitlines()))
    if len(rows) < 2 or not rows[0] or rows[0][0] != 'Date':
        raise ValueError('Expected a Date column and at least one data row')
    header = rows[0]
    if len(header) < 3 or len(set(header)) != len(header) or any(not c.strip() for c in header):
        raise ValueError('Expected unique, nonempty column names and at least two assets')
    dates = []
    previous = None
    invalid = missing = 0
    extreme_returns = []
    for line, row in enumerate(rows[1:], start=2):
        if len(row) != len(header):
            raise ValueError(f'Wrong number of columns at line {line}')
        try:
            day = date.fromisoformat(row[0])
        except ValueError as exc:
            raise ValueError(f'Invalid date at line {line}') from exc
        dates.append(day)
        values = []
        for value in row[1:]:
            if not value.strip():
                missing += 1
                values.append(None)
                continue
            try:
                number = float(value)
            except ValueError:
                number = float('nan')
            if not math.isfinite(number) or number <= 0:
                invalid += 1
                values.append(None)
            else:
                values.append(number)
        if previous is not None:
            for symbol, current, prior in zip(header[1:], values, previous):
                if current is not None and prior is not None:
                    change = current / prior - 1
                    if abs(change) >= 0.5:
                        extreme_returns.append({'date': day.isoformat(), 'asset': symbol, 'simple_return': round(change, 6)})
        previous = values
    intervals = [(dates[i] - dates[i-1]).days for i in range(1, len(dates))]
    return {
        'source': str(path.resolve()), 'sha256': hashlib.sha256(content).hexdigest(),
        'rows': len(dates), 'assets': header[1:], 'first_date': min(dates).isoformat(),
        'last_date': max(dates).isoformat(), 'duplicate_dates': len(dates) - len(set(dates)),
        'strictly_increasing_dates': all(n > 0 for n in intervals),
        'missing_price_cells': missing, 'invalid_or_nonpositive_price_cells': invalid,
        'calendar_gaps_over_four_days': [{'after': dates[i-1].isoformat(), 'before': dates[i].isoformat(), 'days': intervals[i-1]} for i in range(1, len(dates)) if intervals[i-1] > 4],
        'absolute_simple_returns_at_least_50_percent': extreme_returns,
        'interpretation': ['Calendar gaps and large returns are flags, not proof of errors.', 'Price values and checksums cannot establish point-in-time availability, corporate-action adjustments, universe membership, licensing, or original acquisition history.']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prices', type=Path)
    print(json.dumps(audit(parser.parse_args().prices), indent=2))
