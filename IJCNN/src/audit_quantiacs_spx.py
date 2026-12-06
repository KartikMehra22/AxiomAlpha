"""Bounded S&P 500 membership diagnostic for an authorized Quantiacs environment.

Run from a private notebook or terminal; do not redistribute output without checking
provider terms. The screen cannot establish membership or security completeness.
"""
import argparse
import json
from datetime import date

import numpy as np

START = date(2006, 1, 1)
END = date(2018, 12, 31)
# S&P DJI: changes applied after 2013-12-20 close, so compare the next session.
EVENTS = [
    {'symbol': 'FB', 'alternatives': ['META'], 'before': '2013-12-20', 'after': '2013-12-23', 'expected': [0, 1]},
    {'symbol': 'TER', 'alternatives': [], 'before': '2013-12-20', 'after': '2013-12-23', 'expected': [1, 0]},
    {'symbol': 'MHK', 'alternatives': [], 'before': '2013-12-20', 'after': '2013-12-23', 'expected': [0, 1]},
    {'symbol': 'ANF', 'alternatives': [], 'before': '2013-12-20', 'after': '2013-12-23', 'expected': [1, 0]},
]


def valid_interval(start, end):
    start, end = date.fromisoformat(start), date.fromisoformat(end)
    if not START <= start <= end <= END:
        raise ValueError('dates must be ordered and within 2006–2018 development period')
    return start, end


def event_check(flags, event):
    """Report ambiguous/missing identifiers, flags and dates instead of guessing."""
    ids = [str(i) for i in flags.asset.values]
    symbols = {event['symbol'], *event['alternatives']}
    candidates = [i for i in ids if i.split(':')[-1] in symbols]
    result = {'symbol': event['symbol'], 'before': event['before'],
              'after': event['after'], 'expected': event['expected'],
              'candidate_ids': candidates, 'status': 'unresolved'}
    if len(candidates) != 1:
        result['reason'] = 'no unique candidate identifier; historical mapping required'
        return result
    available = {str(t)[:10] for t in flags.time.values}
    if not {event['before'], event['after']} <= available:
        result['reason'] = 'comparison dates absent from requested data'
        return result
    values = [float(flags.sel(asset=candidates[0], time=day).item())
              for day in (event['before'], event['after'])]
    result['observed'] = [v if np.isfinite(v) else None for v in values]
    if any(v is None or v not in (0, 1) for v in result['observed']):
        result['reason'] = 'missing or nonbinary flag'
        return result
    result['status'] = 'matches' if result['observed'] == event['expected'] else 'mismatch'
    result['reason'] = 'provisional: identifier mapping and flag convention require verification'
    return result


def screen(data):
    flags = data.sel(field='is_liquid')
    close = data.sel(field='close')
    vol = data.sel(field='vol')
    flagged = flags == 1
    count = flagged.sum('asset').to_pandas()
    finite_flags = np.isfinite(flags)
    return {
        'dimensions': {k: int(v) for k, v in data.sizes.items()},
        'fields': list(map(str, data.field.values)),
        'range': [str(data.time.values.min())[:10], str(data.time.values.max())[:10]],
        'flag_values': {'zero': int((flags == 0).sum()), 'one': int(flagged.sum()),
                        'missing': int((~finite_flags).sum()),
                        'other_finite': int((finite_flags & (flags != 0) & (flags != 1)).sum())},
        'yearly_flagged': {str(y): {'days': len(g), 'min': int(g.min()),
                            'median': float(g.median()), 'max': int(g.max()),
                            'under_400': int((g < 400).sum())}
                           for y, g in count.groupby(count.index.year)},
        'flagged_missing_close': int((flagged & ~np.isfinite(close)).sum()),
        'flagged_nonpositive_close': int((flagged & np.isfinite(close) & (close <= 0)).sum()),
        'flagged_zero_volume': int((flagged & (vol == 0)).sum()),
        'flagged_missing_volume': int((flagged & ~np.isfinite(vol)).sum()),
        'events': [event_check(flags, event) for event in EVENTS],
        'interpretation': 'diagnostic only; neither membership completeness nor publication rights verified',
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start', default='2006-01-01')
    parser.add_argument('--end', default='2018-12-31')
    args = parser.parse_args()
    try:
        valid_interval(args.start, args.end)
    except ValueError as exc:
        parser.error(str(exc))
    import qnt.data as qndata
    data = qndata.stocks.load_spx_data(min_date=args.start, max_date=args.end,
                                      dims=('time', 'field', 'asset'))
    print(json.dumps(screen(data), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
