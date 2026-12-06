"""Screen provider SPX lists in bounded batches; report aggregates only.

Set API_KEY before starting; do not publish reports until provider terms permit it.
Selection is the provider's returned historical asset list, not proven membership.
"""
import argparse
import json
from datetime import date

import numpy as np


def count_batch(data, before, target, after):
    closes = data.sel(field='close')
    flags = data.sel(field='is_liquid')
    dates = {str(t)[:10] for t in data.time.values}
    if not {before, target, after} <= dates:
        raise ValueError('One or more explicit comparison dates missing in batch')
    ca, cb, cc = (closes.sel(time=x) for x in (before, target, after))
    fa, fb, fc = (flags.sel(time=x) for x in (before, target, after))
    neighbors = np.isfinite(ca) & np.isfinite(cc)
    missing = neighbors & ~np.isfinite(cb)
    flagged_neighbors = (fa == 1) & (fc == 1)
    stable_flagged = neighbors & flagged_neighbors
    out = {'returned_assets': int(data.sizes['asset']),
           'prices_on_both_neighbor_dates': int(neighbors.sum()),
           'missing_target_close': int(missing.sum()),
           'flagged_both_neighbors_with_prices': int(stable_flagged.sum()),
           'flagged_neighbors_missing_target_close': int((missing & flagged_neighbors).sum()),
           'flagged_both_neighbors_target_flag_missing': int((flagged_neighbors & ~np.isfinite(fb)).sum()),
           'target_flag_one': int((fb == 1).sum())}
    for prefix in ('NAS:', 'NYS:'):
        a = data.asset.astype(str).str.startswith(prefix)
        out[prefix] = {'neighbors_with_prices': int((neighbors & a).sum()),
                       'missing_target_close': int((missing & a).sum())}
    return out


def add_counts(left, right):
    for key, value in right.items():
        if isinstance(value, dict):
            add_counts(left.setdefault(key, {}), value)
        else:
            left[key] = left.get(key, 0) + value
    return left


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--before', required=True); p.add_argument('--target', required=True); p.add_argument('--after', required=True)
    p.add_argument('--batch-size', type=int, default=60)
    args = p.parse_args()
    dates = [date.fromisoformat(x) for x in (args.before, args.target, args.after)]
    if not (date(2006,1,1) <= dates[0] < dates[1] < dates[2] <= date(2018,12,31)):
        p.error('dates must be ordered within the 2006–2018 development interval')
    if not 1 <= args.batch_size <= 100:
        p.error('batch size must be 1–100')
    import qnt.data as q
    listing = q.stocks.load_spx_list(min_date=args.before, max_date=args.after)
    ids = sorted(set(str(x['id']) for x in listing))
    total, succeeded, failures = {}, 0, []
    for offset in range(0, len(ids), args.batch_size):
        block = ids[offset:offset+args.batch_size]
        try:
            data = q.stocks.load_spx_data(assets=block, min_date=args.before, max_date=args.after, dims=('time','field','asset'))
            add_counts(total, count_batch(data, args.before, args.target, args.after))
            succeeded += len(block)
        except Exception as exc:
            failures.append({'offset': offset, 'requested': len(block), 'error_type': type(exc).__name__})
        print('PROGRESS', args.target, min(offset + len(block),len(ids)), '/', len(ids), flush=True)
    print('FINAL_JSON', json.dumps({'requested_interval': [args.before,args.target,args.after],
          'listing_ids': len(ids), 'requested_in_successful_batches': succeeded, 'failed_batches': failures,
          'totals': total, 'limitations': 'provider list and flags unverified; returned ID aliases may overlap; neighboring trading sessions must be independently established'}), flush=True)


if __name__ == '__main__':
    main()
