"""Development-only Quantiacs membership screen; never writes data or credentials.

Run in an authorized Quantiacs environment with qnt, numpy, and pandas installed.
Provider's use and publication restrictions still apply to generated output.
"""
import argparse
import json
import numpy as np
import qnt.data as qndata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start', default='2001-01-01')
    parser.add_argument('--end', default='2018-12-31')
    args = parser.parse_args()
    if args.start < '2001-01-01' or args.end > '2018-12-31' or args.start > args.end:
        parser.error('Audit interval must be within 2001-01-01 to 2018-12-31')
    data = qndata.stocks.load_ndx_data(min_date=args.start, max_date=args.end,
                                       dims=('time', 'field', 'asset'))
    flags, close, volume = (data.sel(field=f) for f in ('is_liquid', 'close', 'vol'))
    eligible = flags == 1
    daily = eligible.sum('asset').to_pandas()
    report = {
        'interval_requested': [args.start, args.end],
        'dimensions': dict(data.sizes),
        'fields': list(map(str, data.field.values)),
        'first_date': str(data.time.values.min()),
        'last_date': str(data.time.values.max()),
        'flagged_asset_days': int(eligible.sum()),
        'flagged_missing_close': int((eligible & ~np.isfinite(close)).sum()),
        'flagged_nonpositive_close': int((eligible & np.isfinite(close) & (close <= 0)).sum()),
        'flagged_missing_volume': int((eligible & ~np.isfinite(volume)).sum()),
        'flagged_zero_volume': int((eligible & (volume == 0)).sum()),
        'flag_counts': {'zero': int((flags == 0).sum()), 'one': int(eligible.sum()),
                        'missing': int((~np.isfinite(flags)).sum())},
        'yearly_flagged_counts': {
            str(year): {'days': len(g), 'min': int(g.min()),
                        'median': float(g.median()), 'max': int(g.max())}
            for year, g in daily.groupby(daily.index.year)
        },
        'scope': 'structural audit only; flag semantics and rights not verified',
    }
    if 'NAS:TSLA' in data.asset.values and '2010-12-17' in daily.index.strftime('%Y-%m-%d'):
        report['tesla_flag_2010_12_17'] = float(flags.sel(time='2010-12-17', asset='NAS:TSLA'))
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
