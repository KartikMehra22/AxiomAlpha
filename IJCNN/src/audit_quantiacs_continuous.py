"""Private development-only SPX sample coverage screen, not a final evaluation.

Use an authorized local Quantiacs environment and protect generated output.
"""
import json

import numpy as np


def main():
    import qnt.data as q
    listing = q.stocks.load_spx_list(min_date='2014-01-01', max_date='2018-12-31')
    ids = [a['id'] for a in listing]
    sample = (sorted(x for x in ids if x.startswith('NAS:'))[:30]
              + sorted(x for x in ids if x.startswith('NYS:'))[:30])
    d = q.stocks.load_spx_data(assets=sample, min_date='2014-01-01',
                               max_date='2018-12-31', dims=('time', 'field', 'asset'))
    result = []
    for year in range(2014, 2019):
        y = d.sel(time=str(year))
        close, flags = (y.sel(field=field) for field in ('close', 'is_liquid'))
        eligible, finite = flags == 1, np.isfinite(close)
        daily = eligible.sum('asset').to_pandas()
        prices = finite.to_pandas()
        gaps = [int((prices.iloc[i-1] & prices.iloc[i+1] & ~prices.iloc[i]).sum())
                for i in range(1, len(prices)-1)]
        result.append({'year': year, 'returned_sessions': y.sizes['time'],
                       'asset_coordinates': y.sizes['asset'],
                       'flagged_asset_days': int(eligible.sum()),
                       'flagged_missing_close': int((eligible & ~finite).sum()),
                       'flagged_nonpositive_close': int((eligible & finite & (close <= 0)).sum()),
                       'flagged_daily_min': int(daily.min()),
                       'flagged_daily_median': float(daily.median()),
                       'flagged_daily_max': int(daily.max()),
                       'isolated_missing': sum(gaps),
                       'sessions_with_isolated_missing': sum(g > 0 for g in gaps)})
    print(json.dumps({'sample_method': 'first 30 NAS and 30 NYS IDs from 2014–2018 provider list; nonrandom',
                      'data': result,
                      'limitations': 'not a full universe, membership oracle, calendar audit or independent test'},
                     indent=2))


if __name__ == '__main__':
    main()
