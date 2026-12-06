"""Screen a fixed non-random SPX sample for isolated missing 2013 closes.

Run privately in an authorized Quantiacs environment. Results and downloaded data
are subject to provider terms. This does not establish index membership.
"""
import json


def main():
    import qnt.data as qndata

    assets = qndata.stocks.load_spx_list(min_date='2013-01-01', max_date='2013-12-31')
    ids = [a['id'] for a in assets]
    selected = (sorted(x for x in ids if x.startswith('NAS:'))[:30]
                + sorted(x for x in ids if x.startswith('NYS:'))[:30])
    data = qndata.stocks.load_spx_data(assets=selected, min_date='2013-07-01',
                                      max_date='2013-12-27', dims=('time', 'field', 'asset'))
    close = data.sel(field='close').notnull().to_pandas()
    dates = ('2013-07-03', '2013-11-29', '2013-12-24')
    masks, results = [], {}
    for day in dates:
        pos = close.index.get_loc(day)
        if not 0 < pos < len(close) - 1:
            raise ValueError('comparison date has no adjacent returned session')
        neighbors = close.iloc[pos-1] & close.iloc[pos+1]
        missing = neighbors & ~close.iloc[pos]
        masks.append(set(close.columns[missing]))
        results[day] = {}
        for prefix in ('NAS:', 'NYS:'):
            cols = [x for x in close.columns if str(x).startswith(prefix)]
            results[day][prefix] = {'neighbors_present': int(neighbors[cols].sum()),
                                    'missing_on_date': int(missing[cols].sum())}
    counts = [int((close.iloc[i-1] & close.iloc[i+1] & ~close.iloc[i]).sum())
              for i in range(1, len(close)-1)
              if close.index[i].strftime('%Y-%m-%d') not in dates]
    report = {'sample_method': 'first 30 sorted provider IDs per NAS/NYS prefix, nonrandom',
              'requested_ids': len(selected), 'early_closes': results,
              'same_ids_missing_all_three': len(set.intersection(*masks)),
              'other_sessions': len(counts), 'other_isolated_missing_total': sum(counts),
              'other_sessions_with_missing': sum(x > 0 for x in counts),
              'other_maximum': max(counts) if counts else None,
              'limitations': 'returned sessions only; no true-membership or stable-ID validation'}
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
