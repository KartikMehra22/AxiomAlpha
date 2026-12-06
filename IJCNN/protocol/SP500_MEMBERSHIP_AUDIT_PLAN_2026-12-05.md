# Quantiacs S&P 500 membership audit — prepared 5 December 2026

**Update:** Four targeted event checks have now run; see the [targeted audit](QUANTIACS_SP500_TARGETED_AUDIT_2026-12-05.md). The full-universe script remains uncompleted. The following records the initial plan.

**Initial status:** prepared and synthetic tests passed; actual S&P 500 checks had not yet run. The Quantiacs browser integration was unavailable in this chat, and no local API key was present. The previous 4 December screen of two December 2010 dates remains the only S&P data observation: 440 flagged assets each day. This is a coverage signal, not proof of complete or incomplete membership; an authoritative constituent comparison is required. No credentials were copied or raw provider data redistributed.

The data gate remains open. A [Quantiacs support response](https://quantiacs.com/community/topic/781/how-to-get-stocks-in-sp500-index-at-a-given-time) says the SPX-specific `is_liquid` field can select index members. A different [Quantiacs introduction](https://quantiacs.com/documentation/en/data/intro.html) describes a top-500 liquidity rule, while its [S&P contest example](https://quantiacs.com/documentation/en/examples/q22_quick_start_s_p500.html) refers to both membership and liquidity. These sources do not resolve every loader/version difference. Confirm flag semantics with current implementation and provider before classifying unexpected zero flags as incorrect membership. In an [older support discussion](https://quantiacs.com/community/topic/618/nan-rows-observed-in-is_liquid-data/2), support described missing pre-2014 OHLC values on certain dates; this is historical evidence, not proof the same gaps persist.

## Independent event set

[S&P Dow Jones Indices' 11 December 2013 announcement](https://press.spglobal.com/2013-12-11-Facebook-Set-to-Join-the-S-P-100-500-Alliance-Data-Systems-and-Mohawk-to-Join-the-S-P-500-Changes-to-the-S-P-MidCap-400-and-the-S-P-SmallCap-600) says changes occur after the close on Friday 20 December. For an open-of-day membership convention, compare Friday 20 December with Monday 23 December. For end-of-day conventions, interpret separately; a boundary mismatch alone does not establish a defective dataset.

| Company | Ticker at event | Expected transition |
| --- | --- | --- |
| Facebook | FB | Outside → inside |
| Teradyne | TER | Inside → outside |
| Mohawk Industries | MHK | Outside → inside |
| Abercrombie & Fitch | ANF | Inside → outside |

The FB/META ticker mapping must be verified from provider metadata; the script reports ambiguous or missing matches as unresolved. Provider symbols are not assumed to be durable security identifiers. Comparison on just two dates does not prove full historical membership, and the selected events are not a random sample.

## Execution

Run [audit_quantiacs_spx.py](../src/audit_quantiacs_spx.py) inside the authorized Quantiacs Jupyter environment after ensuring current data terms allow this processing. It bounds requests to 2006–2018, checks yearly flagged counts, missing/nonpositive price and volume conditional on flags, and event observations; it prints a report and does not write files. Any derived output or raw data remains subject to the applicable provider terms. No automatic report publishing or repository upload is authorized by this note. The checks do not establish stable IDs, complete delisting histories, terminal returns, corporate action correctness, publication rights or independent holdout.

Use `python audit_quantiacs_spx.py --start 2006-01-01 --end 2018-12-31` in an environment where this script, qnt, numpy and pandas are installed. A compact event-only first pass may use `--start 2013-12-01 --end 2013-12-31`; a broader request is still necessary to assess annual coverage. Check the installed client version, fetch timestamp and expected date conventions before interpreting discrepancies. Test on synthetic xarray data with `python -m pytest IJCNN/tests/test_audit_quantiacs_spx.py -q` from the repository root.

Then check historical membership and data availability around bankruptcies/removals, documented additions, issuer and share-class changes, dividend/split timing, and the exchange calendar. A model experiment and claims of publication readiness remain gated on both technical findings and research-use rights. Obtain written clarification about derived publication and access by analysis tools before release; an account notice prohibits distribution of data obtained through its API key.
