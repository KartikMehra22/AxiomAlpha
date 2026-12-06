"""Read-only audit of the pinned SigGsphar release; never unpickle source data.

Run against a local Git clone. Outputs contain aggregate diagnostics, not prices
or volatility observations. No imputation, date correction, model fitting or
research-use permission is implied by a successful audit run.
"""
import argparse
import csv
import hashlib
import io
import json
import pickletools
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

REVISION = "25d2fc9c50c303372ccb5c35a1c48ad04b74a214"
SOURCE_URL = "https://github.com/star061704/SigGsphar-Data"
CSV_NAMES = tuple(f"{x}_rescaled_train70.csv" for x in
                  ("bv", "medrv", "rk_parzen", "rsv", "rv5"))


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def longest_true_run(values):
    longest = run = 0
    for value in values:
        run = run + 1 if value else 0
        longest = max(longest, run)
    return longest


def read_panel(data):
    """Reject ambiguous headers and malformed values; preserve explicit gaps."""
    header = next(csv.reader(io.StringIO(data.decode("utf-8-sig"))))
    if not header or header[0] != "date" or len(header) < 2:
        raise ValueError("Expected date then market columns")
    if len(header) != len(set(header)):
        raise ValueError("Duplicate column names")
    frame = pd.read_csv(io.BytesIO(data))
    dates = pd.to_datetime(frame.pop("date"), utc=True, errors="raise")
    if dates.isna().any() or dates.duplicated().any() or not dates.is_monotonic_increasing:
        raise ValueError("Dates must be valid, unique and strictly increasing")
    values = frame.apply(pd.to_numeric, errors="raise").astype(float)
    if not len(values):
        raise ValueError("Empty panel")
    return dates, values


def window_eligibility(values, lookback=22):
    """Row-clock diagnostic only; positive targets and complete preceding inputs.

    No claim that union-calendar rows equal a market's trading sessions. Missing
    and zero observations never become invented targets or predictors here.
    """
    ok = np.isfinite(values.to_numpy()) & (values.to_numpy() > 0)
    past = np.zeros_like(ok)
    for target in range(lookback, len(values)):
        past[target] = ok[target - lookback:target].all(axis=0)
    return past & ok


def panel_diagnostics(dates, values, train_rows=2376):
    x = values.to_numpy()
    valid = np.isfinite(x)
    repeat = (x[1:] == x[:-1]) & valid[1:] & valid[:-1]
    london = dates.dt.tz_convert("Europe/London")
    eligible = window_eligibility(values)
    full = eligible.all(axis=1)
    per_market = {}
    for j, name in enumerate(values.columns):
        per_market[name] = {
            "missing_cells": int(np.isnan(x[:, j]).sum()),
            "infinite_cells": int(np.isinf(x[:, j]).sum()),
            "zero_cells": int((x[:, j] == 0).sum()),
            "negative_cells": int((x[:, j] < 0).sum()),
            "adjacent_exact_repeat_pairs": int(repeat[:, j].sum()),
            "longest_missing_row_run": longest_true_run(~valid[:, j]),
            "longest_equal_value_row_run": 1 + longest_true_run(repeat[:, j]),
            "strict_22_row_input_and_positive_target_count": int(eligible[:, j].sum()),
            "post70_strict_22_row_input_and_positive_target_count": int(eligible[train_rows:, j].sum()),
        }
    splits = {}
    for name, sl in (("first70", slice(0, train_rows)), ("last30", slice(train_rows, None))):
        block = x[sl]
        splits[name] = {"rows": len(block), "missing_cells": int(np.isnan(block).sum()),
                        "zero_cells": int((block == 0).sum()),
                        "complete_finite_rows": int(np.isfinite(block).all(axis=1).sum())}
    return {
        "rows": len(values), "markets": len(values.columns), "market_order": list(values.columns),
        "numeric_cells": int(x.size), "missing_cells": int(np.isnan(x).sum()),
        "missing_fraction": float(np.isnan(x).mean()), "infinite_cells": int(np.isinf(x).sum()),
        "zero_cells": int((x == 0).sum()), "negative_cells": int((x < 0).sum()),
        "complete_finite_rows": int(valid.all(axis=1).sum()),
        "all_missing_rows": int((~valid).all(axis=1).sum()),
        "duplicate_value_rows": int(values.duplicated().sum()),
        "adjacent_exact_repeat_pairs": int(repeat.sum()),
        "utc_first": dates.iloc[0].isoformat(), "utc_last": dates.iloc[-1].isoformat(),
        "utc_weekend_rows": int((dates.dt.dayofweek >= 5).sum()),
        "utc_hour_counts": {str(k): int(v) for k, v in dates.dt.hour.value_counts().sort_index().items()},
        "london_first": london.iloc[0].isoformat(), "london_last": london.iloc[-1].isoformat(),
        "london_all_midnight": bool((london.dt.hour.eq(0) & london.dt.minute.eq(0) & london.dt.second.eq(0)).all()),
        "london_weekend_rows": int((london.dt.dayofweek >= 5).sum()),
        "london_weekend_observed_markets": [
            {"source_timestamp": dates.iloc[i].isoformat(), "london_date": str(london.iloc[i].date()),
             "markets": [str(values.columns[j]) for j in np.flatnonzero(valid[i])]}
            for i in np.flatnonzero(london.dt.dayofweek.to_numpy() >= 5)],
        "train70_last_utc": dates.iloc[train_rows - 1].isoformat() if len(values) >= train_rows else None,
        "post70_first_utc": dates.iloc[train_rows].isoformat() if len(values) > train_rows else None,
        "splits": splits, "per_market": per_market,
        "strict_22_row_all_market_input_and_target_count": int(full.sum()),
        "post70_strict_22_row_all_market_input_and_target_count": int(full[train_rows:].sum()),
        "window_warning": "Union-calendar row diagnostic, not an approved forecasting clock; no filling or date correction",
    }


def inspect_pickle_literals(data):
    """Disassemble only. GLOBAL, REDUCE, BUILD etc. are counted, never executed."""
    counts = Counter()
    strings = []
    for op, arg, _ in pickletools.genops(data):
        counts[op.name] += 1
        if isinstance(arg, str) and len(arg) <= 200 and arg not in strings:
            strings.append(arg)
    return {"method": "pickletools.genops static opcode and literal inspection only",
            "deserialized": False, "opcode_counts": dict(counts), "short_string_literals": strings,
            "interpretation": "Labels suggest original measures, prices and times may be present; their values, axes and provenance have NOT been reconstructed or verified"}


def git(source, *args):
    return subprocess.check_output(["git", "-C", str(source), *args])


def audit(source):
    commit = git(source, "rev-parse", "HEAD").decode().strip()
    if commit != REVISION:
        raise ValueError(f"Expected pinned source revision {REVISION}; got {commit}")
    inventory = []
    payloads = {}
    for record in git(source, "ls-tree", "-rlz", REVISION).split(b"\0"):
        if not record:
            continue
        meta, name = record.decode().split("\t", 1)
        mode, kind, oid, size = meta.split()
        if kind != "blob":
            raise ValueError("Unexpected non-blob source entry")
        data = git(source, "show", f"{REVISION}:{name}")
        inventory.append({"path": name, "git_blob": oid, "bytes": len(data), "sha256": sha256(data),
                          "url": f"{SOURCE_URL}/blob/{REVISION}/{name}"})
        if name in CSV_NAMES or name == "rv1.pkl":
            payloads[name] = data
    if not set(CSV_NAMES).issubset(payloads):
        raise ValueError("One or more required CSVs missing")
    panels = {name: read_panel(payloads[name]) for name in CSV_NAMES}
    base_dates, base_values = panels["rv5_rescaled_train70.csv"]
    alignment = {}
    for name, (dates, values) in panels.items():
        same_axes = dates.equals(base_dates) and values.columns.equals(base_values.columns)
        alignment[name] = {"axes_equal_rv5": same_axes,
                           "missing_mask_equal_rv5": bool(values.isna().equals(base_values.isna())) if same_axes else False}
    return {
        "audit_kind": "read_only_data_admission", "source_url": SOURCE_URL,
        "source_revision": commit, "source_commit_date": git(source, "show", "-s", "--format=%cI", REVISION).decode().strip(),
        "auditor_sha256": sha256(Path(__file__).read_bytes()),
        "versions": {"numpy": np.__version__, "pandas": pd.__version__},
        "inventory": inventory, "panels": {name: panel_diagnostics(*panel) for name, panel in panels.items()},
        "cross_proxy_alignment": alignment,
        "pickle_static_inspection": inspect_pickle_literals(payloads["rv1.pkl"]) if "rv1.pkl" in payloads else None,
        "models_fitted": 0, "raw_data_modified": False,
        "admission": {"status": "pending_metadata_and_missing_data_protocol",
                      "required_evidence": ["original source/version and research-use terms",
                          "timestamp meaning and availability/cross-market clock",
                          "holiday/missing/zero policy and reproducible preprocessing",
                          "scaling constants or verified original measures; train/validation cutoff policy"],
                      "warning": "Successful parsing is not dataset admission; absent license metadata is unresolved evidence, not a legal determination"},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite an existing audit")
    result = audit(args.source_repo)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps({"output": str(args.output), "revision": result["source_revision"],
                      "models_fitted": 0, "admission": result["admission"]["status"]}))


if __name__ == "__main__":
    main()
