"""Independently recount critical admission diagnostics with stdlib CSV/datetime.

No pandas, NumPy, pickle deserialization or imports from the audit implementation.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import subprocess
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


def verify(report_path, source):
    report = json.loads(report_path.read_text())
    auditor = Path(__file__).with_name("audit_international_volatility.py")
    assert hashlib.sha256(auditor.read_bytes()).hexdigest() == report["auditor_sha256"]
    revision = report["source_revision"]
    verified = []
    for item in report["inventory"]:
        data = subprocess.check_output(["git", "-C", str(source), "show", f"{revision}:{item['path']}"])
        assert len(data) == item["bytes"]
        assert hashlib.sha256(data).hexdigest() == item["sha256"]
        if not item["path"].endswith(".csv"):
            continue
        reader = csv.reader(io.StringIO(data.decode()))
        header = next(reader)
        records = list(reader)
        dates = [datetime.fromisoformat(row[0]) for row in records]
        values = [[float(v) if v else math.nan for v in row[1:]] for row in records]
        expected = report["panels"][item["path"]]
        assert len(values) == expected["rows"]
        assert header[1:] == expected["market_order"]
        assert all(len(row) == expected["markets"] for row in values)
        assert all(left < right for left, right in zip(dates, dates[1:]))
        assert dates[0].isoformat() == expected["utc_first"]
        assert dates[-1].isoformat() == expected["utc_last"]
        assert sum(math.isnan(v) for row in values for v in row) == expected["missing_cells"]
        assert sum(math.isinf(v) for row in values for v in row) == expected["infinite_cells"]
        assert sum(v == 0 for row in values for v in row) == expected["zero_cells"]
        assert sum(v < 0 for row in values for v in row) == expected["negative_cells"]
        assert sum(all(math.isfinite(v) for v in row) for row in values) == expected["complete_finite_rows"]
        assert sum(d.weekday() >= 5 for d in dates) == expected["utc_weekend_rows"]
        local = [d.astimezone(ZoneInfo("Europe/London")) for d in dates]
        assert sum(d.weekday() >= 5 for d in local) == expected["london_weekend_rows"]
        assert all(d.hour == d.minute == d.second == 0 for d in local) == expected["london_all_midnight"]
        positive = [[math.isfinite(v) and v > 0 for v in row] for row in values]
        eligibility = [[False] * len(header[1:]) for _ in values]
        for j, market in enumerate(header[1:]):
            per_market = expected["per_market"][market]
            assert sum(math.isnan(row[j]) for row in values) == per_market["missing_cells"]
            for i in range(22, len(values)):
                eligibility[i][j] = all(positive[k][j] for k in range(i - 22, i + 1))
            assert sum(row[j] for row in eligibility) == per_market["strict_22_row_input_and_positive_target_count"]
            assert sum(row[j] for row in eligibility[2376:]) == per_market["post70_strict_22_row_input_and_positive_target_count"]
        assert sum(all(row) for row in eligibility) == expected["strict_22_row_all_market_input_and_target_count"]
        assert sum(all(row) for row in eligibility[2376:]) == expected["post70_strict_22_row_all_market_input_and_target_count"]
        verified.append(item["path"])
    return {"status": "verified", "audit_sha256": hashlib.sha256(report_path.read_bytes()).hexdigest(),
            "verifier_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "source_revision": revision, "csvs_checked": verified,
            "method": "Independent standard-library CSV, math and timezone recount",
            "checks": "All source file hashes/sizes, auditor hash, dimensions/order, date bounds/order, missing/nonfinite/zero/negative counts, finite rows, timezone diagnostics, per-market missingness and strict window counts",
            "not_verified": "Original provider, economic meaning, source permissions, event-time availability, or latent contents of pickle"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--source-repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite verification")
    if not __debug__:
        parser.error("Run without Python optimization: verification uses assertions")
    result = verify(args.audit, args.source_repo)
    with args.output.open("x") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    print(json.dumps({"status": result["status"], "csvs_checked": len(result["csvs_checked"])}))


if __name__ == "__main__":
    main()
