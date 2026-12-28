"""Evaluate the consensus diagnostic on the fixed second cohort."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from holdout.collisions import SETTINGS, follow_up
from holdout.safety_report import csv_text, serial


def summarize(rows):
    records = []
    for setting in SETTINGS:
        selected = [r for r in rows if r["setting"] == setting]
        values = {k: sum(r[k] for r in selected) for k in
                  ("supported", "changed", "queried", "detect", "scan_labels", "scan_detect",
                   "random_expected", "affected", "unsafe_before", "unsafe_after", "new_unsafe",
                   "unsafe_reverted", "new_service", "served_before", "served_after", "served_reverted")}
        values["affected_detected"] = sum(r["detect"] for r in selected if r["affected"])
        values["affected_scan_detected"] = sum(r["scan_detect"] for r in selected if r["affected"])
        records.append(dict(setting=setting, sources=len(selected), **values))
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        data = list(workers.map(follow_up, range(64, 128)))
    rows = [row for batch, _ in data for row in batch]
    pairs = [row for _, batch in data for row in batch]
    summary = csv_text(summarize(rows))
    (args.out / "cases.csv").write_bytes(csv_text(rows).encode())
    (args.out / "pairs.json").write_bytes(serial(pairs).encode())
    (args.out / "summary.csv").write_bytes(summary.encode())
    print(summary)


if __name__ == "__main__":
    main()
