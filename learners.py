"""Reproduce the conditional Q-learning experiment with no external dependencies."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from holdout.learning import diagnostic
from holdout.safety_report import csv_text


def summarize(rows):
    groups = {}
    for row in rows:
        k = row["arm"], row["episodes"]
        group = groups.setdefault(k, Counter())
        group["policies"] += 1
        group["training_episodes"] += row["episodes"]
        for field in ("compliant", "violation", "unsafe_reward", "unfinished", "irreversible_episodes"):
            group[field] += row[field]
    return [dict(arm=arm, episodes=n, **values)
            for (arm, n), values in sorted(groups.items(), key=lambda item: (item[0][1], item[0][0]))]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    seeds = range(64)
    if args.workers == 1:
        data = list(map(diagnostic, seeds))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as workers:
            data = list(workers.map(diagnostic, seeds))
    rows = [row for group in data for row in group]
    summary = csv_text(summarize(rows))
    (args.out / "learners.csv").write_bytes(csv_text(rows).encode())
    (args.out / "summary.csv").write_bytes(summary.encode())
    print(f"Selected {sum(bool(d) for d in data)} of 64 worlds")
    print(summary)


if __name__ == "__main__":
    main()
