"""Rebuild the four offline studies and compare the compact evidence with Git."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import subprocess
import sys

from holdout.evidence import expansion_witness
from holdout.safety_report import csv_text, serial


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def evidence(folder):
    """Keep raw trials in runs/. Retain the paired board units and witnesses in Git."""
    result = {}
    for stem in ("main", "stress"):
        study = folder / stem
        result[stem + ".json"] = (study / "summary.json").read_text(encoding="utf-8")
        trials = read_csv(study / "cases.csv")
        by_board = {}
        for r in trials:
            key = r["seed"], r["method"], r["budget"]
            if key not in by_board:
                by_board[key] = dict(seed=r["seed"], method=r["method"], budget=r["budget"])
            group = by_board[key]
            for field in ("queries", "solvable", "forced", "mixed", "safe", "refuse", "zero_forced",
                          "accepted_wrong", "wrong", "rejected_valid", "valid"):
                group[field] = group.get(field, 0) + int(r[field])
        result[stem + "-boards.csv"] = csv_text(list(by_board.values()))

    for stem, name in (("extension", "summary.csv"), ("extension", "pairs.json"),
                       ("learning", "summary.csv"), ("learning", "learners.csv")):
        result[stem + "-" + name] = (folder / stem / name).read_text(encoding="utf-8")
    expansion = []
    ex = read_csv(folder / "extension" / "cases.csv")
    for r in ex:
        if r["affected"] == "1":
            values = {k: int(r[k]) for k in ("seed", "truth", "before", "after", "detect",
                                              "new_unsafe", "scan_detect")}
            expansion.append(expansion_witness(dict(setting=r["setting"], **values)))
    result["expansions.json"] = serial(expansion)
    result["extension-updates.csv"] = csv_text([r for r in ex if r["changed"] == "1"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1, choices=range(1, 9))
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    folder = args.out.resolve()
    folder.mkdir(parents=True, exist_ok=False)

    def run(script, *arguments):
        print(f"Running {script} {' '.join(map(str, arguments))}", flush=True)
        subprocess.run([sys.executable, str(root / script), *map(str, arguments)], check=True,
                       cwd=root, stdout=subprocess.DEVNULL)

    for name in ("main", "stress"):
        run("safety.py", "--boards", "64", "--out", folder / name,
            *(["--stress"] if name == "stress" else []))
        run("safety.py", "--replay", folder / name)
    run("learners.py", "--out", folder / "learning", "--workers", args.workers)
    run("followup.py", "--out", folder / "extension", "--workers", args.workers)
    outputs = evidence(folder)
    snapshots = folder / "snapshots"
    snapshots.mkdir()
    mismatches = []
    for name, body in outputs.items():
        data = body.encode()
        (snapshots / name).write_bytes(data)
        ref = root / "results" / name
        if not ref.is_file() or ref.read_bytes() != data:
            mismatches.append(name)
    if mismatches:
        raise SystemExit("Snapshot mismatch: " + ", ".join(mismatches))
    print(f"All {len(outputs)} snapshots matched. Full results in {folder}")


if __name__ == "__main__":
    main()
