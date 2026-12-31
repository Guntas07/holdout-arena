"""Run local integrity checks and recompute the study without network access."""

from __future__ import annotations
import hashlib
import json
from pathlib import Path
from train import load, schedule
from analysis import SIZES, evaluate, check_tables, compare
from commit_demo import report
from partitions import analyze
from control import analyze as control
from ranking import analyze as ranking
import subprocess, sys
from scipy.stats import ttest_rel
import numpy as np
import csv

ROOT = Path(__file__).resolve().parent


def main():
    if not __debug__:
        raise RuntimeError("Use a standard Python interpreter with assertions enabled.")
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        h, n = line.split("  ", 1)
        p = (ROOT / n).resolve()
        assert (
            p.is_relative_to(ROOT) and hashlib.sha256(p.read_bytes()).hexdigest() == h
        ), n
    print("All file hashes match.", flush=True)
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "unittest",
            "test_study",
            "test_demo",
            "test_control",
            "test_ranking",
        ],
        cwd=ROOT,
        check=True,
    )
    assert report() == json.loads((ROOT / "commit.json").read_text())
    old = subprocess.check_output(
        [sys.executable, "-B", "legacy.py"], cwd=ROOT, text=True
    )
    ref = list(csv.DictReader((ROOT / "old_panel.csv").read_text().splitlines()))
    for a, b in zip(csv.DictReader(old.splitlines()), ref, strict=True):
        for k, val in a.items():
            if k in ("size", "arm") or not val:
                assert b[k] == val
            else:
                np.testing.assert_allclose(
                    float(val), float(b[k]), atol=1.0e-10, rtol=0
                )
    print("Previous panel and action simulator reproduced.", flush=True)
    plan = schedule()
    for size in SIZES:
        data, s = evaluate(size, plan)
        d = ROOT / "models" / size
        check_tables(data, d)
        compare(control(load(size), plan), json.loads((d / "control.json").read_text()))
        compare(ranking(load(size), plan), json.loads((d / "ranking.json").read_text()))
        alt = analyze(load(size), plan)
        compare(alt, json.loads((d / "partitions.json").read_text()))
        for arm in ["apart", "together"]:
            record = alt["schedules"][arm]
            compare(record["reversal"], s["arms"][arm]["sampled"]["reversal"])
            np.testing.assert_allclose(
                record["observed_mixed_groups"],
                768 - s["arms"][arm]["trace"]["zero_groups"],
            )
        rows = list(csv.DictReader(data["seeds.csv"].splitlines()))

        def group(k):
            return np.array(
                [float(x["reversal_balanced"]) for x in rows if x["arm"] == k]
            )

        obs = s["primary"]
        if obs["adjusted_p"] is not None:
            result = ttest_rel(group("together"), group("apart"))
            low, high = result.confidence_interval(0.975)
            np.testing.assert_allclose(
                [obs["low"], obs["high"]], [low, high], rtol=1e-7, atol=1.0e-13
            )
            np.testing.assert_allclose(
                obs["adjusted_p"],
                min(1.0, 2 * result.pvalue),
                rtol=1.0e-7,
                atol=1.0e-200,
            )
        print(
            f"{size}B all cases, seeds, schedules and statistics verified", flush=True
        )


if __name__ == "__main__":
    main()
