"""Rebuild per-prompt means, checking all seed-level aggregates first."""

import argparse
import csv
import io
from pathlib import Path

import numpy as np
from scipy.special import expit

from holdout.transfer import learning as L
from holdout.transfer import reversal as R
from holdout.transfer.backbone import MODELS
from holdout.transfer.dialogues import cases
from holdout.transfer.inference import read_rows


def reconstruct(folder, key):
    standard = read_rows(folder / key / "seeds.csv", key)
    with (folder / "order" / key / "seeds.csv").open(encoding="utf-8", newline="") as f:
        order = {
            (int(row["seed"]), row["arm"]): [float(row[k]) for k in R.FIELDS]
            for row in csv.DictReader(f)
        }
    model, _ = R.load_order(folder, key)
    panel = cases(False)
    test = slice(L.TRAIN_ROWS, L.TRAIN_ROWS + L.TEST_ROWS)
    pairs = slice(-2 * len(panel), None)
    base = L.optimize(model, key)
    arms = ["initial", *L.RULES]
    initial = np.zeros_like(base[:1])
    for is_order, names, params in (
        (False, arms, np.concatenate((initial, base))),
        (True, R.ARMS, L.optimize(model, key, seeds=R.SEEDS, compare_order=True)),
    ):
        pred = expit(model.logits(test, params @ model.features[test].T)[0]).reshape(
            len(names), -1, len(panel), 5
        )
        data = L.outcomes(pred)
        means = data.mean(axis=1)
        if is_order:
            logits = model.logits(pairs, params @ model.features[pairs].T)[0]
            paired = expit(logits).reshape(len(names), -1, len(panel), 2)
            results = np.concatenate((data.mean(axis=2), paired.mean(axis=2)), axis=2)
            archived = np.array([[order[s, a] for s in R.SEEDS] for a in names])
            extras = paired.mean(axis=1)
        else:
            results = data.mean(axis=2)
            archived = np.stack(
                [np.column_stack([standard[a][m] for m in L.METRICS]) for a in names]
            )
            extras = None
        np.testing.assert_allclose(results, archived, rtol=0, atol=1e-9)
        for i, name in enumerate(names):
            for j, case in enumerate(panel):
                metrics = [f"{v:.10f}" for v in means[i, j]]
                extra = ["", ""] if extras is None else [f"{v:.10f}" for v in extras[i, j]]
                yield (key, name, case.name, *metrics, *extra)


def verify_case_table(path, summary):
    """Check the entire model/arm/prompt grid against the paired-seed means."""
    names = {c.name for c in cases(False)}
    arms = ("initial", *L.RULES, *R.ARMS)
    expected = {(k, a, c) for k in MODELS for a in arms for c in names}
    seen = {}
    with path.open(encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream)
        if next(rows, None) != ["model", "arm", "case", *R.FIELDS]:
            raise ValueError("Wrong case table columns")
        for key, arm, case, *values in rows:
            index = (key, arm, case)
            if index in seen or index not in expected or len(values) != len(R.FIELDS):
                raise ValueError("Unexpected or duplicate case")
            if arm not in R.ARMS:
                if values[-2:] != ["", ""]:
                    raise ValueError("Order outcomes in the primary panel")
                values = values[:-2]
            numbers = list(map(float, values))
            if any(not 0 <= x <= 1 for x in numbers):
                raise ValueError("Invalid case probability")
            seen[index] = numbers
    if expected != seen.keys():
        raise ValueError("Incomplete case table")
    for key in MODELS:
        for arm in arms:
            section = "order_exploratory" if arm in R.ARMS else "results"
            stats = summary[section][key]["means"][arm]
            fields = R.FIELDS if arm in R.ARMS else L.METRICS
            means = np.mean([seen[key, arm, c] for c in sorted(names)], axis=0)
            # Each case is rounded to 10 places, each seed to 12.
            np.testing.assert_allclose(means, [stats[f] for f in fields], atol=6e-11, rtol=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(("model", "arm", "case", *R.FIELDS))
    for key in MODELS:
        writer.writerows(reconstruct(args.out, key))
    result = buffer.getvalue().encode()
    path = args.out / "cases.csv"
    if path.exists():
        if path.read_bytes() != result:
            raise SystemExit("Existing case file differs. Keep it and inspect the inputs.")
    else:
        with path.open("xb") as f:
            f.write(result)
    print("Checked all seed outcomes. Per-case policy means match.")


if __name__ == "__main__":
    main()
