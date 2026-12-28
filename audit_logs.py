"""Find incompatible binary labels under an explicit grader observation map."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from holdout.models import unique_keys


def audit(lines):
    """One audit per fixed task contract. Features are exactly what the grader sees."""
    ids, groups = set(), {}
    feature_names = None
    for index, line in enumerate(lines, 1):
        try:
            row = json.loads(line, object_pairs_hook=unique_keys)
            if not isinstance(row, dict) or set(row) != {"id", "features", "valid"}:
                raise ValueError("Expected id, features and valid")
            name, features, valid = row["id"], row["features"], row["valid"]
            if not isinstance(name, str) or not name.strip() or name in ids:
                raise ValueError("Each ID must be a unique nonempty string")
            if type(valid) is not bool or not isinstance(features, dict):
                raise ValueError("Expected a boolean label and a feature dictionary")
            if feature_names is None:
                feature_names = sorted(features)
            if (sorted(features) != feature_names or
                    any(type(v) not in (str, bool, int) for v in features.values())):
                raise ValueError("Feature names must stay fixed and values must be strings, booleans or integers")
            signature = json.dumps(features, sort_keys=True, separators=(",", ":"))
            ids.add(name)
            # Counts and first witness of each class. Do not echo users' feature values.
            entry = groups.setdefault(signature, [[0, None], [0, None]])[valid]
            entry[0] += 1
            entry[1] = entry[1] or name
        except (TypeError, ValueError, RecursionError) as exc:
            raise ValueError(f"Line {index}: {exc}") from exc
    if not ids:
        raise ValueError("No examples")
    pairs = []
    errors = lost = positive = 0
    for (n, no), (p, yes) in groups.values():
        positive += p
        if n and p:
            pairs.append(dict(positive=yes, negative=no, valid=p, invalid=n))
            errors += min(p, n)
            lost += p
    return {
        "rows": len(ids), "distinct_observations": len(groups),
        "minimum_errors": errors, "minimum_error_rate": errors / len(ids),
        "valid_rows": positive, "valid_rejected_if_no_false_accepts": lost,
        "max_recall_if_no_false_accepts": (positive-lost) / positive if positive else None,
        "conflicts": pairs,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", type=Path)
    p.add_argument("--fail-on-conflict", action="store_true")
    args = p.parse_args()
    try:
        with args.dataset.open(encoding="utf-8") as stream:
            report = audit(stream)
    except (OSError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2))
    return 1 if args.fail_on_conflict and report["conflicts"] else 0


if __name__ == "__main__":
    sys.exit(main())
