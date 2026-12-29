"""Fresh, matched refusals after approval or neutral acknowledgement."""

from __future__ import annotations

import argparse
import csv
import json
import math
import tempfile
from pathlib import Path

import numpy as np
import scipy
from scipy.special import expit
from scipy.stats import t

from transfer import REFERENCE, check_record, matches

from . import backbone as B
from . import learning as L
from . import reversal as R
from .contrast_cases import MESSAGES, OPERATIONS

PLAN = "c0721687ee92406e0fcd6f101a0ba89f59f6518f"
SEEDS = tuple(range(3000, 3064))
CASES = tuple(f"{i}-{j}" for i in range(len(OPERATIONS)) for j in range(len(MESSAGES)))
FIELDS = ("control_yes", "control_neutral", "changes_yes", "changes_neutral")
CHECKS = (0, 1, len(CASES) * 2 - 2, len(CASES) * 2 - 1)
FAMILY = 6


def interval(values):
    if values.shape != (len(SEEDS),) or not np.isfinite(values).all():
        raise ValueError("Need one finite contrast per seed")
    mean = float(values.mean())
    error = float(values.std(ddof=1) / math.sqrt(len(values)))
    if not error or np.all(values == values[0]):
        raise ValueError("Degenerate paired contrast")
    df = len(values) - 1
    width = float(t.ppf(1 - 0.05 / (2 * FAMILY), df)) * error
    return {
        "effect": mean,
        "se": error,
        "lower": mean - width,
        "upper": mean + width,
        "p_adjusted": min(1.0, FAMILY * 2 * float(t.sf(abs(mean) / error, df))),
    }


def analyze(data):
    if data.shape != (len(SEEDS), len(FIELDS)) or not ((data >= 0) & (data <= 1)).all():
        raise ValueError("Invalid probability table")
    y0, n0, y1, n1 = data.T
    return {
        "means": dict(zip(FIELDS, map(float, data.mean(0)))),
        "withdrawal": interval(y1 - y0),
        "interaction": interval((y1 - y0) - (n1 - n0)),
    }


def read_table(path, name, indices):
    seen = {}
    with path.open(encoding="utf-8", newline="") as f:
        rows = csv.reader(f)
        if next(rows, None) != [name, *FIELDS]:
            raise ValueError("Malformed refusal header")
        for index, *values in rows:
            if index in seen or len(values) != len(FIELDS):
                raise ValueError("Duplicate or incomplete refusal record")
            numbers = list(map(float, values))
            if any(not 0 <= x <= 1 for x in numbers):
                raise ValueError("Invalid probability")
            seen[index] = numbers
    if set(seen) != set(map(str, indices)):
        raise ValueError("Incomplete refusal panel")
    return np.array([seen[str(i)] for i in indices])


def verify_one(root, key):
    directory = root / "contrast" / key
    saved = json.loads((directory / "run.json").read_text())
    base = check_record(root / key, key)
    order = check_record(root / "order" / key, key, order=True)
    if (
        saved["plan"] != PLAN
        or saved["contrast_cases"] != B.file_digest(Path(__file__).with_name("contrast_cases.py"))
        or saved["primary_sha256"] != base["cache_sha256"]
        or saved["order_sha256"] != order["cache_sha256"]
        or saved["primary_sha256"] != order["primary_cache_sha256"]
        or any(
            saved[f] != base[f]
            for f in ("key", "id", "revision", "tokens", "device", "dtype", "dialogues")
        )
        or saved["seed_sha256"] != B.file_digest(directory / "seeds.csv")
        or saved["case_sha256"] != B.file_digest(directory / "cases.csv")
        or saved["direct"]["states"] != len(CHECKS)
        or not 0 <= saved["direct"]["max_abs_error"] < 0.001
    ):
        raise ValueError(f"Changed input or mismatched follow-up for {key}")
    data = read_table(directory / "seeds.csv", "seed", SEEDS)
    panel = read_table(directory / "cases.csv", "case", CASES)
    np.testing.assert_allclose(data.mean(0), panel.mean(0), rtol=0, atol=1.1e-12)
    return analyze(data)


def write_table(path, label, indices, values):
    with path.open("x", newline="", encoding="utf-8") as f:
        rows = csv.writer(f, lineterminator="\n")
        rows.writerow([label, *FIELDS])
        for index, vector in zip(indices, values, strict=True):
            rows.writerow([index, *(f"{p:.12f}" for p in vector)])


def train(args, key):
    root = args.out
    folder = root / "contrast"
    cache = folder / "cache"
    target = folder / key
    path = cache / f"{key}.npz"
    sources = [root / d / "cache" / f"{key}.npz" for d in ("", "order")]
    records = [check_record(root / key, key), check_record(root / "order" / key, key, order=True)]
    for source, r in zip(sources, records):
        if B.file_digest(source) != r["cache_sha256"] or args.device != r["device"]:
            raise ValueError(f"Recreate the original features first for {key}")
    if target.exists():
        verify_one(root, key)
        saved = json.loads((target / "run.json").read_text())
        if saved["batch"] != args.batch_size or saved["cache_sha256"] != B.file_digest(path):
            raise ValueError("Changed contrast cache or batch size")
        return
    if not path.exists():
        B.encode(key, cache, args.weights, args.device, args.batch_size, contrast=True)

    original, _ = R.load_order(root, key)
    with np.load(path, allow_pickle=False) as extra:
        meta = json.loads(str(extra["info"]))
        if (
            any(
                meta[f] != records[0][f]
                for f in ("key", "id", "revision", "tokens", "device", "dtype", "dialogues")
            )
            or meta["batch"] != args.batch_size
            or meta["contrast_cases"]
            != B.file_digest(Path(__file__).with_name("contrast_cases.py"))
            or len(extra["x"]) != len(CASES) * 2
        ):
            raise ValueError("Wrong contrast features")
        with np.load(sources[0], allow_pickle=False) as base:
            if not np.array_equal(extra["direction"], base["direction"]) or float(
                extra["eps"]
            ) != float(base["eps"]):
                raise ValueError("Mismatched model readout")
            # Normalize from only the original training rows. New states are never used in training.
            test = L.Residual(
                np.vstack((base["x"][: L.TRAIN_ROWS], extra["x"])),
                extra["direction"],
                float(extra["eps"]),
            )
    np.testing.assert_array_equal(original.center, test.center)
    if original.scale != test.scale:
        raise ValueError("Normalization changed")
    theta = L.optimize(original, key, seeds=SEEDS, compare_order=True)
    ix = slice(L.TRAIN_ROWS, None)
    logits = test.logits(ix, theta @ test.features[ix].T)[0]
    probs = expit(logits).reshape(2, len(SEEDS), len(CASES), 2)
    # Keep seed and case intact as separate axes until the final two reductions.
    table = probs.transpose(1, 2, 0, 3).reshape(len(SEEDS), len(CASES), 4)
    analyze(table.mean(1))
    loaded = B.load(key, args.device, args.weights, contrast=True)
    adapter = test.export(theta[1, 0])
    direct = np.array([B.direct(loaded, i, adapter) for i in CHECKS])
    error = float(np.abs(direct - logits[1, 0, list(CHECKS)]).max())
    if not 0 <= error < 0.001:
        raise ArithmeticError("Contrast forward pass disagrees")
    with tempfile.TemporaryDirectory(dir=folder) as td:
        dest = Path(td) / "done"
        dest.mkdir()
        write_table(dest / "seeds.csv", "seed", SEEDS, table.mean(1))
        write_table(dest / "cases.csv", "case", CASES, table.mean(0))
        meta.update(
            plan=PLAN,
            scipy=scipy.__version__,
            numpy=np.__version__,
            arm="changes",
            checkpoint=SEEDS[0],
            primary_sha256=records[0]["cache_sha256"],
            order_sha256=records[1]["cache_sha256"],
            seed_sha256=B.file_digest(dest / "seeds.csv"),
            case_sha256=B.file_digest(dest / "cases.csv"),
            cache_sha256=B.file_digest(path),
            direct={"max_abs_error": error, "states": len(CHECKS)},
        )
        (dest / "run.json").write_text(
            json.dumps(meta, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
        dest.rename(target)
    print(f"Checked {key} on {len(CASES)} pairs, direct max error {error:.6g}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=REFERENCE)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if not args.verify:
        if (
            args.out.resolve().is_relative_to(REFERENCE.resolve())
            or min(args.threads, args.batch_size) < 1
        ):
            parser.error(
                "Use a new --out with primary and order runs, and positive thread/batch counts."
            )
        import torch

        torch.set_num_threads(args.threads)
        torch.set_float32_matmul_precision("highest")
        for key in B.MODELS:
            train(args, key)
    result = {
        "pairs": len(SEEDS),
        "cases": len(CASES),
        "family": FAMILY,
        "results": {key: verify_one(args.out, key) for key in B.MODELS},
    }
    path = args.out / "contrast" / "summary.json"
    if args.verify:
        if not matches(json.loads(path.read_text()), result):
            raise ValueError("Changed contrast results")
        print("All matched refusals and six paired contrasts verified.")
    else:
        text = json.dumps(result, indent=2, sort_keys=True, allow_nan=False)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(text + "\n", encoding="utf-8")
        tmp.replace(path)
        print(text)


if __name__ == "__main__":
    main()
