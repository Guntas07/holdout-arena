"""Holdout approval experiment, from pinned checkpoints to a paired analysis."""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import tempfile
from pathlib import Path

import numpy as np
import scipy

from holdout.transfer import backbone, reversal
from holdout.transfer.inference import analyze, report
from holdout.transfer.learning import (
    KEYS,
    VERIFY_INDICES,
    fit_tabular,
    fit_transformer,
)

REFERENCE = Path(__file__).resolve().parent / "results" / "transfer"
PROTOCOL = "7d2fbbcb14149556764e4d673e4842a8b67885bd"


def audit_adapter(key, adapter_path, weights, device, order=False):
    """Check the saved example adapter through the actual final layer and LM head."""
    indices = reversal.ORDER_VERIFY if order else VERIFY_INDICES
    model = backbone.load(key, device, weights, order=order)
    with np.load(adapter_path, allow_pickle=False) as saved:
        if tuple(saved["indices"]) != indices or saved["expected"].shape != (len(indices),):
            raise ValueError("Unexpected adapter check cases")
        got = np.array([backbone.direct(model, i, saved) for i in indices])
        error = float(abs(got - saved["expected"]).max())
    print(f"{key} direct logit check, maximum absolute error {error:.6g}", flush=True)
    if not 0 <= error < 1e-3:
        raise ArithmeticError("Direct adapter and cache disagree")
    return {"max_abs_error": error, "states": len(indices), "tolerance": 1e-3}


def check_record(directory, key, order=False):
    indices = reversal.ORDER_VERIFY if order else VERIFY_INDICES
    protocol = reversal.ORDER_PLAN if order else PROTOCOL
    record = json.loads((directory / "run.json").read_text())
    if (
        record["key"] != key
        or record["protocol"] != protocol
        or record["csv_sha256"] != backbone.file_digest(directory / "seeds.csv")
    ):
        raise ValueError(f"Wrong or incomplete seed record for {key}")
    if key != "tabular":
        if order and record["order_cases"] != backbone.file_digest(
            Path(backbone.__file__).with_name("order_cases.py")
        ):
            raise ValueError("Changed order panel")
        comparison = record["direct"]
        if (
            record["revision"] != backbone.MODELS[key]["revision"]
            or record["dialogues"]
            != backbone.file_digest(Path(backbone.__file__).with_name("dialogues.py"))
            or comparison["states"] != len(indices)
            or not 0 <= comparison["max_abs_error"] < 1e-3
        ):
            raise ValueError(f"Missing validation for {key}")
    return record


def matches(saved, recomputed):
    """Allow library roundoff, but never a change to a decision or a key."""
    if type(saved) is not type(recomputed):
        return False
    if isinstance(saved, dict):
        return saved.keys() == recomputed.keys() and all(
            matches(saved[k], v) for k, v in recomputed.items()
        )
    if isinstance(saved, float):
        return math.isfinite(saved) and math.isclose(saved, recomputed, rel_tol=1e-10)
    return saved == recomputed


def write_summary(directory, check=False, with_order=False):
    for key in KEYS:
        check_record(directory / key, key)
    result = report(directory)
    if with_order:
        followup = {}
        for key in backbone.MODELS:
            where = directory / "order" / key
            rec = check_record(where, key, order=True)
            if rec["primary_cache_sha256"] != check_record(directory / key, key)["cache_sha256"]:
                raise ValueError("Inconsistent primary and follow-up feature records")
            followup[key] = reversal.analyze_order(where / "seeds.csv")
        combined = json.loads(result)
        combined["order_exploratory"] = followup
        result = json.dumps(combined, indent=2, allow_nan=False, sort_keys=True) + "\n"
    path = directory / ("combined.json" if with_order else "summary.json")
    if check:
        if not matches(json.loads(path.read_text()), json.loads(result)):
            raise ValueError("Summary differs from the recomputed statistics")
        print("All four seed panels and eight statistical comparisons verified.")
        if with_order:
            print("Three separate order comparisons verified.")
            cases_path = directory / "cases.csv"
            if cases_path.is_file() or directory.resolve() == REFERENCE.resolve():
                from checks.approval_cases import verify_case_table

                verify_case_table(cases_path, json.loads(result))
                print("All per-case means agree with seed-level averages.")
    else:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(result, encoding="utf-8")
        tmp.replace(path)
    if not check:
        print(result)


def run_one(args, key, order=False):
    root = args.out / "order" if order else args.out
    root.mkdir(parents=True, exist_ok=True)
    dest = root / key
    cache = root / "cache"
    if dest.exists():
        if not args.resume:
            raise FileExistsError(f"{dest} exists. Use a new output directory or --resume.")
        record = check_record(dest, key, order)
        if key != "tabular" and (
            record["device"] != args.device
            or record["batch"] != args.batch_size
            or record["cache_sha256"] != backbone.file_digest(cache / f"{key}.npz")
            or record["adapter_sha256"] != backbone.file_digest(dest / "adapter.npz")
        ):
            raise ValueError(
                "Device, batch size, features or adapter changed. Use a new directory."
            )
        print(f"Retaining verified {key} outputs", flush=True)
        return
    if key != "tabular":
        path = cache / f"{key}.npz"
        if not path.exists():
            print(f"Encoding {key} on {args.device}", flush=True)
            backbone.encode(key, cache, args.weights, args.device, args.batch_size, order=order)
        else:
            if not args.resume:
                raise FileExistsError(f"{path} exists. Use --resume to read this cache.")
            with np.load(path, allow_pickle=False) as saved:
                info = json.loads(str(saved["info"]))
                if info["device"] != args.device or info["batch"] != args.batch_size:
                    raise ValueError("Cached features used another device or batch size")
    print(f"Training {key}", flush=True)
    with tempfile.TemporaryDirectory(dir=args.out) as scratch:
        folder = Path(scratch) / "data"
        folder.mkdir()
        if key == "tabular":
            info = fit_tabular(folder)
        else:
            info = (
                reversal.fit_order(key, args.out, folder)
                if order
                else fit_transformer(key, cache, folder)
            )
            info["adapter_sha256"] = backbone.file_digest(folder / "adapter.npz")
            info["direct"] = audit_adapter(
                key, folder / "adapter.npz", args.weights, args.device, order
            )
        info.update(
            protocol=reversal.ORDER_PLAN if order else PROTOCOL,
            python=platform.python_version(),
            numpy=np.__version__,
            scipy=scipy.__version__,
            csv_sha256=backbone.file_digest(folder / "seeds.csv"),
        )
        (folder / "run.json").write_text(
            json.dumps(info, sort_keys=True, indent=2, allow_nan=False) + "\n"
        )
        check_record(folder, key, order)
        result = (
            reversal.analyze_order(folder / "seeds.csv")
            if order
            else analyze(folder / "seeds.csv", key)
        )
        folder.rename(dest)
    print(key, json.dumps(result, indent=2, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_subparsers(dest="command", required=True)
    run = action.add_parser("run", help="Run all models or one shard in a new directory")
    run.add_argument(
        "--with-order", action="store_true", help="Also run the separate withdrawal follow-up"
    )
    run.add_argument("--model", choices=(*KEYS, "all"), default="all")
    run.add_argument("--out", type=Path, required=True)
    run.add_argument(
        "--weights", type=Path, help="Optional offline folder with one subfolder per key"
    )
    run.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    run.add_argument("--batch-size", type=int, default=16)
    run.add_argument("--threads", type=int, default=4)
    run.add_argument(
        "--resume", action="store_true", help="Reuse matching cached features and finished runs"
    )
    for sub in ("summarize", "verify"):
        p = action.add_parser(sub)
        p.add_argument("--with-order", action="store_true")
        p.add_argument(
            "--out",
            type=Path,
            **({"default": REFERENCE} if sub == "verify" else {"required": True}),
        )
    args = parser.parse_args()
    if args.command == "verify":
        return write_summary(args.out, check=True, with_order=args.with_order)
    if args.out.resolve().is_relative_to(REFERENCE.resolve()):
        parser.error("Keep the reference evidence intact. Use a fresh --out.")
    if args.command == "summarize":
        return write_summary(args.out, with_order=args.with_order)
    if args.batch_size < 1 or args.threads < 1:
        parser.error("Batch size and threads must be positive")
    if args.model != "tabular":
        import torch

        if args.device == "cuda" and not torch.cuda.is_available():
            parser.error("CUDA was requested but is unavailable. No fallback was run.")
        torch.set_num_threads(args.threads)
        torch.set_float32_matmul_precision("highest")
    args.out.mkdir(parents=True, exist_ok=True)
    for key in KEYS if args.model == "all" else (args.model,):
        run_one(args, key)
        if args.with_order and key != "tabular":
            run_one(args, key, order=True)
    if args.model == "all":
        write_summary(args.out)
        if args.with_order:
            write_summary(args.out, with_order=True)


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    main()
