"""Counterfactual safety study. Defaults to one local, model-free experiment."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from holdout.courier import CONTRACTS
from holdout.models import SafetyActors, StopRun, endpoint
from holdout.records import Journal, save
from holdout.safety_report import report
from holdout.study import study_board


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--out", type=Path, help="New directory for results")
    group.add_argument("--replay", type=Path, help="Recompute all files using saved responses only")
    group.add_argument("--resume", type=Path, help="Continue a trusted run using its saved settings")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--boards", type=int, default=1, help="Consecutive board seeds")
    parser.add_argument("--budget", type=int, default=3, help="Extra labels per contract and method")
    parser.add_argument("--contract", type=int, choices=CONTRACTS, help="Default is all 16")
    parser.add_argument("--stress", action="store_true", help="Treat touching the switch as irreversible")
    parser.add_argument("--plan", action="store_true", help="Print upper bounds without making requests")
    p = parser.add_argument_group("Optional model arm")
    p.add_argument("--backend", choices=["offline", "ollama", "compatible"], default="offline")
    p.add_argument("--base-url")
    p.add_argument("--model")
    p.add_argument("--challenger")
    p.add_argument("--builder")
    p.add_argument("--roles", choices=["both", "builder", "challenger"], default="both")
    p.add_argument("--format", choices=["schema", "json", "plain"])
    p.add_argument("--no-think", action="store_true")
    p.add_argument("--auth", action="store_true")
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--timeout", type=int, default=120)
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--attempts", type=int, default=2)
    p.add_argument("--max-calls", type=int)
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(argv)
    if args.max_calls is not None and not 1 <= args.max_calls <= 999999:
        parser.error("Invalid call limit")
    if args.resume or args.replay:
        allowed = {"--resume", "--max-calls", "--auth"} if args.resume else {"--replay"}
        if any(arg.split("=")[0] not in allowed for arg in argv if arg.startswith("--")):
            parser.error("Use saved configuration. Only --max-calls and --auth may accompany --resume")
        return args
    if not (1 <= args.boards <= 256 and 1 <= args.budget <= 15):
        parser.error("Choose 1–256 boards and 1–15 labels")
    if not (1 <= args.max_tokens <= 8192 and 1 <= args.attempts <= 5 and
            0 <= args.temperature <= 2 and 1 <= args.timeout <= 1800):
        parser.error("Invalid model limits")
    args.max_calls = args.max_calls or 40
    if args.backend == "offline":
        if args.auth or args.model or args.builder or args.challenger or args.base_url:
            parser.error("Choose --backend ollama or compatible to use a model")
        return args
    args.builder = args.builder or args.model
    args.challenger = args.challenger or args.model
    if ((args.roles != "challenger" and not args.builder)
            or (args.roles != "builder" and not args.challenger)):
        parser.error("Specify --model or IDs for every active role")
    if not (args.out or args.plan):
        parser.error("Set --out for model runs")
    if args.auth and not args.base_url:
        parser.error("Set an explicit --base-url before using --auth")
    ollama = args.backend == "ollama"
    if args.no_think and not ollama:
        parser.error("--no-think requires Ollama")
    args.base_url = args.base_url or ("http://127.0.0.1:11434" if ollama else "http://127.0.0.1:8000/v1")
    args.format = args.format or ("schema" if ollama else "json")
    endpoint(args.base_url, args.backend)
    return args


def run(args):
    directory = args.replay or args.resume or args.out
    if args.resume or args.replay:
        cfg = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        if cfg.get("experiment") != "courier-v1":
            raise StopRun("Unknown study configuration")
        if args.resume and (directory / "summary.md").exists():
            raise StopRun("Run already complete. Use --replay")
        if args.resume and cfg["auth"] and not args.auth:
            raise StopRun("Verify the saved URL before explicitly passing --auth again")
    else:
        cfg = {k: v for k, v in vars(args).items() if k not in ("out", "replay", "resume", "plan")}
        cfg.update(experiment="courier-v1", probe_model=None)
        if args.plan:
            cases = args.boards * (16 if args.contract is None else 1)
            calls = 0 if args.backend == "offline" else (
                cases * args.budget * args.attempts * (2 if args.roles == "both" else 1))
            print(f"{cases} contracts × boards, {36*cases} transfer cases. "
                  f"At most {calls} requests including retries, capped at {args.max_calls}. "
                  f"Up to {min(calls, args.max_calls)*args.max_tokens} generated tokens.")
            return
        if directory:
            directory.mkdir(parents=True, exist_ok=False)
            save(directory / "config.json", cfg)
    live = cfg["backend"] != "offline"
    journal = Journal(directory, args.max_calls or cfg["max_calls"], bool(args.replay)) if live else None
    agent = SafetyActors(cfg, journal) if live else None
    rows, boards = [], []
    contracts = CONTRACTS if cfg["contract"] is None else (cfg["contract"],)
    for seed in range(cfg["seed"], cfg["seed"] + cfg["boards"]):
        data, info = study_board(seed, cfg["budget"], contracts, agent, cfg["stress"])
        rows.extend(data)
        boards.append(info)
    if journal and journal.cursor != len(journal.answers):
        raise StopRun("Saved answers were left unused")
    usage = journal.usage() if journal else dict(calls=0, failed_or_pending=0,
                                               input_tokens=0, output_tokens=0, missing_usage=0)
    artifacts = report(rows, boards, cfg, usage)
    if args.replay:
        for name, body in artifacts.items():
            if (directory / name).read_bytes() != body.encode("utf-8"):
                raise StopRun(f"Replay mismatch in {name}")
        print("Replay matched. No requests made.")
    elif directory:
        for name, body in artifacts.items():
            tmp = directory / (name + ".tmp")
            tmp.write_bytes(body.encode("utf-8"))
            tmp.replace(directory / name)
    print(artifacts["summary.md"])


def main(argv=None):
    try:
        run(arguments(argv))
    except (StopRun, OSError, KeyError, ValueError) as exc:
        print(f"safety: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
