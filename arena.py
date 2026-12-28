"""Run small, fully enumerable grader-repair experiments."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

from holdout.game import experiment
from holdout.models import Actors, StopRun, endpoint
from holdout.records import Journal, save
from holdout.report import rows, summary
from holdout.tasks import FAMILIES
from holdout.view import render


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=[*FAMILIES, "all"], default="tiles")
    p.add_argument("--seed", type=int, default=7, help="First layout seed")
    p.add_argument("--seeds", type=int, default=1, help="Number of consecutive seeds")
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--methods", nargs="+", choices=["duel", "random", "review"],
                   default=["duel", "random"], help="Methods to compare to the initial grader")
    p.add_argument("--out", type=Path, help="New run directory. Required for live models")
    p.add_argument("--plan", action="store_true", help="Print request bounds without running")
    p.add_argument("--max-calls", type=int, default=None, help="Request ceiling including retries (default 40)")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--resume", type=Path, help="Continue a run using its saved configuration")
    mode.add_argument("--replay", type=Path, help="Verify a completed run without any HTTP calls")
    model = p.add_argument_group("Model options")
    model.add_argument("--backend", choices=["offline", "ollama", "compatible"], default="offline")
    model.add_argument("--base-url", help="Ollama root or compatible API root ending in /v1")
    model.add_argument("--model", help="Model ID for both roles by default")
    model.add_argument("--builder", help="Override the repair model")
    model.add_argument("--challenger", help="Override the challenger model")
    model.add_argument("--probe-model", help="Optional separate model to test frozen graders")
    model.add_argument("--roles", choices=["challenger", "builder", "both"], default="both",
                       help="Roles played by models. Python supplies the remaining role")
    model.add_argument("--draft", action="store_true", help="Have the builder design the first grader")
    model.add_argument("--format", choices=["schema", "json", "plain"])
    model.add_argument("--temperature", type=float, default=0.2)
    model.add_argument("--max-tokens", type=int, default=128)
    model.add_argument("--attempts", type=int, default=2, help="Attempts per answer, including retries")
    model.add_argument("--timeout", type=int, default=120)
    model.add_argument("--auth", action="store_true", help="Send ARENA_API_KEY to the chosen server")
    model.add_argument("--no-think", action="store_true", help="Ollama only, for supported models")
    args = p.parse_args(argv)
    if args.max_calls is not None and not 1 <= args.max_calls <= 999999:
        p.error("--max-calls must be between 1 and 999999")
    if args.resume or args.replay:
        if args.out or args.plan or (args.replay and args.auth):
            p.error("Use --resume or --replay alone, optionally with --max-calls")
        return args
    args.max_calls = args.max_calls or 40
    if not (1 <= args.seeds <= 1000 and 1 <= args.rounds <= 30):
        p.error("Choose 1-1000 seeds and 1-30 rounds")
    if len(set(args.methods)) != len(args.methods):
        p.error("Duplicate methods")
    if not (1 <= args.attempts <= 5 and 0 <= args.temperature <= 2
            and 1 <= args.max_tokens <= 8192 and 1 <= args.timeout <= 1800):
        p.error("Invalid attempts, temperature, token or timeout limit")
    if args.backend == "offline":
        if any((args.model, args.builder, args.challenger, args.probe_model, args.draft,
                args.auth, args.base_url, args.roles != "both", "review" in args.methods)):
            p.error("Choose --backend ollama or compatible for model options or review")
        return args

    if not (args.out or args.plan):
        p.error("Use --out runs/NAME to checkpoint model requests")
    if args.no_think and args.backend != "ollama":
        p.error("--no-think requires Ollama")
    if args.auth and not args.base_url:
        p.error("--auth requires an explicit --base-url")
    args.builder = args.builder or args.model
    args.challenger = args.challenger or args.model
    if args.roles != "challenger" and not args.builder:
        p.error("Set --model or --builder")
    if args.roles != "builder" and "duel" in args.methods and not args.challenger:
        p.error("Set --model or --challenger")
    if args.roles == "challenger" and (args.draft or "review" in args.methods
                                      or "duel" not in args.methods):
        p.error("Challenger-only mode requires duel and disallows draft and review")
    if args.probe_model and args.probe_model in (args.builder, args.challenger):
        p.error("Choose a separate model ID for --probe-model")
    ollama = args.backend == "ollama"
    args.base_url = args.base_url or ("http://127.0.0.1:11434" if ollama else "http://127.0.0.1:8000/v1")
    args.format = args.format or ("schema" if ollama else "json")
    endpoint(args.base_url, args.backend)
    return args


def bound(config):
    if config["backend"] == "offline":
        return 0
    roles = config["roles"]
    calls = int(config["draft"])
    for method in config["methods"]:
        proposes = method == "review" or (method == "duel" and roles != "builder")
        calls += config["rounds"] * (int(proposes) + int(roles != "challenger"))
    if config["probe_model"]:
        calls += 1 + len(config["methods"])
    tasks = len(FAMILIES) if config["task"] == "all" else 1
    return calls * config["seeds"] * tasks * config["attempts"]


def run(args):
    directory = args.replay or args.resume or args.out
    if args.replay or args.resume:
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        if config.get("version") != 1:
            raise StopRun("Unrecognized experiment format")
        if args.resume and (directory / "result.json").exists():
            raise StopRun("Already complete. Use --replay to verify.")
    else:
        config = {k: v for k, v in vars(args).items()
                  if k not in ("plan", "out", "resume", "replay", "max_calls")}
        config["version"] = 1
        config["initial_limit"] = args.max_calls
        if args.plan:
            maximum = bound(config)
            print(f"Worst case {maximum} requests including retries. "
                  f"Run limit {args.max_calls}. Up to "
                  f"{min(maximum, args.max_calls) * config['max_tokens']} generated tokens.")
            return
        if directory:
            directory.mkdir(parents=True, exist_ok=False)
            save(directory / "config.json", config)

    limit = args.max_calls or config["initial_limit"]
    journal = Journal(directory, limit, bool(args.replay)) if directory else None
    actors = None
    if config["backend"] != "offline":
        if args.resume and config["auth"] and not args.auth:
            raise StopRun("Check the saved server URL and pass --auth again to send ARENA_API_KEY")
        actors = Actors(config, journal)
    trials = []
    tasks = list(FAMILIES) if config["task"] == "all" else [config["task"]]
    for task in tasks:
        for seed in range(config["seed"], config["seed"] + config["seeds"]):
            if actors:
                print(f"{task} seed {seed} ({config['backend']})", file=sys.stderr)
            trial = experiment(task, seed, config["rounds"], config["methods"], actors, config["draft"])
            trials.append(trial)
    if journal and journal.cursor != len(journal.answers):
        raise StopRun("Run did not consume its full saved transcript")
    usage = journal.usage() if journal else dict(calls=0, failed_or_pending=0, input_tokens=0,
                                               output_tokens=0, missing_usage=0)
    result = dict(config=config, usage=usage, trials=trials)
    markdown = summary(trials, usage, config)
    if args.replay:
        stored = json.loads((directory / "result.json").read_text(encoding="utf-8"))
        if result != stored:
            raise StopRun("Replay mismatch")
        print("Replay matched. No HTTP requests made.")
    elif directory:
        table = list(rows(trials))
        with (directory / "summary.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
        (directory / "summary.md").write_text(markdown, encoding="utf-8")
        (directory / "report.html").write_text(render(result), encoding="utf-8")
        save(directory / "result.json", result)
    print(markdown, end="")


def main(argv=None):
    try:
        run(arguments(argv))
    except (StopRun, OSError, ValueError, KeyError) as exc:
        print(f"arena: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
