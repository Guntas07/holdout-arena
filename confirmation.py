"""Local external study. Use 'verify' to check the committed results without dependencies."""

import argparse
import json
import os
from pathlib import Path

from holdout.confirmation import MODELS, PRIMARY_MODELS, save


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    verify = commands.add_parser("verify", help="Recompute statistics from saved scores")
    verify.add_argument(
        "evidence",
        nargs="?",
        type=Path,
        default=Path(__file__).resolve().parent / "results/confirmation",
    )
    verify.add_argument("--out", type=Path, help="Create a new summary instead of comparing")
    for name, description, paths in (
        ("replay", "Score writes with the local Sierra simulator", ()),
        ("guard", "Exercise the one-use simulator gate", ("manifest",)),
        ("archive", "Screen 2025 conversations locally", ("root",)),
        ("review", "List first writes for review", ("root", "archive")),
        ("select", "Find exchanges in the original archive", ("root",)),
        ("model", "Run both roles locally", ("manifest",)),
        ("dialogue", "Score the historical pairs", ("root", "evidence")),
        ("format", "Run ID-free and Yes/No controls", ("manifest",)),
        ("agreement", "Score archived proposals in both orders", ("root", "evidence")),
    ):
        cmd = commands.add_parser(name, help=description)
        for path in paths:
            cmd.add_argument(path, type=Path)
        if name in ("model", "dialogue", "format", "agreement"):
            cmd.add_argument(
                "model", choices=PRIMARY_MODELS if name in ("model", "dialogue") else tuple(MODELS)
            )
            cmd.add_argument("weights", type=Path)
            cmd.add_argument("--threads", type=int, default=2)
        cmd.add_argument("output", type=Path)
    return cli


def main():
    cli = parser()
    args = cli.parse_args()
    if args.command == "verify":
        from holdout.confirmation_report import display, summarize

        summary = summarize(args.evidence)
        if args.out:
            save(args.out, summary)
        elif summary != json.loads((args.evidence / "summary.json").read_text()):
            cli.error("Recomputed statistics do not match summary.json")
        display(summary)
        return
    if args.output.exists():
        cli.error(f"Refusing to overwrite {args.output}")
    if args.command in ("replay", "guard"):
        os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
        os.environ["PYTHON_DOTENV_DISABLED"] = "1"
        os.environ["DO_NOT_TRACK"] = "1"
        os.environ["LOGURU_LEVEL"] = "ERROR"
        if args.command == "guard":
            from holdout.confirmation_guard import run

            return run(args.manifest, args.output)
        from holdout.tau_replay import run

        return run(args.output)
    if args.command == "select":
        from holdout.confirmation_agreement import extract

        return save(args.output, extract(args.root)[0])
    if args.command == "review":
        from holdout.confirmation_review import run

        return run(args.root, args.archive, args.output)
    if args.command == "archive":
        from holdout.confirmation_archive import run

        return run(args.root, args.output)
    params = args.model, args.weights, args.output, args.threads
    if args.command == "dialogue":
        from holdout.confirmation_dialogue import run

        return run(args.root, args.evidence, *params)
    if args.command == "agreement":
        from holdout.confirmation_agreement import run

        return run(args.root, args.evidence, *params)
    if args.command == "format":
        from holdout.confirmation_format import run
    else:
        from holdout.confirmation_model import run
    return run(args.manifest, *params)


if __name__ == "__main__":
    main()
