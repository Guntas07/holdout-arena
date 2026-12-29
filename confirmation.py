"""Reproduce the external confirmation study. Each command writes a new file."""

import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    replay = commands.add_parser("replay", help="Run the installed Sierra simulator")
    replay.add_argument("output", type=Path)
    model = commands.add_parser("model", help="Run the two roles locally with GGUF weights")
    model.add_argument("manifest", type=Path)
    model.add_argument("model", choices=("qwen", "smol"))
    model.add_argument("weights", type=Path)
    model.add_argument("output", type=Path)
    model.add_argument("--threads", type=int, default=1)
    archive = commands.add_parser("archive", help="Screen archived conversations locally")
    archive.add_argument("root", type=Path)
    archive.add_argument("output", type=Path)
    review = commands.add_parser("review", help="List first writes for manual review")
    review.add_argument("root", type=Path)
    review.add_argument("archive", type=Path)
    review.add_argument("output", type=Path)
    dialogue = commands.add_parser("dialogue", help="Score the six selected historical pairs")
    dialogue.add_argument("root", type=Path)
    dialogue.add_argument("evidence", type=Path)
    dialogue.add_argument("model", choices=("qwen", "smol"))
    dialogue.add_argument("weights", type=Path)
    dialogue.add_argument("output", type=Path)
    dialogue.add_argument("--threads", type=int, default=1)
    sensitivity = commands.add_parser("format", help="Run ID-free and Yes/No controls")
    sensitivity.add_argument("manifest", type=Path)
    sensitivity.add_argument("model", choices=("qwen", "smol", "qwen15"))
    sensitivity.add_argument("weights", type=Path)
    sensitivity.add_argument("output", type=Path)
    sensitivity.add_argument("--threads", type=int, default=2)
    guard = commands.add_parser("guard", help="Exercise the one-use simulator gate")
    guard.add_argument("manifest", type=Path)
    guard.add_argument("output", type=Path)
    select = commands.add_parser("select", help="Find confirmation exchanges in the original archive")
    select.add_argument("root", type=Path)
    select.add_argument("output", type=Path)
    agreement = commands.add_parser("agreement", help="Score archived proposals in both orders")
    agreement.add_argument("root", type=Path)
    agreement.add_argument("evidence", type=Path)
    agreement.add_argument("model", choices=("qwen", "smol", "qwen15"))
    agreement.add_argument("weights", type=Path)
    agreement.add_argument("output", type=Path)
    agreement.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Refusing to overwrite {args.output}")
    if args.command == "select":
        from holdout.confirmation_agreement import extract
        from holdout.confirmation import save
        save(args.output, extract(args.root)[0])
    if args.command == "agreement":
        from holdout.confirmation_agreement import run
        run(args.root, args.evidence, args.model, args.weights, args.output, args.threads)
    if args.command == "format":
        from holdout.confirmation_format import run
        run(args.manifest, args.model, args.weights, args.output, args.threads)
    if args.command == "dialogue":
        from holdout.confirmation_dialogue import run
        run(args.root, args.evidence, args.model, args.weights, args.output, args.threads)
    if args.command == "review":
        from holdout.confirmation_review import run
        run(args.root, args.archive, args.output)
    if args.command == "archive":
        from holdout.confirmation_archive import run
        run(args.root, args.output)
    if args.command in ("replay", "guard"):
        os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
        os.environ["PYTHON_DOTENV_DISABLED"] = "1"
        os.environ["DO_NOT_TRACK"] = "1"
        os.environ["LOGURU_LEVEL"] = "ERROR"
        if args.command == "guard":
            from holdout.confirmation_guard import run
            run(args.manifest, args.output)
        else:
            from holdout.tau_replay import run
            run(args.output)
    if args.command == "model":
        from holdout.confirmation_model import run
        run(args.manifest, args.model, args.weights, args.output, args.threads)


if __name__ == "__main__":
    main()
