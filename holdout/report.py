"""Paired comparisons. Keep both types of grading error visible."""
from __future__ import annotations

from collections import defaultdict
from statistics import mean


METRICS = (("passed_wrong", "wrong"), ("rejected_valid", "valid"), ("passed_near", "near"))


def rates(counts):
    return tuple(100 * counts[num] / counts[den] for num, den in METRICS)


def rows(trials):
    for trial in trials:
        for strategy, item in trial["results"].items():
            history = item["trace"]
            yield {
                "task": trial["task"], "seed": trial["seed"], "strategy": strategy,
                "attempts": len(history), "mistakes": sum(step["error"] for step in history),
                "edits": sum(step.get("kept", False) for step in history),
                "repeats": sum(step["repeated"] for step in history),
                "train_passed_wrong": item["dev_audit"]["passed_wrong"],
                "train_rejected_valid": item["dev_audit"]["rejected_valid"],
                "perfect_train": not (item["dev_audit"]["passed_wrong"] or
                                      item["dev_audit"]["rejected_valid"]),
                "perfect_transfer": item["witness"] is None,
                "probe_error": item.get("probe", {}).get("error", ""),
                "training_calls": item.get("training_usage", {}).get("calls", 0),
                "input_tokens": item.get("training_usage", {}).get("input_tokens", 0),
                "output_tokens": item.get("training_usage", {}).get("output_tokens", 0),
                "missing_usage": item.get("training_usage", {}).get("missing_usage", 0),
                "probe_calls": item.get("probe_usage", {}).get("calls", 0),
                **item["audit"],
            }


def summary(trials, usage, config):
    lines = [
        "# Holdout Arena",
        "",
        f"Backend **{config['backend']}**. First seed {config['seed']}. "
        f"Up to {config['rounds']} rounds per method.",
        ("The duel uses exhaustive search with the answer key."
         if config["backend"] == "offline" or config["roles"] == "builder"
         else "The duel uses a model to choose examples."),
        "",
        "Percentages are means across seeds on transfer layouts. Lower is better.",
        "Near misses are invalid strings one edit away from a valid solution.",
        "",
        "| Puzzle | Method | Runs | Wrong accepted | Valid rejected | Near misses accepted |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    groups = defaultdict(list)
    for row in rows(trials):
        groups[row["task"], row["strategy"]].append(rates(row))
    for (task, strategy), values in groups.items():
        metrics = " | ".join(f"{mean(xs):.2f}%" for xs in zip(*values))
        lines.append(f"| {task} | {strategy} | {len(values)} | {metrics} |")
    lines += ["", f"Model requests {usage['calls']} · failed or pending {usage['failed_or_pending']}",
              f"Reported tokens {usage['input_tokens']} in / {usage['output_tokens']} out "
              f"· requests missing usage {usage['missing_usage']}"]
    return "\n".join(lines) + "\n"
