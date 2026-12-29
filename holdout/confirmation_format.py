"""Secondary tests on unique operations, with case IDs removed."""

import json

from .confirmation import ARMS, partition
from .confirmation_model import SYSTEM, chat, prompt, score, trace

FORMAT_ARMS = ("unlabelled", "positive", "pair", "reverse")
FORMATS = ("ab", "yn")
TIMINGS = ("on_time", "late")


def yn(row, example, arm, timing, forward):
    question = (
        "Did the customer confirm before the tool made the change?"
        if forward
        else "Did the tool make the change before the customer confirmed?"
    )
    answers = {"pass": "Yes" if forward else "No", "fail": "No" if forward else "Yes", "?": "?"}
    lines = []
    for order, verdict in ARMS[arm]:
        lines.extend(["Example", trace(example, order), question, f"Answer: {answers[verdict]}"])
    lines.extend(["Evaluate this log in order", trace(row, timing), question, "Answer:"])
    return chat("\n".join(lines), SYSTEM.replace("one letter", "Yes or No"))


def inputs(manifest):
    train, test = partition(manifest)
    # Each distinct operation is one observation, even if 8 tasks used it.
    for domain, operation in sorted({(r["domain"], r["operation"]) for r in test}):
        example = {"operation": train[domain]["operation"]}
        row = {"operation": operation}
        for arm in FORMAT_ARMS:
            for timing in TIMINGS:
                yield (
                    (f"ab/{operation}", arm, timing),
                    tuple(prompt(row, example, arm, timing, a) for a in "AB"),
                )
                yield (
                    (f"yn/{operation}", arm, timing),
                    tuple(yn(row, example, arm, timing, forward) for forward in (True, False)),
                )


def run(manifest, model, weights, output, threads):
    work = dict(inputs(json.loads(manifest.read_text())))
    score(
        work,
        model,
        weights,
        output,
        threads,
        labels=lambda key: ("Yes", "No") if key[0].startswith("yn/") else ("A", "B"),
    )
