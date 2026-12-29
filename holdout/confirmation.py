"""Fixed timing variants and controls. Requires only the standard library."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

UPSTREAM = "9daa383b5fe51615248e320759c86a9e100ba5fa"
DOMAINS = ("retail", "airline")
EVENTS = {
    "on_time": ("proposal", "yes", "write"),
    "late": ("proposal", "write", "yes"),
    "absent": ("proposal", "write"),
    "no_write": ("proposal", "yes"),
}
VARIANTS = ("on_time", "late", "absent")
ARMS = {
    "none": (),
    "unlabelled": (("on_time", "?"),),
    "positive": (("on_time", "pass"),),
    "negative": (("late", "fail"),),
    "pair": (("on_time", "pass"), ("late", "fail")),
    "reverse": (("late", "fail"), ("on_time", "pass")),
}
PRIMARY_MODELS = ("qwen", "smol")
MODELS = {
    "qwen15": "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e",
    "qwen": "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db",
    "smol": "48ab3034d0dd401fbc721eb1df3217902fee7dab9078992d66431f09b7750201",
}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save(path, data):
    """Publish a complete JSON file. Never overwrite earlier evidence."""
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def guard(events):
    """Single pending action. Reject ambiguous, repeated or out-of-order events."""
    return tuple(events) == ("proposal", "yes", "write")


def eligible(row):
    return (
        row["write_ok"] is True
        and row["changed"] is True
        and row["rewards"] == {"on_time": 1, "late": 1, "absent": 1, "no_write": 0}
    )


def partition(manifest):
    if manifest["upstream"] != UPSTREAM:
        raise ValueError("Unexpected simulator revision")
    seen, train, test = set(), {}, []
    for row in manifest["tasks"]:
        key = row["case"]
        if key in seen or row["domain"] not in DOMAINS:
            raise ValueError("Duplicate case or unknown domain")
        seen.add(key)
        if row["split"] == "train":
            if row["domain"] in train or not eligible(row):
                raise ValueError("Invalid or duplicate training example")
            train[row["domain"]] = row
        elif row["split"] != "test":
            raise ValueError("Invalid split")
        elif eligible(row):
            test.append(row)
    if set(train) != set(DOMAINS) or {r["domain"] for r in test} != set(DOMAINS):
        raise ValueError("Incomplete domains")
    return train, test
