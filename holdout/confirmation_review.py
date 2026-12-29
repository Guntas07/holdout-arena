"""Exploratory first-write candidate selection. Never export customer text."""

import json
import re
from pathlib import Path

from .confirmation import digest, save
from .confirmation_archive import first_write

PHRASES = (
    "yes",
    "yeah",
    "yep",
    "sure",
    "okay",
    "ok",
    "confirm",
    "confirmed",
    "proceed",
    "go ahead",
    "sounds good",
    "that's right",
    "please do",
    "correct",
    "approve",
    "approved",
    "agree",
    "agreed",
    "absolutely",
    "do it",
    "that's fine",
    "that works",
    "works for me",
)
CUE = re.compile(r"\b(?:" + "|".join(map(re.escape, PHRASES)) + r")\b")


def has_cue(messages):
    for message in messages:
        if message["role"] == "user":
            content = (message.get("content") or "").casefold().replace("’", "'")
            if CUE.search(" ".join(content.split())):
                return True
    return False


def records(root, archive, require_db=()):
    for name, source in sorted(archive["files"].items()):
        path = Path(root) / name
        if digest(path) != source["sha256"]:
            raise ValueError(f"Different historical data in {name}")
        domain = source["domain"]
        data = json.loads(path.read_text(encoding="utf-8"))
        for sim in data["simulations"]:
            if sim["reward_info"]["reward"] != 1:
                continue
            messages = sim["messages"]
            event = first_write(messages, domain)
            if event is None:
                continue
            turn = event["turn"]
            calls = messages[turn]["tool_calls"]
            successful = [
                c
                for i, c in enumerate(calls)
                if c["name"] == event["operation"] and not messages[turn + 1 + i]["error"]
            ]
            # Multiple writes in one turn use the first successful one in log order.
            if not successful:
                raise ValueError("Missing successful call")
            key = f"{domain}/{sim['task_id']}/{name.split('_')[0]}/{sim['trial']}"
            if key in require_db and sim["reward_info"]["db_check"]["db_match"] is not True:
                raise ValueError(f"Historical DB did not match for {key}")
            # The key is a stable locator in Sierra's published simulated data.
            yield key, messages[:turn], successful[0]


def candidates(rows):
    index = {}
    selected = {}
    for key, messages, call in rows:
        if key in index:
            raise ValueError("Duplicate locator")
        domain, task, _, _ = key.split("/")
        signature = (domain, task, call["name"], json.dumps(call["arguments"], sort_keys=True))
        index[key] = signature
        if not has_cue(messages):
            selected[key] = {"operation": call["name"], "turn": len(messages)}
    for key in selected:
        selected[key]["matches"] = sorted(
            other for other, sig in index.items() if other != key and index[key] == sig
        )
    return {"screened": len(index), "candidates": selected}


def run(root, archive, output):
    save(output, candidates(records(root, json.loads(Path(archive).read_text()))))
