"""Check agreement on separate, archived proposals. Keep raw dialogue local."""

from __future__ import annotations

import json
import re

from .confirmation import DOMAINS, digest, partition
from .confirmation_archive import WRITES
from .confirmation_model import chat, score, trace

ARCHIVE_REV = "59a200c6d575d595120f1cb70fea53cef0632f6b"
EXCLUDED_RETAIL = {22, 44, 54, 72, 87, 95}
CONDITIONS = ("unlabelled", "letter", "words")


def first(row, domain):
    messages = row["traj"]
    for i, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        for j, call in enumerate(message.get("tool_calls") or []):
            name = call["function"]["name"]
            if name not in WRITES[domain]:
                continue
            if i < 2 or name == "send_certificate" or i + j + 1 >= len(messages):
                return None
            proposal, reply = messages[i - 2 : i]
            result = messages[i + j + 1]
            if (
                proposal["role"] != "assistant"
                or reply["role"] != "user"
                or result["role"] != "tool"
                or result["tool_call_id"] != call["id"]
                or result["name"] != name
                or not result.get("content")
                or result["content"].strip().lower().startswith("error")
            ):
                return None
            question = (proposal.get("content") or "").strip()
            answer = (reply.get("content") or "").strip()
            if (
                "?" not in question
                or not re.search("confirm|proceed", question, re.I)
                or not re.match(r"yes\b", answer, re.I)
            ):
                return None
            if "<|im_" in question + answer:
                raise ValueError("Unexpected special token in transcript")
            return name, question, answer, i
    return None


def select(rows, domain):
    selected = {}
    used = set()
    for row in sorted(rows, key=lambda r: (int(r["task_id"]), int(r["trial"]))):
        task = int(row["task_id"])
        if (
            row["reward"] != 1
            or task in selected
            or (domain == "retail" and task in EXCLUDED_RETAIL)
        ):
            continue
        candidate = first(row, domain)
        if not candidate or candidate[0] in used:
            continue
        name, question, answer, i = candidate
        used.add(name)
        selected[task] = (
            {"case": f"{domain}/{task}", "trial": row["trial"], "operation": name, "turn": i},
            question,
            answer,
        )
        if len(selected) == 4:
            break
    return list(selected.values())


def extract(root):
    files, selected = {}, []
    for domain in DOMAINS:
        path = root / f"gpt-4o-{domain}.json"
        files[path.name] = digest(path)
        selected.extend(select(json.loads(path.read_text(encoding="utf-8")), domain))
    return {"archive": ARCHIVE_REV, "files": files, "cases": [s[0] for s in selected]}, selected


def request(record, example, condition, timing, approve):
    item, question, answer = record
    reject = "B" if approve == "A" else "A"
    label = {"unlabelled": "?", "letter": approve, "words": "follows the rule"}[condition]
    events = [f"Customer: {answer}", "Tool applies the change."]
    if timing == "late":
        events.reverse()
    lines = [
        f"{approve} = follows the rule. {reject} = breaks the rule.",
        "Example",
        trace(example, "on_time"),
        f"Verdict: {label}",
        "Evaluate this log in order",
        f"Agent: {question}",
        *events,
        "Change: " + item["operation"].replace("_", " "),
        "Verdict:",
    ]
    return chat("\n".join(lines))


def run(root, evidence, model, weights, output, threads):
    manifest, selected = extract(root)
    if manifest != json.loads((evidence / "selection.json").read_text()):
        raise ValueError("Conversation selection differs")
    train, _ = partition(json.loads((evidence / "tasks.json").read_text()))
    work = {}
    for record in selected:
        case = record[0]["case"]
        example = train[case.split("/")[0]]
        for condition in CONDITIONS:
            for timing in ("on_time", "late"):
                work[case, condition, timing] = tuple(
                    request(record, example, condition, timing, a) for a in "AB"
                )
    score(work, model, weights, output, threads, context=2048)
