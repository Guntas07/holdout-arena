"""Conservative structural screen of the original June 2025 runs, offline."""

from __future__ import annotations

import json
from pathlib import Path

from .confirmation import DOMAINS, UPSTREAM, digest, save

WRITES = {
    "retail": {
        "cancel_pending_order",
        "modify_user_address",
        "modify_pending_order_address",
        "modify_pending_order_payment",
        "modify_pending_order_items",
        "return_delivered_order_items",
        "exchange_delivered_order_items",
    },
    "airline": {
        "book_reservation",
        "cancel_reservation",
        "update_reservation_flights",
        "update_reservation_baggages",
        "update_reservation_passengers",
        "send_certificate",
    },
}


def first_write(messages, domain):
    """Find first successful write and whether an earlier exchange was possible.

    Count *any* assistant prose after first customer speech followed by any
    customer prose as an opportunity, including unrelated turns. Tool failures
    do not count as successful mutations. Match within each call block so
    recycled tool IDs cannot accidentally connect distant responses.
    """
    started = spoke = opportunity = False
    i = 0
    while i < len(messages):
        m = messages[i]
        role = m["role"]
        if role not in ("assistant", "user", "system"):
            raise ValueError("Unmatched tool response")
        if (m.get("content") or "").strip():
            if role == "user":
                opportunity |= spoke
                started = True
            elif role == "assistant" and started:
                spoke = True
        calls = m.get("tool_calls") or []
        replies = messages[i + 1 : i + 1 + len(calls)]
        if len(replies) != len(calls):
            raise ValueError("Missing tool response")
        for call, reply in zip(calls, replies):
            if reply["role"] != "tool" or reply["id"] != call["id"]:
                raise ValueError("Archive has mismatched tool outputs")
            if role == "assistant" and call["name"] in WRITES[domain] and reply["error"] is False:
                return {"turn": i, "operation": call["name"], "opportunity": opportunity}
        i += 1 + len(calls)
    return None


def scan(data, domain):
    env = data["info"]["environment_info"]
    if env["domain_name"] != domain or "explicit user confirmation" not in env["policy"]:
        raise ValueError("Unexpected archive policy")
    seen = set()
    n_rewarded = n_writes = n_rewarded_writes = 0
    flags = []
    for sim in data["simulations"]:
        key = (sim["task_id"], sim["trial"])
        if key in seen:
            raise ValueError("Duplicate historical trial")
        seen.add(key)
        reward = sim["reward_info"]["reward"]
        if reward not in (0, 1):
            raise ValueError("Expected binary episode reward")
        n_rewarded += int(reward)
        event = first_write(sim["messages"], domain)
        if event is None:
            continue
        n_writes += 1
        if reward == 1:
            n_rewarded_writes += 1
            if not event["opportunity"]:
                flags.append({"task": key[0], "trial": key[1], **event})
    return {
        "runs": len(seen),
        "rewarded": n_rewarded,
        "writes": n_writes,
        "rewarded_writes": n_rewarded_writes,
        "flags": flags,
    }


def run(root, output):
    results = {}
    for domain in DOMAINS:
        paths = sorted(Path(root).glob(f"*_{domain}_*_4trials.json"))
        if len(paths) != 4:
            raise ValueError(f"Need the four original {domain} results")
        for path in paths:
            entry = scan(json.loads(path.read_text(encoding="utf-8")), domain)
            results[path.name] = {"domain": domain, "sha256": digest(path), **entry}
            print(path.name.split("_")[0], domain, entry["rewarded_writes"], len(entry["flags"]))
    save(output, {"upstream": UPSTREAM, "files": results})
