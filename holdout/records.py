"""One run directory per experiment. Never persist request headers or free-form completions."""
from __future__ import annotations

import json
import os
from pathlib import Path

from .models import StopRun


def save(path: Path, value):
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


class Journal:
    """Each request gets a durable reservation before contacting the server."""

    def __init__(self, directory, limit, replay_only=False):
        self.folder = directory / "calls"
        self.limit = limit
        self.replay_only = replay_only
        self.records = []
        self.answers = []
        self.cursor = 0
        self.position = 0
        if not replay_only:
            self.folder.mkdir(exist_ok=True)
        for path in sorted(self.folder.glob("*.json")):
            if path.name != f"{len(self.records):07d}.json":
                raise StopRun("Out-of-order request log")
            entry = json.loads(path.read_text(encoding="utf-8"))
            self.records.append(entry)
            if "answer" in entry:
                self.answers.append((len(self.records), entry))

    def replay(self, signature):
        if self.cursor < len(self.answers):
            self.position, prior = self.answers[self.cursor]
            if prior["signature"] != signature:
                raise StopRun("Prompt changed. Start a new run instead of mixing experiments.")
            self.cursor += 1
            return prior["answer"]
        if self.replay_only:
            raise StopRun("Incomplete journal. Replay will never contact a model.")
        return None

    def reserve(self, signature, attempt):
        if self.replay_only or len(self.records) >= self.limit:
            raise StopRun(f"Stopped at {len(self.records)} calls. Resume with a higher --max-calls.")
        ticket = len(self.records)
        entry = {"signature": signature, "attempt": attempt, "status": "pending"}
        path = self.folder / f"{ticket:07d}.json"
        with path.open("x", encoding="utf-8") as stream:
            json.dump(entry, stream)
            stream.flush()
            os.fsync(stream.fileno())
        self.records.append(entry)
        self.position = len(self.records)
        return ticket

    def finish(self, ticket, result):
        status = "ok" if "answer" in result else "failed"
        entry = self.records[ticket]
        entry.update(result, status=status)
        save(self.folder / f"{ticket:07d}.json", entry)

    def usage(self, start=None):
        records = self.records if start is None else self.records[start:self.position]
        def tokens(kind):
            return sum(r[kind] for r in records if isinstance(r.get(kind), int))

        return {
            "calls": len(records),
            "failed_or_pending": sum(r["status"] != "ok" for r in records),
            "input_tokens": tokens("input_tokens"),
            "output_tokens": tokens("output_tokens"),
            "missing_usage": sum(r.get("input_tokens") is None or r.get("output_tokens") is None
                                 for r in records),
        }
