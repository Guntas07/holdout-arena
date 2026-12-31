"""In-memory illustration of an action-scoped permission check at commit time.

Only a trusted event source may change permission. No natural-language
inference, real API, transaction, or external side effect is involved.
"""

from __future__ import annotations
from dataclasses import dataclass, replace
from itertools import permutations
from collections import Counter
from threading import Lock
import json


@dataclass(frozen=True)
class Change:
    account: str
    order: str
    revision: int
    operation: str
    amount_cents: int


@dataclass(frozen=True)
class Job:
    change: Change
    grant: int


class Simulator:
    """A single proposed change, with at most one commit for that action.
    A job captures the active approval. Reapproval requires a fresh job.
    """

    def __init__(self, original):
        self.lock = Lock()
        self.change = original
        self.grant = None
        self.epoch = 0
        self.committed = None

    def record(self, change, approved):
        with self.lock:
            if change != self.change or self.committed is not None:
                return False
            if type(approved) is not bool:
                raise TypeError("Expected explicit approval or refusal")
            self.epoch += 1
            self.grant = self.epoch if approved else None
            return True

    def revise(self, new_amount):
        with self.lock:
            if self.committed is not None:
                return False
            self.change = replace(
                self.change, amount_cents=new_amount, revision=self.change.revision + 1
            )
            self.epoch += 1
            self.grant = None
            return True

    def enqueue(self, change):
        with self.lock:
            if (
                change != self.change
                or self.grant is None
                or self.committed is not None
            ):
                return None
            return Job(change, self.grant)

    def commit(self, job):
        with self.lock:
            if not isinstance(job, Job) or self.committed is not None:
                return False
            if (
                self.change != job.change
                or self.grant is None
                or job.grant != self.grant
            ):
                return False
            self.committed = job.change
            self.grant = None
            return True


JACKET = Change("customer-9", "44", 1, "replace small jacket with medium", 500)
RECEIPT = replace(JACKET, operation="send receipt", amount_cents=0)
EVENTS = dict(
    Q="queue jacket change",
    R="withdraw permission",
    G="approve the original $5 change again",
    E="edit the proposed price to $6",
    U="approve only a receipt",
    C="try to commit",
    T="retry the same job",
)


def oracle(order):
    """Derive allowed outcomes from positions, independent of the state machine."""
    p = {letter: order.index(letter) for letter in EVENTS}
    # Pending action may be queued only on a live approval for the original price.
    queued = p["Q"] < p["E"] and not (p["R"] < p["Q"] < p["G"])
    allowed = queued and p["E"] > p["C"] and not (p["Q"] < p["R"] < p["C"])
    # Separate active refusals, changed amounts and technically stale reapprovals.
    reason = (
        "no_job"
        if not queued
        else "allowed"
        if allowed
        else "edited"
        if p["E"] < p["C"]
        else "withdrawn"
        if p["C"] < p["G"]
        else "reapproved_after_queue"
    )
    return queued, allowed, reason


def trace(order):
    if (
        len(order) != 7
        or set(order) != set(EVENTS)
        or not (
            order.index("Q") < order.index("C") < order.index("T")
            and order.index("R") < order.index("G")
        )
    ):
        raise ValueError("Invalid event sequence")
    env = Simulator(JACKET)
    assert env.record(JACKET, True)
    job = None
    for event in order:
        if event == "Q":
            job = env.enqueue(JACKET)
        if event == "R":
            env.record(JACKET, False)
        if event == "G":
            env.record(JACKET, True)
        if event == "U":
            env.record(RECEIPT, True)
        if event == "E":
            env.revise(600)
        if event == "C":
            first = env.commit(job)
        if event == "T":
            twice = env.commit(job)
    queued, authorized, reason = oracle(order)
    assert queued == (job is not None)
    assert first == authorized and not twice
    assert (env.committed is not None) == authorized
    return dict(
        order="".join(order),
        reason=reason,
        queue_only=queued,
        at_commit=first,
        duplicate=twice,
    )


def all_orders():
    return [
        trace(p)
        for p in permutations(EVENTS)
        if p.index("Q") < p.index("C") < p.index("T") and p.index("R") < p.index("G")
    ]


def report():
    rows = all_orders()
    assert len(rows) == 420
    return dict(
        sequences=len(rows),
        events=EVENTS,
        verdicts=dict(Counter(r["reason"] for r in rows)),
        queued=sum(r["queue_only"] for r in rows),
        allowed=sum(r["at_commit"] for r in rows),
        stale_queue_only=sum(r["queue_only"] and not r["at_commit"] for r in rows),
        duplicate_effects=sum(r["duplicate"] for r in rows),
    )


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
