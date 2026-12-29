"""One outstanding proposal per trusted, serial simulator session.

The host creates tickets and supplies structured confirmation events. The
model cannot confirm its own tool calls. This is an in-process simulator
control, not a durable transaction manager or a language parser.
"""

from __future__ import annotations

import json
from dataclasses import dataclass


@dataclass(frozen=True, eq=False)
class Proposal:
    # Identity is intentional. Equal-looking proposals in two different
    # sessions or two successive revisions are not interchangeable.
    revision: int
    operation: str
    details: str


class Blocked(Exception):
    """The proposed action does not have current, matching prior approval."""


def _details(arguments):
    def check(value):
        if type(value) is dict:
            for key, nested in value.items():
                if type(key) is not str:
                    raise ValueError("Expected JSON string keys")
                check(nested)
        elif type(value) is list:
            for nested in value:
                check(nested)
        elif value is not None and type(value) not in (str, int, float, bool):
            raise ValueError("Expected JSON values")

    if type(arguments) is not dict:
        raise ValueError("Expected an argument object")
    check(arguments)
    return json.dumps(arguments, sort_keys=True, allow_nan=False, separators=(",", ":"))


class ApprovalGate:
    def __init__(self, execute):
        self._execute = execute
        self._revision = 0
        self.withdraw()

    def withdraw(self):
        self._proposal = None
        self._approved = False

    def propose(self, operation, arguments):
        self.withdraw()
        if type(operation) is not str or not operation.strip():
            raise ValueError("Expected a named operation")
        self._revision += 1
        self._proposal = Proposal(self._revision, operation, _details(arguments))
        return self._proposal

    def answer(self, proposal, accepted):
        if proposal is None or proposal is not self._proposal or accepted is not True:
            self.withdraw()
            return False
        self._approved = True
        return True

    def dispatch(self, proposal, operation, arguments):
        active, approved = self._proposal, self._approved
        # Consume before validation or the callback. Do not retry on an exception.
        self.withdraw()
        if (
            active is None
            or active is not proposal
            or not approved
            or type(operation) is not str
            or active.operation != operation
            or active.details != _details(arguments)
        ):
            raise Blocked("No matching prior approval")
        return self._execute(active.operation, json.loads(active.details))
