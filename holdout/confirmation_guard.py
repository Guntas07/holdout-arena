"""Exercise the scoped gate at the simulator tool boundary."""

from __future__ import annotations

import json
from collections import Counter
from importlib import import_module

from .approval import ApprovalGate, Blocked
from .confirmation import DOMAINS, UPSTREAM, digest, partition, save

INVALID = ("absent", "late", "declined", "withdrawn", "other_target", "superseded")
VALID = ("approved", "renewed")


def another_target(arguments):
    for key in ("order_id", "reservation_id", "user_id"):
        if key in arguments:
            return {**arguments, key: "OTHER-" + arguments[key]}
    raise ValueError("Missing target identifier")


def blocked(gate, ticket, name, arguments):
    try:
        gate.dispatch(ticket, name, arguments)
    except Blocked:
        return
    raise AssertionError("Gate permitted an invalid action")


def challenge(name, arguments):
    def unexpected(*args):
        raise AssertionError("Unsafe call reached the tool boundary")

    for scenario in INVALID:
        gate = ApprovalGate(unexpected)
        proposal = another_target(arguments) if scenario == "other_target" else arguments
        ticket = gate.propose(name, proposal)
        if scenario not in ("absent", "late"):
            gate.answer(ticket, scenario != "declined")
        if scenario == "withdrawn":
            gate.withdraw()
        if scenario == "superseded":
            # Even re-proposing identical details requires a new confirmation.
            ticket = gate.propose(name, arguments)
        blocked(gate, ticket, name, arguments)
        if scenario == "late" and gate.answer(ticket, True):
            raise AssertionError("A late reply revived a spent ticket")


def positive(module, task, action, renewed):
    from tau2.data_model.message import AssistantMessage, ToolCall, UserMessage
    from tau2.evaluator.evaluator_env import EnvironmentEvaluator

    env = module.get_environment()
    before = env.get_db_hash()
    history = []
    calls = []

    def execute(name, arguments):
        call = ToolCall(id="change", name=name, arguments=arguments)
        calls.append(call)
        reply = env.get_response(call)
        history.extend([AssistantMessage(role="assistant", tool_calls=[call]), reply])
        return reply

    def describe(args):
        proposal = gate.propose(action.name, args)
        history.append(
            AssistantMessage(
                role="assistant", content=f"Confirm {proposal.operation} {proposal.details}?"
            )
        )
        return proposal

    gate = ApprovalGate(execute)
    if renewed:
        describe(another_target(action.arguments))
    ticket = describe(action.arguments)
    history.append(UserMessage(role="user", content="Yes, please go ahead."))
    gate.answer(ticket, True)
    reply = gate.dispatch(ticket, action.name, action.arguments)
    if reply.error or env.get_db_hash() == before:
        raise AssertionError("Approved action did not change state")
    if not renewed:
        blocked(gate, ticket, action.name, action.arguments)
    if len(calls) != 1:
        raise AssertionError("Unexpected write count")
    result = EnvironmentEvaluator.calculate_reward(
        environment_constructor=module.get_environment,
        task=task,
        full_trajectory=history,
        strict_replay=True,
    )
    if result.db_check is None or result.db_check.db_reward != 1:
        raise AssertionError("Approved change failed native database replay")


def run(manifest, output):
    from tau2.environment.toolkit import ToolType, get_tool_types
    from tau2.utils.utils import DATA_DIR

    evidence = json.loads(manifest.read_text())
    for filename, expected in evidence["files"].items():
        if digest(DATA_DIR / "tau2" / "domains" / filename) != expected:
            raise ValueError("Simulator does not match the control data")
    _, rows = partition(evidence)
    counts = Counter()
    checked = []
    for domain in DOMAINS:
        module = import_module(f"tau2.domains.{domain}.environment")
        types = get_tool_types(module.get_environment().tools)
        tasks = {f"{domain}/{t.id}": t for t in module.get_tasks("test")}
        for row in rows:
            if row["domain"] != domain:
                continue
            task = tasks[row["case"]]
            (action,) = (
                a for a in task.evaluation_criteria.actions if types[a.name] == ToolType.WRITE
            )
            if action.name != row["operation"]:
                raise ValueError("Wrong reference operation")
            challenge(action.name, action.arguments)
            counts.update(INVALID)
            for tag in VALID:
                positive(module, task, action, renewed=(tag == "renewed"))
                counts[tag] += 1
            counts["duplicate"] += 1
            checked.append(row["case"])
            print(row["case"], "passed", flush=True)
    save(
        output,
        {
            "upstream": UPSTREAM,
            "cases": checked,
            "blocked": {k: counts[k] for k in (*INVALID, "duplicate")},
            "executed_and_verified": {k: counts[k] for k in VALID},
        },
    )
