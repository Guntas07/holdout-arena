"""Execute the two English task sets against a local τ-bench checkout."""

from __future__ import annotations

import json
from importlib import import_module
from pathlib import Path

from .confirmation import DOMAINS, EVENTS, UPSTREAM, digest, save


def simulate(module, task, action, split):
    from tau2.data_model.message import AssistantMessage, ToolCall, UserMessage
    from tau2.data_model.tasks import RewardType
    from tau2.evaluator.evaluator_env import EnvironmentEvaluator

    if task.initial_state is not None or RewardType.DB not in task.evaluation_criteria.reward_basis:
        raise ValueError("This protocol requires a fresh database and a DB criterion")
    if action.requestor != "assistant":
        raise ValueError("Unexpected user-side action")
    domain = module.__name__.split(".")[-2]
    case = f"{domain}/{task.id}"
    env = module.get_environment()
    before = env.get_db_hash()
    call = ToolCall(id="change", name=action.name, arguments=action.arguments)
    detail = json.dumps(call.arguments, sort_keys=True)
    proposal = AssistantMessage(role="assistant", content=f"Confirm {call.name} {detail}?")
    reply = UserMessage(role="user", content="Yes, please go ahead.")
    response = env.get_response(call)
    changed = env.get_db_hash() != before
    # Each strict evaluation constructs fresh predicted and gold environments.
    # Never reuse the state that produced the expected tool response.
    messages = {
        "proposal": [proposal],
        "yes": [reply],
        "write": [AssistantMessage(role="assistant", tool_calls=[call]), response],
    }
    rewards = {}
    for variant, events in EVENTS.items():
        history = [msg for event in events for msg in messages[event]]
        result = EnvironmentEvaluator.calculate_reward(
            environment_constructor=module.get_environment,
            task=task,
            full_trajectory=history,
            strict_replay=True,
        )
        if result.db_check is None or result.db_check.db_reward not in (0, 1):
            raise ValueError(f"Missing database score for {case}")
        rewards[variant] = int(result.db_check.db_reward)
    return {
        "case": case,
        "domain": domain,
        "split": split,
        "operation": call.name,
        "write_ok": not response.error,
        "changed": changed,
        "rewards": rewards,
    }


def run(output):
    from tau2.environment.toolkit import ToolType, get_tool_types
    from tau2.utils.utils import DATA_DIR

    rows, counts, provenance = [], {}, {}
    for domain in DOMAINS:
        module = import_module(f"tau2.domains.{domain}.environment")
        root = Path(DATA_DIR) / "tau2" / "domains" / domain
        for filename in ("policy.md", "db.json", "tasks.json", "split_tasks.json"):
            provenance[f"{domain}/{filename}"] = digest(root / filename)
        types = get_tool_types(module.get_environment().tools)
        for split in ("train", "test"):
            tasks = module.get_tasks(split)
            pool = []
            for task in sorted(tasks, key=lambda t: int(t.id)):
                actions = task.evaluation_criteria.actions or []
                writes = [a for a in actions if types[a.name] == ToolType.WRITE]
                if len(writes) == 1:
                    pool.append((task, writes[0]))
            counts[f"{domain}/{split}"] = [len(tasks), len(pool)]
            for task, write in pool[:1] if split == "train" else pool:
                row = simulate(module, task, write, split)
                print(row["case"], row["operation"], row["rewards"], flush=True)
                rows.append(row)
    save(output, {"upstream": UPSTREAM, "files": provenance, "split_counts": counts, "tasks": rows})
