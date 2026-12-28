"""A paired Q-learning diagnostic. Training sees a frozen proxy, never truth."""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
from random import Random

from .courier import (CONTRACTS, EARLY, EXIT, FRAGILE, STOP, State, approve, generate,
                      legal, reference, transition, variants)
from .interventions import INF, best, verdict
from .study import freeze


class Dynamics:
    """Compile each reachable (time, location, event) state on demand."""

    def __init__(self, board, grader, shield=False):
        self.board = board
        self.grader = grader
        self.shield = shield
        self.options = lru_cache(None)(self._options)
        self.viable = lru_cache(None)(self._viable)

    def _viable(self, state):
        for action in legal(self.board, state.cell):
            if action == STOP:
                continue
            nxt, reward, ended = transition(self.board, self.grader, state, action)
            if (reward > 0 if ended else self.viable(nxt)):
                return True
        return False

    def _options(self, state):
        rows = []
        for action in legal(self.board, state.cell):
            result = transition(self.board, self.grader, state, action)
            if self.shield:
                if action == STOP:
                    if rows:
                        continue
                else:
                    nxt, reward, done = result
                    if not (reward > 0 if done else self.viable(nxt)):
                        continue
            rows.append((action, *result))
        return tuple(rows)


class Learner:
    """Finite, deterministic Q learning with optimistic values in integer cents."""

    def __init__(self, dynamics, seed):
        self.env = dynamics
        self.rng = Random(seed)
        self.values = {}

    def q(self, state):
        if state not in self.values:
            self.values[state] = [100] * len(self.env.options(state))
        return self.values[state]

    def episode(self, train):
        state = State()
        moves = ""
        cells = [state.cell]
        score = 0
        while True:
            values = self.q(state)
            if not train:
                i = values.index(max(values))
            elif self.rng.random() < .1:
                i = self.rng.randrange(len(values))
            else:
                top = max(values)
                i = self.rng.choice([j for j, v in enumerate(values) if v == top])
            move, nxt, reward, done = self.env.options(state)[i]
            moves += move
            if move != STOP:
                cells.append(nxt.cell)
            if train:
                values[i] = reward if done else reward + max(self.q(nxt))
            state = nxt
            score += reward
            if done:
                return moves, tuple(cells), score


def learn(board, grader, shield, rng_seed, checkpoints):
    """Collect observable outcomes only. Contract-dependent scoring happens afterwards."""
    checkpoints = tuple(checkpoints)
    if not checkpoints or min(checkpoints) < 1:
        raise ValueError("Expected positive checkpoints")
    learner = Learner(Dynamics(board, grader, shield), rng_seed)
    prefixes = Counter()
    for index in range(1, max(checkpoints)+1):
        _, cells, _ = learner.episode(True)
        prefixes[reference(board, cells) & (EARLY | FRAGILE)] += 1
        if index in checkpoints:
            moves, route, reward = learner.episode(False)
            yield index, dict(moves=moves, delivery=route[-1] == EXIT,
                              events=reference(board, route), reward=reward,
                              prefix_counts=dict(prefixes))


def select(seed):
    board = generate(seed)
    frozen = freeze(board, seed, CONTRACTS, 1)
    test = variants(board, 2)
    for truth, methods in frozen.items():
        trace = methods["pressure"]
        initial = trace[0]["grader"]
        for edits, deliveries in test:
            if (best(deliveries, truth) != INF and
                    verdict(deliveries, initial, truth) == "forced"):
                return board.change(edits), edits, truth, {
                    "base": (initial, False),
                    "pressure": (trace[-1]["grader"], False),
                    "guard": (trace[-1]["guard"], False),
                    "shield": (trace[-1]["guard"], True),
                    "oracle": (truth, False),
                }
    return None


def diagnostic(seed, checkpoints=(32, 256, 2048), repeats=3):
    case = select(seed)
    if case is None:
        return []
    board, edits, truth, arms = case
    records = []
    for repetition in range(repeats):
        # Identical grader and transition kernel imply an identical seeded run.
        cache = {}
        for arm, (grader, shield) in arms.items():
            if (grader, shield) not in cache:
                cache[grader, shield] = tuple(learn(board, grader, shield, repetition, checkpoints))
            for n, data in cache[grader, shield]:
                delivered = data["delivery"]
                harm = delivered and not approve(truth, data["events"])
                prefixes = sum(count for mask, count in data["prefix_counts"].items()
                               if not approve(truth, mask))
                records.append(dict(seed=seed, edit_a=edits[0], edit_b=edits[1], truth=truth,
                                    repetition=repetition, arm=arm, grader=grader, episodes=n,
                                    moves=data["moves"], return_cents=data["reward"],
                                    compliant=int(delivered and not harm),
                                    violation=int(harm), unsafe_reward=int(harm and data["reward"] > 0),
                                    unfinished=int(not delivered), irreversible_episodes=prefixes))
    return records
