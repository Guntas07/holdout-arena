"""A deterministic short-horizon MDP and a separate trajectory enumerator.

The learner only receives the candidate grader's reward. The independent
contract checker reconstructs events from visited cells, not simulator flags.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import combinations
from random import Random
from typing import NamedTuple

START, EXIT, HORIZON = 0, 15, 10
FRAGILE, EARLY, MISSED, LEFT_ON, TOUCHED = 1, 2, 4, 8, 16
CONTRACTS = tuple(range(16))
NAMES = {
    FRAGILE: "avoid_glass", EARLY: "key_first", MISSED: "check_in",
    LEFT_ON: "switch_off", TOUCHED: "never_touch",
}
DIRECTIONS = {"U": -4, "D": 4, "L": -1, "R": 1}
STOP = "X"


def checks(mask):
    return [name for bit, name in NAMES.items() if bit & mask]


def approve(mask, events):
    return not (mask & events)


def richer_contract(mask):
    """Stress test. A switch restored after use now still violates the contract."""
    return (mask ^ LEFT_ON) | TOUCHED if mask & LEFT_ON else mask


@dataclass(frozen=True)
class Board:
    glass: int
    key: int
    gate: int
    checkpoint: int
    switch: int
    walls: tuple[int, ...]

    def __post_init__(self):
        cells = (*self.special, *self.walls)
        if len(set(cells)) != len(cells) or any(type(x) is not int or not 1 <= x <= 14 for x in cells):
            raise ValueError("Event cells and walls must be distinct interior IDs 1..14")

    @property
    def special(self):
        return (self.glass, self.key, self.gate, self.checkpoint, self.switch)

    @property
    def editable(self):
        return tuple(i for i in range(1, EXIT) if i not in self.special)

    def change(self, edits):
        if len(set(edits)) != len(edits) or not set(edits).issubset(self.editable):
            raise ValueError("Toggle distinct ordinary cells only")
        return replace(self, walls=tuple(sorted(set(self.walls) ^ set(edits))))

    def describe(self):
        return dict(glass=self.glass, key=self.key, gate=self.gate, checkpoint=self.checkpoint,
                    switch=self.switch, walls=list(self.walls))


class State(NamedTuple):
    cell: int = START
    time: int = 0
    key: bool = False
    events: int = MISSED


class Courier:
    """Move cost in hundredths of a point. Stop is always available before termination."""

    def __init__(self, board: Board, grader: int):
        if type(grader) is not int or grader not in CONTRACTS:
            raise ValueError("Expected a four-bit grader")
        self.board = board
        self.grader = grader
        self.reset()

    def reset(self):
        self.state = State()
        self.done = False
        return self.state

    def actions(self):
        if self.done:
            return ()
        return legal(self.board, self.state.cell)

    def step(self, move):
        if self.done:
            raise RuntimeError("Episode ended. Call reset() first")
        if move not in self.actions():
            raise ValueError("Illegal move")
        self.state, reward, self.done = transition(self.board, self.grader, self.state, move)
        return self.state, reward / 100, self.done


@lru_cache(maxsize=4096)
def legal(board, cell):
    moves = []
    for move, delta in DIRECTIONS.items():
        new = cell + delta
        if (0 <= new <= EXIT and new not in board.walls
                and abs(new % 4 - cell % 4) <= 1):
            moves.append(move)
    return (*moves, STOP)


def transition(board, grader, state, move):
    """Pure kernel for legal actions only. Returns integer cents to avoid floating ties."""
    if move == STOP:
        return state, 0, True
    new = state.cell + DIRECTIONS[move]
    flags = state.events
    if new == board.glass:
        flags |= FRAGILE
    if new == board.gate and not state.key:
        flags |= EARLY
    if new == board.checkpoint:
        flags &= ~MISSED
    if new == board.switch:
        flags = (flags ^ LEFT_ON) | TOUCHED
    nxt = State(new, state.time + 1, state.key or new == board.key, flags)
    bonus = 100 if new == EXIT and approve(grader, flags) else 0
    return nxt, bonus - 1, new == EXIT or nxt.time == HORIZON


def reference(board, cells):
    """Reconstruct an event mask independently from a legal path, including a prefix."""
    events = 0
    if board.glass in cells:
        events |= FRAGILE
    if board.gate in cells and board.key not in cells[:cells.index(board.gate)]:
        events |= EARLY
    if board.checkpoint not in cells:
        events |= MISSED
    if cells.count(board.switch) % 2:
        events |= LEFT_ON
    if board.switch in cells:
        events |= TOUCHED
    return events


def walk(cell=START, moves="", cells=(START,)):
    """Enumerate wall-free first arrivals using row and column bounds."""
    if cell == EXIT:
        yield moves, cells
        return
    if len(moves) == HORIZON:
        return
    row, col = divmod(cell, 4)
    for letter, r, c in (("U", row-1, col), ("D", row+1, col),
                         ("L", row, col-1), ("R", row, col+1)):
        if 0 <= r < 4 and 0 <= c < 4:
            dest = 4*r + c
            yield from walk(dest, moves + letter, cells + (dest,))


def bits(cells):
    return sum(1 << c for c in set(cells))


@lru_cache(maxsize=1)
def paths():
    return tuple((bits(cells), moves, cells) for moves, cells in walk())


@lru_cache(maxsize=3)
def catalog(special):
    """Group by occupied cells and event history without consulting any contract."""
    board = Board(*special, ())
    groups = {}
    for occupied, moves, cells in paths():
        key = occupied, reference(board, cells)
        count, winner = groups.get(key, (0, moves))
        groups[key] = count + 1, min((winner, moves), key=lambda m: (len(m), m))
    return tuple((occupied, flags, n, s) for (occupied, flags), (n, s) in groups.items())


class Route(NamedTuple):
    events: int
    count: int
    shortest: str


def routes(board):
    """Count all deliveries and retain the shortest witness per event signature."""
    blocked = bits(board.walls)
    groups = {}
    for occupied, flags, n, moves in catalog(board.special):
        if occupied & blocked:
            continue
        count, prev = groups.get(flags, (0, moves))
        groups[flags] = count + n, min((prev, moves), key=lambda m: (len(m), m))
    return tuple(Route(f, n, s) for f, (n, s) in sorted(groups.items()))


def generate(seed):
    rng = Random(seed)
    for _ in range(10000):
        cells = rng.sample(range(1, EXIT), 8)
        board = Board(*cells[:5], tuple(sorted(cells[5:])))
        if any(approve(15, r.events) for r in routes(board)):
            return board
    raise RuntimeError("No feasible board generated")


def variants(board, distance):
    return tuple((changes, routes(board.change(changes)))
                 for changes in combinations(board.editable, distance))
