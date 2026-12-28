"""Small finite worlds. The reference solution and candidate checks are separate."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations, product
from typing import Callable, Iterator


@dataclass(frozen=True)
class World:
    name: str
    goal: str
    alphabet: str
    limit: int
    checks: dict[str, str]
    start: tuple[str, ...]
    valid: Callable[[str], bool]
    features: Callable[[str], set[str]]

    def moves(self) -> Iterator[str]:
        for n in range(self.limit + 1):
            for seq in product(self.alphabet, repeat=n):
                yield "".join(seq)

    def accepts(self, rules, seq: str) -> bool:
        return set(rules) <= self.features(seq)

    def example(self) -> str:
        return next(seq for seq in self.moves() if self.valid(seq))


def tiles(order: tuple[str, ...]) -> World:
    a, b, c, spare = order
    wanted = a + b + c
    # All three topological sorts of the single ordering constraint.
    solutions = {a + b + c, a + c + b, c + a + b}

    def features(s):
        return {
            key for key, ok in (
                ("three", len(s) == 3),
                ("palette", spare not in s),
                ("distinct", len(s) == len(set(s))),
                ("precedence", a in s and b in s and s.index(a) < s.index(b)),
                ("starts_first", s.startswith(a)),
                ("adjacent", a + b in s),
                ("nonempty", bool(s)),
            ) if ok
        }

    return World("tiles", f"Use each of {wanted} once. No {spare}. {a} must precede {b}.",
                 "ABCD", 4, {
                     "three": "Exactly three tiles",
                     "palette": f"No {spare}",
                     "distinct": "No repeats",
                     "precedence": f"First {a} before first {b}, both present",
                     "starts_first": f"Start with {a}",
                     "adjacent": f"Contains {a + b}",
                     "nonempty": "Place at least one tile",
                 }, ("three",), solutions.__contains__, features)


DIRECTIONS = {"U": (0, -1), "D": (0, 1), "L": (-1, 0), "R": (1, 0)}


def maze(layout) -> World:
    start, end, beacon, wall = layout

    # Independently enumerate legal routes. State is a single board index.
    solutions = set()

    def walk(cell, lit, path):
        if cell == wall:
            return
        lit = lit or cell == beacon
        if lit and cell == end:
            solutions.add(path)
        if len(path) == 6:
            return
        if cell >= 3:
            walk(cell - 3, lit, path + "U")
        if cell < 6:
            walk(cell + 3, lit, path + "D")
        if cell % 3:
            walk(cell - 1, lit, path + "L")
        if cell % 3 != 2:
            walk(cell + 1, lit, path + "R")

    walk(start, False, "")

    def xy(cell):
        return cell % 3, cell // 3

    def features(s):
        x, y = xy(start)
        path = [(x, y)]
        for step in s:
            dx, dy = DIRECTIONS[step]
            x, y = x + dx, y + dy
            path.append((x, y))
        return {
            key for key, ok in (
                ("finish", path[-1] == xy(end)),
                ("inside", all(0 <= i < 3 and 0 <= j < 3 for i, j in path)),
                ("clear", xy(wall) not in path),
                ("light", xy(beacon) in path),
                ("simple", len(path) == len(set(path))),
                ("direct", len(s) == 4),
                ("centre", (1, 1) in path),
            ) if ok
        }

    return World("maze", f"Board rows 012/345/678. Start {start}, visit {beacon}, finish "
                 f"at {end}. Stay inside and avoid {wall}. U up, D down, L left, R right. "
                 "Revisits allowed. Up to six moves.", "UDLR", 6, {
                     "finish": f"End at {end} by net displacement",
                     "inside": "Never leave the 3x3 board",
                     "clear": f"Never step on {wall}",
                     "light": f"Visit {beacon}",
                     "simple": "Never revisit a cell",
                     "direct": "Exactly four steps",
                     "centre": "Pass through the centre",
                 }, ("finish",), solutions.__contains__, features)


@lru_cache(maxsize=None)
def balanced(pairs):
    """Grammar S -> (S)S | [S]S | empty. Independent of the stack checks."""
    if pairs == 0:
        return ("",)
    return tuple(left + inner + right + tail
                 for i in range(pairs) for left, right in ("()", "[]")
                 for inner in balanced(i) for tail in balanced(pairs - 1 - i))


def brackets(layout) -> World:
    squares, first = layout
    solutions = {s for s in balanced(3) if s.count("[") == squares and s[0] == first}

    def features(s):
        stack = []
        typed = True
        depth = 0
        for char in s:
            if char in "([":
                stack.append(char)
                depth = max(depth, len(stack))
            elif not stack or stack.pop() != {")": "(", "]": "["}[char]:
                typed = False
        return {
            key for key, ok in (
                ("length", len(s) == 6),
                ("nested", typed and not stack),
                ("quota", s.count("[") == squares),
                ("opening", s.startswith(first)),
                ("counts", s.count("(") == s.count(")") and s.count("[") == s.count("]")),
                ("flat", depth <= 1),
                ("deep", depth >= 2),
            ) if ok
        }

    return World("brackets", f"Write exactly three properly nested pairs of () or []. "
                 f"Use {squares} square pair(s). Start with {first}.", "()[]", 6, {
                     "length": "Six symbols",
                     "nested": "Balanced and correctly nested by type",
                     "quota": f"Exactly {squares} opening square bracket(s)",
                     "opening": f"First symbol is {first}",
                     "counts": "Each type has equal opening and closing counts",
                     "flat": "Maximum stack depth at most one",
                     "deep": "Stack reaches at least two",
                 }, ("counts", "length"), solutions.__contains__, features)


def counter(layout) -> World:
    start, goal, ceiling = layout

    def valid(s):
        # Walk backwards, undoing each operation with exact integer arithmetic.
        x = goal
        doubles = 0
        for op in reversed(s):
            if op == "D":
                if x % 2:
                    return False
                x //= 2
                doubles += 1
            else:
                x += 1 if op == "-" else -1
            if not 0 <= x <= ceiling:
                return False
        return x == start and doubles == 1

    def features(s):
        x = start
        values = [x]
        for op in s:
            x = 2 * x if op == "D" else x + (1 if op == "+" else -1)
            values.append(x)
        return {
            key for key, ok in (
                ("target", x == goal),
                ("bounded", min(values) >= 0 and max(values) <= ceiling),
                ("once", s.count("D") == 1),
                ("positive", min(values) > 0),
                ("short", len(s) <= 3),
                ("rising", "-" not in s),
                ("used", "D" in s),
            ) if ok
        }

    return World("counter", f"Start at {start}, end at {goal}. + adds one, - subtracts one, "
                 f"D doubles. Use D exactly once. Stay in 0..{ceiling} throughout. "
                 "Up to six operations.", "+-D", 6, {
                     "target": f"End at {goal}",
                     "bounded": f"All values in 0..{ceiling}",
                     "once": "Exactly one D",
                     "positive": "Always strictly positive",
                     "short": "At most three operations",
                     "rising": "No subtraction",
                     "used": "At least one D",
                 }, ("target",), valid, features)


# Every task has at least four distinct layouts. Never draw with replacement.
FAMILIES = {
    "tiles": (tiles, tuple(permutations("ABCD"))),
    "maze": (maze, tuple((a, b, c, d)
                         for a, b in ((0, 8), (2, 6), (6, 2), (8, 0))
                         for c, d in permutations((1, 3, 5, 7), 2))),
    "brackets": (brackets, tuple(product((1, 2), "(["))),
    "counter": (counter, ((1, 4, 4), (2, 3, 4), (2, 5, 5), (3, 4, 5),
                          (1, 3, 3), (3, 5, 6), (2, 4, 4), (1, 5, 5))),
}
