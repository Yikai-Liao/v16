# SPDX-License-Identifier: MIT
"""Bounded feedback corpus for the differential AST fuzzer."""
from __future__ import annotations

import ast
from collections import Counter, deque
from contextlib import contextmanager
import copy
import random
import sys
from types import CodeType
from typing import Any, Iterator

Case = tuple[ast.FunctionDef, list[tuple[str, tuple[Any, ...]]], str | None, str, list[ast.stmt]]
Edge = tuple[bytes, int, int]


@contextmanager
def trace_edges(module: CodeType) -> Iterator[set[Edge]]:
    """Only instrument this disposable stock clone, including its nested helpers."""
    mon = sys.monitoring
    events = mon.events.BRANCH_LEFT, mon.events.BRANCH_RIGHT, mon.events.JUMP
    edges: set[Edge] = set()

    def hit(code: CodeType, src: int, dst: int) -> None:
        # Ignore co_name so renamed AST copies share control-flow coverage.
        edges.add((code.co_code, src, dst))

    for tool in (3, 4, mon.COVERAGE_ID):
        try:
            mon.use_tool_id(tool, "v16-fuzz")
            break
        except ValueError:
            continue
    else:
        raise RuntimeError("no free monitoring tool for fuzz feedback")
    codes = [module]
    try:
        for event in events:
            mon.register_callback(tool, event, hit)
        for code in codes:
            codes.extend(c for c in code.co_consts if isinstance(c, CodeType))
            mon.set_local_events(tool, code, sum(events))
        yield edges
    finally:
        mon.clear_tool_id(tool)
        mon.free_tool_id(tool)


class Corpus:
    """Give each discovery the next turn, then rotate older parents fairly."""

    def __init__(self) -> None:
        self.parents: deque[tuple[int, Case]] = deque()
        self.edges: set[Edge] = set()
        self.states: Counter[str] = Counter()

    def observe(self, step: int, case: Case, edges: set[Edge], info: dict[str, Any]) -> None:
        flags = ("compiled", "native_ok_returns", "stock_fallbacks", "deopt_exits")
        state = "+".join(k for k in flags if info.get(k)) or "stock"
        if state not in self.states or not edges.issubset(self.edges):
            self.parents.appendleft((step, case))
        self.states[state] += 1
        self.edges.update(edges)

    def select(self) -> tuple[int, Case]:
        parent = self.parents[0]
        self.parents.rotate(-1)
        return parent


def mutate(case: Case, seed: int, structural: bool, ints: tuple[int, ...], floats: tuple[float, ...]) -> Case:
    rng = random.Random(seed)
    fn, calls, shadow, profile, setup = case
    if structural:
        # Flip a branch, or introduce one for straight-line code. Never edit loop
        # counters, shift masks, bounded ranges or the helpers' recursion guards.
        fn = copy.deepcopy(fn)
        branches = [n for n in ast.walk(fn) if isinstance(n, (ast.If, ast.IfExp))]
        if branches:
            branch = rng.choice(branches)
            branch.test = ast.UnaryOp(op=ast.Not(), operand=branch.test)
        elif fn.args.args:
            x, y = (rng.choice(fn.args.args).arg for _ in range(2))
            op = rng.choice(("<", ">=", "==", "!="))
            fn.body.insert(0, ast.parse(f"if {x} {op} 0: {y} = -{x}").body[0])
    elif calls:
        calls = calls.copy()
        i = rng.randrange(len(calls))
        phase, args = calls[i]
        if not args:
            return fn, calls, shadow, profile, setup
        j = rng.randrange(len(args))
        old = args[j]
        if type(old) is bool:
            pool: tuple[Any, ...] = (True, False)
        elif type(old) is float:
            pool = floats
        elif type(old) is int:
            pool = ints
        else:
            return fn, calls, shadow, profile, setup
        choices = [v for v in pool if repr(v) != repr(old)]
        if choices:
            calls[i] = phase, args[:j] + (rng.choice(choices),) + args[j + 1:]
    return fn, calls, shadow, profile, setup
