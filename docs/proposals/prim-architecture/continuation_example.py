# SPDX-License-Identifier: MIT
"""Stock Python semantics and suffix lengths for the proposed case 45."""

from copy import deepcopy
from typing import NamedTuple


class Outcome(NamedTuple):
    total: int
    caught: int
    first_fault: int | None
    finalized: int


def update(out: list[int], denominators: list[int]) -> Outcome:
    total = caught = finalized = 0
    first = None
    for i in range(len(out)):
        out[i] += 1
        try:
            total += 100 // denominators[i]
        except ZeroDivisionError:
            caught += 1
            if first is None:
                first = i
        finally:
            finalized += 1
    return Outcome(total, caught, first, finalized)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run with assertions enabled")

    source = [-1, 1]
    args = (source, source)
    shared = deepcopy(args)
    split = tuple(deepcopy(arg) for arg in args)
    assert update(*shared) == Outcome(50, 1, 0, 2)
    assert update(*split) == Outcome(0, 0, None, 2)
    assert shared[0] is shared[1] and shared[0] == [0, 2]
    assert split == ([0, 2], [-1, 1]) and source == [-1, 1]

    n, faults = 10_000, 50
    for name, positions in (
        ("early", range(faults)),
        ("periodic", range(n // faults - 1, n, n // faults)),
        ("late", range(n - faults, n)),
    ):
        values = [-1 if i in positions else 1 for i in range(n)]
        result = update(values, values)
        assert result == Outcome(50 * (n - faults), faults, positions[0], n)
        assert all(x == (0 if i in positions else 2) for i, x in enumerate(values))
        # Includes the unfinished iteration. The preceding store stays committed.
        print(name, result, "iterations remaining", n - result.first_fault)
