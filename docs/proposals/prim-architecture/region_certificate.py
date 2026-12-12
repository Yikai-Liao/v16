# SPDX-License-Identifier: MIT
"""Integer witnesses for region-selection.md. No timing or engine dependency."""

from collections import Counter
from dataclasses import dataclass
from itertools import pairwise, product

# The sink t stands for both forced boxed occurrences. Their costs cancel.
PATH = "LGRtDtT"
SITES = "LGRDT"
BOXED = (80, 20, 80, 40, 100)
NATIVE = (20, 40, 20, 10, 20)
SIZE = (2, 1, 2, 1, 2)
EXIT, ENTRY = 20, 30


@dataclass(frozen=True)
class Witness:
    budget: int
    chosen: str
    price: int
    paths: tuple[tuple[str, int], ...]


def size(plan: str) -> int:
    return sum(n for i, n in zip(SITES, SIZE, strict=True) if i in plan)


def score(plan: str, corner: str | None) -> int:
    # Score the path directly. The same corner is used for every competitor.
    total = 0
    for i, b, n in zip(SITES, BOXED, NATIVE, strict=True):
        total += n if i in plan else b
        if corner is not None:
            total += 1 if (i in plan) == (i in corner) else -1
    for i, j in pairwise(PATH):
        if (i in plan) != (j in plan):
            total += EXIT if i in plan else ENTRY
            if corner is not None:
                total += 1 if (i in plan) == (i in corner) and (j in plan) == (j in corner) else -1
    return total


def certify(w: Witness) -> int:
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    chosen = w.chosen
    assert len(set(chosen)) == len(chosen) and set(chosen) <= set(SITES)
    assert w.price >= 0 and size(chosen) <= w.budget
    capacity = Counter()
    for i, b, n, m in zip(SITES, BOXED, NATIVE, SIZE, strict=True):
        capacity["s", i] += b + (-1 if i in chosen else 1)
        capacity[i, "t"] += n + (1 if i in chosen else -1) + w.price * m
    for i, j in pairwise(PATH):
        capacity[i, j] += EXIT + (1 if i in chosen and j not in chosen else -1)
        capacity[j, i] += ENTRY + (1 if j in chosen and i not in chosen else -1)

    # Nonnegative s-to-t path amounts give conservation by construction.
    flow = Counter()
    value = 0
    for path, amount in w.paths:
        assert path.startswith("s") and path.endswith("t") and amount > 0
        value += amount
        for edge in pairwise(path):
            flow[edge] += amount
            if flow[edge] > capacity[edge]:
                raise ValueError(f"capacity exceeded on {edge}")

    lower = value - w.price * w.budget
    assert score(chosen, chosen) == lower
    for flags in product((False, True), repeat=len(SITES)):
        plan = "".join(i for i, yes in zip(SITES, flags, strict=True) if yes)
        cut = sum(c for (i, j), c in capacity.items() if i in "s" + plan and j not in "s" + plan)
        assert cut == score(plan, chosen) + w.price * size(plan)
        if size(plan) <= w.budget:
            assert lower <= score(plan, chosen)
            assert score(chosen, None) <= score(plan, None)
    return lower


if __name__ == "__main__":
    for witness in (
        Witness(7, "LGRT", 0, (("sLt", 21), ("sGt", 19), ("sRt", 42), ("sDt", 41),
                                ("sTt", 52), ("sLGt", 19), ("sRGt", 3))),
        Witness(4, "LT", 16, (("sLt", 53), ("sGt", 21), ("sRt", 70), ("sDt", 41),
                               ("sTt", 84), ("sLGt", 21), ("sRGt", 11))),
    ):
        bound = certify(witness)
        print(witness.budget, witness.chosen, score(witness.chosen, None), bound)
        # Same value, one unit diverted onto a saturated arc.
        paths = witness.paths[:-2]
        (left, a), (right, b) = witness.paths[-2:]
        try:
            certify(Witness(witness.budget, witness.chosen, witness.price,
                            paths + ((left, a + 1), (right, b - 1))))
        except ValueError:
            continue
        raise AssertionError("overdrawn arc accepted")
