# SPDX-License-Identifier: MIT
"""Stock oracle for a join, a possibly aliasing store and two owning results."""

from dataclasses import dataclass
import weakref


@dataclass(frozen=True)
class Item:
    value: int


def select(left, right, replacement, from_slot):
    saved = left[0] if from_slot else replacement
    right[0] = replacement
    return saved, saved


def reload_after_store(left, right, replacement, from_slot):
    # Negative control. All payloads and the final reference balance still agree.
    right[0] = replacement
    saved = left[0] if from_slot else replacement
    return saved, saved


def observe(fn, alias, from_slot):
    left = [Item(7)]
    right = left if alias else [Item(7)]
    replacement = Item(7)
    events = []
    old = weakref.ref(left[0], lambda _: events.append("released"))
    pair = fn(left, right, replacement, from_slot)
    assert right[0] is replacement
    assert left[0] is (replacement if alias else old())
    assert pair == (replacement, replacement) and pair[0] is pair[1]
    assert pair[0] is old() or pair[0] is replacement
    events.append("old" if pair[0] is old() else "replacement")
    del pair
    events.append("dropped pair")
    left.clear()
    return tuple(events)


def verify(fn):
    # (alias, from_slot) determines the identity and when the weakref fires.
    cases = {
        (True, True): ("old", "released", "dropped pair"),
        (True, False): ("released", "replacement", "dropped pair"),
        (False, True): ("old", "dropped pair", "released"),
        (False, False): ("replacement", "dropped pair", "released"),
    }
    for (alias, from_slot), expected in cases.items():
        observed = observe(fn, alias, from_slot)
        assert observed == expected, (alias, from_slot, observed, expected)

    # Keep a separate identity witness for a path with no user finalizer.
    first, second = float("7.25"), float("7.25")
    assert first == second and first is not second
    source = [first]
    result = fn(source, source, second, True)
    assert source[0] is second and result[0] is first and result[1] is first


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    verify(select)
    for fn in (select, reload_after_store):
        print(fn.__name__, observe(fn, True, True))
    assert observe(reload_after_store, True, True) == ("released", "replacement", "dropped pair")
