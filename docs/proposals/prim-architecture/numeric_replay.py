# SPDX-License-Identifier: MIT
"""Replay numeric counterexamples on installed V16 0.x and isolated stock CPython."""

from difflib import unified_diff
from math import ceil, exp, floor, sin
import subprocess
import sys


def greater(x: int, limit: float):
    return x > limit


def count_above(x: int, limit: float, n: int):
    total = 0
    for i in range(n):
        if x + i > limit:
            total += 1
    return total


def quotient(x: int, y: int):
    return x / y


def power(x: float):
    return x ** -1.5


def down(x: float):
    return floor(x)


def up(x: float):
    return ceil(x)


def exponential(x: float):
    return exp(x)


def sine(x: float):
    return sin(x)


def winner(x: float, y: float):
    return min(x, y)


def store(out: list[float], x: float):
    out[0] = x
    return x


def cases():
    x, limit = 2**53 + 1, float(2**53)
    yield greater, (x, limit)
    yield count_above, (x, limit, 1024)
    yield quotient, (x, 3)
    yield power, (2.0**700,)
    yield down, (1.5,)
    yield up, (1.5,)
    yield exponential, (1000.0,)
    yield sine, (float("inf"),)
    yield winner, (float("1.5"), float("1.5"))
    yield store, ([float("0.0")], float("2.75"))


def observe(fn, args):
    try:
        result = fn(*args)
    except (OverflowError, ValueError) as error:
        return f"{fn.__name__} {type(error).__name__} {error.args!r}"
    value = result.hex() if type(result) is float else repr(result)
    line = f"{fn.__name__} {type(result).__name__} {value}"
    if fn is winner:
        line += f" first={result is args[0]}"
    if fn is store:
        line += f" returned_input={result is args[1]} stored_input={args[0][0] is args[1]}"
    return line


def runtime():
    jit = getattr(sys, "_jit", None)
    return (sys._is_gil_enabled(), jit.is_enabled() if jit else None)


def replay():
    stock = subprocess.check_output(
        [sys.executable, "-I", "-S", __file__, "--stock"], text=True
    ).splitlines()
    import v16

    if stock.pop(0) != repr(runtime()) or runtime()[1]:
        raise RuntimeError("require matching GIL modes and disabled CPython JIT")
    for fn, args in cases():
        v16.jit(fn, warmup=1)
        for _ in range(4):
            observe(fn, (1.5,) if fn in (exponential, sine) else args)
    actual = []
    unconfirmed = []
    for fn, args in cases():
        before = v16.inspect(fn)
        actual.append(observe(fn, args))
        after = v16.inspect(fn)
        calls = after["native_calls"] - before["native_calls"]
        exits = after["bailout_calls"] - before["bailout_calls"]
        print(fn.__name__, "native", calls, "bailouts", exits, file=sys.stderr)
        if not after["compiled"] or calls != 1 or exits:
            unconfirmed.append(fn.__name__)
    if unconfirmed:
        print("Unconfirmed native results", unconfirmed, file=sys.stderr)
    print(*unified_diff(stock, actual, "stock", "v16", lineterm=""), sep="\n")
    return 1 if stock != actual else 2 if unconfirmed else 0


if __name__ == "__main__":
    if sys.argv[1:] == ["--stock"]:
        print(runtime())
        for fn, args in cases():
            print(observe(fn, args))
    elif len(sys.argv) == 1:
        raise SystemExit(replay())
    else:
        raise SystemExit("usage: numeric_replay.py [--stock]")
