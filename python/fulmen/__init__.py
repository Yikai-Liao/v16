"""Fulmen: Minimalist C++20 + Google Highway + PulseGC JIT for stock CPython 3.14+."""

from __future__ import annotations
import os
from ._fulmen import (
    compile_dry_run,
    disable,
    enable,
    inspect,
    instrument as _instrument,
    is_enabled,
    reset_stats,
    sort,
    stats,
    top_bailouts,
)

__version__ = "0.3.0"
__all__ = [
    "enable",
    "disable",
    "is_enabled",
    "jit",
    "inspect",
    "sort",
    "compile_dry_run",
    "stats",
    "top_bailouts",
    "reset_stats",
]


def jit(fn=None, *, warmup: int | None = None):
    """Decorator to mark a Python function for Fulmen native vectorcall compilation."""
    if warmup is not None:
        enable(warmup=warmup)

    def _wrap(f):
        return _instrument(f)

    return _wrap(fn) if fn is not None else _wrap


if os.environ.get("FULMEN", "").strip() not in ("", "0", "false", "False"):
    try:
        _w = int(os.environ["FULMEN"]) if os.environ["FULMEN"].isdigit() else 2
    except ValueError:
        _w = 2
    enable(warmup=_w)
