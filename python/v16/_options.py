# SPDX-License-Identifier: MIT
"""Authoritative enable-option validator and environment parser for `v16.enable()`."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

DEFAULT_WARMUP = 8
DEFAULT_TYPE_HINTS = True
DEFAULT_PARALLEL_LOOPS = False

_TRUTHY_WORDS = frozenset({"true", "yes", "on"})
_TRUTHY = frozenset({"1", *_TRUTHY_WORDS})
_FALSY = frozenset({"", "0", "false", "no", "off"})


@dataclass(frozen=True, slots=True)
class EnableOptions:
    warmup: int = DEFAULT_WARMUP
    type_hints: bool = DEFAULT_TYPE_HINTS
    parallel_loops: bool = DEFAULT_PARALLEL_LOOPS


def validate_warmup(value: Any, *, allow_none: bool = False) -> int | None:
    if value is None:
        if allow_none:
            return None
        raise TypeError("warmup must be a non-negative int, not None")
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"warmup must be a non-negative int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"warmup must be >= 0, got {value}")
    return value


def validate_bool(value: Any, name: str, *, allow_none: bool = False) -> bool | None:
    if value is None:
        if allow_none:
            return None
        raise TypeError(f"{name} must be a bool, not None")
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def parse_bool_str(raw: str, name: str) -> bool:
    norm = raw.strip().lower()
    if norm in _TRUTHY:
        return True
    if norm in _FALSY:
        return False
    raise ValueError(f"Invalid boolean value for {name}: {raw!r}")


def validate_enable_options(
    *,
    warmup: int = DEFAULT_WARMUP,
    type_hints: bool = DEFAULT_TYPE_HINTS,
    parallel_loops: bool = DEFAULT_PARALLEL_LOOPS,
) -> EnableOptions:
    w = validate_warmup(warmup, allow_none=False)
    th = validate_bool(type_hints, "type_hints", allow_none=False)
    pl = validate_bool(parallel_loops, "parallel_loops", allow_none=False)
    assert w is not None and th is not None and pl is not None
    return EnableOptions(warmup=w, type_hints=th, parallel_loops=pl)


def parse_env_options(environ: Mapping[str, str]) -> EnableOptions | None:
    raw = environ.get("V16", "").strip()
    norm = raw.lower()
    if norm in _FALSY:
        return None
    if norm in _TRUTHY_WORDS:
        warmup = DEFAULT_WARMUP
    elif raw.isascii() and raw.isdigit():
        warmup = int(raw)
    else:
        raise ValueError(
            f"Invalid value for V16: {raw!r} "
            "(expected a non-negative integer or true/false/yes/no/on/off)"
        )

    th_raw = environ.get("V16_TYPE_HINTS", "").strip()
    type_hints = parse_bool_str(th_raw, "V16_TYPE_HINTS") if th_raw else DEFAULT_TYPE_HINTS

    pl_raw = environ.get("V16_PARALLEL_LOOPS", "").strip()
    parallel_loops = (
        parse_bool_str(pl_raw, "V16_PARALLEL_LOOPS") if pl_raw else DEFAULT_PARALLEL_LOOPS
    )
    return validate_enable_options(
        warmup=warmup, type_hints=type_hints, parallel_loops=parallel_loops
    )
