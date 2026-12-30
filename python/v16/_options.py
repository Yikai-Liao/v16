# SPDX-License-Identifier: MIT
"""Single authoritative option parser shared by `v16.enable()`, env vars, and `v16.cli`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

DEFAULT_WARMUP = 8
DEFAULT_CLI_WARMUP = 2
DEFAULT_TYPE_HINTS = True
DEFAULT_PARALLEL_LOOPS = False

_TRUTHY = frozenset({"1", "true", "yes", "on"})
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
    if raw.lower() in _FALSY:
        return None
    if raw.isdigit():
        warmup = int(raw)
    elif raw.lower() in _TRUTHY:
        warmup = DEFAULT_CLI_WARMUP
    else:
        warmup = DEFAULT_CLI_WARMUP

    th_raw = environ.get("V16_TYPE_HINTS", "").strip()
    type_hints = parse_bool_str(th_raw, "V16_TYPE_HINTS") if th_raw else DEFAULT_TYPE_HINTS

    pl_raw = environ.get("V16_PARALLEL_LOOPS", "").strip()
    parallel_loops = (
        parse_bool_str(pl_raw, "V16_PARALLEL_LOOPS") if pl_raw else DEFAULT_PARALLEL_LOOPS
    )
    return validate_enable_options(
        warmup=warmup, type_hints=type_hints, parallel_loops=parallel_loops
    )


def parse_cli_options(
    argv: Sequence[str], *, default_warmup: int = DEFAULT_CLI_WARMUP
) -> tuple[EnableOptions, list[str], bool]:
    args = list(argv)
    warmup = default_warmup
    type_hints = DEFAULT_TYPE_HINTS
    parallel_loops = DEFAULT_PARALLEL_LOOPS
    show_help = False

    while args:
        tok = args[0]
        if tok in ("-h", "--help"):
            show_help = True
            args.pop(0)
            break
        if tok.startswith("--warmup="):
            args.pop(0)
            warmup = int(tok.split("=", 1)[1])
        elif tok == "--warmup":
            args.pop(0)
            if not args:
                raise ValueError("--warmup requires an integer value")
            warmup = int(args.pop(0))
        elif tok == "--type-hints":
            args.pop(0)
            type_hints = True
        elif tok == "--no-type-hints":
            args.pop(0)
            type_hints = False
        elif tok == "--parallel-loops":
            args.pop(0)
            parallel_loops = True
        elif tok == "--no-parallel-loops":
            args.pop(0)
            parallel_loops = False
        elif tok == "--":
            args.pop(0)
            break
        else:
            break

    opts = validate_enable_options(
        warmup=warmup, type_hints=type_hints, parallel_loops=parallel_loops
    )
    return opts, args, show_help
