"""Fulmen: Minimalist C++20 + Google Highway + PulseGC Arena + unipar JIT for CPython 3.15+."""

from __future__ import annotations
import copy
import gc
import os
import sys
from ._fulmen import (
    compile_dry_run,
    compiled_units,
    disable,
    enable,
    enable_crash_diagnostics,
    inspect,
    instrument as _instrument,
    is_enabled,
    reset_stats,
    set_compile_fuel,
    stats,
    top_bailouts,
)

__version__ = "0.5.0"
__all__ = [
    "enable",
    "disable",
    "is_enabled",
    "jit",
    "inspect",
    "compile_dry_run",
    "compiled_units",
    "set_compile_fuel",
    "enable_crash_diagnostics",
    "verify",
    "stats",
    "top_bailouts",
    "reset_stats",
]


def jit(fn=None, *, warmup: int | None = None):
    """Decorator to mark a Python 3.15+ function for Fulmen native compilation."""
    if warmup is not None:
        enable(warmup=warmup)

    def _wrap(f):
        return _instrument(f)

    return _wrap(fn) if fn is not None else _wrap


def verify(fn, sample_args=(), *, runs: int = 6, check_refcounts: bool = True) -> dict:
    """Differential verification & debugging surface for Fulmen JIT compilation.

    1. Cross-compiles `fn` to both `arm64` and `x86_64`, running the MachProgram
       IR/bank/bounds verifier and checking strictly zero `nop` instructions.
    2. Executes `fn` in pure CPython (JIT disabled) as the reference oracle.
    3. Enables crash symbolization + JIT, executes `fn` natively across `runs`
       calls, and checks result equivalence and input `sys.getrefcount` invariance.
    """
    enable_crash_diagnostics()
    args_tup = tuple(sample_args)
    dry_arm64 = compile_dry_run(fn, args_tup, arch="arm64")
    dry_x64 = compile_dry_run(fn, args_tup, arch="x86_64")
    if dry_arm64["ok"] != dry_x64["ok"]:
        raise AssertionError(f"Asymmetric backend result: arm64={dry_arm64.get('error')} vs x86_64={dry_x64.get('error')}")
    for arch_name, dr in (("arm64", dry_arm64), ("x86_64", dry_x64)):
        nops = [ins for ins in dr.get("ir_asm_map", []) if "nop" in ins["asm"].lower()]
        if nops:
            raise AssertionError(f"Forbidden nop instruction in {arch_name}: {nops[0]}")

    was_enabled = is_enabled()
    disable()
    ref_args = [copy.deepcopy(a) for a in args_tup]
    expected = fn(*ref_args)

    enable(warmup=1)
    _instrument(fn)
    gc.collect()
    rc_before = [sys.getrefcount(a) for a in args_tup]
    got = None
    for _ in range(max(runs, 3)):
        call_args = [copy.deepcopy(a) if isinstance(a, (list, dict, set, bytearray)) else a for a in args_tup]
        got = fn(*call_args)
    del call_args
    gc.collect()
    rc_after = [sys.getrefcount(a) for a in args_tup]

    if not was_enabled:
        disable()

    if got != expected:
        raise AssertionError(f"Differential mismatch in {fn.__qualname__}: got={got!r} != expected={expected!r}")
    if check_refcounts:
        for idx, ( a, b0, b1 ) in enumerate(zip(args_tup, rc_before, rc_after)):
            if not isinstance(a, (int, float, bool, str, bytes, type(None))) and b0 != b1:
                raise AssertionError(f"Refcount leak/underflow on arg[{idx}] ({type(a).__name__}): {b0} -> {b1}")

    info = inspect(fn)
    return {
        "ok": True,
        "compiled": info.get("compiled", False),
        "arm64_bytes": dry_arm64.get("code_bytes", 0),
        "x86_64_bytes": dry_x64.get("code_bytes", 0),
        "native_calls": info.get("native_calls", 0),
        "bailout_calls": info.get("bailout_calls", 0),
        "intrinsics": info.get("lowered_intrinsics", []),
    }


if os.environ.get("FULMEN", "").strip() not in ("", "0", "false", "False"):
    try:
        _w = int(os.environ["FULMEN"]) if os.environ["FULMEN"].isdigit() else 2
    except ValueError:
        _w = 2
    enable(warmup=_w)
