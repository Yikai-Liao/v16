"""V16: Minimalist C++20 + Google Highway + DCT8 Arena + unipar JIT for CPython 3.15+.

Interface contract:
  - Hides: CPython 3.15/3.15t direct `fn->vectorcall` patching, FlatSSA/Highway native
    compilation, push-invalidated `WatcherGraph`, sharded execution counters, and epoch
    reclamation.
  - Caller contract: `enable()`, `disable()`, and `disabled()` are process-wide (thread-safe
    on CPython 3.15t); `@jit` is strictly function-scoped and never mutates global state.
  - Failure semantics: unsupported functions execute identically in stock CPython; `verify()`
    raises `AssertionError` on any backend asymmetry, `nop` emission, semantic divergence, or
    refcount drift without mutating global JIT configuration.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import copy
import gc
import importlib
import os
import sys
from typing import Any

from ._options import (
    DEFAULT_PARALLEL_LOOPS,
    DEFAULT_TYPE_HINTS,
    DEFAULT_WARMUP,
    parse_env_options as _parse_env_options,
    validate_bool as _validate_bool,
    validate_enable_options as _validate_enable_options,
    validate_warmup as _validate_warmup,
)
from ._v16 import (
    _begin_verify,
    _end_verify,
    _enter_disabled,
    _exit_disabled,
    compile_dry_run as _compile_dry_run,
    disable as _disable,
    enable as _enable,
    inspect as _inspect,
    instrument as _instrument,
    is_enabled as _is_enabled,
    stats as _stats,
)

__version__ = "0.5.0"
__all__ = [
    "enable",
    "disable",
    "is_enabled",
    "disabled",
    "jit",
    "inspect",
    "stats",
    "verify",
]


def enable(
    *,
    warmup: int = DEFAULT_WARMUP,
    type_hints: bool = DEFAULT_TYPE_HINTS,
    parallel_loops: bool = DEFAULT_PARALLEL_LOOPS,
) -> None:
    """Enable process-wide V16 native JIT compilation."""
    opts = _validate_enable_options(
        warmup=warmup, type_hints=type_hints, parallel_loops=parallel_loops
    )
    _enable(warmup=opts.warmup, type_hints=opts.type_hints, parallel_loops=opts.parallel_loops)


def disable() -> None:
    """Disable process-wide V16 native JIT (function-scoped `@v16.jit` stays active)."""
    _disable()


def is_enabled() -> bool:
    """Return True iff global JIT is active (`user_enabled and disable_depth == 0`)."""
    return bool(_is_enabled())


@contextmanager
def disabled() -> Iterator[None]:
    """Process-wide re-entrant/thread-safe context manager pausing all JIT execution."""
    _enter_disabled()
    try:
        yield
    finally:
        _exit_disabled()


def jit(
    fn: Any = None,
    *,
    warmup: int | None = None,
    type_hints: bool | None = None,
) -> Any:
    """Function-scoped decorator marking one Python function for V16 compilation.

    Never mutates global `enable()` / `disable()` state or global thresholds.
    """
    w = _validate_warmup(warmup, allow_none=True)
    th = _validate_bool(type_hints, "type_hints", allow_none=True)
    w_arg = -1 if w is None else w
    th_arg = -1 if th is None else (1 if th else 0)

    def _wrap(f: Any) -> Any:
        return _instrument(f, warmup=w_arg, type_hints=th_arg)

    return _wrap(fn) if fn is not None else _wrap


def inspect(fn: Any) -> dict[str, Any]:
    """Return Schema v2 inspection metadata (entries, deps, SSA, reg_alloc, ASM) for `fn`."""
    return _inspect(fn)


def stats(*, reset: bool = False) -> dict[str, Any]:
    """Return aggregated sharded runtime counters; optionally reset counters after capture."""
    do_reset = _validate_bool(reset, "reset", allow_none=False)
    assert do_reset is not None
    return _stats(reset=do_reset)


def _check_dual_isa_dry_run(
    fn: Any, args_tup: tuple[Any, ...], *, type_hints: bool
) -> tuple[dict[str, Any], dict[str, Any]]:
    dry_arm64 = _compile_dry_run(fn, args_tup, arch="arm64", type_hints=type_hints)
    dry_x64 = _compile_dry_run(fn, args_tup, arch="x86_64", type_hints=type_hints)
    if dry_arm64["ok"] != dry_x64["ok"]:
        raise AssertionError(
            f"Asymmetric backend result (type_hints={type_hints}): "
            f"arm64={dry_arm64.get('error')} vs x86_64={dry_x64.get('error')}"
        )
    for arch_name, dr in (("arm64", dry_arm64), ("x86_64", dry_x64)):
        nops = [ins for ins in dr.get("ir_asm_map", []) if "nop" in ins["asm"].lower()]
        if nops:
            raise AssertionError(
                f"Forbidden nop instruction in {arch_name} (type_hints={type_hints}): {nops[0]}"
            )
    return dry_arm64, dry_x64


def verify(
    fn: Any,
    sample_args: tuple[Any, ...] | list[Any] = (),
    *,
    runs: int = 6,
    thorough: bool = False,
) -> dict[str, Any]:
    """Differential verification of `fn` against stock CPython without mutating global config.

    1. Cross-compiles `fn` to both `arm64` and `x86_64`, verifying IR parity and zero `nop`s.
    2. Runs stock CPython oracle under `with v16.disabled():`.
    3. Instruments `fn` strictly function-scoped, runs `runs` invocations, and verifies
       result equivalence and `sys.getrefcount` invariance before restoring `fn`'s binding.
    4. When `thorough=True`, also cross-verifies `type_hints=False`, checks mutated container
       argument parity, and verifies `with v16.disabled():` toggle invariance.
    """
    if isinstance(runs, bool) or not isinstance(runs, int) or runs < 1:
        raise ValueError(f"runs must be a positive int, got {runs!r}")
    is_thorough = _validate_bool(thorough, "thorough", allow_none=False)
    assert is_thorough is not None

    args_tup = tuple(sample_args)
    dry_arm64, dry_x64 = _check_dual_isa_dry_run(fn, args_tup, type_hints=True)
    dry_no_hints: dict[str, Any] | None = None
    if is_thorough:
        nh_arm64, nh_x64 = _check_dual_isa_dry_run(fn, args_tup, type_hints=False)
        dry_no_hints = {
            "ok": bool(nh_arm64["ok"] and nh_x64["ok"]),
            "arm64_bytes": nh_arm64.get("code_bytes", 0),
            "x86_64_bytes": nh_x64.get("code_bytes", 0),
        }

    with disabled():
        ref_args = [copy.deepcopy(a) for a in args_tup]
        expected = fn(*ref_args)

    tok = _begin_verify(fn)
    info: dict[str, Any]
    got: Any = None
    mut_mismatch: str | None = None
    try:
        gc.collect()
        rc_before = [sys.getrefcount(a) for a in args_tup]
        call_args: list[Any] = []
        for _ in range(max(runs, 3)):
            call_args = [
                copy.deepcopy(a) if isinstance(a, (list, dict, set, bytearray)) else a
                for a in args_tup
            ]
            got = fn(*call_args)
        if is_thorough:
            for idx, (ra, ca) in enumerate(zip(ref_args, call_args)):
                if isinstance(ra, (list, dict, set, bytearray)) and ca != ra:
                    mut_mismatch = (
                        f"Mutated arg[{idx}] divergence in {fn.__qualname__}: {ca!r} != {ra!r}"
                    )
                    break
        del call_args
        gc.collect()
        rc_after = [sys.getrefcount(a) for a in args_tup]

        if is_thorough:
            with disabled():
                toggle_args = [copy.deepcopy(a) for a in args_tup]
                toggle_got = fn(*toggle_args)
            if toggle_got != expected:
                raise AssertionError(
                    f"Disabled-toggle mismatch in {fn.__qualname__}: {toggle_got!r} != {expected!r}"
                )
            resume_args = [copy.deepcopy(a) for a in args_tup]
            resume_got = fn(*resume_args)
            if resume_got != expected:
                raise AssertionError(
                    f"Post-disabled resume mismatch in {fn.__qualname__}: "
                    f"{resume_got!r} != {expected!r}"
                )

        info = _inspect(fn)
    finally:
        _end_verify(fn, tok)

    if got != expected:
        raise AssertionError(
            f"Differential mismatch in {fn.__qualname__}: got={got!r} != expected={expected!r}"
        )
    if mut_mismatch is not None:
        raise AssertionError(mut_mismatch)
    for idx, (a, b0, b1) in enumerate(zip(args_tup, rc_before, rc_after)):
        if not isinstance(a, (int, float, bool, str, bytes, type(None))) and b0 != b1:
            raise AssertionError(
                f"Refcount leak/underflow on arg[{idx}] ({type(a).__name__}): {b0} -> {b1}"
            )

    out: dict[str, Any] = {
        "ok": True,
        "compiled": info.get("compiled", False),
        "thorough": is_thorough,
        "arm64_bytes": dry_arm64.get("code_bytes", 0),
        "x86_64_bytes": dry_x64.get("code_bytes", 0),
        "native_calls": info.get("native_calls", 0),
        "bailout_calls": info.get("bailout_calls", 0),
        "intrinsics": info.get("lowered_intrinsics", []),
    }
    if dry_no_hints is not None:
        out["dry_run_no_hints"] = dry_no_hints
    return out


def __getattr__(name: str) -> Any:
    if name == "debug":
        return importlib.import_module("v16.debug")
    raise AttributeError(f"module 'v16' has no attribute {name!r}")


_env_opts = _parse_env_options(os.environ)
if _env_opts is not None:
    enable(
        warmup=_env_opts.warmup,
        type_hints=_env_opts.type_hints,
        parallel_loops=_env_opts.parallel_loops,
    )
