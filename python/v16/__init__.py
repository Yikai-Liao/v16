# SPDX-License-Identifier: MIT
"""V16: Pure-Rust native JIT compiler for CPython 3.15+/3.15t (`arm64`, `x86_64`).

Interface contract:
  - Hides: CPython 3.15/3.15t direct `fn->vectorcall` patching, orthogonal 7-op PrimIR
    compilation via `v16-codegen` (`regalloc2` + `asmkit-rs`), push-invalidated dict/function
    watchers, W^X `CodePool` slabs, and exact deopt to stock CPython.
  - Caller contract: `enable()`, `disable()`, and `disabled()` are process-wide (thread-safe
    on CPython 3.15t).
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
    is_enabled as _is_enabled,
    stats as _stats,
)

__version__ = "0.1.0"
__all__ = [
    "enable",
    "disable",
    "is_enabled",
    "disabled",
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
    _enable(
        warmup=opts.warmup,
        type_hints=opts.type_hints,
        parallel_loops=opts.parallel_loops,
        caller_globals=sys._getframe(1).f_globals,
    )


def disable() -> None:
    """Disable process-wide V16 native JIT."""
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


def inspect(fn: Any) -> dict[str, Any]:
    """Return Schema v2 inspection metadata (entries, deps, SSA, reg_alloc, ASM) for `fn`."""
    return _inspect(fn)


def stats(*, reset: bool = False) -> dict[str, Any]:
    """Return aggregated sharded runtime counters; optionally reset counters after capture."""
    do_reset = _validate_bool(reset, "reset", allow_none=False)
    assert do_reset is not None
    return _stats(reset=do_reset)


def _check_dual_isa_dry_run(fn: Any, args_tup: tuple[Any, ...]) -> tuple[dict[str, Any], dict[str, Any]]:
    dry_arm64 = _compile_dry_run(fn, args_tup, arch="arm64")
    dry_x64 = _compile_dry_run(fn, args_tup, arch="x86_64")
    if dry_arm64["ok"] != dry_x64["ok"]:
        raise AssertionError(
            f"Asymmetric backend result: "
            f"arm64={dry_arm64.get('error')} vs x86_64={dry_x64.get('error')}"
        )
    for arch_name, dr in (("arm64", dry_arm64), ("x86_64", dry_x64)):
        nops = [ins for ins in dr.get("ir_asm_map", []) if "nop" in ins["asm"].lower()]
        if nops:
            raise AssertionError(f"Forbidden nop instruction in {arch_name}: {nops[0]}")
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
    2. Runs stock CPython oracle under `with v16.disabled():`, capturing value or exception.
    3. Verifies `fn` under process-wide JIT policy, runs `runs` invocations, and checks exact
       value/type/`NaN`/`-0.0`/exception `(module, qualname, args, tb_lineno)` parity and
       `sys.getrefcount` invariance (including heap scalars) before restoring `fn`'s binding.
    4. When `thorough=True`, also checks mutated container argument parity and verifies
       `with v16.disabled():` toggle invariance.
    """
    if isinstance(runs, bool) or not isinstance(runs, int) or runs < 1:
        raise ValueError(f"runs must be a positive int, got {runs!r}")
    is_thorough = _validate_bool(thorough, "thorough", allow_none=False)
    assert is_thorough is not None
    # Import lazily so `import v16` stays free of `_oracle` (math/struct) heap overhead.
    from ._oracle import (
        capture_obs as _capture_obs,
        diff_obs as _diff_obs,
        refcounts as _refcounts,
        values_equal as _verify_equal,
    )

    args_tup = tuple(sample_args)
    dry_arm64, dry_x64 = _check_dual_isa_dry_run(fn, args_tup)

    with disabled():
        ref_args = [copy.deepcopy(a) for a in args_tup]
        gc.collect()
        ref_rc0 = _refcounts(ref_args)
        exp_obs = _capture_obs(fn, ref_args)
        # Measure stock deltas before JIT runs can replace a single-slot saved reference (e.g., last[0] = a).
        # Both sides keep their observation tuple live during *_rc1 measurement so returned args stay symmetric.
        gc.collect()
        ref_rc1 = _refcounts(ref_args)

    tok = _begin_verify(fn)
    info: dict[str, Any]
    val_mismatch: str | None = None
    mut_mismatch: str | None = None
    toggle_mismatch: str | None = None
    resume_mismatch: str | None = None
    container_rc_err: str | None = None
    try:
        gc.collect()
        rc_before = _refcounts(args_tup)
        call_args: list[Any] = []
        total_runs = max(runs, 3)
        for run_idx in range(total_runs):
            call_args = [
                copy.deepcopy(a) if isinstance(a, (list, dict, set, bytearray)) else a
                for a in args_tup
            ]
            gc.collect()
            call_rc0 = _refcounts(call_args)
            obs = _capture_obs(fn, call_args)
            gc.collect()
            call_rc1 = _refcounts(call_args)
            if val_mismatch is None:
                diff = _diff_obs(f"{fn.__qualname__} run {run_idx}", exp_obs, obs, check_exc_identity=True)
                if diff is not None:
                    val_mismatch = f"Differential mismatch ({diff[0]}): {diff[1]}"
            if container_rc_err is None:
                for idx in range(len(args_tup)):
                    if isinstance(args_tup[idx], (list, dict, set, bytearray)):
                        exp_delta = ref_rc1[idx] - ref_rc0[idx]
                        got_delta = call_rc1[idx] - call_rc0[idx]
                        if got_delta != exp_delta:
                            container_rc_err = (
                                f"Refcount leak/underflow on arg[{idx}] ({type(args_tup[idx]).__name__}) "
                                f"at run {run_idx}: got {call_rc0[idx]} -> {call_rc1[idx]} (delta={got_delta}) "
                                f"vs stock {ref_rc0[idx]} -> {ref_rc1[idx]} (delta={exp_delta})"
                            )
                            break
            del obs
        if is_thorough:
            for idx in range(len(ref_args)):
                if isinstance(ref_args[idx], (list, dict, set, bytearray)) and not _verify_equal(
                    ref_args[idx], call_args[idx]
                ):
                    mut_mismatch = (
                        f"Mutated arg[{idx}] divergence in {fn.__qualname__}: "
                        f"{call_args[idx]!r} != {ref_args[idx]!r}"
                    )
                    break
        del call_args
        gc.collect()
        rc_after = _refcounts(args_tup)

        if is_thorough:
            with disabled():
                toggle_args = [copy.deepcopy(a) for a in args_tup]
                toggle_obs = _capture_obs(fn, toggle_args)
            if (tdiff := _diff_obs(f"{fn.__qualname__} disabled", exp_obs, toggle_obs, check_exc_identity=True)) is not None:
                toggle_mismatch = f"Disabled-toggle mismatch ({tdiff[0]}): {tdiff[1]}"
            del toggle_obs
            resume_args = [copy.deepcopy(a) for a in args_tup]
            resume_obs = _capture_obs(fn, resume_args)
            if (rdiff := _diff_obs(f"{fn.__qualname__} resume", exp_obs, resume_obs, check_exc_identity=True)) is not None:
                resume_mismatch = f"Post-disabled resume mismatch ({rdiff[0]}): {rdiff[1]}"
            del resume_obs

        del exp_obs
        info = _inspect(fn)
    finally:
        _end_verify(fn, tok)

    for err in (val_mismatch, mut_mismatch, toggle_mismatch, resume_mismatch, container_rc_err):
        if err is not None:
            raise AssertionError(err)
    for idx in range(len(args_tup)):
        if rc_before[idx] != rc_after[idx]:
            raise AssertionError(
                f"Refcount leak/underflow on arg[{idx}] ({type(args_tup[idx]).__name__}): "
                f"{rc_before[idx]} -> {rc_after[idx]}"
            )

    return {
        "ok": True,
        "compiled": info.get("compiled", False),
        "thorough": is_thorough,
        "arm64_bytes": dry_arm64.get("code_bytes", 0),
        "x86_64_bytes": dry_x64.get("code_bytes", 0),
        "native_calls": info.get("native_calls", 0),
        "bailout_calls": info.get("bailout_calls", 0),
        "intrinsics": info.get("lowered_intrinsics", []),
    }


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
