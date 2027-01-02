# Runtime and compiler semantics

Every pass in `crates/` preserves these contracts on stock CPython 3.15+/3.15t.

## Equivalence

V16 must match stock CPython (`with v16.disabled():`) in return type/value, mutations, and exceptions.

- **Exact scalars.** Speculative `int64` guards overflow and deopt to `PyLong` before observable writes. Floats follow IEEE-754 `double` (signed zero, NaN, infinity).
- **Internal-API island.** `-DPy_BUILD_CORE=1` is passed solely to `crates/v16-py/c_island/py315.c`. It provides bytecode normalization, exact unboxers, and `eval_breaker` snapshots (`v16_eval_breaker_snapshot`) for signals and `sys.monitoring`.
- **Hints are priors.** Annotations never skip runtime guards.

## ABI and Vectorcall

- `PyObject` layout and C-extension wheel ABI stay unmodified. Hot entries bind via `PyFunction_SetVectorcall` (`crates/v16-py/src/dispatch.rs`).
- Free-threaded 3.15t support declares `#[pymodule(gil_used = false)]`.

## Refcounts, watchers, and deopt

- Normal returns, exceptions, and bailouts preserve exact `sys.getrefcount` on arguments, globals, and containers.
- `PyDict_AddWatcher` and `PyFunction_AddWatcher` (`crates/v16-py/src/dispatch.rs`) bump epochs and detach units immediately on mutation.
- Guard misses and unsupported ops exit cleanly into stock CPython without losing exceptions or replaying stores.

## Dual-ISA and W^X

- `v16.verify` and `v16.debug.dry_run` agree on `arm64` and `x86_64` with zero `nop`s.
- `crates/v16-codepool/src/os_wx.rs` enforces W^X (`MAP_JIT` on macOS ARM64; `memfd_create` RW/RX on Linux) with icache flush.
