# Runtime and compiler semantics

Every pass in `cpp/src/v16/` and `cpp/src/substrate/` preserves these contracts on stock CPython 3.15+/3.15t.

## Equivalence

V16 must match stock CPython (`with v16.disabled():`) in return type/value, mutations, and exceptions.

- **Exact scalars.** Speculative `int64` guards overflow and deopts to `PyLong` before observable writes. Floats follow IEEE-754 `double` (signed zero, NaN, infinity).
- **Internal-API island.** `Py_BUILD_CORE` exists solely in `cpp/src/v16/cpython_core_island.cpp`. It provides opcode deopt, cache counts, and `eval_breaker` polling (`init_eval_breaker_anchor`, `handle_pending_eval`) for signals and `sys.monitoring`.
- **Hints are priors.** Annotations never skip runtime guards.

## ABI and Vectorcall

- `PyObject` layout and C-extension wheel ABI stay unmodified. Hot entries bind via `PyFunction_SetVectorcall` (`cpp/src/v16/vectorcall_dispatch.cpp`).
- Free-threaded 3.15t support declares `PyUnstable_Module_SetGIL(m, Py_MOD_GIL_NOT_USED)`.

## Refcounts, watchers, and deopt

- Normal returns, exceptions, and bailouts preserve exact `sys.getrefcount` on arguments, globals, and containers.
- `PyDict_AddWatcher` and `PyFunction_AddWatcher` (`cpp/src/v16/registry.cpp`) bump epochs and detach units immediately on mutation.
- Guard misses, exceptions, and unsupported ops exit via `v16_step_cursor` (`cpp/include/substrate/abi.hpp`) into stock CPython without losing exceptions or replaying stores.

## Dual-ISA and W^X

- `v16.verify` and `v16.debug.dry_run` agree on `arm64` and `x86_64` with zero `nop`s.
- `cpp/src/substrate/runtime/code_pool.cpp` enforces W^X (`MAP_JIT` on macOS ARM64; `memfd_create` RW/RX on Linux) with icache flush.
