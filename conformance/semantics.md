# Runtime and compiler semantics

This document defines the behavioral, ABI, refcount, invalidation, and exception guarantees of V16 on stock CPython 3.15+. Every optimization in `cpp/src/pyjit/` and every lowering in `cpp/src/substrate/` must preserve these contracts.

## Semantic equivalence with stock CPython 3.15+

Executing any Python function under V16 must produce the same return value, side effects, mutated containers, and raised exceptions (type and observable state) as executing the same function with V16 disabled on stock CPython 3.15+.

- **Exact integer and float semantics.** Speculative `int64` arithmetic guards against 64-bit signed overflow (`AddI64Ovf`, `SubI64Ovf`, `MulI64Ovf`) and deoptimizes to CPython arbitrary-precision `PyLong` arithmetic before committing observable state. Floating-point operations follow IEEE 754 `double` semantics matching CPython `float`.
- **Single bytecode authority.** All bytecode inspection in `cpp/src/pyjit/` decodes CPython 3.15 adaptive bytecode through `rt::for_each_bytecode` (`EXTENDED_ARG`-exact) and checks the CPython inline-cache contract (`verify_cpython_ic_contract`) before specializing on PEP 659 cache entries.
- **Type-hint optimism with mandatory guards.** PEP 649/749 annotations (`extract_param_hints`) provide speculative priors only; runtime type guards at entry and dynamic boundaries verify actual object types before entering unboxed paths.

## CPython 3.15+ ABI, PEP 523, and Vectorcall

V16 embeds into stock CPython 3.15+ without altering `PyObject` layouts, interpreter headers, or the C-extension ABI.

- **Warmup via PEP 523.** While a function warms up (`warmup` invocations), CPython executes its normal frame evaluator so PEP 659 adaptive inline caches populate.
- **Steady state via `PyFunction_SetVectorcall`.** Once a function compiles and passes profitability checks (`is_profitable_native_unit`), V16 binds its vectorcall slot directly to the compiled `JitNativeEntryFn` entry point, avoiding `_PyInterpreterFrame` allocation on steady-state calls.
- **Precompiled C-extension wheel compatibility.** Native code invokes `METH_NOARGS`, `METH_O`, `METH_FASTCALL`, and general `PyObject_Vectorcall` targets (including `numpy`, `orjson`, `xxhash`, `zstandard`, `pyyaml`, `sqlite3`, and `cwheel_probe`) using CPython's official calling conventions and `PY_VECTORCALL_ARGUMENTS_OFFSET` staging (`MachProgram::alloc_vectorcall_staging`). C-to-JIT reentrancy (a C extension calling back into a JIT-compiled Python callable) preserves stack, frame, and exception invariants.
- **PEP 3118 buffer protocol.** Vectorized buffer loops (`dot_f64`, `sum_f64`, `scale_bias_f64`, `hwy_splice`) acquire and release `Py_buffer` views strictly around the native kernel, verifying contiguity, item format, and element count before reading or writing raw memory.

## Reference-count invariance

Every compiled call must leave the reference count (`sys.getrefcount`) of every argument, global, container element, and temporary object identical to stock CPython upon both normal return and exception unwind.

- **Borrowed slots (`LOAD_FAST_BORROW`).** Borrowed references are never decremented on exit or bailout and never outlive the owning slot or container mutation.
- **Owned references in compiled units.** Constants, attribute names, and watched objects retained by `CompiledPyUnit::owned_py_refs` are released when the unit is destroyed while `Py_IsInitialized() && !Py_IsFinalizing()`.
- **SROA and arena lifetimes.** Stack/scalar-replaced temporaries and `dct8::lexical_arena` scratch allocations are either materialized into valid `PyObject*` instances before escaping or rewound cleanly without leaking heap objects.

## Watcher invalidation

V16 subscribes to CPython's official watcher APIs to guard speculative assumptions without per-instruction dictionary probes:

- **`PyDict_AddWatcher`** guards module globals and builtins dictionaries (`watched_dicts`, `globals_ver`, `builtins_ver`). Any key insertion, update, or deletion bumps the dictionary's atomic epoch and invalidates dependent compiled units or inline-cache entries immediately.
- **`PyType_AddWatcher`** guards class hierarchies, `tp_version_tag`, `Py_TPFLAGS_INLINE_VALUES` layouts, `__slots__` offsets, and method resolution in 4-way polymorphic attribute (`AttrPicSite`) and method (`MethPicSite`) caches.
- **`PyFunction_AddWatcher`** guards function code (`__code__`), defaults, globals, and closure mutations, retiring or detaching native vectorcall bindings when a function object is modified.

## Deoptimization and exception safety

- **Side-effect-safe bailouts.** When a runtime guard fails (type mismatch, integer overflow, watcher epoch change, polymorphic cache miss, or container shape change), execution exits via `out_bailout` before mutating observable Python state that cannot be replayed, and seamlessly falls back to stock CPython evaluation.
- **Exact exception propagation.** Whenever a CPython C-API call or C-extension wheel returns `NULL` with `PyErr_Occurred()`, compiled code releases all owned temporaries along the unwind path and returns `NULL` to the caller without swallowing, replacing, or duplicating the active exception.

## Dual-ISA verification contract

Every `MachProgram` produced by V16 must satisfy the following invariants checked by `verify_mach_program` and `v16.verify`:

1. **Dual-ISA parity.** `v16.compile_dry_run(fn, args, arch="arm64")` and `v16.compile_dry_run(fn, args, arch="x86_64")` agree on compilation success and lower every `MachOp` symmetrically.
2. **Register-bank and frame-slot soundness.** Virtual registers respect integer vs. floating-point banks, every `FrameSlot` resolves within `[0, scratch_bytes)`, and caller-saved registers and frame pointers are preserved across calls.
3. **Zero `nop` instructions.** Emitted machine code for both `arm64` and `x86_64` contains strictly zero `nop` padding instructions.
4. **W^X memory safety.** Native code pages never have simultaneous write and execute permissions (`MAP_JIT` + `pthread_jit_write_protect_np` on macOS ARM64; `mprotect` RW -> RX + icache flush on Linux).
