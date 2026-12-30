# Engine architecture

Two C++20 layers plus a thin Python package, enforced by [`policy.toml`](../../policy.toml):

```text
python/v16/            __init__.py, cli.py, _options.py, debug.py, _exporters.py, _lldb.py
cpp/src/v16/           _v16 CPython 3.15/3.15t ext (Py_BUILD_CORE only in cpython_core_island.cpp)
cpp/{include,src}/substrate/   v16_substrate (zero <Python.h>, cpython/*, v16/*, stria/*)
```

## `v16_substrate` (language-neutral)

- **PrimIR** (`cpp/include/substrate/prim/`, `cpp/src/substrate/prim/`): `ops.def`, `reps.def`, `ssa_builder.cpp`, `simplify.cpp`, `ownership.cpp`, `container.cpp`, `resume_boxed.cpp`, `scalar_eval.cpp`, `leanker_bridge.cpp`. See [PrimIR and ABI](../proposals/prim-architecture/prim-ir-and-abi.md).
- **MachIR & codegen**: `mach_ir.hpp`, `mach_ops.def`, `mach/lower_prim.cpp`, `reg_alloc.cpp`, symmetric zero-`nop` emitters `emit_arm64.cpp` and `emit_x86_64.cpp`.
- **SIMD & runtime**: Highway kernels (`tile_kernels.cpp`), C11 ABI (`abi.hpp`), W^X slabs (`runtime/code_pool.cpp`), `runtime/sym_table.cpp`, `runtime/arena.hpp`.

## `_v16` (`cpp/src/v16/`)

- `v16_module.cpp`: Python API, `_prim_schema`, `Py_MOD_GIL_NOT_USED`.
- `lift_py315.cpp`: CPython 3.15 bytecode → PrimIR.
- `runtime_bridge.cpp`: lowering callbacks, deopt state, `eval_breaker` binding.
- `vectorcall_dispatch.cpp`: `PyFunction_SetVectorcall` trampolines and warmup.
- `registry.cpp`: unit storage, epochs, `PyDict_AddWatcher` / `PyFunction_AddWatcher`.
- `cpython_core_island.cpp` (`runtime/island.hpp`): sole `Py_BUILD_CORE` TU.

Core SLOC scope: [`policy.toml`](../../policy.toml) (`tools/repo_guard.py --sloc`).
