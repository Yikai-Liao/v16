# Engine architecture

V16 is organized into two C++20 layers with a strict one-way dependency boundary (`_v16` -> `v16_substrate`) and a thin Python package (`python/v16/`) providing the public API, CLI, and debugging surface.

```
python/v16/          Public API, v16.verify(), CLI, v16.debug bisector
      │
      ▼
cpp/src/pyjit/       CPython 3.15+ extension (_v16): PEP 523/659/649,
cpp/include/pyjit/   FlatSSA, 4-way PICs, watchers, vectorcall binding
      │
      ▼  (strict zero-<Python.h> boundary enforced by policy.toml)
cpp/src/substrate/   v16_substrate static library: Unified64 IR, RegAlloc,
cpp/include/substrate/ ARM64/x86_64 emitters, W^X ExecutablePool, Highway,
                     dct8::lexical_arena, unipar integration
```

## Layer 1: `v16_substrate` (language-neutral native backend)

`v16_substrate` (`cpp/include/substrate/`, `cpp/src/substrate/`) has zero dependency on `<Python.h>` or CPython internals.

- **`Unified64` Machine IR (`mach_ir.hpp`)**: Fixed-form 64-bit machine IR (`MachOp`, `MachInst`, `ConstPoolEntry`) with typed `FrameSlot` scratch allocation (including `PY_VECTORCALL_ARGUMENTS_OFFSET` staging) and pre-codegen structural verification (`verify_mach_program`).
- **Register allocation (`reg_alloc.hpp`)**: Backward-loop-aware linear scan allocator separating integer and floating-point register banks and tracking live caller-saved registers across call sites.
- **Symmetric dual-ISA emitters (`emit_arm64.cpp`, `emit_x86_64.cpp`)**: Lower every `MachOp` identically to AArch64 and x86-64 machine code with PC-relative constant pools, frame-pointer preservation, and zero `nop` padding instructions. Both backends can always run dry-run emission on any host for cross-ISA verification.
- **W^X code memory (`executable_pool.hpp`, `executable_pool.cpp`)**: Allocates and manages executable pages using `MAP_JIT` + `pthread_jit_write_protect_np` on macOS ARM64 and `mprotect` RW/RX transitions on Linux, flushing the instruction cache before handing out `ExecutableCodeHandle` pointers.
- **Google Highway SIMD & register stencil splicing (`tile_kernels.cpp`, `hwy_splice.cpp`, `hwy_stencils_gen.hpp`)**:
  - Hand-written L1-tiled Highway micro-kernels (`sum_f64`, `dot_f64`, `scale_bias_f64`, SWAR+SIMD `count_byte_u8`, 128-bit `VQSort` `stable_argsort`).
  - Position-independent Highway vector stencils generated offline by [`tools/extract_hwy_stencils.py`](../../tools/extract_hwy_stencils.py) (NEON 2x2 `f64` on ARM64, AVX2 4-lane `f64` on x86_64) and spliced by `hwy_splice.cpp` so fused vector loops keep intermediate lanes pinned in hardware SIMD registers without runtime LLVM overhead.
- **Bedrock runtime hooks (`arch_traits.cpp`, `bedrock_hooks.hpp`, `diag_ledger.cpp`)**: Integrates [`dct8::lexical_arena`](https://github.com/Yikai-Liao/dct8) (4 GiB virtual cage with 1-ALU `in_cage(ptr)` check and 1-store LIFO rewind), [`unipar`](https://github.com/Yikai-Liao/unipar) work-stealing tasks, and the diagnostic/bailout flight recorder (`diag_ledger`).

## Layer 2: `_v16` (`pyjit` CPython 3.15+ compiler)

`_v16` (`cpp/include/pyjit/`, `cpp/src/pyjit/`) bridges CPython 3.15+ bytecode and object semantics onto `v16_substrate`.

- **Warmup and promotion (`v16_module.cpp`)**: Hooks CPython's PEP 523 frame evaluation during warmup to observe call frequency and PEP 659 adaptive inline caches. Once compiled and confirmed profitable (`is_profitable_native_unit`), binds `PyFunction_SetVectorcall` directly to `CompiledPyUnit::exec_handle` so steady-state calls skip `_PyInterpreterFrame` allocation.
- **Bytecode analysis and `FlatSSA` (`analysis.hpp`, `ssa_values.hpp`, `flat_ssa.hpp`, `flat_ssa.cpp`, `mixed_compiler.hpp`)**: Decodes CPython 3.15 bytecode through `rt::for_each_bytecode`, combines PEP 649/749 type-hint priors (`extract_param_hints`) with observed runtime types, builds compact 16-byte `FlatSsaInst` streams, performs scalar/unboxed lowering, and emits `Unified64` IR.
- **Loop and recursion passes (`tiled_loops.hpp`, `vec_loop_pass.hpp`, `unboxed_recursion.hpp`)**: Recognizes PEP 3118 contiguous buffer reductions/elementwise loops for L1-tiled Highway micro-kernels or `hwy_splice` vector codegen, and generates dual-entry unboxed self-recursion (`inner_exec`) to avoid boxing on recursive calls.
- **Polymorphic inline caches (`flat_ssa.hpp`, `py_runtime.hpp`)**:
  - `AttrPicSite` (4-way cache, 64-byte aligned): caches `(PyTypeObject*, tp_version_tag)` to byte offsets for `Py_TPFLAGS_INLINE_VALUES` heap instances and fixed `__slots__` descriptors, with an inline fast path for slot 0.
  - `MethPicSite` (4-way cache, 64-byte aligned): maps `(Py_TYPE(self), tp_version_tag)` directly to the resolved `PyFunctionObject*` and, when compiled, its native `JitNativeEntryFn` + watcher epoch pointers, bypassing MRO lookup and CPython frame trampolines.
- **Watcher invalidation (`v16_module.cpp`, `py_runtime.hpp`)**: Subscribes to `PyDict_AddWatcher`, `PyType_AddWatcher`, and `PyFunction_AddWatcher` so dynamic mutations bump atomic epochs and immediately invalidate affected native entries or inline caches.

## Handwritten Core Engine SLOC

Foundry tracks handwritten Core Engine Production SLOC (`bun run --silent tools code HEAD --text`) over `cpp/include/substrate/**/*.hpp`, `cpp/src/substrate/**/*.{cpp,hpp}`, `cpp/include/pyjit/**/*.hpp`, and `cpp/src/pyjit/**/*.{cpp,hpp}`, excluding the generated stencil byte table (`cpp/include/substrate/hwy_stencils_gen.hpp`) and the thin Python wrapper (`python/v16/`). The authoritative scope is defined in [`policy.toml`](../../policy.toml).
