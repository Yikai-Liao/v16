# V16 Architecture

1. **`v16_substrate` (`include/substrate/`, `src/substrate/`)** — Zero-`<Python.h>` C++20 static library:
   - **`Unified64` Machine IR & RegAlloc**: 64-bit machine IR, backward-loop-aware linear scan register allocator, PC-relative constant pool, and `arm64` / `x86_64` native code emitters (`ExecutablePool` W^X `MAP_JIT` / `mprotect`).
   - **Highway Vector Copy-and-Patch & L1 Tile Kernels**: Google Highway SIMD micro-kernels (`tile_kernels.cpp`) and stencil splicer (`hwy_splice.cpp`).
   - **Bedrock Runtime Integration (`arch_traits.cpp`)**: Integrates [`dct8`](https://github.com/Yikai-Liao/dct8) 4 GiB `dct8::lexical_arena` (`in_cage` + 1-store LIFO frame rewind) and [`unipar`](https://github.com/Yikai-Liao/unipar) work-stealing background tasks.

2. **`_v16` (`include/pyjit/`, `src/pyjit/`, `python/v16/`)** — CPython 3.15+ JIT Extension:
   - **PEP 523 Warmup -> Vectorcall Steady State**: Harvests PEP 659 inline caches during warmup, then binds `PyFunction_SetVectorcall` so steady-state calls bypass `_PyInterpreterFrame` allocation.
   - **Watcher-Guarded Speculation**: Uses `PyDict_AddWatcher`, `PyType_AddWatcher`, and `PyFunction_AddWatcher` for zero-lookup global/builtin/method folding with instant invalidation.
   - **Differential Verification (`v16.verify`)**: Cross-compiles to both `arm64` and `x86_64`, runs IR/register-bank verification, checks zero `nop` instructions, compares against CPython 3.15, and asserts exact `sys.getrefcount` preservation.
