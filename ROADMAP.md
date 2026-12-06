# Roadmap

This page tracks unfinished work and its acceptance conditions. Current guarantees live in [shared semantics](conformance/semantics.md) and the [engine reference](docs/design/engine.md); delete an item when it lands or is rejected.

## Compiler and runtime

- **Broader megamorphic OOP & closure specialization.** Extend polymorphic inline caches beyond 4-way dispatch where profiling shows megamorphic call sites dominating AWFY/application latency, while keeping deoptimization overhead and Core Engine SLOC bounded.
- **Richer Highway vector loop splicing.** Expand `hwy_splice` and `vec_loop_pass` coverage for multi-input reductions, masked stores, and int32/int64 PEP 3118 buffer views without increasing per-loop compile latency on the `cold_compile_gate`.
- **Compilation-unit decomposition.** Extract self-contained lowering passes from `cpp/src/pyjit/flat_ssa.cpp` into focused modules under `cpp/src/pyjit/` only when each boundary hides a coherent IR invariant and reduces change amplification, validated with paired benchmarks.
- **Unipar parallel loop execution.** Generalize parallel execution of verified side-effect-free PEP 3118 and numeric loops over `unipar` work-stealing queues while preserving CPython GIL/free-threading safety and deterministic float semantics.
- **Free-threaded CPython 3.15t validation.** Add dedicated CI coverage and watcher/refcount stress tests for free-threaded CPython builds (`--disable-gil`), guarding shared inline caches and `ExecutablePool` code pages against concurrent mutation.

## Tooling and packaging

- **Prebuilt binary wheels.** Publish manylinux (`x86_64`, `aarch64`) and macOS (`arm64`) wheels for CPython 3.15+ via `scikit-build-core` once the ABI matrix stabilizes.
- **Linux ELF stencil extractor.** Extend [`tools/extract_hwy_stencils.py`](tools/extract_hwy_stencils.py) with a native ELF section parser so Highway stencil tables can be regenerated identically on Linux hosts as well as macOS.

## Not planned

- **Alternative Python interpreters or C-ABI forks.** V16 targets stock CPython 3.15+ exclusively and will not require recompiling C-extension wheels.
- **Runtime LLVM dependency.** Compilation stays in-process via `v16_substrate` (`Unified64` + Highway stencils) to preserve sub-millisecond cold compile latency.
