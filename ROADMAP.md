# Roadmap

The [unified `v16::prim` proposal](docs/proposals/prim-architecture/README.md) directs new compiler work. Current 0.x guarantees live in [shared semantics](conformance/semantics.md) and [the engine reference](docs/design/engine.md).

## Compiler verification and continuation acceptance

- Map each supported contract to [D20’s proof obligations and release criteria](docs/proposals/prim-architecture/semantic-verification.md#adoption-and-release-decisions). Check the expected theorem independently of the proof producer.
- Preserve aliases in differential runs and distinguish native coverage from fallback.
- Demonstrate [recovery after a visible store](docs/proposals/prim-architecture/verification-and-benchmarks.md#13-continuation-acceptance) on a scalar path before applying the same test to strip execution.
- Qualify frame support separately for each ABI and report the effect of first-exit position on paired timings.
- Evaluate [entry into a running coroutine and elimination of immediate awaits](docs/proposals/prim-architecture/async-continuations.md#one-region-in-the-caller) together. Demonstrate a profitable transfer on an unchanged application and a correct miss when a child becomes observable or blocks.

---

The remaining sections record the [superseded v2 plan](docs/design/architecture-v2.md) for historical reference.

## PR Workflow and Sequencing

Implementation lands as focused pull requests ordered single-thread-first (Phase 1 and Phase 2) before adaptive multi-core loop offload (Phase 3), with paired Foundry benchmarks and governance checks on every PR.

## Phase 1: `v16_substrate` v2, modular `_v16`, and single-threaded JIT core

- **`v16_substrate` v2 purification, first-class x86_64 parity, and separate `.cpp` TUs:** Land the `mach_ir.hpp` extensions (`FastJit`, unsigned compares, shifts, acquire/release, `call_arg_pool`), first-class x86_64 codegen (`R_TLS = rbx`, native `bt`/`and`/`RetPair` idioms, 2-address/`rcx`-aware `reg_alloc`, and Highway `HWY_DYNAMIC_DISPATCH` for portable AVX2/AVX-512), unified `ExecutableCode`, overflow-checked `sum_i64_checked`, language-neutral `gather_typed_f64`, and `parallel_exec.hpp` (deleting `bedrock_hooks.hpp`), moving `reg_alloc` and substrate helpers into separately compiled `.cpp` translation units within `policy.toml` SLOC budgets.
- **`_v16` modular decomposition and direct `fn->vectorcall`:** Break up `flat_ssa.cpp` and header-heavy `py_runtime.hpp` into thin `cpp/include/v16/*.hpp` headers and separately compiled `.cpp` TUs (`watcher_graph.cpp`, `shape_registry.cpp`, `module_summary.cpp`, `mid_ssa.cpp`, `compile_driver.cpp`, `py_runtime.cpp`) as specified in [architecture v2](docs/design/architecture-v2.md). Land `WatcherGraph` (`PyFunction_EVENT_DESTROY`, direct `fn->vectorcall` dispatch, epoch-deferred `CompiledUnit`/`CallTable::Slab` reclamation, and the 2-variable `user_enabled × disable_depth` state machine).
- **Single-arena 5-pass `MidSsa` pipeline:** Land `dct8::lexical_scope`-backed `MidSsa` with Bounded BBV, Loop Versioning, `kSideEffect` restart verification, `ShapeRegistry`/`CallTable` polymorphic dispatch, closure and `try/except` lowering, and L1-tile narrowed `i64` Highway SIMD while meeting the cold-compile latency gate and dual-ISA zero-`nop` invariant.
- **Free-threaded CPython 3.15t and clean `python/v16/` API:** Declare `PyUnstable_Module_SetGIL(m, Py_MOD_GIL_NOT_USED)`, add 3.15t concurrency stress tests, and converge the Python surface to the minimal public primitives and `v16.debug` submodule specified in [architecture v2](docs/design/architecture-v2.md) sharing a single option parser.

## Phase 2: DCT8 1.0 per-thread heaps and dual-mode SWAR objects

- **Phase 2a (Per-thread `dct8_heap_t` + Mode-1 `SWAR_HOST_RC`):** Integrate DCT8 1.0 `<dct8/jit_abi.h>` per-thread heaps with deterministic hot-bin registration and Mode-1 `SWAR_HOST_RC` over the verified CPython 3.15/3.15t inline-values SWAR ABI (`DCT8_RECLAIM_MANUAL` inline bump on GIL 3.15, thread-local mimalloc on 3.15t, zero scalar boxing/RC, full `pickle`/`copy`/`sys.getrefcount` fidelity, and zero-UB `v16_swar_free`).
- **Phase 2b (Mode-2 `SWAR_REGION_GC`):** Land static escape analysis plus the zero-post-allocation-deopt gate enabling closed-region `DCT8_RECLAIM_TRACED_LAZY_FIN` O(0) bitmap bulk sweeps with zero shadow stacks, zero whole-region promotion, and zero cross-thread STW pauses.

## Phase 3: Adaptive `unipar` offload and benchmark-gated extensions

- **Adaptive `unipar` parallel loop offload (`parallel_loops`):** Introduce an adaptive policy that offloads verified large side-effect-free numeric and PEP 3118 loops onto `unipar` work-stealing queues while preserving CPython 3.15/3.15t safety and deterministic float semantics.
- **Benchmark-gated `AoSoA Shape Slab` and `__slots__` SWAR:** Evaluate `AoSoA Shape Slab` and unboxed `__slots__` SWAR only if Phase-2 paired benchmarks show remaining gaps against V8 on target workloads.

## Tooling and packaging

- **Prebuilt binary wheels:** Publish manylinux (`x86_64`, `aarch64`) and macOS (`arm64`) wheels for CPython 3.15+ via `scikit-build-core` once the ABI matrix stabilizes.

## Not planned

- **Alternative Python interpreters or C-ABI forks:** V16 targets stock CPython 3.15/3.15t exclusively and will not require recompiling C-extension wheels or installing global PEP 445 allocator hooks.
- **Runtime LLVM dependency or separate Baseline JIT:** Compilation stays in-process via a single compiled tier over `v16_substrate` (`Unified64` + mandatory Google Highway) to preserve sub-millisecond cold compile latency.
- **Mid-loop `_PyInterpreterFrame` OSR:** Hot loops are entered via direct `fn->vectorcall` promotion rather than mutating internal CPython frame layouts mid-execution.
