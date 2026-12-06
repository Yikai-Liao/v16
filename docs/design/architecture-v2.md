# V16 v2 Architecture, CPython 3.15/3.15t SWAR ABI Bridge, and Interface Specification

This document owns the finalized V16 v2 architecture, `v16_substrate` v2 boundaries, `_v16` modular compiler seams, public `python/v16/` interface contract, byte-verified CPython 3.15/3.15t 48 B SWAR ABI bridge, per-thread `dct8_heap_t` Mode 1 / Mode 2 lifecycle, retained-copy drift registry, and PR-scoped Phase 1–3 plan. The current 0.x implementation is documented in [the engine reference](engine.md), semantic guarantees live in [shared semantics](../../conformance/semantics.md), and phase tracking lives in [the roadmap](../../ROADMAP.md).

## 1. North-Star Strategy and Five Hard Engineering Rules

V16 is a **two-tier zero-framework speculative JIT** targeting stock CPython 3.15 and free-threaded CPython 3.15t (`--disable-gil`). Stock CPython's adaptive interpreter serves as Tier 0, and a single compiled tier (a single-arena 5-pass `MidSsa` pipeline with Bounded BBV, Loop Versioning, and L1-tile Google Highway dynamically narrowed `int64` SIMD) lowers directly to `Unified64` machine code patched onto `fn->vectorcall`, eliminating the steady-state `jit_trampoline`. V16 intentionally avoids a separate Baseline JIT, split Open/Closed/Runtime codegen modes, and mid-loop `_PyInterpreterFrame` OSR.

1. **Mandatory, unconditional Google Highway:** `v16_substrate` (`tile_kernels.cpp`, `hwy_splice.cpp`) and DCT8 depend unconditionally on Google Highway; no `no-Highway` build toggle or scalar-only fallback mode is permitted. Public headers stay thin and free of `<hwy/...>` and `<Python.h>`.
2. **Avoid header-only whenever possible — compile implementations in separate `.cpp` translation units:** Break up header-heavy `cpp/src/pyjit/*.hpp` (`py_runtime.hpp`, etc.) and `cpp/src/substrate/reg_alloc.hpp` into thin `.hpp` declarations paired with separately compiled `.cpp` translation units registered in `CMakeLists.txt` (`reg_alloc.cpp`, `watcher_graph.cpp`, `shape_registry.cpp`, `module_summary.cpp`, `mid_ssa.cpp`, `compile_driver.cpp`, `swar_runtime.cpp`, `py_runtime.cpp`, etc.) to maximize parallel and incremental build speed.
3. **100% stock CPython 3.15 / 3.15t wheel ABI compatibility and `0.0 ns` C-extension call overhead:** Zero global PEP 445 `PYMEM_DOMAIN_OBJ` hooks; never hijack static builtin types (`PyFloat`, `PyLong`, `PyTuple`, `PyList` keep native freelists and layouts); preserve exact `sys.getrefcount`, `pickle`/`copy`/`deepcopy`/`vars()`, `weakref`, cyclic GC, and `Py_MOD_GIL_NOT_USED`; run per-thread `dct8_heap_t` heaps so JIT code emits zero `dct8_foreign_call`, zero `safepoint_flag` polling, and zero cross-thread STW pauses.
4. **Deep-module architecture and Single Authority:** Every module hides substantial complexity behind minimal, orthogonal, hard-to-misuse interfaces. Every layout, tag, ownership, and invalidation rule has one authoritative source, with mechanical drift checks (`static_assert`, `-Werror=switch`, or differential oracles) guarding any retained copy.
5. **Single-threaded performance first, adaptive `unipar` offload in Phase 3:** Phases 1 and 2 focus strictly on deterministic single-threaded performance and zero-overhead CPython 3.15/3.15t execution (`parallel_loops=False` by default); Phase 3 adds an adaptive `parallel_loops` `unipar` offload policy for verified large pure loops. Across all phases, `v16_substrate` maintains zero `<Python.h>` coupling, symmetric `arm64`/`x86_64` emission with strictly zero `nop`s, and strict compliance with [`policy.toml`](../../policy.toml) SLOC ceilings.

```mermaid
flowchart LR
    subgraph DCT8["DCT8 1.0 (Compiled libdct8.a)"]
        L0["Layer 0: lexical_arena.hpp (64B RAII Scratch)"]
        L1["Layer 1: jit_abi.h (C11/C++20 VM Substrate)"]
    end

    subgraph V16["V16 v2 (Two-Tier Zero-Framework Speculative JIT)"]
        SUB["v16_substrate (Zero Python.h, Mandatory Highway, <=535 LOC/emitter)"]
        PYJIT["_v16 (Arena 5-Pass MidSsa, WatcherGraph, ShapeRegistry, SWAR Bridge)"]
        PYAPI["python/v16 (8 Public Primitives + v16.debug)"]
        SUB --> PYJIT --> PYAPI
    end

    L0 --> SUB
    L1 --> PYJIT
    CPY["Stock CPython 3.15 / 3.15t (Zero PEP 445 Hook)"] <--> PYJIT
```

## 2. Layer 1: `v16_substrate` v2 Boundaries

`v16_substrate` strips all leaked CPython layout knowledge (`gather_pyfloat_f64`, `alloc_vectorcall_staging`) and mixed thin shims (`bedrock_hooks.hpp`), converging on four single-responsibility deep-module headers backed by separately compiled `.cpp` translation units (`reg_alloc.cpp`, `emit_arm64.cpp`, `emit_x86_64.cpp`, `executable_pool.cpp`, `tile_kernels.cpp`, `hwy_splice.cpp`, `parallel_exec.cpp`, `arch_traits.cpp`, `diag_ledger.cpp`).

1. **`cpp/include/substrate/mach_ir.hpp` (backed by `reg_alloc.{hpp,cpp}`, `emit_arm64.cpp`, `emit_x86_64.cpp`):**
   - *Contract:* Hides ARM64/x86_64 machine encoding, Hot/Cold two-pass layout, parallel-move argument shuffling, and PC-relative constant pools; callers supply bank-typed virtual registers and valid `FrameSlot`s; `verify_mach_program` deterministically rejects malformed IR and emitters never emit `nop` instructions.
   - *Eight orthogonal IR extensions:* (1) unsigned `CondCode` (`Ult`, `Ule`, `Ugt`, `Uge`); (2) bit shifts and masks (`ShrU64`, `ShiftImmI64` with `aux` distinguishing `Shl`/`ShrU`/`Sar`, `AndImmI64`); (3) narrow memory ops (`LoadU16`, `StoreU8Idx` for two-instruction card marks); (4) acquire/release atomics (`LoadAcquireI64`, `StoreReleaseI64`); (5) calls and multi-value returns (`CallConv::{SysV_C, FastJit}`, `RetKind::{Void, I64, F64, PairI64, F64Status}`, `CallBundleEntry`, `TailJumpBundleEntry`, `RetPair`, and `MachProgram::call_arg_pool` supporting up to 16 arguments while keeping `MachInst` compact at 32 bytes). `alloc_vectorcall_staging` is deleted from `v16_substrate`; `_v16` allocates staging slots generically via `alloc_slot((1 + max_args) * 8)`.
   - *SLOC budgets:* `emit_arm64.cpp` ~510 LOC, `emit_x86_64.cpp` ~535 LOC, and `reg_alloc.{hpp,cpp}` ~465 LOC (each comfortably below the 650-LOC `substrate-module-budget` ceiling in `policy.toml`).
2. **`cpp/include/substrate/executable_pool.hpp` (backed by `executable_pool.cpp`):**
   - *Contract:* Hides 2 MiB `MAP_JIT`/`mprotect` W^X slabs, instruction-cache flushing, 64-byte entry alignment, and intra-bundle PC-relative relocations. Unifies `ExecutableCodeHandle` and `ExecutableBundleHandle` into one handle type `ExecutableCode` and one `materialize(std::span<const CodeEntrySpec>)` API (a single function is a 1-entry span; `entry_as<Fn>(idx = 0)`). Validates all `target_idx < entries.size()` before writing executable pages and returns `!valid()` on error (`noexcept`).
3. **`cpp/include/substrate/tile_kernels.hpp` (backed by `tile_kernels.cpp`):**
   - *Contract:* Hides mandatory Google Highway SIMD kernels, L1-tile (1024-element) blocking, and `i64 -> i32/i16` dynamic narrowing. Replaces silent-wraparound `sum_i64` with `sum_i64_checked` (L1-tile `acc |= (v ^ (v >> 63))` sign-magnitude OR reduction narrowing to `i16`/`i32` for 4x throughput when overflow-free) and replaces CPython-specific `gather_pyfloat_f64` with language-neutral `gather_typed_f64(items, type_off, expected_type, val_off, dst, n)`.
4. **`cpp/include/substrate/parallel_exec.hpp` (backed by `parallel_exec.cpp`, replacing and deleting `bedrock_hooks.hpp`):**
   - *Contract:* Single-responsibility wrapper hiding the `unipar` work-stealing executor (`active_parallel_name`, `parallel_worker_count`, `submit_background_task`, `parallel_for_range`). Internal C++ scratch allocations include `<dct8/lexical_arena.hpp>` directly rather than routing through a mixed hook header.

## 3. Layer 2: `_v16` Modular Compiler Seams

To eliminate the 4,662-line monolithic `flat_ssa.cpp` and header-heavy `py_runtime.hpp`, `_v16` is decomposed into thin declaration headers under `cpp/include/pyjit/` paired with separately compiled `.cpp` translation units under `cpp/src/pyjit/` in `CMakeLists.txt`.

| Header (`cpp/include/pyjit/`) | Compiled TU(s) (`cpp/src/pyjit/`) | Responsibility and core interface | Single authority and invariant |
|---|---|---|---|
| `abi_layout.hpp` | Header-only constants + `static_assert`s | Centralizes all CPython 3.15 / 3.15t struct offsets and SWAR 2-bit tag constants (`SwarTag::{Empty=0, Int64=1, Float64=2, PyObj=3}`) | Sole CPython layout authority in `_v16`; compile-time `static_assert(offsetof(...))` checked in both GIL and 3.15t builds |
| `shape_registry.hpp` | `shape_registry.cpp` | Maintains `PyTypeObject* <-> ShapeDescriptor`, lazy `__init__` slot-prior inference (absorbing `ClassInitSummary`), and Prefix-Capability slot alignment | Lock-free reads of immutable `ShapeDescriptor*`; returns `nullptr` when eligibility fails |
| `watcher_graph.hpp` | `watcher_graph.cpp` | Owns Dict, Type, and Function (including `PyFunction_EVENT_DESTROY`) watchers, `WatcherGraph::mu_`, the exact 2-variable state machine (`user_enabled × disable_depth`), `(CallTable*, ShapeId)` invalidation, and epoch-deferred reclamation of `CompiledUnit` and immutable `CallTable::Slab` | Eliminates dangling `PyFunctionObject*`, `CallTable` resize UAF, and hot-path `g_enabled` polling; performs atomic release switches of `fn->vectorcall` on 3.15t |
| `module_summary.hpp` | `module_summary.cpp` | Lazy interprocedural `FuncSummary` (call depth `<= 2`, SCC self-recursion fixed point, bytecode cap `<= 512`) | Never pre-scans entire modules; returns conservative fallback summary above caps |
| `mid_ssa.hpp` | `mid_ssa.cpp` (and focused pass `.cpp` TUs) | Single `dct8::lexical_scope` arena-allocated 5-pass pipeline (`bc_frontend` -> `mid_bbv_opt <= 4` -> `mid_loop_ver` -> `mid_sroa_tile` -> `mid_lower`) | Enforces `kSideEffect` legality (pre-side-effect guards may take `LoopRestartSlow`; post-side-effect guards must exit via point cold continuations, never full-iteration restart); linear caps guarantee `cold_compile_gate < 350 us` P95 |
| `compile_driver.hpp` | `compile_driver.cpp` | `CompileMode { Production, Inspect, Verify }`, `CompilePolicy { allow_type_hints, allow_parallel_loops, AllocPolicy { Auto, StockOnly, ManualOnly } }`, `DebugCompileHooks`, and compact `FastCallSig` (`ParamSpec[16]`, transitive `needs_tls`) | Counted 16,384-backedge polling checks only CPython `PyThreadState::eval_breaker` (0 memory loads per hot iteration); `VectorcallEntry` executes `TailJump` into `FastEntry` whenever `!needs_tls` and return requires no boxing |
| `swar_runtime.hpp` | `swar_runtime.cpp`, `py_runtime.cpp` | SWAR eligibility gate, `tp_{new,alloc,getattro,setattro,traverse,clear,dealloc,free}` + lazy `__getstate__` materialization, Mode 1 / Mode 2 allocation bridge, and thin runtime helpers split out of `py_runtime.hpp` | Never pollutes `C.__dict__`; transparently delegates ineligible types and subclasses to stock CPython |

## 4. Layer 3: Public Python API (`python/v16/`)

`python/v16/` exposes eight orthogonal public primitives and consolidates internal diagnostics and CI hooks into `v16.debug`.

```python
# Interface Contract (python/v16/__init__.py):
# - Hides: CPython 3.15/3.15t vectorcall patching, MidSsa/Highway compilation, WatcherGraph invalidation, and DCT8 arenas.
# - Caller contract: enable()/disable()/disabled() are process-wide (thread-safe on 3.15t); @jit is strictly function-scoped.
# - Failure semantics: unsupported functions execute identically in stock CPython; verify() raises AssertionError on divergence.

def enable(*, warmup: int = 8, type_hints: bool = True, parallel_loops: bool = False) -> None: ...
def disable() -> None: ...
def is_enabled() -> bool: ...
@contextmanager def disabled() -> Iterator[None]: ... # Process-wide disable_depth under WatcherGraph::mu_
def jit(fn=None, *, warmup: int | None = None, type_hints: bool | None = None): ...
def inspect(fn) -> dict[str, Any]: ...                # Schema v2: entries, fast_sig, shapes, deps, mid_ssa, asm
def stats(*, reset: bool = False) -> dict[str, Any]: ... # Thread-local shards + active thread heaps + orphaned MANUAL stats
def verify(fn, sample_args=(), *, runs: int = 6, thorough: bool = False) -> dict[str, Any]: ...
```

- **Exact 2-variable state machine (`user_enabled × disable_depth`):** Maintained under `WatcherGraph::mu_` to eliminate 3.15t and nested `with v16.disabled():` races. `enable()`/`disable()` mutate only `user_enabled`; `disabled()` mutates only `disable_depth`. Derived truth: global JIT is active iff `user_enabled && disable_depth == 0`; `@v16.jit` functions are active iff `disable_depth == 0`. Registered `fn->vectorcall` pointers and `valid_flag` bits flip atomically only on derived-state transitions.
- **Single option parser:** `cli.py`, environment variables, and `v16.enable(...)` share one authoritative option parser.
- **`v16.debug` submodule:** Centralizes internal and CI controls: `snapshot`, `dry_run`, `bisect_command`, `set_compile_fuel`, `set_max_code_bytes`, `set_allocator_mode("auto" | "stock" | "manual")`, `compiled_units`, `top_bailouts`, `enable_crash_diagnostics`, and `memory_report`.
- **Free-threaded module declaration:** `PyInit__v16` explicitly declares `PyUnstable_Module_SetGIL(m, Py_MOD_GIL_NOT_USED)`.
- **Adaptive `parallel_loops` policy (Phase 3):** Phases 1 and 2 keep single-threaded execution (`parallel_loops=False`) as the default for predictable single-thread tail latency; Phase 3 introduces an adaptive `unipar` offload policy for verified large pure loops.

## 5. Byte-Verified CPython 3.15 / 3.15t 48 B SWAR ABI Bridge

Verified against local CPython 3.15.2 headers (`clang++ -std=c++20 -DPy_BUILD_CORE`) and runtime probes, every ordinary heap class meeting the Phase-2 SWAR eligibility gate (`HEAPTYPE | MANAGED_DICT | MANAGED_WEAKREF | INLINE_VALUES`, `tp_basicsize == sizeof(PyObject)`, `tp_itemsize == 0`, `tp_new == object_new`, `tp_alloc == PyType_GenericAlloc`, `tp_getattro == PyObject_GenericGetAttr`, `tp_setattro == PyObject_GenericSetAttr`, `tp_del == tp_finalize == NULL`, and static attributes `<= 32`) shares an identical **48-byte** prefix across GIL and free-threaded builds:

| Region | GIL CPython 3.15 (64-bit) | Free-Threaded CPython 3.15t (`Py_GIL_DISABLED`) | Byte offset from `slot_base` |
|---|---|---|---|
| `PreHeader` | `32 B` (`-32` weakref, `-24` dict, `-16` `PyGC_Head`) | `16 B` (`-16` weakref, `-8` dict, no `PyGC_Head`) | `+0 .. +31` (GIL) / `+0 .. +15` (3.15t) |
| `PyObject` | `16 B` (`ob_refcnt@+0`, `ob_type@+8`) | `32 B` (`ob_tid@+0`, `ob_ref_local@+12`, `ob_ref_shared@+16`, `ob_type@+24`) | `+32 .. +47` (GIL) / `+16 .. +47` (3.15t) |
| **`PreHeader + PyObject` total** | **`48 B`** | **`48 B`** | **Identical across both builds** |
| `SwarHeader` (`8 B`) | `{ dv_cap, dv_size, dv_embedded=0x56, dv_valid=0, shape_id(u16), swar_flags(u8), num_slots(u8) }` | Identical | **`+48 .. +55`** |
| `uint64_t slot_tags` | 32 × 2-bit tags: `00=EMPTY`, `01=INT64`, `10=FLOAT64`, `11=PYOBJ` | Identical | **`+56 .. +63`** |
| `uint64_t raw_slots[N]` | Unboxed `int64`, `double`, or `PyObject*` compact slots | Identical | **`+64 ..`** |

- **`__slots__` and subclass safety:** Checking `tp_basicsize == sizeof(PyObject)` automatically excludes `__slots__` classes (whose `PreHeader + PyObject` is 32 bytes without `INLINE_VALUES`) and mixed `__slots__` subclasses, preventing `obj+18` pointer corruption. `__slots__` classes run on zero-dict `ShapeStorage::FixedSlots` in Phase 1; unboxed `__slots__` SWAR is deferred to Phase 3 and built only if benchmarks demonstrate a clear need.
- **`pickle`, `copy`, and `deepcopy` fidelity:** Patching `tp_new = v16_swar_new` alongside `tp_alloc = v16_swar_alloc` and calling `PyType_Modified` covers CPython 3.15's `CALL_ALLOC_AND_ENTER_INIT` specialization while passing subclasses cleanly through. `v16_swar_getattro` intercepts interned `"__getstate__"`, invokes `v16_swar_materialize(self)`, and delegates to `object.__getstate__`, preserving serialization and copy semantics without polluting `C.__dict__`.
- **Zero-UB `v16_swar_free`:** Dispatches in one ALU instruction via `if (dct8_in_managed_pool(self)) dct8_manual_free(self); else PyObject_GC_Del(self);`, never reading uninitialized or freed payload bytes on subclasses or destroyed instances.

## 6. Per-Thread `dct8_heap_t` and Strict Dual-Mode Object Lifecycle

Each Python thread lazily creates a private `dct8_heap_t` sharing DCT8's global 64 GiB Cage-1 `va_pool` (1 MiB on-demand super-chunks; thread-exit TLS destructor sweeps `TRACED*` blocks and orphans any `MANUAL` blocks still referenced from other threads). Upon creation, every thread registers the exact same **static 16-bin table** in deterministic order so shared `CompiledUnit` machine code indexes identical `bins[hot_bin]` offsets across threads:

- `bins[0..7]`: `DCT8_RECLAIM_MANUAL` with fixed strides `{80, 96, 112, 128, 160, 192, 224, 256}` bytes (used on GIL 3.15; unused on 3.15t).
- `bins[8..15]`: `DCT8_RECLAIM_TRACED_LAZY_FIN` with `DCT8_SCAN_TAGGED_SLOTS {tag_offset=56, slots_offset=64, bits_per_slot=2, ptr_tag=3}` across the same 8 strides.

| Mode | Scope | Allocation and reclamation | Refcount / GC semantics | Key benefit |
|---|---|---|---|---|
| **Mode 1: `SWAR_HOST_RC`** (Phase 2a, default) | Any potentially escaping SWAR heap-class instance (`NBody`, `Bounce`, `CD`, `DeltaBlue`, `Richards`) | **GIL 3.15:** DCT8 `DCT8_RECLAIM_MANUAL` 4-instruction inline bump (~1.5 ns) + lock-free `dct8_manual_free`; **3.15t:** CPython thread-local mimalloc `_Py_MIMALLOC_HEAP_GC_PRE` (100% compatible with 3.15t cyclic GC) | Exact `rc = 1` at birth; zero boxing and zero RC for `INT64`/`FLOAT64` scalar slots; `PointerFree` instances skip `PyObject_GC_Track` (lazy `PyObject_GC_Track` on first potentially cyclic `PYOBJ` write on GIL builds) | 100% exact `sys.getrefcount`; eliminates partial-promotion UAF and `10^6`-object cycle leaks |
| **Mode 2: `SWAR_REGION_GC`** (Phase 2b) | Regions statically proven completely closed with **zero post-allocation speculative deoptimization back to CPython** (e.g., `BinaryTrees`) | Thread-private `dct8_heap_t` `DCT8_RECLAIM_TRACED_LAZY_FIN` (`bins[8..15]`) | Zero RC and zero `GC_Track` on intra-region edges; external `PYOBJ` stores call `Py_INCREF` + `dct8_mark_block_finalizable`; pure JIT blocks (`needs_finalize == 0`) sweep in O(0) bitmap bulk | Zero shadow stacks, zero whole-region promotion, zero `dct8_ext_pin`, zero cross-thread STW pauses |

- **List `ShadowSpan` (zero `PROT_NONE` fault traps):** `PyListObject::ob_item` remains a valid `PyObject**` at every externally observable point. Inside opaque-C-call-free numeric loops, V16 operates over a 64-byte-aligned `lexical_arena` or `dct8_alloc_bytes` (`DCT8_SCAN_POINTER_FREE`) shadow buffer with Highway SIMD and flushes back once on loop exit.

## 7. Key Audit Resolutions

| Audit round | Defect or shallow abstraction intercepted | Structural resolution |
|---|---|---|
| Red-Team R1 | Partial `DCT8_MANAGED -> HOST_OWNED` promotion causes RC underflow / UAF under `p.child=c; ext=[p.child]`; `bias=2` breaks 3.15.2 `LOAD_FAST_BORROW` (`getrefcount == 1`); global PEP 445 breaks `float`/`tuple` freelists and 3.15t mimalloc; `pickle`/`copy` drops state when bypassing `C.__dict__["__dict__"]`; `__slots__` header is `32 B != 48 B` | Eliminated partial promotion and PEP 445; established strict dual-mode `SWAR_HOST_RC` / `SWAR_REGION_GC`; locked the verified 48 B `INLINE_VALUES` eligibility gate plus `tp_new` and `__getstate__` materialization |
| Deep-Module R1 | Mode-2 shadow stack and whole-region deopt added four complex subsystems; `v16_substrate` leaked CPython layout (`gather_pyfloat_f64` crashes on 3.15t); `with v16.disabled():` raced under 3.15t nesting | Added zero-post-alloc-deopt static gate to Mode 2 (deleting all four subsystems); purified `v16_substrate` to `gather_typed_f64`, unified `ExecutableCode`, and `parallel_exec.hpp`; introduced the 2-variable `user_enabled × disable_depth` state machine |
| Deep-Module R2 | Process-shared `dct8_heap_t` deadlocks if Thread 1 blocks in `time.sleep` while Thread 2 triggers Mode-2 STW GC; shared `CompiledUnit` could observe mismatched `hot_bin` indices across per-thread heaps | Switched V16 to per-thread `dct8_heap_t` + static deterministic 16-bin registration + 1 MiB super-chunks + lock-free orphaned `MANUAL` reclamation, eliminating `time.sleep` deadlock, 3.15t STW pauses, `dct8_foreign_call`, and `safepoint_flag` polling |

## 8. Retained-Copy Drift Registry

| Retained copy | Single authority | Reason retained | Mechanical drift check |
|---|---|---|---|
| CPython 3.15/3.15t and SWAR offsets in `cpp/include/pyjit/abi_layout.hpp` | Installed CPython 3.15+ headers (`object.h`, `pycore_*.h`, `pystate.h`) | Emit immediate offsets in JIT codegen without pulling `Py_BUILD_CORE` into every TU | Compile-time `static_assert(offsetof(...))` in `abi_layout.hpp` (GIL and 3.15t) + runtime probes in `tests/test_wheel_compat.py` |
| ISA instruction encoders in `emit_arm64.cpp` / `emit_x86_64.cpp` | `cpp/include/substrate/mach_ir.hpp` + `arch_traits.hpp` | Distinct physical encodings for ARM64 and x86_64 | `-Werror=switch`, cross-ISA `v16.verify()` dry-run validation, and zero-`nop` gate |
| `cpp/include/substrate/hwy_stencils_gen.hpp` | [`tools/extract_hwy_stencils.py`](../../tools/extract_hwy_stencils.py) + Google Highway | Sub-millisecond copy-and-patch vector splicing | Differential oracle in `test_substrate` against live Highway `tile_kernels` |
| `dct8_thread_hot` field offsets | `<dct8/jit_abi.h>` (zero copy: `_v16` uses `offsetof(...)` directly) | — | Bidirectional `static_assert` in `dct8/cpp/src/jit_abi.cpp` and `v16/cpp/include/pyjit/abi_layout.hpp` |

## 9. PR-Scoped Three-Phase Delivery Plan

Work lands via focused, independently benchmarked PRs ordered strictly single-thread-first before multi-core offload:

1. **Phase 1 (Substrate v2 + Modular `_v16` + Clean API — single-threaded focus):** Enable `Py_MOD_GIL_NOT_USED` (3.15t); land `sum_i64_checked`, `v16_substrate` Hot/Cold + `FastJit` + unified `ExecutableCode` + `gather_typed_f64` + `parallel_exec.hpp` + separate `.cpp` TUs (`reg_alloc.cpp`, etc.); land `WatcherGraph` (`PyFunction_EVENT_DESTROY` + direct `fn->vectorcall` binding); decompose `flat_ssa.cpp` and `py_runtime.hpp` into single-arena 5-pass `MidSsa` (Bounded BBV, Loop Versioning, `kSideEffect` verification, `ShapeRegistry`/`CallTable`, closures/`try-except`, L1-tile narrowed `i64` SIMD) across separate `.cpp` TUs; ship the 8-primitive `python/v16/` API and `v16.debug`. Acceptance: `cold_compile_gate < 350 us` P95, dual-ISA zero `nop`s, 100% `test_wheel_compat` pass, and strong OOP/call/loop parity with V8.
2. **Phase 2a (Per-Thread `dct8_heap_t` + Mode-1 `SWAR_HOST_RC`):** Integrate DCT8 1.0 `<dct8/jit_abi.h>` per-thread heaps with the static 16-bin registry and Mode 1 `SWAR_HOST_RC` (GIL 4-instruction inline bump / 3.15t mimalloc, zero scalar boxing/RC, full `pickle`/`copy`/`sys.getrefcount` fidelity).
3. **Phase 2b (Mode-2 `SWAR_REGION_GC`):** Land static escape + zero-post-alloc-deopt gating for closed-region Mode 2 `SWAR_REGION_GC` (`DCT8_RECLAIM_TRACED_LAZY_FIN` O(0) bitmap bulk sweep) with zero cross-thread STW pauses.
4. **Phase 3 (Adaptive `unipar` + Benchmark-Gated Extensions):** Introduce adaptive `unipar` offload (`parallel_loops`) for verified large pure loops on CPython 3.15/3.15t; introduce `AoSoA Shape Slab` or unboxed `__slots__` SWAR strictly if Phase-2 benchmarks show a remaining gap against V8.
