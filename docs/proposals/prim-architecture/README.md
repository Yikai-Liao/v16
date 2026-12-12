# V16 Unified `v16::prim` Architecture Proposal

V16 targets stock CPython 3.12 and later on `x86_64` and `arm64`, including free-threaded builds from 3.13. Python behavior and conforming C extensions must keep working on the same interpreter build. Qualify each [host capability](runtime-and-deopt.md#qualify-a-continuing-activation) separately. Keep the original call available when an optimization cannot meet its contract. The design shares a [C++20 SSA graph](prim-ir-and-abi.md) across native compilation, strip processing and [same-invocation re-entry](runtime-and-deopt.md#return-to-a-native-block). Section 5 owns the code budget.

**First principle. Preserve full compatibility with stock CPython 3.12 and later.** On each supported build, unmodified Python programs and conforming C-extension wheels must retain the behavior of that build, including observations during execution. [D20](semantic-verification.md#two-top-level-theorems) defines the evidence required. Where V16 cannot preserve an observation or recover on every reachable edge, keep that work with CPython before committing to the optimization. No configuration trades compatibility for speed.

**Keep control of the caller across Python work.** For `a = plugin(x)`, run the call once. On success keep the returned object. On failure the handler can still need the previous `a`. Follow the actual path through cleanup. [Enter the next eligible native region](runtime-and-deopt.md#who-controls-the-next-transition) in this invocation, even if there is no loop. The same rule covers a branch, a loop header or a tail reached after several misses. [Select regions](runtime-and-deopt.md#selecting-native-regions) that repay their transfers. Keep a frequent dynamic operation inside native control flow when possible. [Check both execution and coverage](verification-and-benchmarks.md#13-continuation-acceptance). The [JIT design survey](jit-design.md) explains the choices on x86-64 first.

**Verification spans the whole compiler.** [D20](semantic-verification.md) requires both safe machine execution and preservation of Python behavior. It links each claim to proofs, deployed code, independent observations and a test that detects a broken assumption.

Where a declaration has landed, the source header owns the current layout. This proposal records pending changes against that baseline. The version matrix, code budgets, latencies and speedups in this proposal are design targets unless accompanied by measurements. Report native coverage separately from semantic agreement, including paths that still require interpreter entry.

## 1. Proposal Map (Single Owner per Fact)

| Document | Scope and Decisions Owned |
|---|---|
| [README.md](README.md) | Architectural overview, complete **D1–D20** decision ledger, First-Principles Naming Charter, full `cpp/` + `python/v16/` + `bench/` layout, retired legacy module list, and per-layer SLOC budget |
| [prim-ir-and-abi.md](prim-ir-and-abi.md) | **D1, D6, D7**: `<substrate/prim/ir.hpp>`, `<substrate/prim/ssa_builder.hpp>`, `rep_pair_table`, orthogonal SSA primitives and `val_rep` tags, Template Instantiation Firewall, two-tier container algebra, three-domain `borrow_kind`, and `<substrate/abi.hpp>` |
| [async-continuations.md](async-continuations.md) | **D5** in coroutines. Entry, suspension, C-extension compatibility and ASGI acceptance |
| [runtime-and-deopt.md](runtime-and-deopt.md) | **D2, D3, D4, D5**: Four-state function lifecycle, 7-runtime (`3.12 ~ 3.16t` + `PUBLIC_FALLBACK`) compatibility matrix, type-stable `unit_header_pool` & `compiled_unit` layout, `dep_snapshot` `pinned_consts[]`, 4-slot `sig_table` + `tuple_ret_abi`, `code_slab` layout and exit stubs, `prim::resume_boxed`, `exc_range`, and `cpython_core_island.cpp` |
| [observability-and-debugging.md](observability-and-debugging.md) | **D8–D13**: `<substrate/debug.hpp>` (`~90 Core SLOC`), `<substrate/prim/stepper.hpp>`, dual-track Python/`prim` stepping, prologue/epilogue-exact `.eh_frame` + FP unwinding, append-only `sym_arena` + `CPUPROFILE` subpage quarantine, `v16` & `v16.debug` Python/CLI/LLDB interfaces, and tail-amplification attribution |
| [verification-and-benchmarks.md](verification-and-benchmarks.md) | **D14–D19**: Six global hard invariants, crown-path `composite_strip_deopt_315t` walkthrough, 4-layer race & deopt verification, full **65-case (`#1..#65`) / 165-extended** authoritative benchmark catalog, Foundry dual-ABI TOML configs, and 4-tier CI/CD gates |
| [semantic-verification.md](semantic-verification.md) | **D20** owns the two top-level theorems, proof boundaries, leanker integration, test admission and release evidence |
| [region-selection.md](region-selection.md) | **D13** appendix. What can be proved about re-entry cost, including uncertain estimates, switching costs and hard code limits |
| [jit-design.md](jit-design.md) | Comparative research, rejected alternatives, conditions for reconsideration and the order of experiments. The decision owners above specify the contracts. |

## 2. Master Architectural Decision Ledger (D1–D20)

| ID | Architectural Decision | Core Invariant Enforced |
|---|---|---|
| **D1** | Untyped SSA (`prim_node` × `val_rep` in [prim-ir-and-abi.md](prim-ir-and-abi.md)) + Template Instantiation Firewall + `slot_ssa_builder` + `rep_pair_table` + varint `slot_map` & `exit_ok` monotonicity | One SSA representation serves both `Unified64` native lowering and `prim::resume_boxed` continuation; zero `<T>` instantiation across CFG/GVN/LICM/RA |
| **D2** | Zero-thread single-pass synchronous compilation (`15–40 µs`) + passive `PyFunction_AddWatcher` warmup ([one entry](runtime-and-deopt.md#one-function-entry), `cold_reject_buckets[16]`) | `0` background threads, `0 B` `fn_meta` allocation for `90%+` cold-rejected functions, body caches warmed via `interp_vectorcall` during calls `1..K-1` |
| **D3** | 16-shard `fn_meta` (`py::mutex`) + type-stable `unit_header_pool` (`nonzero_cas` + slot/epoch re-verify) + immutable `dep_snapshot` (`pinned_consts[]` + leaf-spinlock `(dict, key)` watcher) + 4-slot `sig_table` & `tuple_ret_abi` + [overflow-specific widening](runtime-and-deopt.md#22-sharded-fn_meta-immutable-dep_snapshot-4-slot-sig_table-and-tuple_ret_abi) | Zero borrowed-pointer watcher UAF on `3.13t ~ 3.16t`, zero CMODX live RX code patching, zero `pin_count` dereference UAF (`unit_allocs == unit_reclaims + live_units`) |
| **D4** | Contiguous `code_slab` subpage allocator + reserved scratch `x16`/`r10` cold micro-stubs (ARM64 `TBZ` relaxation) + shared slab-head spill trampoline ([layout and size owner](runtime-and-deopt.md#3-2-mib-code_slab-layout-8-b11-b-exit-stubs-and-tbz-relaxation-d4)) | Hot code and cold micro-stubs co-reside inside one subpage window; full-slab `munmap` when empty; zero veneer bloat |
| **D5** | One `prim::resume_boxed` stepper, [return to selected blocks](runtime-and-deopt.md#return-to-a-native-block) and `span_guard` RAII. The host owns exception dispatch and [coroutine suspension](async-continuations.md) | Preserve committed effects, evaluation stack and frame identity. Release each buffer exactly once. Require [frame support](runtime-and-deopt.md#4-primresume_boxed-continuation-span_guard-raii-and-exc_range-d5) before admitting a path that needs it |
| **D6** | Per-build `pmost`/`cabi` manifest and optional `cpython_core_island.cpp` for audited private operations. Compile the rest with `-UPy_BUILD_CORE` | No Python headers or `Py*` / `_Py*` symbols in `v16_substrate`. Verify [activation support](runtime-and-deopt.md#qualify-a-continuing-activation) independently of whether the island builds. |
| **D7** | `step_cursor` ([ABI owner](prim-ir-and-abi.md#4-dual-language-standard-layout-binary-abi-cppincludesubstrateabihpp)) strip transactions (with signed-stride/same-width entry routing to unboxed `bb_scalar_hdr(0)`) + two-tier comprehension/list algebra + three-domain `borrow_kind::{call_arg, pinned_const, locked_scope}` ([privacy or protection](prim-ir-and-abi.md#ownership-across-edges)) | Only order-preserving folds with recoverable state use `O(1)` space; `stream_kernel` relays `(committed_idx, acc)` on mid-strip fault; zero dangling borrows across `MAY_SUSPEND_CS` |
| **D8** | Signed `prim_loc` (`V16_NO_LINE = -1`) and `pc_loc` cold side tables ([debug ABI owner](observability-and-debugging.md)) | `0 B` hot `prim_node` inflation; lossless `> 64 KiB` `EXTENDED_ARG` bytecode offsets and `< co_firstlineno` decorator line numbers |
| **D9** | Pre-entry `interp_vectorcall` bypass and observation at the next uncommitted event | Preserve CPython callback order, active frame and live locals on supported mid-loop transitions |
| **D10** | Optional `step_observer` in `prim::resume_boxed` + three-way IR diffing (`v16.debug.trace_prim`) + $O(\log N)$ `bisect_command` | Zero hot-path branch tax (`observer == nullptr`); automated divergence localization across initial `prim_graph`, optimized `prim_graph`, and `mach_ir` |
| **D11** | Full-stack leaf frame pointers + `noexcept` cross-frame ABI + top-of-frame FP/LR prologue + prologue/epilogue-exact per-slab `.eh_frame` & `export_pprof` boundary handling | Lock-free async-signal `SIGPROF` unwinding (`gperftools` `generic_fp`, `perf --call-graph fp`, `Instruments`, LLDB) with `0` steady-state FDE lock contention |
| **D12** | `~90 Core SLOC` append-only `sym_arena` (`v16_copy_sym_records`) + `CPUPROFILE` subpage quarantine + offline `python/v16/` `pprof`/`JITDUMP`/`_lldb.py` | Zero C++ Mach-O/ELF/protobuf serializers; `1-to-1` `PC -> function` bijection for timeless `.prof` and `[load_mono_ns, unload_mono_ns)` for `JITDUMP` |
| **D13** | Zero-heap `cold_reject_buckets[16]` + `compile_metrics` ([debug ABI owner](observability-and-debugging.md)) + per-cause tail attribution | Report exit frequency and remaining work separately without hot counter instructions or a global profiling mutex |
| **D14** | Single-registry (`suites/_registry.py`) three-segment Foundry IDs + `--lang py315 --plan continuous` (`60 @serial`) / `--lang py315t --plan continuous_315t` (`10 ft_core`, [shard owner](verification-and-benchmarks.md#52-schema-valid-dual-abi-foundry-toml-contracts)) + `165` extended matrix + pure baseline-seeding PR | `100%` Case-ID intersection in Foundry `continuous.ts`; physical isolation between mutually exclusive `cp315` and `cp315t` `.venv` builds |
| **D15** | Zero-`addaudithook` timing `worker.py` (`< 95` lines, lazy per-op import) + Tier-0 `audit_conformance.py` routed by `BuildCapabilityContext` | Keep audit hooks out of timed execution. Report observed events, allocations and loop conversions on the exercised paths |
| **D16** | Stratified 9-block interleaved subprocess reference efficiency $\eta_{\text{ref}} = T_{\text{cpp-o3}} / T_{\text{v16}}$ across 20 compute-isomorphic cases | Honest subprocess-isolated C++20 `-O3` efficiency and `Speedup / 1k Core SLOC` tracking stratified by `(uarch, isa, compiler, abi)` |
| **D17** | Same-core 31-pair `zero_tax_veto.py` (`median <= 1.005x`, CI99 `high <= 1.015x`) + `verify_bundle_gates.py` (`3.5%` / `1/0.965` CI99 veto, `Δhot_code_bytes <= +15%`) | Closes Foundry's default `±5%` paired deadzone, excludes `zero_tax_lifecycle` from positive geomean, and publishes Loci Sketch PR previews |
| **D18** | Recursive `policy.toml` `"bench/**/*.py"` & `"bench/cpp/**/*.cpp"` globs + mixed `cpp/**` + `TRUSTED_BENCH_PATHS` hard governance veto | Blocks unlabelled benchmark edits bundled inside compiler PRs |
| **D19** | Eligibility-contracted 4-way semantic-preserving AST `adversarial_canary.py` normalized against same-variant `cpython` | Detects hidden benchmark overfitting and shape narrowing without breaking keyword calls or penalizing `+576 B` CPython short-leaf frame constants |
| **D20** | [Verify Python behavior and execution safety](semantic-verification.md) from entry through code reclamation | State the assumptions and distinguish a model proof, a checked compilation and a guarantee for every future output. |

## 3. First-Principles Naming Charter

Every C++20 and Python identifier in V16 obeys six lexical invariants:

1. **Three Orthogonal Namespaces, Zero Prefix Stutter**: Physical boundaries in [`policy.toml`](../../../policy.toml) map 1-to-1 onto `v16::prim` (language- and ISA-neutral SSA primitives, ownership passes, graph verifier, and boxed stepper), `v16::substrate` (`Unified64` machine IR, register allocator, dual-ISA emitters, `2 MiB` `code_slab` / `code_pool`, Highway strip kernels, and `sym_arena` `sym_record` table), and `v16::py` (the sole `<Python.h>` layer, including `v16::py::island` in `cpython_core_island.cpp`). C++ symbols never repeat `v16_` or `V16`; dual-language POD headers expose `v16_*` layout names to C11 and alias them prefix-free into C++ namespaces under `#ifdef __cplusplus`.
2. **Uniform Case Grammar**: All C++20 namespaces, classes, structs, unions, enums, concepts, functions, methods, fields, and local variables use STL `snake_case` (zero `PascalCase` structs, zero Hungarian `A*` prefixes). Compile-time constants, macros, and bitflags use `UPPER_CASE` (zero `kCamelCase` mixing). Template type parameters use `T`, `To`, `From`, `Fn`. Python modules follow PEP 8 (`snake_case` functions/variables, `PascalCase` session classes, `kebab-case` CLI subcommands).
3. **Canonical Stem Law (Consistent Abbreviation)**: When a domain stem is abbreviated, every identifier in the repository uses that exact stem without mixing abbreviated and spelled-out forms:
   - **Value** -> `val` (`val<T>`, `val_rep`, `val_slot`, `scalar_val`, `prim_val`; never `value`)
   - **Object & Virtual Aggregate** -> `obj` + `virt` (`obj_ref`, `alloc_virt`, `commit_virt`, `virt_obj_id`, `virt_obj_plan`; never `object`, `opaque_ref`, or `virtual`)
   - **Function & Calling Convention** -> `fn` + `pmost` / `cabi` (`fn_meta`, `pmost_unary_fn`, `cabi_unary_fn`, `incref_pmost`, `incref_cabi`; never mix `func` and `fn`)
   - **Descriptor / Location / Exception / Signature / Symbol / Dependency** -> `desc` (`field_desc`, `int_layout_desc`, `cutpoint_desc`), `loc` (`prim_loc`, `pc_loc`), `exc` (`exc_range`), `sig` (`sig_key`, `sig_table`), `sym` (`sym_arena`, `sym_record`, `copy_sym_records`), `dep` (`dep_epoch`, `dep_snapshot`)
   - **Index / Offset / Count / Epoch / Cutpoint** -> `idx`, `offset`, `count`, `epoch` (never `dep_gen`), and `cutpoint` (spelled uniformly to avoid colliding with `copy`).
4. **Ban on Meaningless `fast` Modifiers**: Never prefix or suffix any identifier with `fast` / `Fast` / `slow` / `opt`. Distinguishing names state the actual calling convention, layout, or precondition (e.g., `incref_pmost` vs `incref_cabi`, `interp_vectorcall` vs `jit_vectorcall`).
5. **Zero Homonym Collision (`box` vs `compiled_unit`)**: `box`, `unbox`, and `resume_boxed` refer exclusively to scalar <-> `PyObject*` representation conversion. Immutable native code artifacts are named `compiled_unit` (`active_unit`, `unit_header_pool`, `UNIT_FRAME_OFFSET`, `pin_count`, `pinned_consts[]`, `pinned_callees[]`, `unit_allocs == unit_reclaims + live_units`).
6. **Self-Evident State Predicates, Zero Paper Acronyms**: Replace external nicknames and metaphors with direct structural names (`sig_table` instead of `CLSV`, `dep_snapshot` instead of `Preloader`, `widened_cutpoint_mask` instead of `blown_fuse_mask`, `borrow_kind` instead of `BorrowSupport`, `has_side_effect` instead of `ext_mutated`, `clean_eval_breaker` instead of `quiescent_breaker`).

## 4. Hierarchical `include/` and `src/` Directory Architecture

Public headers under `cpp/include/` expose only thin cross-layer contracts (zero `<Python.h>`, zero `<hwy/highway.h>`, zero OS headers); private subsystem headers live beside their `.cpp` files in two-level subdirectories (`~90–750` lines per file) without modifying [`policy.toml`](../../../policy.toml) engine rules:

```text
cpp/
├── include/
│   ├── substrate/                   # v16::prim + v16::substrate public boundary (zero Python.h / highway.h / OS headers)
│   │   ├── substrate.hpp            # Single top-level umbrella header
│   │   ├── abi.hpp                  # Dual-language binary ABI: val_slot, stream_view, step_cursor, sig_key, cutpoint_desc, exc_range, field_desc, int_layout_desc, rc_contract
│   │   ├── debug.hpp                # Zero-tax diagnostics ABI: prim_loc, pc_loc, strip_mode, compile_metrics, step_observer, sym_record
│   │   ├── hwy_stencils_gen.hpp     # Build-generated stencils (preserves exact policy.toml exclude path; consumed only by src/substrate/simd/)
│   │   ├── prim/
│   │   │   ├── ops.def              # 6-category untyped orthogonal primitives truth table
│   │   │   ├── ir.hpp               # val_rep, val<T>, borrow_kind, prim_node, prim_graph, visit_scalar_rep
│   │   │   ├── ssa_builder.hpp      # Braun-2013 single-pass on-the-fly sealing slot_ssa_builder
│   │   │   └── stepper.hpp          # verify_graph() pre-codegen theorem gate + resume_boxed() continuation stepper
│   │   ├── mach/                    # Consumed only by backend and test_substrate (never leaked into v16::py)
│   │   │   ├── ops.def
│   │   │   └── ir.hpp
│   │   └── runtime/
│   │       ├── arena.hpp            # Single-pass linear compile_arena
│   │       └── code_pool.hpp        # code_slab (.eh_frame FDEs) + subpage code_pool + copy_sym_records()
│   └── v16/
│       └── v16.hpp                  # Sole external _v16 extension umbrella header
│
└── src/
    ├── substrate/                   # 100% -UPy_BUILD_CORE; nm -u enforces 0 Py* / _Py* symbols
    │   ├── prim/
    │   │   ├── ssa_builder.cpp      # slot_ssa_builder block sealing and trivial block-argument pruning
    │   │   ├── simplify.cpp         # Template-firewall constant folding, range propagation, rep_pair_table, GVN, LICM
    │   │   ├── container.cpp        # virt_obj_id singleton SROA and two-tier comprehension deforestation
    │   │   ├── ownership.cpp        # Three-domain borrow_kind materialize_ownership and verify_graph
    │   │   └── resume_boxed.cpp     # Boxed graph execution, host block transfers and step_observer
    │   ├── mach/
    │   │   ├── lower_prim.cpp       # prim_graph -> Unified64 lowering + <= 64 KiB hot/cold subpage layout
    │   │   ├── reg_alloc.hpp        # Private RA header (permanently reserves ARM64 x16 / x86-64 r10 scratch registers)
    │   │   ├── reg_alloc.cpp        # Dual-bank priority allocation with block liveness and spill slot reuse
    │   │   ├── arm64_scalar.cpp     # AArch64 scalar emitter, top-of-frame FP/LR prologue, TBZ > ±32 KiB relaxation
    │   │   ├── arm64_vec.cpp        # AArch64 NEON vector emitter
    │   │   ├── x86_64_scalar.cpp    # SysV x86-64 scalar emitter and top-of-frame [rbp - UNIT_FRAME_OFFSET] prologue
    │   │   └── x86_64_vec.cpp       # x86-64 AVX2 vector emitter
    │   ├── simd/
    │   │   ├── strip_kernels.cpp    # Google Highway 1.4.0 strip kernels (512-bit exact_acc, f64/f32 map, sequential sum)
    │   │   └── stencil_splice.cpp   # Position-independent SIMD micro-kernel splicing
    │   └── runtime/
    │       ├── code_pool.cpp        # code_slab (offset-0 spill trampoline + .eh_frame FDEs) & subpage reclaim / UDF-0xdead or PROT_NONE poison
    │       └── sym_table.cpp        # ~90 SLOC append-only sym_arena + sym_mutex copy_sym_records() & CPUPROFILE subpage quarantine
    │
    └── v16/                         # v16::py CPython 3.12 ~ 3.17+ host bridge (stria::flat_map only; zero std::unordered_map)
        ├── module.cpp               # _v16 module bindings (enable/disable/inspect/stats/debug) & os.register_at_fork
        ├── cpython_core_island.cpp  # Sole Py_BUILD_CORE file permitted by policy.toml (v16::py::island; enabled on 3.14 ~ 3.16)
        ├── runtime/
        │   ├── compat.hpp           # 3.12 ~ 3.17+ shims (py::mutex, read_unicode_cached_hash, 3.12 PyDict_GetItemWithError+Py_XNewRef, V16_RACE_PAUSE)
        │   ├── manifest.cpp         # ABI checks and host capabilities, incref_pmost / decref_pmost / decref_cabi binding, _PyLong_NON_SIZE_BITS == 3 check
        │   ├── registry.hpp         # 16-shard stria::flat_map<uintptr_t, fn_meta*>, type-stable unit_header_pool, compiled_unit, cold_reject_buckets[16]
        │   ├── registry.cpp         # Passive watchers, pre-import scan, pending_overflow drain, dep_snapshot locked strong refs, pin_count cascade reclaim
        │   ├── dispatch.cpp         # jit_vectorcall, 4-slot sig_table, tuple_ret_abi, compiling_latch, safepoint_poll dep_epoch re-check
        │   └── deopt_bridge.cpp     # resume_host activation, span_guard, exception dispatch and Python callbacks
        └── lift/                    # Single active per-wheel minor-version lifter (zero cross-version #ifdef tangles)
            ├── lift_common.hpp      # co_exceptiontable -> exc_range parser and PEP 659 / PEP 709 pattern helpers
            ├── py312.cpp            # CPython 3.12 single-pass bytecode lifter (~170 lines)
            ├── py313.cpp            # CPython 3.13 / 3.13t single-pass bytecode lifter (~170 lines)
            ├── py314.cpp            # CPython 3.14 / 3.14t single-pass bytecode lifter (~170 lines)
            ├── py315.cpp            # CPython 3.15 / 3.15t single-pass bytecode lifter (~170 lines)
            └── py316.cpp            # CPython 3.16 / 3.16t single-pass bytecode lifter (~170 lines)

python/v16/                          # Zero Core C++ SLOC thin user wrapper and offline symbol/diagnostic layer
├── __init__.py                      # Top-level 7-function API: enable, disable, is_enabled, disabled, inspect, stats, verify
├── _options.py                      # Option and environment variable validation
├── cli.py                           # uv run v16 zero-intrusion runner
├── debug.py                         # profile, export_pprof, export_jitdump, trace_prim, snapshot, dry_run, bisect_command, force_cutpoint_sweep, set_allocator_mode, race_pause_scope
└── _lldb.py                         # LLDB live symbolization plugin (v16-bt / v16-dis)
```

**Retired Legacy Monoliths and Dead Subsystems**: Replaces and retires `flat_ssa/*` (`flat_ssa.{hpp,cpp}`), `py_runtime.hpp`, `swar_object.{hpp,cpp}`, `watcher_graph*.{hpp,cpp}`, `entry_stub_table.{hpp,cpp}`, `ic_recipe.{hpp,cpp}`, `jit_dispatch.cpp`, `inline_cache.cpp`, `abi_layout.hpp`, `mixed_compiler.hpp`, `tiled_loops.hpp`, `unboxed_recursion.hpp`, `vec_loop_pass.hpp`, `parallel_exec.{hpp,cpp}` (`unipar`), and `diag_ledger.{hpp,cpp}`.

## 5. Full-Stack Core SLOC and Boundary Budget (vs `origin/main` @ `ff7c82a`)

| Layer / Subsystem | Modules Included | `ff7c82a` AST Core SLOC | Target AST Core SLOC | Target Physical Lines | Compiler & Boundary Redlines |
|---|---|---:|---:|---:|---|
| **`v16_substrate` (`v16::prim` + `v16::substrate`)** | `abi.hpp`, `debug.hpp`, `prim/*` (`ops.def`, `slot_ssa_builder`, `rep_pair_table`, GVN/LICM/SROA, `borrow_kind`, `verify_graph`, `resume_boxed`), `mach/*` (`Unified64`, `reg_alloc`, ARM64/x86-64 scalar & SIMD), `simd/*` (Highway 1.4.0), `runtime/{code_pool, sym_table}` | `4,786` (`policy.toml` cap `7,500`) | `~6,400–6,900` | `~9,720` | `-UPy_BUILD_CORE`, zero `<Python.h>`, `nm -u` enforces **`0` `Py*` / `_Py*` symbols** |
| **`v16` Public Host Runtime (`v16::py`)** | `module.cpp`, `runtime/{compat.hpp, manifest.cpp, registry.hpp, registry.cpp, dispatch.cpp, deopt_bridge.cpp}` | *(part of `16,641`)* | `~620–720` | `~740` | `-UPy_BUILD_CORE -Wall -Wextra -Werror -pedantic-errors`; `stria::flat_map` only |
| **`v16` Per-Minor Bytecode Lifters** | `lift/lift_common.hpp` + `lift/py312..316.cpp` (`~170` lines × 5 minor versions; 1 compiled per wheel) | *(part of `16,641`)* | `~850–980` (all 5) | `~850` (`~170` active/wheel) | `-UPy_BUILD_CORE -Wall -Wextra -Werror -pedantic-errors`; zero cross-version `#ifdef` |
| **`v16` Optional Core Island** | `cpython_core_island.cpp` (`3.14 ~ 3.16`: `PyDictValues` descriptor, `_Py_TryIncrefCompare`, `active_monitors` 16B bitmap, `_Py_HandlePending`, `_PyEval_AddPendingCall`; 15-line stub otherwise) | *(part of `16,641`)* | `~130–180` | `~150` | Sole `Py_BUILD_CORE` `SOLE_CORE_ISLAND`; sole owner of any audited private frame operations |
| **`python/v16/` Offline Tooling** | `__init__.py`, `_options.py`, `cli.py`, `debug.py` (`pprof`/`JITDUMP`/`trace_prim`), `_lldb.py` | `0` Core C++ | **`0` Core C++** | `~280` Python | Zero hot-path residency; writes profiles to `~/.cache/v16/profiles/` |
| **Total Core Engine (`cpp/`)** | **Full method JIT + 4-slot `sig_table` + strip-SIMD + `prim::resume_boxed` + zero-tax observability** | **`21,427`** (`policy.toml` cap `27,500`) | **`~8,000–8,800`** | **`~11,460` full-tree `cpp/`** (`~10,780` active/wheel) | **`> 58%` net AST Core SLOC reduction; zero runtime LLVM, zero `unipar`, zero background threads** |
