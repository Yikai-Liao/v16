# Four-Layer Race Verification and Foundry Dual-ABI Continuous Benchmarks

This specification owns V16's four-layer concurrency/deoptimization verification stack and continuous performance monitoring decisions **D14–D19**. See [README.md](README.md) for the naming charter, [runtime-and-deopt.md](runtime-and-deopt.md) for runtime state machines, and [observability-and-debugging.md](observability-and-debugging.md) for `<substrate/debug.hpp>` and `v16.debug`.

## 1. Four-Layer Concurrency Race and Deoptimization Verification

Manual code review cannot reliably catch `2–5 ns` free-threaded CPython (`3.13t ~ 3.16t`) memory-ordering windows or cold cutpoint leaks. V16 enforces four orthogonal machine-verified gates:

| Layer | Target Failure Class | Verification Mechanism and Hard Invariant |
|---|---|---|
| **1. Weak-Memory Model Checking (Relacy / CDSChecker)** | ARM64 store/load reordering, ABA, `pin_count` / `dep_snapshot` / `compiling_latch` / `span_guard` protocol races | Standalone C++20 harnesses exhaustively explore C++20 acquire/release/relaxed schedules across (a) type-stable `unit_header_pool` `nonzero_cas(&u->pin_count)` + slot/`unit_epoch` re-verification & `call_direct` `pinned_callees[]` subpage reclamation, (b) `dep_snapshot` `pinned_consts[]` lock-rechecked publication vs CPython `Notify -> Store -> Decref` dict mutation, (c) `compiling_latch` CAS + `reset_after_fork`, and (d) `span_guard` exact-once `PyBuffer_Release` |
| **2. Pre-Codegen Theorem Gate (`prim::verify_graph`)** | Dangling `borrow_kind::locked_scope` or raw container pointers across suspension points; frameless callbacks after side effects | Runs in $O(N)$ before every native emission; rejects any `locked_scope` borrow or raw `ob_item` pointer live across `critical_exit` / `MAY_SUSPEND_CS`, any frameless `MAY_RUN_PY` node after `has_side_effect`, and any `cutpoint_desc` whose incoming edges disagree on `active_cs_mask` or `active_span_mask` |
| **3. Deterministic Race Amplification (`3.15t + TSan + Py_DEBUG`)** | Nanosecond-wide watcher/GC/STW/resize races and premature `64 KiB` subpage recycling | Custom `CPython 3.15t --with-pydebug --with-thread-sanitizer` runner combines `-DV16_TESTING_HOOKS=1` `V16_RACE_PAUSE(site_id)` (`v16.debug.race_pause_scope(pause_us=50)`) with a `100 µs` background STW/GC/dict-mutation/`bytearray.resize`/`set_local_events` chaos thread and `v16.debug.set_allocator_mode("quarantine_poison")` (on macOS `MAP_JIT` where XNU rejects subpage `mprotect(PROT_NONE)` with `EACCES`, fills retired `64 KiB` subpages with `UDF #0xdead` `0x0000dead` + `sys_icache_invalidate` and withholds them from `free_head` to trap with `SIGILL`; on Linux `memfd`/`W->RX`, applies `mprotect(..., 65536, PROT_NONE)` to trap with `SIGSEGV`, paired with `PYTHONMALLOC=debug` `0xDD` poisoning) |
| **4. Exhaustive Cutpoint Sweep (`force_cutpoint_sweep`)** | Mid-execution `step_cursor` continuation drift, `Py_buffer` export leaks, reference-count leaks, or traceback mismatch | Forces every cutpoint $0 .. M-1$ to deoptimize into `prim::resume_boxed` at step ordinals `(0, 1, 131)` and asserts 4-tuple conservation against `with v16.disabled():`: (1) return value or `(exc_type, tb_lineno, f_locals)`, (2) mutated input containers, (3) `ob_exports == 0`, and (4) net non-immortal `sys.getrefcount` delta `== 0` |

## 2. Six Continuous Performance Monitoring Decisions (D14–D19)

| Decision | Converged Architecture | Rooted Pitfall Eliminated |
|---|---|---|
| **D14. Single-Registry Dual-ABI Funnel (`32 Local -> 60+10 PR -> 165 Extended`)** | `bench/python/suites/_registry.py` is the single source of truth for three-segment Foundry IDs `<operation>/<workload>/<regime>@<execution>` and `PRIM_OBLIGATION_MAP` (`32 × 16`). Foundry `--lang` isolates mutually exclusive ABIs into `bench/py315/catalog.toml` (`uv_args = ["--python", "3.15"]`, `60 @serial`, `shards = 2 × 30`) and `bench/py315t/catalog.toml` (`uv_args = ["--python", "3.15t"]`, `regime = "ft_core"`, `5 @t4 + 5 @serial = 10`, `shards = 1`). Landed first via a **zero-`cpp/` baseline-seeding PR** | Prevents `0` Case-ID intersection (`no-baseline` neutral bypass in Foundry `continuous.ts`), `cp315`/`cp315t` `.venv` SOABI collisions, and `64 -> 69` selector cross-contamination |
| **D15. Zero-Hook Timing Worker & Capability-Aware Causal Gate** | `bench/python/worker.py` (`< 95` lines) registers **zero `sys.addaudithook` callbacks** (`interp->audit_hooks == NULL`) and lazy-imports only `suites.<operation>`. Deep causal checks (`audit_armed` zero dynamic code-object audit, `tracemalloc` zero temporary tuples/lists, `v16.debug.snapshot` loop-body `box/unbox == 0`) run in Tier-0 `audit_conformance.py` routed by `BuildCapabilityContext(abi, island, debug)` | Eliminates `3.52x` `sys.addaudithook` timing distortion and dynamic `FunctionType` self-detonation while keeping `compile_metrics` fixed at `32 B` |
| **D16. Stratified Dual-Anchor Reference Efficiency ($\eta_{\text{ref}}$)** | `main` 9-block shuffled runs measure interleaved `cpython` ($T_{\text{py}}$) and nanobind C++20 `-O3` ($T_{\text{cpp-o3}}$) subprocesses across the **20 compute-isomorphic cases**, tracking $\eta_{\text{ref}} = T_{\text{cpp-o3}} / T_{\text{v16}} \in (0, +\infty)$ and `Geomean(S_positive) / (Core_SLOC / 1000)` stratified by `(uarch, isa, compiler, abi)` | Reflects true subprocess isolation semantics without failing dynamic-protocol cases that have no C++ peer column |
| **D17. Same-Core Zero-Tax Veto & Exact `3.5%` Ratio Gate** | `zero_tax_veto.py` runs 31 same-core `AB/BA` pairs comparing `v16.enable()` vs `v16.disable()` on uncompiled cold paths (`median <= 1.005x`, CI99 `high <= 1.015x`) and excludes `zero_tax_lifecycle` from the positive speedup geomean. `verify_bundle_gates.py` enforces CI99 `low <= 1.035` latency (`low <= 1 / 0.965 = 1.03627` throughput), `Δhot_code_bytes <= +15%`, and `3.15t` `@t4/@serial >= 3.4x`, followed by `foundry preview --publish` | Closes Foundry's default `±5%` paired deadzone (which otherwise lets `1.04x` regressions slip through) and prevents multi-PR cold-path drift |
| **D18. Recursive `policy.toml` Coverage & Mixed-PR Hard Veto** | Upgrades [`policy.toml`](../../../policy.toml) `[license].include` and `portable-uv-and-nanobind` globs to recursive `"bench/**/*.py"` and `"bench/cpp/**/*.cpp"`; CI governance hard-blocks any PR without the `trusted-bench-governance` label that modifies both `cpp/**` and `TRUSTED_BENCH_PATHS` (`bench/**`, `policy.toml`, `.github/workflows/**`) | Upgrades soft benchmark-edit warnings into a hard CI gate covering all modular suite files |
| **D19. Eligibility-Contracted 4-Way AST `adversarial_canary.py`** | Nightly AST canary applies four semantic-preserving perturbations normalized against same-variant `cpython` and checks stable compiled-function identity sets: (1) rename `self`/`cls`, locals, and non-keyword positional parameters (exempting `@dataclass`), (2) inject `+72` cold local slots (`<= 5%` normalized delta on loops with `>= 256` logical steps), (3) load resident open-world sibling subclasses without altering call distributions, and (4) vary deterministic RNG seeds at fixed logical work | Catches benchmark overfitting and hidden shape narrowing without breaking keyword arguments or flagging `+576 B` CPython frame-size constants on short leaves |

## 3. Ten Orthogonal Benchmark Dimensions (`65` Core Mechanisms · `70` PR · `165` Extended)

Every benchmark case uses the canonical three-segment Foundry ID `<operation>/<workload>/<regime>@<execution>`, enforces **one distinct compiler/runtime mechanism per case**, and registers its covered `(prim_op, val_rep)` pairs in `PRIM_OBLIGATION_MAP`:

| # | Dimension (`<operation>`) | PR Cases | Extended | Key Mechanisms and Boundary Obligations Verified |
|---|---|---:|---:|---|
| 1 | `zero_tax_lifecycle` | `6 @serial` | `12` | Uncompiled short leaves, `CALL_KW`/defaults, rejected generators/coroutines (`0 B` `fn_meta`), stale `_co_monitoring` & `c_profilefunc`/`c_tracefunc` recovery, cold `sync_compile_latency` (`restore(batch)` clones via `fn.__code__.replace()` and executes a post-loop Python call to drain `_PyEval_AddPendingCall`; verifies `Δcompiled == batch`), and `64 KiB` subpage `unit_allocs == unit_reclaims + live_units` churn (**excluded from positive geomean**) |
| 2 | `scalar_algebra` | `7 @serial` | `14` | `i64`/`u64` wrapping & `guard_ovf` widening to `512-bit exact_acc`, `u64 -> i64` narrowing range check, Python floor division/modulo (`divmod_floor`, including negative-sign and float `1.0 // 0.1 == 9.0`), IEEE-754 `f64` math intrinsics, and `> 64` local-slot register allocation |
| 3 | `callable_dispatch` | `6 @serial` | `12` | 4-slot `sig_table` monomorphic/polymorphic unboxed `call_direct`, slot-3 generic `obj_ref` fallback, `tuple_ret_abi` (`2 <= k <= 4` unboxed scalar return registers), dynamic `PyFunction_GET_CLOSURE` cells, and mutual-recursion SCC atomic `fn_meta` pin balance |
| 4 | `object_layout_sroa` | `7 @serial` | `14` | `guard_shape` `tp_version_tag` inline slot loads/stores, `alloc_virt` + `commit_virt` diamond-aliasing SROA, and two-tier comprehension deforestation (`iter_len_hint` single pre-allocation + fused `map`/`filter`/`sum` reduction with `0` intermediate list allocations) |
| 5 | `container_bytes_str` | `6 @serial` | `14` | Homogeneous `list`/`tuple` `load_indexed`/`store_indexed` under `borrow_kind`, `dict` `depend_watch` (`pinned_consts[]` snapshot + `dep_epoch` invalidation), and PEP 393 ASCII / 2-byte / 4-byte `Unicode` + `bytes`/`bytearray` views |
| 6 | `strip_simd` | `9 @serial` | `44` | `1280 B` `step_cursor` Highway strip transactions (`GB/s`): `short_64`, `strip_256k`, pure `inplace_alias` (`V16_STRIP_MODE_INPLACE_SIMD`), pure `hazard_overlap` (`V16_STRIP_MODE_HAZARD_SCALAR`), `strided_2d`, and all 13 PEP 3118 `array` / `memoryview` typecodes (`bf_getbuffer == bf_releasebuffer`) |
| 7 | `deopt_exceptions` | `5 @serial` | `10` | `prim::resume_boxed` mid-loop scalar/strip relay, `widened_cutpoint_mask` steady-state (`recompile_epoch == 1`) vs bounded transition (`recompile_epoch <= 2`), intra-function `exc_range` catching, and uncaught traceback synthesis (`co_nfreevars == 0` vs `co_nfreevars > 0` `PyCode_NewEmpty`) |
| 8 | `free_threading_315t` | `5 @t4 + 5 @serial` | `15` | Isolated `regime = "ft_core"` lane on `CPython 3.15t` (`gil=False`): embarrassingly parallel numeric & strip-SIMD scaling (`@t4 / @serial >= 3.4x`), `val<locked_tok>` critical-section locking vs 3-tuple `(ob_tid == self && ob_ref_local == 1 && ob_ref_shared == 0)` private witness, and concurrent dict/type/buffer mutation across `MAY_SUSPEND_CS` + `safepoint_poll` `dep_epoch` re-verification |
| 9 | `canonical_suites` | `9 @serial` | `17` | Unmodified standard literature benchmarks: Are We Fast Yet (`DeltaBlue`, `Richards`, `Bounce`, `Mandelbrot`, `NBody`, `Sieve`), CLBG (`fannkuch-redux`, `spectral-norm`, `binary-trees`), and PolyBench kernels |
| 10 | `realworld_composites` | `5 @serial` | `13` | End-to-end engineering pipelines combining OOP dispatch, dict lookup, comprehension fusion, strip-SIMD, and mid-stream deopt (`composite_strip_deopt_315t` under `Extended`) |
| **Total** | **10 Dimensions** | **`60 @serial + 10 @315t = 70`** | **`165`** | **`65` distinct core mechanisms; `100%` of 32 `prim_op`s covered in `PRIM_OBLIGATION_MAP`** |

## 4. Dual-ABI Directory Layout and Subprocess Budget

```text
bench/
├── py315/
│   └── catalog.toml                   # --lang py315: uv_args = ["--python", "3.15"] (stock GIL ABI)
├── py315t/
│   └── catalog.toml                   # --lang py315t: uv_args = ["--python", "3.15t"] (Py_GIL_DISABLED=1 ABI)
├── plans/
│   ├── local.toml                     # 32 Cases · pairs = 10 · fast local paired verification
│   ├── continuous.toml                # py315: 60 @serial (shards = 2 × 30); py315t: 10 ft_core (shards = 1 × 10)
│   └── extended.toml                  # 165 Cases · blocks = 9 · dual-anchor main & nightly matrix
├── cpp/
│   └── bench_ref.cpp                  # nanobind C++20 -O3 peer (_bench_ref, FREE_THREADED, 20 isomorphic cases)
├── tools/
│   ├── zero_tax_veto.py               # Same-core 31-pair AB/BA cold-path veto (median <= 1.005x, CI99_high <= 1.015x)
│   ├── audit_conformance.py           # Tier-0 non-timed causal gate: audit_armed, tracemalloc, v16.debug.snapshot
│   ├── verify_bundle_gates.py         # CI99 3.5% / (1/0.965) veto, positive geomean split, Δhot_code_bytes <= +15%
│   └── adversarial_canary.py          # D19 4-way semantic-preserving AST anti-narrowing canary
└── python/
    ├── benchkit.py                    # benchkit.ipc.v1 protocol (zero sys.addaudithook)
    ├── worker.py                      # < 95 lines: lazy-imports suites.<operation> per case_id
    └── suites/
        ├── _registry.py               # Single authority: BenchCase, BuildCapabilityContext, PRIM_OBLIGATION_MAP
        └── {zero_tax, scalar, callable, layout_sroa, containers, strip_simd, deopt_exc, ft_315t, canonical, composites}.py
```

With `pairs = 16` (`34` subprocess launches per paired case in Foundry `runner.ts`), `shards = 2` (`30` cases / shard = `1,020` launches) plus per-operation lazy suite import, algebraic/cached canary digests (zero `v16.disable()` pre-runs during timed `prepare()`), and direct `.venv/bin/python` invocation keep each PR shard within `~1.2–1.6 min` of pure measurement (`~2.5–3.5 min` end-to-end wall clock on `ubuntu-24.04-arm`).

## 5. Four-Tier CI/CD Pipeline

1. **Tier 0 (Every PR / Push — `macOS ARM64` + `Linux x86_64`)**:
   - Dual-ISA (`arm64` + `x86_64`) and dual-standard (`C11` + `C++20`) `-Wall -Wextra -Werror -pedantic-errors` header check on `<substrate/abi.hpp>` and `<substrate/debug.hpp>`, plus `nm -u` verifying `0` `Py*` / `_Py*` symbols in `v16_substrate`.
   - `audit_conformance.py` across `3.15` (GIL), `3.15t` (`gil=False`), and `-DV16_PURE_PUBLIC_FALLBACK=1`: verifies `32 B` `compile_metrics`, `0` dynamic code-object audit events under `audit_armed`, `0` temporary loop allocations under `tracemalloc`, `0` loop-body `box`/`unbox` ops in `v16.debug.snapshot`, `100%` 32-primitive coverage in `PRIM_OBLIGATION_MAP`, and standalone `pytest` `os.register_at_fork` recovery.
2. **Tier 1 (Every PR — `ubuntu-24.04-arm` Dual-ABI Paired Gate & Loci Preview)**:
   - Runs `--lang py315` (`2` shards × `30` `@serial` cases), `--lang py315t` (`1` shard × `10` `ft_core` cases), and `zero_tax_veto.py` (`31` same-core `AB/BA` pairs).
   - `verify_bundle_gates.py` enforces CI99 `low <= 1.035` latency / `low <= 1 / 0.965` throughput, strips `zero_tax_lifecycle` from the 9-dimension positive geomean, enforces `Δhot_code_bytes <= +15%` and `3.15t` `@t4/@serial >= 3.4x`, and runs `foundry preview --publish`.
3. **Tier 2 (`main` Push — Stratified Dual-Anchor Tracking)**:
   - Runs 9-block shuffled interleaved subprocesses, archives $\eta_{\text{ref}} = T_{\text{cpp-o3}} / T_{\text{v16}}$ across the 20 compute-isomorphic cases stratified by `(uarch, isa, compiler, abi)`, and records `Geomean(S_positive) / (Core_SLOC / 1000)`.
4. **Tier 3 (Nightly Matrix — Full 165-Case & Race/Fuzz Gate)**:
   - Executes all `165` `extended.toml` cases, 4-way `adversarial_canary.py`, `CPython 3.12 ~ 3.16` + `3.15t + TSan + Py_DEBUG` with `race_pause_scope` + `quarantine_poison`, `force_cutpoint_sweep`, and 8-thread `1000 Hz` `SIGPROF` `pprof` round-trip symbolization.
