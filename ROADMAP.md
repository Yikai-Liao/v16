# Roadmap

**First priority: raise the speed floor of ordinary and complex Python programs without lowering the ceiling or slowing cold paths.** A faster scalar kernel does not compensate for a slow application. Count the code users actually run, including cold calls, mixed types, unsupported paths, and time spent back in CPython.

- **Main quest:** ordinary complex Python (calls, dispatch, closures, class/object attributes, `__slots__`, `@property`, SROA, `list`/`tuple`/`dict`/`str`, and composite applications).
- **Optional side-quests:** PEP-3118 numeric buffers (`B1`) and Level 2 SIMD (`B2`, AVX2/NEON) are strictly independent and never block or subsidize main-quest release gates.
- **Early version scope:** CPython `3.15` and `3.15t` only (no `3.12–3.14` backports).
- **Two-step `3.15t` release policy:** run both ABIs unconditionally in CI for safety on every change; Alpha commits only to tested Linux `3.15` GIL cells, while public `3.15t` multicore speedup claims require separate concurrency, extension, and scaling certification.

This roadmap owns priorities, OKRs, and dependencies. See [semantics](conformance/semantics.md), [current engine](docs/design/engine.md), [rejected designs](docs/design/decisions.md), and the [closed-loop mechanism plan](docs/todo/closed-loop-architecture.md#single-mechanism-vertical-slice-pr-plan) for the contracts behind each slice.

## Landed

1. **Anti-cheat, verification & governance gates.** Offline `tools/repo_guard.py` (with `syn` AST SLOC/naming checks), mutation and planted-bug checks, honest 3-tier attribution (`bench/tools/honest_leaderboard.py`), dual-ISA fuzz/stdlib/forced-deopt CI with base `repo_guard` and `PYTHONMALLOC=debug`, async monitoring check hardening, dev-only offline `z3-solver` PrimIR SMT baseline, and pinned Foundry paired benchmarks.
2. **Pure-Rust + C11 island foundation.** 5-crate Rust workspace (`v16-{macros,ir,codegen,codepool,py}`) behind `c_island/py315.c`, Turboshaft SSA reducer, Maglev lifter, direct-reg dual-ISA (`arm64`/`x86_64`) codegen, declarative 31-op `math` closure, scalar tuple construction and return (arity `>= 2`), `O(log N)` `SymTable` (`S2a`), 1:1 `compile_fuel` recovery (`S1`), and `seize` SMR, `3.15t` `DirectHot256`, and single-flight publication (`S5`).

## Honest 54-case partition

The single valid native-coverage definition is **declared-target native coverage** (participation never substitutes for acceleration, and fully inlined callees report separate inline evidence rather than fabricated returns):

```text
clean(case, window) = exact nonempty frozen hot-body target set AND for every target:
    compiled_after == True
    AND delta(native_ok_returns) > 0   # counted strictly after successful boxing/transfer
    AND delta(stock_fallbacks) == 0
    AND delta(deopt_exits) == 0
```

Legacy participation minima remain separate historical floors and are never mixed with `clean`. Official 54 PR serial cases (Tier 1: `7`, Tier 2: `33`, Tier 3: `14`) carry this versioned supplementary partition (gate exact integer counts, never rounded percentages):

| Cohort | Case IDs | Count | Role in OKRs |
|---|---|---:|---|
| **S · Pure scalar** | `#7–9, #11–13` | **6** | Foundation and scalar closure |
| **D · Calls & dispatch** | `#14–19` | **6** | Main quest 1 (`M2`); `#18/#19` require guarded list indexing |
| **O · Objects & non-byte containers/text** | `#20–30, #32` | **12** | Main quest 2 (`M3`): 7 object + 5 non-byte container/text |
| **L · Ordinary list aggregation** | `#40–41` | **2** | Ordinary Python (no PEP-3118 or SIMD dependency) |
| **A · Real composite applications** | `#52–65` | **14** | Main quest 2–3 (`M3–M4`): 9 canonical + 5 composites (`#64` byte-mixed, reported separately) |
| **Main non-buffer total (`S+D+O+L+A`)** | Above 5 groups | **40** | All main release gates score only these 40 cases with `B1`/`B2` disabled |
| **B · Byte/buffer side-quest** | `#31, #33–39, #43` | **9** | Reported strictly under optional `B1`/`B2`; zero main-quest credit |
| **X · Policy sentinels** | `#10, #42, #44–46` | **5** | Frozen expected exit reason, effect log, and recovery; kept in timing/anti-regression floors, excluded from coverage denominator |

## Milestone chain

### Foundations (`M0 -> M1a -> M1b`)

- **`M0` · Trust containment, entry legality & unconditional CI.** Fix or safely quarantine `F1–F5`, `F7`, and `F8` across every entry path (cold, hot, wide, explicit, verify), distinguishing fixed from quarantined (refusal is never native coverage), and quarantine `F6`-dependent paths (`F1`: watcher/hook lifetime split; `F2`: return identity loss; `F3`: unguarded `math.__class__` / lookup override; `F4`: frameless entry recursion & foreign-`vectorcall` legality; `F5`: `3.15t` in-loop mutable global reloads; `F6`: exit/frame continuation contract; `F7`: `island.rs` borrowed lifetimes & checked operand bounds; `F8`: oracle discrimination & post-boxing credit). Remove `PyFunction_SetVectorcall` mutations from watcher callbacks (invalidate/tombstone only, eliminating per-`def` global STW on `3.15t`) and enforce foreign-`vectorcall`, recursion-boundary, PEP 523/669, module-class, and `3.15t` loop-global guards. Land `v16.ratchet.v2` and make all **5 Python CI cells** (Linux `x86_64`/`arm64` GIL, macOS `arm64` GIL, Linux `x86_64`/`arm64` `3.15t`) unconditional on every change (including docs-only PRs).
- **`M1a` · Production one-way scalar continuation (`F6`).** Prove genuine mid-loop handoff at an internal generated-code exit point (not post-hoc deopt converting a finished result into whole-function replay): interrupt iteration `k` at a legal interruptible point, materialize a complete real frame (original code, exact PC, bound/unbound locals, stack, iterator state), let a signal handler observe exact `f_locals` and mutate a global, and resume the remaining suffix in stock CPython with zero duplicated prefix and zero native success credit for the exited call. Wire offline dev-only `z3-solver` directly to real sealed-graph/exit-site artifacts with revision linkage and negative PC/live-set/effect mutants (`0` Core SLOC).
- **`M1b` · Linear object ownership, controlled effects & safe lifetime.** Establish linear ownership and alias-preserving materialization (no borrowed pointers across safepoints, allocation/GC, release, mutation, callbacks, or exception edges; treat last decref as arbitrary Python). Pin code, frame metadata, counters, and Python roots across callbacks, release engine locks and short SMR guards before re-entry, revalidate afterwards, and route object drops through a deferred Python-attached decref queue drained before shutdown.

### Ordinary-Python main quest (`M2a -> M2b -> M3 -> M4`)

- **`M2a` · Call & exception boundary.** Complete stock argument binding and errors (positional, keyword, defaults, duplicates, missing, excess), recursion depth and frame visibility, and exact exception unwinding (exception object, handled state, traceback chain/locals, `finally`/`with` executed once via safe transfer to CPython). Before intentionally covering `#1/#2` or default-arg controls, add independent equivalent unsupported controls via isolated governance to preserve `zero_tax_veto` without name refusals or deleting slow cases.
- **`M2b` · Dynamic dispatch, live closures & controlled inlining.** Guard callable, code, defaults/in-place kwdefaults, receiver/MRO/descriptor/globals/builtins, and live closure cells (function watchers do not observe `cell_contents` writes; read safely at use or truly version them). Add coherent data PICs and controlled inlining with virtual frame chains (plus guarded list indexing needed by `#18/#19`).
- **`M3` · Object layouts, attributes, SROA & containers/text.** Support `__slots__`, instance dicts (including split→combined transitions), `@property` data/non-data descriptor precedence and re-entry safety, SROA only where identity/allocation/finalization are unobservable or reconstructed once on escape, and `list`/`tuple`/`dict` (hash/eq callbacks, order, re-entry), `str` (Unicode width/slicing), comprehensions, and composed iterators with before/after cutpoint tests for mutation, resize, deletion, aliasing, and destructor re-entry.
- **`M4` · Complex real-world applications.** Close `awfy_deltablue`, `crown_v7_pipeline`, `json_recursive_parser`, `tessera_keyed_sort`, `csr_graph_dijkstra`, and a frozen, unmodified third-party Python library end to end.

### Optional independent side-quests (`B1 -> B2`)

- **`B1` · PEP-3118 numeric buffers.** All 12 numeric formats plus `bytes`/`bytearray` in pure Rust `pyo3-ffi` (`0` lines of `buf_runtime.c`), with independent export-lifetime, RAII, alias, and concurrency certification.
- **`B2` · Level 2 SIMD (AVX2 + NEON).** Built on `B1`; independently gated on same-source incremental speedup over scalar V16 (`>= 1.5x` gate, `>= 2.5x` stretch) and dual-ISA tail/mid-lane exit parity.

## OKRs

### Objective 1: Build a zero-exposed-P0, falsifiable-continuation foundation (`M0 -> M1`)

- **KR1.1 (`M0` containment & probe matrix):** `0` exposed known P0s across all entry paths on `origin/main`, tracked by an explicit mapping (issue → probe → baseline fail → fixed pass → CI class detector → ABI applicability; `F6` paths quarantined), with all 5 Python CI cells unconditional.
- **KR1.2 (Governance & honest target manifests):** `v16.ratchet.v2` enforced end to end with non-equivalent planted mutations killed; isolated governance PR freezes full hot-body target manifests (closing wrapper-only gaps on `#12/#24/#25/#32/#52/#62/#63`), and `native_ok_returns` increments strictly after boxing/transfer.
- **KR1.3 (`M1a` continuation + `M1b` ownership):** real internal forced exit with signal-handler `f_locals` observation and non-repeating visible effect passes on both ISAs; offline `z3-solver` binds real sealed-graph/exit artifacts; `M1b` linear ownership, re-entry release, and deferred decref drain land.

### Objective 2: Raise ordinary-Python coverage and speed floor across the 40 non-buffer cases

All main exit gates use exact integer counts and paired base/head lower confidence bounds with `B1`/`B2` disabled. Every stage preserves existing `bench/ratchet.json` floors, blocks confirmed tail and former-winner regressions (no warning-only promotion), and enforces **`min(all 54 cases) >= 0.95x`** (including sentinels; no competing `0.90x` rule). `stock_time_covered_pct` is explicitly the reference stock time of cases whose declared targets are all `clean` (never "% of time native" or "% saved"); `C2–C4` require nonregression on the main view plus positive preregistered newly covered ordinary stock cost. Measure cold startup, first call, sync compile, churn, and recovery separately from warm throughput; Linux `zero_tax_veto` keeps median `enabled/disabled <= 1.005` and CI99 upper `<= 1.015`.

| Stage | Non-substitutable main exit (`B1`/`B2` disabled) | Separate stretch / reporting (non-blocking) | Claim boundary | Core SLOC **planning hypothesis** *(not a cap grant)* |
|---|---|---|---|---|
| **KR2.1 · `C0` (`M0`)** | Complete KR1.1/KR1.2 and establish post-containment paired baseline (no floor waivers) | Recover `>= 4/49` and legacy `5/54` floor | Internal only | `<= 11,100` (`c_island` net reduction vs baseline) |
| **KR2.2 · `C1` (`M1a+M1b`)** | Complete KR1.3; **`S = 6/6`**; Tier 1 (all 7 cases) geomean **`>= 3.0x`** | `>= 7/49` once a 7th full target set is named | Internal foundation | `<= 11,800` (within current `12,000` cap) |
| **KR2.3 · `C2` (`M2`)** | Retain `S = 6/6`; **`D >= 5/6`** (`>= 11` distinct `S+D`) + default/kwargs/recursion witnesses; all-`D` geomean **`>= 1.5x`** and preregistered call-heavy real program **`>= 1.5x`** | `15/49` and all-54 geomean `>= 1.6x` | **Alpha candidate** (tested Linux `3.15` GIL cells only) | `~13,200` *(bottom-up cost + council required)* |
| **KR2.4 · `C3` (`M3`)** | Retain prior; **`O >= 10/12`**, **`A >= 8/14`** (incl. `>= 2` of `#61, #62, #63, #65`), **`>= 30/40`** non-buffer; `A` geomean **`>= 2.0x`** and frozen unmodified third-party library **`>= 1.5x`** | Historical `O+byte >= 10/13`, `30/49`, all-54 `>= 2.5x` | **Ordinary Beta candidate** | `~15,800` *(bottom-up cost + council required)* |
| **KR2.5 · `C4` (`M4`)** | Retain prior; **`A >= 12/14`** covering **all** of `#52, #61, #62, #63, #65` plus the frozen library with paired end-to-end gains; `A` geomean **`>= 3.0x`** (`#64` parity and nonregression separately) | `>= 42/49`, all-54 `>= 3.5x`, `B2` SIMD vs scalar V16 `>= 1.5x` (stretch `2.5x`) | **Preview / RC candidate** (signed evidence matrix, not auto-1.0) | Inherit last council-approved cap; `c_island` zero growth |

### Objective 3: Dual-ABI safety, two-step release & Buy-Before-Build

- **KR3.1 (`3.15t` dual-run CI, two-step release):** All 5 CI cells run unconditionally; new features default off on `3.15t` until passing deterministic publish/use/retire, lookup/mutate, critical-section suspension, re-entry, disable, thread-exit, and `A->B->A` drain tests on Linux `x86_64`/`arm64`. Public `3.15t` multicore speedup claims require `1/2/4`-worker lower bounds `> 1` vs same-build stock `3.15t` and `V16-FT` multicore vs single-worker scaling lower bounds `> 1` on real ordinary workloads.
- **KR3.2 (SLOC authority & Buy-Before-Build):** The active `12,000` Core / `60` `unsafe` limits stand until global simplification, retired paths, cross-family review, and formal governance approve any change (table numbers above are budget warnings, never authorizations). Reconcile the 6 disjoint Core module buckets (`v16-codepool`, `v16-macros`, `v16-ir`, `v16-codegen`, `v16-py/rust`, `v16-py/c_island`, summing to `12,000`) plus separate `stdlib_math` (`500`) to Rust `syn` authority, keep `c_island/` zero-net-growth per merge, keep `PrimOp <= 32` and `ValType <= 8`, and reuse `pyo3-ffi`/`regalloc2`/`seize`/CPython protocols unless a flamegraph proves necessity.
- **KR3.3 (Deterministic + stochastic verification):** Deterministic internal exit cutpoints, race interleavings, drain-baseline checks, and planted bugs complement differential fuzzing, stdlib differential tests, and [`audit_conformance.py`](bench/tools/audit_conformance.py) — none substitutes for the others.

## Five non-negotiable vetoes

1. **No case-specific tuning or moving goalposts.** No function-name, constant, shape, range, warmup-sample, or cutoff heuristics, and no removing controls without an isolated governance migration.
2. **No wrapper attribution or metric inflation.** No crediting `compiled=False`, native shells around stock parsers/sort keys, pre-boxing native counts, or optional `B1`/`B2` rows to mask main-quest regressions.
3. **No bypassing Buy-Before-Build or `c_island/` isolation.** No moving pure public-API logic into `c_island/`, smuggling SLOC through macros/codegen/broad `unsafe` blocks, or rewriting mature libraries without measured justification.
4. **No enabling side effects or observable paths beyond verified contracts.** No path that can observe, execute Python, raise, allocate/release, mutate, or suspend is enabled before its exit continuation, linear ownership, invalidation guard, and concurrency contracts pass.
5. **P0 circuit-breaker & OKR re-evaluation.** If consecutive distinct-root-cause P0 defects emerge (`>= 2` different invariants broken within one vertical slice or adjacent merge cycle), immediately freeze feature expansion and coverage sprints, run a cross-family architectural review, and revisit this roadmap's OKRs, prerequisites, and pacing instead of pushing past systemic defects.

Before merging coverage expansions, require [`audit_conformance.py`](bench/tools/audit_conformance.py), paired speedups, and [coverage and performance evidence](docs/development/benchmarking.md#coverage-and-speed-floor); reorder by remaining end-to-end cost rather than opcode count.

## Not planned

- Alternative interpreters or C-ABI forks that break wheels.
- Runtime LLVM or a separate baseline interpreter tier.
