# Agent-First Observability, Debug & Profiling Workbench

> Synthesized from 4 independent zero-anchor reviews (`gpt-6.2-sol:high`, `gpt-6.3-astra:high`, `gemini-4-neon-xhigh`, `gemini-4-carbon-high`) + founder requirement: **Run heavy workloads ONCE, persist full lossless bundle, query offline with O(1) tokens and ZERO hot-path distortion.**

## 1. Audited Bugs & Blind Spots in Today's Stack

1. **339 Core SLOC of Paid-For Diagnostic Engines Sit Unwired + Dead C++ Relics**:
   - `crates/v16-codepool/src/sym_table.rs` (192 lines; `O(log N)` lookup landed in `S2a` / `79881de`): `crates/v16-py/src/dispatch.rs` still passes `sym: None` to `pool.allocate(...)`, leaving `live_syms == 0` permanently (`S2c`); `python/v16/_exporters.py` (`SYM_LAYOUT`) and `python/v16/_lldb.py` still target deleted C++ `v16_copy_sym_records`.
   - `PrimGraph::format_ir()` (`crates/v16-ir/src/graph.rs`, 77 SLOC), `eval_reference()` (`crates/v16-ir/src/eval.rs`, 127 SLOC), and `regalloc2::checker::Checker` are completely unexposed to Python diagnostics.
   - `enable_crash_diagnostics` (`crates/v16-py/src/lib.rs`) is a literal no-op (`let _ = enabled;`).
2. **Fabricated Zeros, Broken Byte Offsets & Neutered Anti-Cheat Check**:
   - `compile_dry_run()` (`crates/v16-py/src/dispatch.rs`) sets `offset = inst_idx` (not byte offset → bogus `ARM64 +0001 [L0]`), `py_line = 0`, drops `art.pc_locs()`/`frame_bytes()`/`spilled_vregs()`, discards `type_hints`, and **omits `ssa_id` — silently turning `bench/tools/audit_conformance.py`'s `verify_hot_loop_zero_c_calls` into a no-op!**
   - `ZERO_METRICS` injects 7 fake-zero fields; `stats()` omits process-wide `deopt_exits`/`stock_fallbacks` and conflicts with `inspect()` on `bailout_calls`; `FnCounters::merge_into` drops `C_DEOPT`/`C_FALLBACK` on function GC; `stats(reset=True)` forgets `unit_reclaims`; `inspect()` reads only `specs[0]` static metrics, hiding spills in polymorphic specs `#2..#4`.
3. **Zero Coverage-Blocker Diagnostics**: `record_compile_failure()` and `is_scalar_candidate()` discard `LiftErr` opcode, bytecode offset, line, and rejected arg signature — explaining none of the non-native leaderboard cases.
4. **Zero Causal Deopt / Native-vs-CPython Attribution**: All deopts funnel to `STATUS_DEOPT = 1`; running single-pass `cProfile` triggers `py315.c`'s monitoring guard and silently disables JIT (measuring stock CPython instead!).
5. **Partial `v16 bisect` CLI Gaps (`python/v16/debug.py`)**:
   - **Resolved in `S1` (`47caec0`, PR #148)**: `CompileBudget` + `TraceOrder` now bind `V16_MAX_COMPILES` / `set_compile_fuel` 1:1 to installed specs in strict `V16_TRACE_COMPILES` order with budget-epoch recovery.
   - **Open (`S4b`)**: CLI still defaults `auto_site_hook=False` (scripts without `import v16` silently report `"clean"`), ignores `stderr` diffs when exit codes match, ignores `--json`, and uses `/tmp`.
6. **Token Bomb & Stderr Corruption**: `v16.debug.snapshot()` dumps full dual-ISA ASM + operand-less `flat_ssa` with `indent=2` (5k–15k tokens), and `python/v16/cli.py` writes JSON to `stderr` where target warnings corrupt parsing.

- **Converged PR Slices (`S1`, `S2a` landed; `S2c`, `S4a`–`S4b` open)**: Ticket-reserved 1:1 `compile_fuel` <-> `V16_TRACE_COMPILES` bijection (`S1`, landed at `47caec0` / PR #148), `O(log N)` half-open `SymTable` lookup (`S2a`, landed at `79881de` / PR #147), live `SymSpec` registration (`S2c`), cold `observe.rs` split (`S4a`), and Python lossless bundle CLI (`S4b`) follow [`closed-loop-architecture.md`](../closed-loop-architecture.md#single-mechanism-vertical-slice-pr-plan).

## 2. Target Architecture: Asymmetric Split (`~220–280` Cold Rust SLOC + `0 Core SLOC` Python)

### A. Run-Once Lossless Export + Instant Offline Retrieval (`python/v16/`, 0 Core SLOC)
- **Single-run capture (never re-run heavy workloads to drill down!)**:
  - `v16 --inspect --save <bundle.json> --json script.py` (or auto-saved under `.v16-obs/<run-id>.json`).
  - Collected strictly inside `finally: with v16.disabled():` (zero hot-path distortion). Saves **100% complete** per-function records (tracked/compiled/rejected), per-spec metrics, real `format_ir()`, tuple-packed real byte-offset ASM `[[pc_off, ssa_id, py_line, "insn"], ...]`, `SymTable`, and deopt/fallback breakdowns.
  - CLI prints ONLY a **`<= 400`-token single-line compact summary JSON** + `"bundle": "<path>"` (never corrupts target `stdout`/`stderr`; optional `--report-file <path>`).
- **Offline `< 20 ms` query CLI (`v16 query <bundle>`)**:
  - `v16 query <bundle> --top 15 --sort fallbacks|deopts|spills|code_bytes|native`
  - `v16 query <bundle> --blockers` (ranked coverage blockers grouped by opcode/reason + example file:line)
  - `v16 query <bundle> --fn mod:kern --show summary|ir|ra|asm|bc --block bb2 --arch host` (progressive 3-level zoom)
  - `v16 query <bundle> --grep <pat> --min-spills 1 --has-deopt --limit 40`
  - `v16 query <bundle> --export perf-map|jitdump|pprof`
- **2-Pass Zero-Distortion Coverage Radar (`v16 coverage`)**:
  - Pass 1: `v16.disabled() + cProfile` captures true hotspot time shares; Pass 2: clean V16 captures native execution + reject reasons; offline join by `(file, line, qualname)` ranks top blockers by CPython `%time`.
- **3-Way Stage Localizer (`v16 triage mod:fn --args "(...)"`)**:
  - Compares `CPython` vs `v16_ir::eval_reference` vs `Native` + `regalloc2::checker` + refcount delta in one call → pinpoints `lifter_bug` / `regalloc_bug` / `codegen_or_abi_bug` / `deopt_site`.

### B. Thin Cold-Path Rust Facts (`~220–280` Core SLOC; extract cold `observe.rs` from `dispatch.rs`)
- Retain bounded `FnRecord.last_reject` (`kind`, `op`, `bc_off`, `sig`) and per-spec metrics/counters.
- Pass `Some(SymSpec)` into `pool.allocate(...)` to activate the landed `S2a` `SymTable` (`192` lines; never lock `SymTable` mutex inside a signal handler!).
- Split cold exit tail into **5 semantic deopt codes** (`overflow`, `divzero`, `shift`, `domain`, `guard` — **0 bytes / 0 cycles on hot path**) + cold `FallbackReason` buckets + fix `stats()`/`merge_into`/`unit_reclaims` reset semantics.
- Expose `inst_bc_offsets`, real byte offsets + `ssa_id` from `disassemble()`, `CodegenStats` (`spill_slots`, reg/spill/reload/stack moves, `callee_saves`, `libm_calls`), `format_ir()`, and `eval_reference()`.
- Add `V16_ONLY_SEQ` solo culprit confirmation (building on `S1`'s landed 1:1 `compile_fuel` <-> `V16_TRACE_COMPILES` install bijection); remove no-op `enable_crash_diagnostics` and dead C++ `_lldb.py` ABI.

### C. Explicitly Rejected (4/4 Consensus)
- Hot-path `rdtsc`/`clock_gettime` timers, always-on Rust flight-recorder ring buffers, per-instruction deopt stubs, hand-rolled DWARF `.debug_line` emitters, adding `serde`/`tracing` crates, in-repo HTML/TUI dashboards.

## 3. Concrete TODO Slices

Ordered under [`closed-loop-architecture.md`](../closed-loop-architecture.md#single-mechanism-vertical-slice-pr-plan):

- [x] **S1 (Landed at `47caec0`, PR #148)**: Restore 1:1 `compile_fuel` <-> `V16_TRACE_COMPILES` install bijection and budget-epoch recovery.
- [x] **S2a (Landed at `79881de`, PR #147)**: Upgrade `SymTable` to `O(log N)` half-open predecessor lookup & overlap rejection.
- [ ] **S2c**: Wire live `SymSpec` registration into `CodePool::allocate`.
- [ ] **S4a**: Extract cold reporting authority `observe.rs` from `crates/v16-py/src/dispatch.rs`, remove `ZERO_METRICS` & stale C++ `_lldb.py` ABI, and expose `format_ir()` / `eval_reference()` / `last_reject`.
- [ ] **S4b**: Build `0 Core SLOC` Python CLI workbench (`--save` lossless bundle + offline `v16 query` / `v16 coverage` / `v16 triage`) and add `V16_ONLY_SEQ` / `auto_site_hook` bisect polish.
