# V16 SOTA Roadmap & Engineering TODO Ledger

> Master index of V16's 2024–2026 SOTA architecture targets, gap audit, open-source references, and vertical-slice dependencies.

## Hierarchical Index

| Domain | Document | Core Focus |
|---|---|---|
| **Master Contract** | [`closed-loop-architecture.md`](closed-loop-architecture.md) | Converged 5-pillar Zero-NIH `pyo3 0.30.1`, 3-level closed-loop OSR, `seize 0.5.1` SMR, inline `Guard`/`ValType::Obj`/`JitOutcome` & `S0`–`S15` PR slices (rejected ledger in [`docs/design/decisions.md`](../design/decisions.md)) |
| **Compiler** | [`compiler/frontend-ssa-pep659.md`](compiler/frontend-ssa-pep659.md) | V8 Maglev `BytecodeAnalysis` + `LoopInfo`, PEP 659 `co_tlbc` feedback, inline `Guard`, `FrameState`/Cutpoint |
| **Compiler** | [`compiler/midend-ir-sroa.md`](compiler/midend-ir-sroa.md) | V8 Turboshaft flat-CFG stacked reducers + single-enode GVN/LICM, Stadler PEA & Julia EA, `cranelift-entity` |
| **Compiler** | [`compiler/backend-codegen-deopt.md`](compiler/backend-codegen-deopt.md) | Dual-ISA direct emission, `regalloc2` `Fastalloc`+`Ion`+`GHSA-grwg-pjfq-cww7`, TPDE baseline, OSR, `cranelift-isle`, W^X slab & `.eh_frame` |
| **Runtime** | [`runtime/free-threading-315t.md`](runtime/free-threading-315t.md) | Unified `_Thread_local DirectHot256` + per-fn epoch + `PyFunction_SetVectorcall` parity + `seize 0.5.1` (`fast-barrier`) SMR + single-flight |
| **Runtime** | [`runtime/dispatch-ic-inlining.md`](runtime/dispatch-ic-inlining.md) | V8 `JSDispatchTable` RW data-table PICs (W^X-safe, zero code patching), speculative inlining, `ZJIT invariants.rs`, `small_ints` |
| **Runtime** | [`runtime/refcount-borrows.md`](runtime/refcount-borrows.md) | OOPSLA 2026 Morphic borrow+lifetime inference, CPython 3.15 `LOAD_FAST_BORROW`, offline `JITAtlas` CI verifier |
| **Runtime** | [`runtime/tierup-adaptive.md`](runtime/tierup-adaptive.md) | V8 `TieringManager` bytecode-size-scaled budget + IC-stability gate + ZJIT decoupled thresholds + `warmup=` 3-PR hard removal |
| **Tooling** | [`tooling/observability-workbench.md`](tooling/observability-workbench.md) | Run-Once lossless bundle + offline `v16 query`, 2-pass `v16 coverage`, 3-way `v16 triage`, `SymTable` PMU export, `bisect` fixes |
| **Tooling** | [`tooling/dependencies-and-forks.md`](tooling/dependencies-and-forks.md) | Full Rust crate verdict table, `Yikai-Liao/asmkit` fork bug list & upstream PR plan, open-source reference map |

## Standing Governance Conventions

1. **Algorithm Provenance Comments (`// Ref:`)**: Every paper or open-source engine mechanism implemented in Rust or C11 carries a header comment (0 Core SLOC cost, queryable via `rg '// Ref:'`):
   ```rust
   // Ref: <Engine/Author (Year, Repo/Path or Paper)> — <Specific mechanism>
   ```
2. **One Clean Vertical Slice per PR**: Ship small, live-witnessed, dual-ISA (`x86_64` + `aarch64`) PRs with green CI.

## Delivery rules and dependencies

[ROADMAP.md](../../ROADMAP.md) orders work by blocked workloads and safety dependencies; slice IDs name mechanisms, not a global queue. Prepare independent slices in parallel, recheck `main`, run [gates](../../AGENTS.md), and land serially via PR.

- **Production design first:** compare maintained libraries and existing repo paths before building replacements; narrow slice scope rather than substituting weaker algorithms.
- **Simplify without losing speed:** drop redundant representations/checks only after proving equivalent safety and checking [fast and slow cases](../development/benchmarking.md#coverage-and-speed-floor).
- **SLOC ceiling shortfalls (Council Protocol):** `max_core_sloc` and `max_stdlib_sloc` are anti-bloat ratchets, never performance ceilings or line-golf targets. If the production design still exceeds either ceiling after simplification, open a dedicated pure-governance `trusted-bench-governance` PR (zero `crates/`/`python/`/`.cargo/`/`bench/**` edits outside `bench/ratchet.json`) updating `bench/ratchet.json` with a `sloc_council` record (`ceiling`, `from`, `to`, `verdict: "approved"`, `rationale`, `evidence`, and `reviewers` spanning `>= 2` distinct model families, each with explicit `verdict: "approved"`, `family`, and `model`/`id`). `tools/repo_guard.py` enforces this contract and keeps `max_unsafe_*`, `max_bare_*`, and `max_except_*` strictly non-increasing.

- [x] **Slice 0 / W1 Foundation (Landed on `main`)**: Bench catalog fix, Slice 0 diet, `W1-B` direct-reg dual-ISA + branch fusion + `GHSA-grwg-pjfq-cww7` guard, `W1-C` V8 Maglev `BytecodeAnalysis` + `LoopInfo` pinning, `W1-A` flat-CFG single-enode GVN/LICM + O(N) CFG cleanup, forced-deopt stress gate, and pinned Foundry CI.
- [ ] **W1.5**: Complete `Yikai-Liao/asmkit` (`cdf4511` already in `Cargo.toml`) upstream patch & `// Ref:` rule in [`AGENTS.md`](../../AGENTS.md).
- [ ] **Converged Closed-Loop Slices (`S0`, `S1`, `S2a` landed through `47caec0`; `S2b`–`S15` active)**: Mechanisms and their safety contracts live in [`closed-loop-architecture.md`](closed-loop-architecture.md#single-mechanism-vertical-slice-pr-plan).
- [ ] **Wave 3 (`W3-a`–`W3-g`), gated by dependencies**: V8 `JSDispatchTable` RW data-table PICs, speculative inlining, Stadler PEA / Julia `Compiler.EscapeAnalysis` SROA, Morphic RC elision, `cranelift-isle` addressing-mode ISel, and sealed multi-unit W^X slabs & bulk `.eh_frame`.
