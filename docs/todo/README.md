# V16 SOTA Roadmap & Engineering TODO Ledger

> Master index of V16's verified 2024–2026 SOTA architecture targets, current-state gap audit, red-team pitfalls, open-source references, and vertical-slice dependencies.
> Every item here was cross-verified by 3 `Gemini Helium (XHigh)` research audits, 2 independent adversarial `Gemini Helium (XHigh)` red-team verifiers, and 4 cross-family observability reviews (`gpt-6.2-sol`, `gpt-6.3-astra`, `gemini-4-neon-xhigh`, `gemini-4-carbon-high`).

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

1. **No Lagging Implementations**: Never settle for textbook/outdated algorithms merely to shave a few Core SLOC. Follow the [design and budget review](#delivery-rules-and-dependencies) under [`AGENTS.md`](../../AGENTS.md).
2. **Algorithm Provenance Comments (`// Ref:`)**: Every paper or open-source engine mechanism implemented in Rust or C11 carries a machine-parsable header comment (0 Core SLOC cost, queryable via `rg '// Ref:'`):
   ```rust
   // Ref: <Engine/Author (Year, Repo/Path or Paper)> — <Specific mechanism>
   ```
3. **One Clean Vertical Slice per PR**: Ship small, live-witnessed, 2-family blind-reviewed PRs with dual-ISA (`x86_64` + `aarch64`) parity and green CI.

## Delivery rules and dependencies

[ROADMAP.md](../../ROADMAP.md) orders work by blocked Python workloads and safety dependencies. Slice numbers identify mechanisms, not a global queue. Before starting, check local and compute-host worktrees and prior PRs for reusable work. Preserve unmerged edits. Prepare independent slices in parallel, then recheck the base, run the [gates](../../AGENTS.md) and land serially by PR.

- **State of the art from day one.** Name the strongest applicable production design, its invariants and a workload that can falsify the choice. Compare maintained libraries and existing repository paths first. Record the specific gap and measurements before building a replacement. A small slice may narrow the delivery boundary, not substitute a toy algorithm, a benchmark-specific subset or a lower performance ceiling.
- **Simplify without losing speed.** Remove redundant representations, checks and ownership paths only after proving equivalent safety and measuring the [fast and slow cases](../development/benchmarking.md#coverage-and-speed-floor). Do not trade throughput, latency, observability or correctness for line count.
- **If the production design will not fit**, stop before lowering the design standard or changing the cap. Show measured Core SLOC, retired code, remaining shortfall, library alternatives, paired performance and the smallest justified increase. Obtain independent, blind, cross-family and multi-size agent reviews of the full alternatives under the [charter](../../.agentic-review.md). Bring the evidence and disagreements to the maintainer for a decision. The [base guard](../../tools/repo_guard.py) currently vetoes a ceiling increase even with `trusted-bench-governance`. Changing that rule would itself require a separately authorized governance change before any budget PR; review alone grants no waiver.

- [x] **Slice 0 / W1 Foundation (Landed on `main`)**: Bench catalog fix, Slice 0 diet, `W1-B` direct-reg dual-ISA + branch fusion + `GHSA-grwg-pjfq-cww7` guard, `W1-C` V8 Maglev `BytecodeAnalysis` + `LoopInfo` pinning, `W1-A` flat-CFG single-enode GVN/LICM + O(N) CFG cleanup, forced-deopt stress gate, and pinned Foundry CI.
- [ ] **W1.5**: Complete `Yikai-Liao/asmkit` (`cdf4511` already in `Cargo.toml`) upstream patch & `// Ref:` rule in [`AGENTS.md`](../../AGENTS.md).
- [ ] **Converged Closed-Loop Slices (`S0`, `S1`, `S2a` landed through `47caec0`; `S2b`–`S15` active)**: Mechanisms and their safety contracts live in [`closed-loop-architecture.md`](closed-loop-architecture.md#single-mechanism-vertical-slice-pr-plan).
- [ ] **Wave 3 (`W3-a`–`W3-g`), gated by dependencies**: V8 `JSDispatchTable` RW data-table PICs, speculative inlining, Stadler PEA / Julia `Compiler.EscapeAnalysis` SROA, Morphic RC elision, `cranelift-isle` addressing-mode ISel, and sealed multi-unit W^X slabs & bulk `.eh_frame`.
