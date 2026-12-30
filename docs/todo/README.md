# V16 SOTA Roadmap & Engineering TODO Ledger

> Master index of V16's verified 2024–2026 SOTA architecture targets, current-state gap audit, red-team pitfalls, open-source references, and vertical-slice execution order.
> Every item here was cross-verified by 3 `Gemini Helium (XHigh)` research audits, 2 independent adversarial `Gemini Helium (XHigh)` red-team verifiers, and 4 cross-family observability reviews (`gpt-6.2-sol`, `gpt-6.3-astra`, `gemini-4-neon-xhigh`, `gemini-4-carbon-high`).

## Hierarchical Index

| Domain | Document | Core Focus |
|---|---|---|
| **Compiler** | [`compiler/frontend-ssa-pep659.md`](compiler/frontend-ssa-pep659.md) | V8 Maglev `BytecodeAnalysis` + `LoopInfo`, PEP 659 `co_tlbc` feedback, inline `Guard`, `FrameState`/Cutpoint |
| **Compiler** | [`compiler/midend-ir-sroa.md`](compiler/midend-ir-sroa.md) | V8 Turboshaft flat-CFG stacked reducers + single-enode GVN/LICM, Stadler PEA & Julia EA, `cranelift-entity` |
| **Compiler** | [`compiler/backend-codegen-deopt.md`](compiler/backend-codegen-deopt.md) | Dual-ISA direct emission, `regalloc2` `Fastalloc`+`Ion`+`GHSA-grwg-pjfq-cww7`, TPDE baseline, OSR, `cranelift-isle`, W^X slab & `.eh_frame` |
| **Runtime** | [`runtime/free-threading-315t.md`](runtime/free-threading-315t.md) | Zero-new-crate TLS `stria::EpochCache` + per-fn epoch + `PyUnstable_Code_GetExtra` + CPython QSBR + single-flight |
| **Runtime** | [`runtime/dispatch-ic-inlining.md`](runtime/dispatch-ic-inlining.md) | V8 `JSDispatchTable` RW data-table PICs (W^X-safe, zero code patching), speculative inlining, `ZJIT invariants.rs`, `small_ints` |
| **Runtime** | [`runtime/refcount-borrows.md`](runtime/refcount-borrows.md) | OOPSLA 2026 Morphic borrow+lifetime inference, CPython 3.15 `LOAD_FAST_BORROW`, offline `JITAtlas` CI verifier |
| **Runtime** | [`runtime/tierup-adaptive.md`](runtime/tierup-adaptive.md) | V8 `TieringManager` bytecode-size-scaled budget + IC-stability gate + ZJIT decoupled thresholds + `warmup=` 3-PR hard removal |
| **Tooling** | [`tooling/observability-workbench.md`](tooling/observability-workbench.md) | Run-Once lossless bundle + offline `v16 query`, 2-pass `v16 coverage`, 3-way `v16 triage`, `SymTable` PMU export, `bisect` fixes |
| **Tooling** | [`tooling/dependencies-and-forks.md`](tooling/dependencies-and-forks.md) | Full Rust crate verdict table, `Yikai-Liao/asmkit` fork bug list & upstream PR plan, open-source reference map |

## Standing Governance Conventions

1. **No Lagging Implementations**: Never settle for textbook/outdated algorithms merely to shave a few Core SLOC. Hold `max_core_sloc` honest via global simplification first; adjust only *after* cross-family review + paired speedup proves necessity (see [`AGENTS.md`](../../AGENTS.md)).
2. **Algorithm Provenance Comments (`// Ref:`)**: Every paper or open-source engine mechanism implemented in Rust or C11 carries a machine-parsable header comment (0 Core SLOC cost, queryable via `rg '// Ref:'`):
   ```rust
   // Ref: <Engine/Author (Year, Repo/Path or Paper)> — <Specific mechanism>
   ```
3. **One Clean Vertical Slice per PR**: Ship small, live-witnessed, 2-family blind-reviewed PRs with dual-ISA (`x86_64` + `aarch64`) parity and green CI.

## Phased Execution Order (S0 → W3)

- [ ] **S0 (In Flight)**: Land bench catalog `library_paths` fix (PR #119) → land Slice 0 diet + stop-loss (PR #118, `-287` Core SLOC, receiver auto-unhook, `co_exceptiontable` gate, lazy disasm).
- [ ] **W1 (In Blind Re-Review)**: Land `W1-B` (dual-ISA direct reg + branch fusion + `GHSA-grwg-pjfq-cww7` guard), `W1-C` (V8 Maglev `BytecodeAnalysis` + `LoopInfo` pinning + checked budget), `W1-A` (Turboshaft flat-CFG single-enode GVN/LICM + O(N) CFG cleanup); wire optimizer into `crates/v16-py/src/dispatch.rs` and measure paired speedup.
- [ ] **W1.5**: Fork & fix `asmkit-rs 0.9.0` → `Yikai-Liao/asmkit`, add 102-pattern exhaustive AArch64 immediate oracle upstream, delete `crates/v16-codegen/src/a64.rs` workaround shims, and add `// Ref:` rule to [`AGENTS.md`](../../AGENTS.md).
- [ ] **W1-D**: Land 4-family observability workbench (Run-Once Bundle + `v16 query` + `v16 triage` + `SymTable` wiring + cold `observe.rs` split), `dispatch.rs` diet, adaptive V8 `TieringManager` + ZJIT tier-up, and 3-PR `[bench-isolation]` hard removal of `warmup=`.
- [ ] **W2-0**: Inline `Guard` ops (stop CFG block splitting) + compact PC-indexed `StackMap`/`FrameState` side-exits + `ValType::Obj` + C11 runtime helper table (unlocking heap writes & 13/18 PEP 709 inlined comprehensions).
- [ ] **W2-1**: 3.15t lock-free hot path (TLS `stria::EpochCache`/C11 `_Thread_local` + per-fn epoch + `PyUnstable_Code_GetExtra` + CPython QSBR delayed retirement + single atomic `monitoring_active` + per-thread counters).
- [ ] **W2-2**: PEP 659 `co_tlbc` feedback ingestion + loop OSR (V8 `dc8880d4cbe0` in-loop invalidation rule) + `regalloc2::Algorithm::Fastalloc` Tier-1 gate.
- [ ] **W3**: V8 `JSDispatchTable` RW data-table PICs + speculative inlining + Stadler PEA / Julia `Compiler.EscapeAnalysis` SROA + OOPSLA 2026 Morphic borrow/RC elision + `cranelift-isle` addressing-mode ISel + sealed W^X slab & bulk `.eh_frame`.
