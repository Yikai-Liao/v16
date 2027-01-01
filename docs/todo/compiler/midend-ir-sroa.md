# Mid-End SSA IR, Fused Optimizers & SROA / Escape Analysis

## 1. Baseline V16 Status & Remaining Gaps (`79881de`)

| Component | Current Code | Status & Remaining Gap |
|---|---|---|
| SSA IR optimization | `crates/v16-ir/src/opt.rs`, `crates/v16-py/src/dispatch.rs:512` | **Landed in `W1-A`**: fused dom-preorder GVN/LICM/const-fold reducer + O(N) iterative CFG cleanup wired into `dispatch.rs` (`optimize_graph`). **Open (`S6a`)**: retire `prefix_bb` via inline `PrimOp::Guard`. |
| Arena & entity collections | `crates/v16-ir/src/graph.rs`, `crates/v16-ir/src/verify.rs` | `W1-A` adopted `stria::FlatMap`, `SecondaryMap`, and `EntitySet` in optimizer/dominance; `graph.rs` still stores per-block/edge `Vec`s (`EntityList`/`ListPool` & Euler `(tin, tout)` compaction deferred post-`S15`). |
| Duplicate verification | `crates/v16-py/src/lifter.rs`, `crates/v16-codegen/src/lib.rs` | **Open (`S2b`)**: `verify_graph()` still runs twice on the same IR (end of lifting and entry to codegen). |
| SROA / Escape Analysis | `crates/v16-ir/src/op.rs`, `crates/v16-py/src/lifter.rs:1023-1040` | General scalar `BuildTuple(n >= 2)` → `Terminator::ReturnTuple` is already landed (`dispatch.rs:1026-1072`). **Open**: general object-tuple returns (`S9b`) and virtual/heap object allocation nodes + partial escape analysis (`W3-a`). |

## 2. Verified 2024–2026 SOTA Targets & Red-Team Corrections

1. **V8 Turboshaft Flat-CFG Stacked Reducers + Single-Enode GVN/LICM**:
   - **2025 Industry Verdict Against Sea-of-Nodes**: V8 *"Land ahoy: leaving the Sea of Nodes"* (Mar 2025) proved SoN causes ~3× avg / up to 7× L1 d-cache misses and +5% compile time on dynamic languages where deopt/effect chains pin floating nodes anyway. Flat CFG + block parameters (`PrimGraph`) + composable single-pass reducers roughly halved compile time.
   - **2026 Red-Team Correction on Cranelift `aegraph`**: Fallin's Apr 2026 retrospective (`cfallin.org`) noted Cranelift's aegraph is sea-of-nodes-first and multi-enode union e-classes may not pull their weight under directional rewrite rules.
   - **Locked Choice**: Keep **flat-CFG stacked single-pass reducers** + **downhill algebraic/const folding** + **dom-preorder scoped `stria::FlatMap` GVN** + **`loop_stack` LICM** (requiring preheader dominance and irreducible-loop rejection in `verify.rs::natural_loop`) + **O(N) worklist CFG cleanup/DCE**. **Drop** multi-enode union e-classes, full cyclic `egg`/`egglog`, and RVSDG (double-translation tax for Python exceptions/OSR/regalloc).
2. **SROA / Escape Analysis (Post-`ValType::Obj`)**:
   - **Stadler Partial Escape Analysis (PEA, CGO 2014 / GraalPy / OpenJDK C2 discussions)** remains undefeated through 2026 for virtualizing `tuple`/`list`/instance allocations in registers and materializing (`force`) them only on escape/side-exit edges via `FrameState`.
   - **Red-team correction**: V8 Turboshaft's `late-escape-analysis-reducer.h` is **NOT** partial escape analysis (it is a cheap non-partial full-EA cleanup for strictly non-escaping allocations).
   - **Flat-CFG SSA Fit**: Evaluate **Julia `Compiler.EscapeAnalysis`** (backward dataflow lattice directly over flat SSA IR, field-sensitive & alias-aware) alongside Stadler PEA when implementing Wave 3 SROA.

## 3. Open-Source References (`// Ref:`)

- `v8/v8`: `src/compiler/turboshaft/value-numbering-reducer.h`, `src/compiler/turboshaft/late-escape-analysis-reducer.h` (blog *"Land ahoy: leaving the Sea of Nodes"*, Mar 2025)
- `bytecodealliance/wasmtime`: `cranelift/codegen/src/egraph/elaborate.rs`, `cranelift/codegen/src/scoped_hash_map.rs` (single-enode dom-preorder GVN + `loop_stack` LICM pattern only)
- Stadler et al. (CGO 2014), *"Partial Escape Analysis and Scalar Replacement for Java"*; `JuliaLang/julia` `Compiler/src/ssair/EscapeAnalysis.jl`

## 4. Concrete TODO Slices

- [x] **W1-A (Landed on `main`)**: Land fused dom-preorder GVN/LICM/const-fold reducer + O(N) iterative CFG cleanup (`stria::FlatMap`, `SecondaryMap`, `EntitySet`, iterative `compute_idom`, irreducible `natural_loop` rejection, trampoline-cycle test), wire into `crates/v16-py/src/dispatch.rs`, measure paired speedup, and calibrate `max_core_sloc` only after review confirms justification.
- [ ] **S2b / S6a**: Land post-`optimize_graph` `VerifiedGraph` seal (`S2b`) and retire `prefix_bb` via inline `PrimOp::Guard` (`S6a`) per [`closed-loop-architecture.md`](../closed-loop-architecture.md#single-mechanism-vertical-slice-pr-plan); defer `EntityList`/`ListPool` & Euler `(tin, tout)` compaction to post-`S15` profiling.
- [ ] **W3-a (requires sealed side exits and object ownership)**: Implement CFG-level Partial Escape Analysis + Allocation Sinking (Stadler PEA + Julia SSA lattice) over `FrameState` side-exits to eliminate temporary tuples/slices/instances inside hot loops.
