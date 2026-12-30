# Mid-End SSA IR, Fused Optimizers & SROA / Escape Analysis

## 1. Current V16 Status & Gaps

| Component | Current Code | Concrete Gap / Lagging Design |
|---|---|---|
| SSA IR optimization | `crates/v16-ir/src/lib.rs` | Zero mid-end optimization passes on `main` (duplicate `Constant`s, redundant loop guards, dead block params, and jump trampolines pass straight to `v16-codegen`). W1-A is currently in blind re-review. |
| Arena & entity collections | `crates/v16-ir/src/graph.rs`, `crates/v16-ir/src/verify.rs` | `Cargo.toml` already includes `cranelift-entity 0.139`, yet `graph.rs` allocates per-block/edge `Vec<ValueId>`/`Vec<InstId>` instead of `EntityList`/`ListPool`, and `verify.rs` uses `BTreeSet`/`BTreeMap` + linear `idom` walks instead of `SecondaryMap`/`EntitySet` + Euler `(tin, tout)` O(1) dominance checks. |
| Duplicate verification | `crates/v16-py/src/lifter.rs`, `crates/v16-codegen/src/lib.rs` | `verify_graph()` runs twice on the same IR (once at end of lifting, again at entry to codegen). |
| SROA / Escape Analysis | `crates/v16-ir/src/op.rs` | No virtual/object allocation nodes, no partial escape analysis; `BuildTuple` only handles arity 2. |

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

- [ ] **W1-A (In Blind Re-Review)**: Land fused dom-preorder GVN/LICM/const-fold reducer + O(N) iterative CFG cleanup (`stria::FlatMap`, `SecondaryMap`, `EntitySet`, iterative `compute_idom`, irreducible `natural_loop` rejection, trampoline-cycle test), wire into `crates/v16-py/src/dispatch.rs`, measure paired speedup, and calibrate `max_core_sloc` only after review confirms justification.
- [ ] **W2-0c**: Upgrade `PrimGraph` storage to `cranelift-entity`'s `EntityList`/`ListPool`, add Euler `(tin, tout)` O(1) dominance queries in `crates/v16-ir/src/verify.rs`, and eliminate redundant double `verify_graph()` calls in release builds.
- [ ] **W3-a**: Implement CFG-level Partial Escape Analysis + Allocation Sinking (Stadler PEA + Julia SSA lattice) over `FrameState` side-exits to eliminate temporary tuples/slices/instances inside hot loops.
