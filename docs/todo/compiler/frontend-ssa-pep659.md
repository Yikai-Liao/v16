# Frontend, Bytecode-to-SSA & PEP 659 Feedback

## 1. Current V16 Status & Gaps

| Component | Current Code | Concrete Gap / Lagging Design |
|---|---|---|
| Bytecode lifting | `crates/v16-py/src/lifter.rs` | BFS worklist cloning `(pc, FrameShape)` without liveness pruning cloned nested loops 3× (`awfy_mandelbrot`: 176 PrimIR nodes, 9 `SafepointPoll`s, 42 spills). Being upgraded in W1-C to Maglev `BytecodeAnalysis` + `LoopInfo`. |
| Guard emission | `crates/v16-py/src/lifter.rs` | `emit_guard()` splits every guard into 2 extra CFG blocks (`cont_bb` + `deopt_bb` + `BranchIf`). One `coerce_exact_f64` emits 4 extra blocks, shattering straight-line blocks and fragmenting GVN/LICM/RA. |
| Deopt model | `crates/v16-py/src/lifter.rs`, `crates/v16-py/src/dispatch.rs` | Whole-function `PC=0` restart (`Terminator::Deopt { reason: 1 }` with zero live-frame snapshot). Blocks compiling any function with observable heap mutations, user calls, or exceptions (`conformance/semantics.md`). |
| PEP 659 IC feedback | `crates/v16-py/c_island/py315.c` | `base_opcode()` calls `_PyOpcode_Deopt[raw]` and `inline_cache_units()` skips every `CACHE` slot blind — discarding 100% of CPython 3.12–3.15 runtime type/attr/method feedback. |
| Type & op coverage | `crates/v16-ir/src/rep.rs`, `crates/v16-ir/src/op.rs` | Scalar-only (`I64`, `F64`, `Bool`), 7 `PrimOp`s; rejects `co_exceptiontable` (blocking 18/54 leaderboard cases, 13 of which are PEP 709 inlined comprehensions with zero `try/except`). |

## 2. Verified 2024–2026 SOTA Targets

1. **V8 Maglev `BytecodeAnalysis` + `LoopInfo` → Single-Pass Forward SSA** *(beats raw Braun et al., CC 2013 on structured bytecode)*:
   - Single backward sweep + `LoopInfo.assignments` bitset (dynamic `Vec<u64>` / `cranelift-bitset`, zero 64-local cap, checked `MAX_LIVENESS_BYTES` DoS budget) + reverse-CFG delta worklist for nested backedges.
   - Pin loop-invariant live locals (`!lp.is_assigned(i)`) at single-entry loop headers to avoid unnecessary loop block params.
   - Red-team condition: strictly reject irreducible multi-entry loops (or switch to TPDE's Wei 2007 + Kohn 2018 loop-forest if irreducible bytecode ever matters).
2. **Inline `Guard` Ops + `FrameState` Side-Exits** *(V8 Maglev `Check*` + ZJIT `hir.rs`/`state.rs`)*:
   - Represent guards as inline `MayDeopt` ops inside straight-line basic blocks; lower cold exit stubs out-of-line in codegen with compact PC-indexed `StackMap` / `FrameState` descriptors (`bc_offset`, live locals, stack slots) to reconstruct CPython frames mid-function.
   - Note red-team attribution fix: `CompactInterpreterFrameState` is **V8 Maglev** (`maglev-ir.h`); **ZJIT** uses `FrameState` + side exits + `PatchPoint` (`zjit/src/{hir,state}.rs`, VMIL '26, `arXiv:2609.01502`).
3. **PEP 659 Feedback Ingestion (3.15t-Safe `co_tlbc` Path)**:
   - **Critical 3.15t red-team catch**: under `Py_GIL_DISABLED`, CPython 3.14–3.15 specializes **thread-local bytecode copies (`co_tlbc`, via `_PyCode_GetTLBCFast`)**, NOT shared `co_code_adaptive`! Reading `co_code_adaptive` misses thread-local specializations, and multi-word `CACHE` entries (`tp_version_tag` + offset) can tear under concurrent writes.
   - **Design**: Inside `crates/v16-py/c_island/py315.c` only (keeping zero `pycore_*` leakage into Rust), read the calling thread's own `co_tlbc` atomically and treat every `CACHE` value strictly as a **guarded prior** (never an unchecked type assumption).
   - Do **not** copy CPython 3.15's Tier-2 trace-only copy-and-patch backend (stuck around 1.07–1.12× geomean and frozen/removed from trunk in 2026); keep V16's whole-method SSA CFG + ZJIT-style `hir_type` lattice.

## 3. Open-Source References (`// Ref:`)

- `v8/v8`: `src/compiler/bytecode-analysis.{h,cc}`, `src/maglev/maglev-graph-builder.{h,cc}`, `src/maglev/maglev-ir.h`
- `ruby/ruby`: `zjit/src/hir.rs`, `zjit/src/hir_type.rs`, `zjit/src/profile.rs`, `zjit/src/state.rs` (`arXiv:2609.01502`, Sep 2026)
- `python/cpython` (3.14/3.15): `Python/specialize.c`, `Python/optimizer.c`, `Python/optimizer_symbols.c` (`_PyCode_GetTLBCFast`)

## 4. Concrete TODO Slices

- [ ] **W1-C (In Blind Re-Review)**: Land Maglev `BytecodeAnalysis` + reverse-CFG delta worklist + `LoopInfo.assignments` dominance pinning + constant-step `range` + checked `MAX_LIVENESS_BYTES` budget (`crates/v16-py/src/lifter.rs`).
- [ ] **W2-0a**: Replace block-splitting `emit_guard()` with inline `Guard` PrimOp + out-of-line cold exit lowering.
- [ ] **W2-0b**: Add `ValType::Obj`, `FrameState`/`Cutpoint` bytecode-offset resume descriptors, and C11 runtime helper table (unlocking heap writes, containers, and 13/18 PEP 709 inlined comprehensions).
- [ ] **W2-2a**: Expose atomic thread-local `co_tlbc` + PEP 659 `CACHE` hints from `crates/v16-py/c_island/py315.c` to feed guarded `LOAD_ATTR`/`BINARY_OP`/`CALL` specialization.
