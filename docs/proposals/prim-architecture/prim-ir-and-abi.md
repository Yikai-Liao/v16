# PrimIR and ABI contract

Single authorities live in code:

- 32 ops: [`ops.def`](../../../cpp/include/substrate/prim/ops.def)
- 16 `val_rep` tags: [`reps.def`](../../../cpp/include/substrate/prim/reps.def)
- IR types: [`ir.hpp`](../../../cpp/include/substrate/prim/ir.hpp)
- C11 ABI (`v16_step_cursor`): [`abi.hpp`](../../../cpp/include/substrate/abi.hpp)
- Runtime schema: `_v16._prim_schema()` (`v16.debug.prim_schema()`)

## Proof boundary (`leanker_v16_compute_prove`)

- Compute (`v16::prim`) runs IEEE-754 `f32`/`f64`, boxed `obj_ref`, and tagged erased `any_rep`.
- Proof (`leanker.Rat`) does not model IEEE-754 rounding, NaN, infinity, or signed zero on its own.
- Declarations enter via `add_decl_checked`. Guard elision requires admitted preconditions and an audited `ClaimSet`; graphs or passing witnesses grant none. Unproved paths keep guards and CPython fallback.
- `v16.debug.dry_run` emits op names under legacy key `flat_ssa` — insufficient alone for proof admission.

## Invariants

- Lowering validates op, rep, operands, arity, effects, and successors.
- SSA joins verify stack height and rep per edge; zero payloads stay distinct from unbound locals.
- Borrowed values keep explicit anchors; critical-section exit ends raw borrows.
- Source graphs stay immutable; projections keep exit bindings, event order, and recovery edges.
- Conformance uses live schemas and `ENABLED_PRIM_SLICES` in [`_registry.py`](../../../bench/python/suites/_registry.py); disabled slices get zero credit.
