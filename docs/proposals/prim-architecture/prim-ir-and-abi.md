# PrimIR and ABI contract

Single authorities live in code:

- 7 orthogonal PrimOps: [`op.rs`](../../../crates/v16-ir/src/op.rs) (`v16_macros::define_ops!`)
- Scalar `ValType` / `ValRep` tags (`i64`, `f64`, `bool`): [`rep.rs`](../../../crates/v16-ir/src/rep.rs)
- Multi-block SSA graph: [`graph.rs`](../../../crates/v16-ir/src/graph.rs)
- Verifier & reference oracle: [`verify.rs`](../../../crates/v16-ir/src/verify.rs), [`eval.rs`](../../../crates/v16-ir/src/eval.rs)
- C11 ABI (`V16AbiLayout`, `V16CanonicalOp`): [`v16_py_island.h`](../../../crates/v16-py/c_island/v16_py_island.h)
- Runtime schema: `v16._v16._prim_schema()` (`v16.debug.prim_schema()`)

## Invariants

- Every graph passes `verify_graph` before register allocation and dual-ISA (`x86_64`/`aarch64`) emission.
- Operators (`UnaryOp`, `BinaryOp`, `CmpPred`) stay orthogonal to `ValType` (no Cartesian `Op×Type` variants).
- Every `f64` math call checks domain guards before dispatch; `i64` ops overflow-deopt before observable writes.
- Emitted artifacts are decode-verified with zero invalid instructions and zero `nop`s.
- Conformance uses live schemas and `ENABLED_PRIM_SLICES` in [`_registry.py`](../../../bench/python/suites/_registry.py); disabled slices get zero credit.
