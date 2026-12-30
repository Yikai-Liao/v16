# Roadmap

Contracts live in [`conformance/semantics.md`](conformance/semantics.md); current layout in [`docs/design/engine.md`](docs/design/engine.md).

## Active

1. **Step 1 — Anti-cheat gates.** Offline `tools/repo_guard.py`, honest 3-tier attribution (`bench/tools/honest_leaderboard.py`), engine honesty fixes, and pruned single-authority docs.
2. **Rust + C11 island migration.** Move core compiler/IR/runtime infrastructure to Rust + `fearless_simd` + `stria` behind the minimal C11 `Py_BUILD_CORE` island, preserving stock CPython 3.15+/3.15t ABI and wheels.
3. **Real-world vertical slices.** Expand verified PrimIR lowering and native coverage across `CALL`, `LOAD_ATTR`, `SUBSCR`, SIMD kernels, and 3.15t — gated by `ENABLED_PRIM_SLICES`, `bench/tools/audit_conformance.py`, and paired speedups.

## Not planned

- Alternative interpreters or C-ABI forks that break wheels.
- Runtime LLVM or a separate baseline interpreter tier.
