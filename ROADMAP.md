# Roadmap

Contracts live in [`conformance/semantics.md`](conformance/semantics.md); current layout in [`docs/design/engine.md`](docs/design/engine.md); rejected designs and pinned pitfalls in [`docs/design/decisions.md`](docs/design/decisions.md); detailed vertical-slice execution order in [`docs/todo/closed-loop-architecture.md`](docs/todo/closed-loop-architecture.md).

## Landed

1. **Anti-cheat & governance gates.** Offline `tools/repo_guard.py`, mutation/planted-bug checks, honest 3-tier attribution (`bench/tools/honest_leaderboard.py`), dual-ISA fuzz/stdlib/forced-deopt CI, and pinned Foundry paired benchmarks.
2. **Pure-Rust + C11 island foundation.** 5-crate Rust workspace (`v16-{macros,ir,codegen,codepool,py}`) behind `c_island/py315.c`, Turboshaft SSA reducer, Maglev lifter, direct-reg dual-ISA (`arm64`/`x86_64`) codegen, declarative 31-op `math` closure, scalar tuple construction and return (arity `>= 2`), `O(log N)` `SymTable` (`S2a`), and 1:1 `compile_fuel` recovery (`S1`).

## Active

1. **M2 closed-loop & 3.15t convergence (`S2b`–`S15`).** Zero-NIH `pyo3 0.30.1` diet (`S3`), 3.15t lock-free dispatch + `seize 0.5.1` SMR (`S5`), inline `PrimOp::Guard` + `JitOutcome` ABI (`S6`–`S7`), compiler-sealed `FrameState` resume (`S8`), linear `ValType::Obj` ownership + closures/object tuples (`S9`), adaptive widening (`S10`–`S12`), and stock-wheel PEP 669 OSR + `Fastalloc` (`S13`–`S15`).
2. **M3/W3 real-world coverage expansion.** Non-patching RW `DataIC` (`LOAD_ATTR`/`STORE_ATTR`/`CALL`), speculative inlining, closed PEP-3118 numeric/container SIMD lowering, and escape analysis / SROA — gated by `bench/tools/audit_conformance.py` and paired speedups.

## Not planned

- Alternative interpreters or C-ABI forks that break wheels.
- Runtime LLVM or a separate baseline interpreter tier.
