# Roadmap

**First priority: raise the speed floor of ordinary and complex Python programs without lowering the ceiling.** A faster scalar kernel does not compensate for a slow application. Count the code users actually run, including cold calls, mixed types, unsupported paths and time spent back in CPython.

This roadmap owns priorities and dependencies. See [semantics](conformance/semantics.md), [current engine](docs/design/engine.md), [rejected designs](docs/design/decisions.md) and the [closed-loop mechanism plan](docs/todo/closed-loop-architecture.md#single-mechanism-vertical-slice-pr-plan) for the contracts behind each slice.

## Landed

1. **Anti-cheat & governance gates.** Offline `tools/repo_guard.py`, mutation/planted-bug checks, honest 3-tier attribution (`bench/tools/honest_leaderboard.py`), dual-ISA fuzz/stdlib/forced-deopt CI, and pinned Foundry paired benchmarks.
2. **Pure-Rust + C11 island foundation.** 5-crate Rust workspace (`v16-{macros,ir,codegen,codepool,py}`) behind `c_island/py315.c`, Turboshaft SSA reducer, Maglev lifter, direct-reg dual-ISA (`arm64`/`x86_64`) codegen, declarative 31-op `math` closure, scalar tuple construction and return (arity `>= 2`), `O(log N)` `SymTable` (`S2a`), and 1:1 `compile_fuel` recovery (`S1`).

## Parallel work, ordered by dependencies

| Start | Work and exit evidence | Unlocks |
|---|---|---|
| Now: compatibility | Yield to foreign frame evaluators, tracing, profiling and monitoring on cold and cached entries. Show frame visibility, exception parity and native recovery after removal, including a real TorchDynamo run on supported wheels. | Required for wider admission and for every new entry or re-entry path. |
| Now: coverage | Rank missed hot functions by stock time and shared blocker. Prepare pure prefixes with exceptional branches and no exception table. Land after the entry guard. Restart only if the prefix produced no visible event and each dependency is proven stable from its first read in the original execution through the end of replay. A poll can change globals even in a read-only loop. Require sealed continuation where replay is unsafe and before admitting exception handlers. Require an independent Python workload, a fast native path and a cold path with correct effects and traceback. Reject repeat deopt slowdowns. | More useful work before object support; never replay observable effects. |
| Now: compiler and runtime | In parallel, seal optimized graphs (`S2b`), simplify the PyO3 boundary (`S3`), protect publication and reclamation (`S5`), and converge guard lowering and the return ABI (`S6`–`S7`). Improve attribution (`S2c`, `S4`) alongside these, not as a prerequisite for unrelated wins. | Verified exit state and safe entry lifetimes on both ABIs. |
| After verified exits, entry lifetime and ABI foundations | Establish `FrameState` (`S8`), linear object ownership (`S9`) and safe poll continuation (`S10`). Start guarded calls, closures, attribute caches, containers, comprehensions and buffer loops as their specific guards, alias checks and cleanup become available. | Mixed object/scalar applications. Require mutation, invalidation, exception and identity witnesses, not only the successful path. |
| As data warrants | Adaptive recovery and tiering (`S11`–`S12`), OSR, feedback and register allocation (`S13`–`S15`), inlining, SROA and SIMD. | Recover long loops, polymorphic calls and short-call latency without delaying independent coverage work until all tiers ship. |

Before merging coverage expansions, require [`audit_conformance.py`](bench/tools/audit_conformance.py), paired speedups and the [coverage and performance evidence](docs/development/benchmarking.md#coverage-and-speed-floor). Recheck after landing. Reorder by remaining end-to-end cost, not the number of opcodes implemented. Use separate worktrees and focused PRs; integrate one green, independently reviewed candidate at a time against current `main`.

## Not planned

- Alternative interpreters or C-ABI forks that break wheels.
- Runtime LLVM or a separate baseline interpreter tier.
