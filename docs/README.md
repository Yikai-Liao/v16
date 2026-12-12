# Documentation

Every fact has one owner. Other pages link to the owner instead of restating numbers or rules, so a change updates its owner and the code rather than a chain of pages.

## Start here

| Task | Read |
|---|---|
| Install and run V16 | [Getting started](guide/getting-started.md) |
| Check ABI, refcount, watcher, or deopt guarantees | [Runtime and compiler semantics](../conformance/semantics.md) |
| Change the current 0.x C++20 substrate or `_v16` compiler | [Engine reference](design/engine.md) and [`cpp/AGENTS.md`](../cpp/AGENTS.md) |
| Review the active compiler proposal, verification and exit semantics | [Unified `v16::prim` architecture](proposals/prim-architecture/README.md), [verification design](proposals/prim-architecture/semantic-verification.md) and [continuation example](proposals/prim-architecture/verification-and-benchmarks.md#13-continuation-acceptance) |
| Look up the superseded v2 plan and SWAR ABI bridge | [Architecture v2](design/architecture-v2.md) |
| Run paired commits or peer benchmarks | [Benchmarking protocol](development/benchmarking.md) |
| Review coroutine compatibility and ASGI recovery | [Async continuations](proposals/prim-architecture/async-continuations.md) and [executable example](proposals/prim-architecture/async-continuations.md#executable-example) |
| Contribute or open a PR | [Contributing](../CONTRIBUTING.md) and [review rubric](../.agentic-review.md) |
| Release or version V16 | [Versions and releases](../RELEASING.md) |
| Track unfinished work | [Roadmap](../ROADMAP.md) |

## Who owns what

| Fact | Owner | Update it when |
|---|---|---|
| CPython 3.15+ semantic equivalence, ABI, refcount, watcher, deopt, and dual-ISA contracts | [`conformance/semantics.md`](../conformance/semantics.md) | A runtime or compiler guarantee changes |
| Current 0.x two-layer architecture (`v16_substrate` vs `_v16`), IR stages, inline caches, Highway SIMD, and bedrock integration | [`docs/design/engine.md`](design/engine.md) | A current 0.x pipeline boundary, IR contract, or layer invariant changes |
| Historical v2 architecture and SWAR ABI bridge | [`docs/design/architecture-v2.md`](design/architecture-v2.md) | Correcting the historical record |
| Unified `v16::prim` 32-op SSA middle-end, `step_cursor` strip-commit deopt, first-principles naming & directory layout, zero-tax profiling/debugging, and compiler-wide verification proposal | [`docs/proposals/prim-architecture/`](proposals/prim-architecture/README.md) | A `v16::prim` primitive, ABI contract, naming/directory rule, or benchmark/verification gate in the next-generation proposal changes |
| C++20 coding, W^X, Highway stencil, and zero-`<Python.h>` rules | [`cpp/AGENTS.md`](../cpp/AGENTS.md) | A C++ layer rule or build/validation check changes |
| Public Python API, CLI, environment variables, and debugging workflow | [`docs/guide/getting-started.md`](guide/getting-started.md) | Public Python entry points or CLI flags change |
| Benchmark regimes, physical units, Foundry commands, and anti-hardcoding rules | [`docs/development/benchmarking.md`](development/benchmarking.md) | Benchmark suites, units, or measurement commands change |
| Mechanical boundaries, SPDX headers, and handwritten Core Engine SLOC scope | [`policy.toml`](../policy.toml) | A directory boundary or SLOC rule changes |
| Unfinished work and acceptance conditions | [`ROADMAP.md`](../ROADMAP.md) | Work starts, lands, or is rejected |
| Versioning and release checklist | [`RELEASING.md`](../RELEASING.md) | Versioning policy or release steps change |
