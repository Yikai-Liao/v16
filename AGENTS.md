# Working on V16

2027 academic+industrial reference JIT making real-world Python 3.12–3.15+ / 3.15t (`arm64`, `x86_64`) fast; ABI/wheel compatible, anti-AI-slop stronghold. `CLAUDE.md` symlinks here.

## Architectural Sovereignty

- Reject LLVM family outright (cold-start latency unacceptable).
- No monolithic JIT lock-in boxing in IR, ICs, speculative guards, or deopt.
- Reuse sub-JIT building blocks (assemblers, disassemblers, regalloc, W^X pools, unwind, EBR, SIMD) while owning Python-first IR, patchable ICs, SROA, RC, and deopt.

## Iron Laws

- Zero ornamental code: every pass, op, hook, or module needs a live Python witness.
- Real-world truth over micro-toys: credit native execution only via per-function `v16.inspect(fn)` (`native_ok_returns > 0`, `stock_fallbacks == 0`, `deopt_exits == 0`); zero silent fallbacks.
- General passes only; no magic ceilings, peepholes, or name heuristics.
- Buy-before-build: reuse proven crates unless a flamegraph justifies custom code; judge by paired speedup vs Core SLOC (`tools/repo_guard.py --sloc`).
- Follow [docs/design/engine.md](docs/design/engine.md) for Rust crate boundaries, `pyo3`/C11-island isolation, and naming (no `v16_` macro prefixes; one `py3XX.c` per CPython minor version).
- Never edit `policy.toml`, `bench/**`, `tests/**`, `tools/**`, or `.github/**` in opt PRs. Refactors set `ratchet_mode="refactor"` + non-empty `phase` in `bench/ratchet.json`; never skip benchmarks.
- Small vertical slices, 64-bit only: ship live-witness slices per commit (no big-bang dumps); 64-bit targets only.
- Overlapping review & CI ratchet: 2+ cross-family, multi-size, full-scope reviews per slice; every bug adds test + CI class detector.

## Local Gates

Use `CC=clang CXX=clang++` on Linux (GCC 14 hits `-Wnarrowing`).

```sh
.venv/bin/python tools/repo_guard.py
cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace
CC=clang CXX=clang++ cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j && ctest --test-dir build --output-on-failure
.venv/bin/python tests/test_anticheat.py
.venv/bin/python bench/tools/honest_leaderboard.py --quick --check-ratchet bench/ratchet.json
```

Single authority: link [docs/README.md](docs/README.md), never duplicate.

| Need | Read |
|---|---|
| Semantics, ABI, refcounts, deopt | [conformance/semantics.md](conformance/semantics.md) |
| Engine layout | [docs/design/engine.md](docs/design/engine.md) |
| Review rubric | [.agentic-review.md](.agentic-review.md) |
