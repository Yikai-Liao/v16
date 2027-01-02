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
- Protocol closure over subsets: lower closed Python families via one declarative authority (`math` float algebra, all PEP-3118 numeric formats + `bytearray`/`bytes`, general tuple arity)—never cherry-pick benchmark-seen ops or encode `Format×Width` tags in `SigKey`/`ValType`.
- Invariants over snapshots; verified lifetimes: never specialize on unguarded warmup samples (`list[0]`, arg values); require provenance, watcher epochs, or per-access guards. Borrowed `PyObj` pointers must never cross safepoints, calls, or mutations (`3.15t`-safe).
- Buy-before-build: reuse crates unless flamegraph justifies custom code; judge by paired speedup vs Core SLOC (`tools/repo_guard.py --sloc`). Never raise `max_core_sloc` preemptively (only after global simplification + cross-family review proves necessity), and never line-golf or use `#[rustfmt::skip]` to game SLOC (`rustfmt.toml` + `cargo fmt --check` enforced).
- SLOC council protocol: `max_core_sloc` and `max_stdlib_sloc` are anti-bloat ratchets, never performance ceilings or line-golf incentives. Raising either requires a pure-governance `trusted-bench-governance` PR (zero `crates/`/`python/`/`.cargo/`/`bench/**` edits outside `bench/ratchet.json`) with a `sloc_council` record in `bench/ratchet.json` (`ceiling`, `from`, `to`, `verdict: "approved"`, `rationale`, `evidence`, and `reviewers` spanning `>= 2` distinct model families, each with explicit `verdict: "approved"`, `family`, and `model`/`id`); `max_unsafe_*`, `max_bare_*`, and `max_except_*` remain strictly non-increasing.
- Follow [docs/design/engine.md](docs/design/engine.md) for Rust crate boundaries, `pyo3`/C11-island isolation, and naming (no `v16_` macro prefixes; one `py3XX.c` per CPython minor version).
- PR-only workflow: never commit or push directly to `main`; every change lands via a feature branch + GitHub PR with green PR CI.
- Never edit `policy.toml`, `bench/**`, `tests/**`, `tools/**`, or `.github/**` in opt PRs. Refactors set `ratchet_mode="refactor"` + non-empty `phase` in `bench/ratchet.json`; never skip benchmarks.
- Small vertical slices, 64-bit only: ship live-witness slices per commit (no big-bang dumps); 64-bit targets only.
- Overlapping review & CI ratchet: 2+ cross-family, multi-size, full-scope reviews per slice; every bug adds test + CI class detector.
- Concise test names (CI-enforced by `tools/repo_guard.py`): Rust `#[test] fn` `<= 40` chars, Python `def test_*` `<= 44` chars (`<subject>_<behavior>`). Put shared context in `mod` / `class Test*` and details in docstrings; never chain `_and_..._and_` sentences or process tags (`adversarial_catches_*`, `review*_p*`, `addendum*_bug*`).

## Local Gates

```sh
uv run python tools/gate.py                  # quick lane: lock, repo_guard, fmt, clippy, cargo test, sync, live witness suites
uv run python tools/gate.py --lane pr        # full PR parity: quick + governance/runtime planted-bug checks + anticheat + fuzzer + stdlib + leaderboard
uv run python tools/gate.py --lane wheel     # isolated wheel build + clean-venv install verification (env -u PYTHONPATH)
uv run python tools/land_queue.py            # single-writer batch=1 serial rebase + base-authority diff guard + PR/wheel gates
```

Single authority: link [docs/README.md](docs/README.md), never duplicate.

| Need | Read |
|---|---|
| Semantics, ABI, refcounts, deopt | [conformance/semantics.md](conformance/semantics.md) |
| Engine layout | [docs/design/engine.md](docs/design/engine.md) |
| Review rubric | [.agentic-review.md](.agentic-review.md) |
