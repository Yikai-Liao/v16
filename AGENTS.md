# Working on V16

Compact JIT for stock CPython 3.15+/3.15t (`arm64`, `x86_64`), 100% ABI and wheel compatible; preparing Rust + C11 island migration after Step 1 gates. `CLAUDE.md` symlinks here.

## Commands

Use `CC=clang CXX=clang++` on Linux (GCC 14 hits `-Wnarrowing`).

```sh
.venv/bin/python tools/repo_guard.py
CC=clang CXX=clang++ cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j && ctest --test-dir build --output-on-failure
.venv/bin/python tests/test_anticheat.py
.venv/bin/python bench/tools/honest_leaderboard.py --quick
```

## Rules

- General passes over special cases; judge by paired speedup vs Core SLOC (`tools/repo_guard.py --sloc`).
- Credit native execution only from per-function `v16.inspect(fn)`; zero silent fallbacks.
- Never edit `policy.toml`, `bench/**`, or `.github/**` in optimization PRs.
- Single authority: link owners in [docs/README.md](docs/README.md), never duplicate.

| Need | Read |
|---|---|
| Semantics, ABI, refcounts, deopt | [conformance/semantics.md](conformance/semantics.md) |
| Engine layout | [docs/design/engine.md](docs/design/engine.md) |
| Review rubric | [.agentic-review.md](.agentic-review.md) |
