# V16 Agent Instructions

`CLAUDE.md` is a symlink to this file; edit `AGENTS.md` directly.

## Overview

`v16` is a C++20 + Google Highway + `dct8::lexical_arena` + `unipar` native JIT compiler for stock CPython 3.15+ (`arm64` & `x86_64` native execution + 4-ISA cross-verification), preserving 100% CPython ABI and C-extension wheel compatibility.

## Non-Negotiable Architectural & Anti-Cheat Invariants

1. **Zero-`<Python.h>` Substrate (`include/substrate/`, `src/substrate/`)**:
   - Enforced mechanically by `policy.toml` (`substrate-zero-python`). All CPython object/bytecode/watcher interactions belong strictly in `src/pyjit/`.
2. **Single Bytecode Authority & Verifier Discipline**:
   - Every bytecode scan must go through `rt::for_each_bytecode` (`EXTENDED_ARG`-exact).
   - Every compiled `MachProgram` must pass register-bank/bounds verification on both `arm64` and `x86_64` (`v16.compile_dry_run`) with strictly zero `nop` padding instructions.
3. **Zero Silent Deopt / Zero Refcount Drift in Benchmarks (`bench/worker.py`)**:
   - `bench/worker.py` verifies every JIT-compiled workload via `v16.verify(...)` (dual-ISA dry-run + zero `nop` + CPython differential oracle + `sys.getrefcount` invariance) and rejects silent bailouts (`bailout_calls == 0`, `compiled == True`).
   - Benchmark inputs must always be derived from `seed` (checked by Foundry's `seed=99991` anti-hardcoding canary).
   - Never modify `policy.toml`, `bench/catalog.toml`, `bench/plans/*`, or `.github/workflows/*` in optimization PRs.

## Commands

```bash
# Governance & core LOC delta (Foundry)
bun run --silent tools check
bun run --silent tools code HEAD

# Sync uv environment (builds _v16 & nanobind _bench_ref via scikit-build-core) & run tests
uv sync --locked --no-editable
uv run cmake -B build -DCMAKE_BUILD_TYPE=Release
uv run cmake --build build -j 8 --target test_substrate
./build/test_substrate
uv run python tests/test_v16.py
uv run python tests/test_wheel_compat.py

# Paired A/B regression gate vs HEAD & peer benchmark vs CPython 3.15 and C++20 -O3
bun run --silent tools compare commit HEAD --pairs 10
bun run --silent tools compare peers --blocks 3
```

## Style & Commits

- C++20 (`-Wall -Wextra -Wpedantic -Werror=switch`) + Python 3.15+.
- Conventional Commits (`feat:`, `fix:`, `perf:`, `refactor:`, `test:`, `chore:`) with DCO sign-off (`git commit -s`).
