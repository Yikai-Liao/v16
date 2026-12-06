# Working on V16

Build a compact, sound C++20 + Google Highway native JIT compiler for stock CPython 3.15+ (`arm64` and `x86_64`), preserving 100% CPython ABI and C-extension wheel compatibility. Prefer general compiler passes, shared IR primitives, and strict layer boundaries over workload-specific special cases. Code and documentation are in English. `CLAUDE.md` is a symlink to this file; edit `AGENTS.md` directly.

## Start with the task

| Task | Read |
|---|---|
| Semantics, ABI, refcounts, watchers, or deoptimization | [Semantics](conformance/semantics.md) |
| C++20 substrate (`v16_substrate`) or `pyjit` compiler changes | [Engine reference](docs/design/engine.md) and [`cpp/AGENTS.md`](cpp/AGENTS.md) |
| Public Python API, CLI, or `v16.debug` | [Getting started](docs/guide/getting-started.md) |
| Performance work or peer benchmarks | [Benchmarking protocol](docs/development/benchmarking.md) |
| Mechanical boundaries, SPDX headers, or Core SLOC | [`policy.toml`](policy.toml) |
| Commit, review rubric, or PR | [Contributing](CONTRIBUTING.md) and [review rubric](.agentic-review.md) |
| Releases or unfinished work | [Releasing](RELEASING.md) or [Roadmap](ROADMAP.md) |

[The documentation index](docs/README.md) maps every fact to its single owner.

## Development loop

Use `uv` for Python 3.15+ + `scikit-build-core` builds and the Foundry CLI (`bun run --silent tools ...`) from the repository root:

- Governance and boundary check: `bun run --silent tools check`
- Handwritten Core Engine SLOC delta: `bun run --silent tools code HEAD --text`
- Build and sync native extensions (`_v16`, `cwheel_probe`, `_bench_ref`): `uv sync --locked --no-editable`
- Paired A/B regression gate vs a commit: `bun run --silent tools compare commit HEAD --pairs 10`
- Peer comparison vs Stock CPython 3.15 and C++20 `-O3`: `bun run --silent tools compare peers --blocks 3 --out target/v16-peers`

Keep raw benchmark outputs and build directories (`build/`, `target/`) outside Git.

## Engine design and discipline

- **Respect the two-layer boundary.** `v16_substrate` (`cpp/include/substrate/`, `cpp/src/substrate/`) is language-neutral and must never include `<Python.h>`, `cpython/*`, or `pyjit/*` (`substrate-zero-python`). All CPython bytecode, object, and watcher logic stays in `cpp/src/pyjit/`.
- **Single bytecode authority.** Decode CPython 3.15 bytecode exclusively through `rt::for_each_bytecode` (`EXTENDED_ARG`-exact) and honor `verify_cpython_ic_contract`.
- **Dual-ISA parity and zero `nop`s.** Every `MachProgram` must pass `verify_mach_program` and `v16.compile_dry_run` identically on `arm64` and `x86_64` with strictly zero `nop` instructions.
- **Unconditional Google Highway.** Never add an optional-Highway CMake toggle or scalar-only build mode; Highway is a mandatory core dependency.
- **Generalize, do not special-case.** Judge changes by net handwritten Core Engine SLOC (`bun run --silent tools code origin/main --text`) against paired speedup. Never special-case benchmark function names, constants, or seeds.
- **Zero silent deopt or refcount drift.** Every `pyjit` optimization touching `LOAD_FAST_BORROW`, `tp_version_tag`, PEP 649 annotations, SROA escape rollback, or `dct8::lexical_arena` frame lifetimes must preserve exact `sys.getrefcount` invariance and deopt safety under dynamic mutation.

## Quality boundaries

- Never modify `policy.toml`, `bench/catalog.toml`, `bench/plans/*`, or `.github/workflows/*` in optimization PRs.
- Keep all Python environments and native benchmark references portable via `uv`, `scikit-build-core`, and `nanobind` — zero machine-local paths (`/opt/homebrew`, `/Users/`, `/home/`) and zero `ctypes.CDLL` (`portable-uv-and-nanobind`).
- Benchmark inputs in `bench/python/worker.py` must derive from `seed` (verified by Foundry's `seed=99991` canary) and report physical units (`bytes` for conserved buffer bandwidth, `calls` for composite JIT programs — never synthetic `ops/s`).
- Every fact has one owner in [`docs/README.md`](docs/README.md#who-owns-what); link instead of restating numbers or rules.

## Commands

Run checks for the affected boundary from the repository root:

```sh
bun run --silent tools check
bun run --silent tools code HEAD --text
uv sync --locked --no-editable
uv run cmake -B build -DCMAKE_BUILD_TYPE=Release
uv run cmake --build build -j 8 --target test_substrate
./build/test_substrate
uv run python tests/test_v16.py
uv run python tests/test_wheel_compat.py
uv run python bench/python/worker.py
```

Use Conventional Commits (at most 64 characters) with DCO sign-off (`git commit -s`).
