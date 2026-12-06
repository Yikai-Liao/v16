# Benchmarking protocol

V16 uses [Foundry](https://github.com/Yikai-Liao/foundry) (`bench/catalog.toml`, `bench/plans/`, `bench/python/worker.py`, and the nanobind C++20 `-O3` reference module `bench/cpp/bench_ref.cpp`) for paired commit comparisons, peer comparisons, and continuous main tracking. Raw measurements stay outside Git.

## Benchmark regimes and physical metrics

All 13 cases in `bench/python/worker.py` use first-principles physical units rather than synthetic `ops/s` multipliers:

| Operation | Cases | Implementations | Unit & display |
|---|---|---|---|
| `awfy_oop` | `deltablue`, `poly_scheduler`, `bounce_towers` | `v16`, `cpython` | `calls` (`work_units = 1`), wall-clock latency |
| `numeric_loops` | `clbg_nbody`, `clbg_spectral_norm`, `polybench_jacobi2d` | `v16`, `cpython` | `calls` (`work_units = 1`), wall-clock latency |
| `control_alloc` | `storage_binarytrees`, `clbg_fannkuch`, `sieve_queens` | `v16`, `cpython` | `calls` (`work_units = 1`), wall-clock latency |
| `simd_buffers` | `pep3118_dot` (2 × 80,000 `float64` = 1.28 MB/call) | `v16`, `cpython`, `cpp-o3` | `bytes` (`work_units = 1_280_000`), bandwidth (`GB/s`) |
| `data_runtime` | `awfy_json_parser`, `keyed_sort` | `v16`, `cpython` (+ `cpp-o3` on `keyed_sort`) | `calls` (`work_units = 1`), wall-clock latency |
| `jit_lifecycle` | `cold_compile_gate` | `v16`, `cpython` | `calls` (`work_units = 1`), wall-clock latency |

Every case derives its inputs from the IPC `seed` (verified by Foundry's `seed=99991` anti-hardcoding canary), verifies its output digest against stock CPython 3.15, and requires `compiled_functions >= 1` on `cold_compile_gate`.

## Commands

Run from the repository root (with `uv` synced via `uv sync --locked --no-editable`):

```sh
# Fast smoke check across all 13 cases and peers
uv run python bench/python/worker.py

# Paired A/B regression gate against a baseline commit
bun run --silent tools compare commit HEAD --pairs 10

# Peer comparison against Stock CPython 3.15 and C++20 -O3 (nanobind)
bun run --silent tools compare peers --blocks 3 --out target/v16-peers

# Core Engine SLOC delta against baseline
bun run --silent tools code HEAD --text
```

## Fairness and governance rules

- **Portable nanobind reference (`_bench_ref`).** C++20 `-O3` peer baselines live in [`bench/cpp/bench_ref.cpp`](../../bench/cpp/bench_ref.cpp) and build via `nanobind` + `scikit-build-core` (`CMakeLists.txt`). Never use `ctypes.CDLL` or hardcoded host paths.
- **No silent bailouts or benchmark special-casing.** Every workload must preserve full CPython 3.15 semantics and `sys.getrefcount` invariance without matching benchmark function names or seed values.
- **Trusted files.** Optimization PRs must not modify `policy.toml`, `bench/catalog.toml`, `bench/plans/*`, or `.github/workflows/*`.
