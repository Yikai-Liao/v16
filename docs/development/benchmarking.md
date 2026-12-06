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

## Local-only competitive benchmark matrix (4 tiers / 8 external peers)

Hosted CI/CD (`pr-benchmarks` and `main-benchmarks`) runs only lightweight, deterministic paired baselines (`v16` against stock CPython 3.15, the portable `cpp-o3` nanobind reference, and `origin/main`). The heavy external peers below are strictly **local-only** for milestone evaluations and are **never run in CI/CD**; raw measurements stay outside Git.

| Tier / Radar slice | Workloads | Local-only peers (alongside `v16`) | Primary evaluation dimensions |
|---|---|---|---|
| **1. Pure Python OOP & control flow** | AWFY 14 + PyPy suite | Stock CPython 3.15 + `PYTHON_JIT=1`, **CinderX**, **PyPy 8.1.1**, **Node.js V8** + **LuaJIT** | Match or beat CinderX, PyPy, and V8 under 100% stock CPython object identity (`MidSsa` + SWAR + `CallTable`) |
| **2. Numeric computing & vectorized loops** | CLBG + PolyBench | Stock CPython 3.15, **Numba 0.68.1** (`@njit`), **Node.js V8** | Side-by-side steady-state throughput and cold-compile P95 latency (`v16 < 0.35 ms` vs Numba LLVM `50–300 ms`) |
| **3. Real-world C-extension interop** | `orjson`, `re`, native C wheels in hot loops | Stock CPython 3.15, **PyPy 8.1.1**, **GraalPy** | `0.0 ns` zero-bridge C-extension call overhead, cold startup latency, and peak RSS (vs `cpyext` / Truffle cliffs) |
| **4. Static AOT & 3.15t multi-core** | Typed OOP, 3.15t parallel loops | **mypyc (Mypy 2.4) / Cython**, **Nuitka 4.4 / Codon 0.20.8**, Stock CPython 3.15t (`--disable-gil`) | Zero-build-step in-process JIT vs offline AOT/static-dialect boundaries and 3.15t multi-core scaling |

Discontinued method-at-a-time Python JITs (Pyston, Pyjion) and orthogonal tensor-graph or new-language compilers (`torch.compile`, JAX, Mojo) are intentionally excluded from this competitive matrix.

## Local-only dual-baseline C++ reference (`-DV16_BUILD_LOCAL_WALLS_BENCH=ON`)

To verify Three-Walls optimization targets against portable vs SIMD-native C++ locally, Phase 2a introduces an opt-in single-source `nanobind` reference target (`bench/cpp/bench_walls_ref.cpp`) gated behind `-DV16_BUILD_LOCAL_WALLS_BENCH=ON` (default `OFF`, strictly **local-only**, never built or run in CI/CD):

- **x86_64 dual baseline:** portable scalar/SSE2 (`-O2 -march=x86-64 -mno-avx -msse2`) alongside SIMD-native (`-O2 -mavx2 -mfma`).
- **ARM64 dual baseline:** scalar (`-O2 -fno-vectorize`) alongside NEON (`-O2`).
- **Six seed-derived anti-hardcoding workloads:** `wall1_fma4_f64`, `wall1_quad_i64_narrow`, `wall2_bodies_100k_sweep`, `wall2_bodies_100k_post_sort`, `wall3_affine_bitmix_grid`, and `wall3_neg_idx_floordiv`.
