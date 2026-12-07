# Benchmarking protocol

V16 uses [Foundry](https://github.com/Yikai-Liao/foundry) (`bench/catalog.toml`, `bench/plans/`, `bench/python/worker.py`, and the nanobind C++20 `-O3` reference module `bench/cpp/bench_ref.cpp`) for paired commit comparisons, peer comparisons, and continuous main tracking. Raw measurements stay outside Git.

## Benchmark regimes and physical metrics

All 17 CI cases (`@serial`) in `bench/python/worker.py` use first-principles physical units rather than synthetic `ops/s` multipliers (plus an opt-in `@t4` execution on `interop/c_boundary_mix` for local CPython 3.15t 4-thread measurements):

| Operation | Cases | Implementations | Unit & display |
|---|---|---|---|
| `awfy_oop` | `deltablue`, `poly_scheduler`, `bounce_towers` | `v16`, `cpython` | `calls` (`work_units = 1`), wall-clock latency |
| `numeric_loops` | `clbg_nbody`, `clbg_spectral_norm`, `polybench_jacobi2d` | `v16`, `cpython` | `calls` (`work_units = 1`), wall-clock latency |
| `control_alloc` | `storage_binarytrees`, `clbg_fannkuch`, `sieve_queens` | `v16`, `cpython` | `calls` (`work_units = 1`), wall-clock latency |
| `simd_buffers` | `pep3118_dot` (2 × 80,000 `float64` = 1,280,000 B/call), `pianoroll_or_arrow` (128 × 192 `int16`/`uint8` RMW + 1,280 Arrow-masked notes = 130,560 B/call) | `v16`, `cpython`, `cpp-o3` | `bytes`, bandwidth (`GB/s`) |
| `data_runtime` | `awfy_json_parser`, `keyed_sort`, `midi_smf_roundtrip` (3,060-note SMF Format-1 VLQ + 4-attr plain objects), `dict_event_group` (dense local + module dict churn) | `v16`, `cpython` (+ `cpp-o3` on `keyed_sort`, `midi_smf_roundtrip`) | `calls` (`work_units = 1`), wall-clock latency |
| `jit_lifecycle` | `cold_compile_gate` | `v16`, `cpython` | `calls` (`work_units = 1`), wall-clock latency |
| `interop` | `c_boundary_mix` (hot Python loop + `memoryview` + `_bench_ref` `FREE_THREADED` C boundary calls + ~0.5% `MetaMessage` cold exits; `@serial` in CI, `@t4` reports `gil_enabled` in `aux` and guards against silent GIL re-enable on 3.15t) | `v16`, `cpython` | `calls` (`work_units = 1`), wall-clock latency |

Every case derives its inputs from the IPC `seed` (verified by Foundry's `seed=99991` anti-hardcoding canary), verifies its output digest against stock CPython 3.15 (and byte-for-byte against `cpp-o3` where present), and requires `compiled_functions >= 1` on `cold_compile_gate`.

## Commands

Run from the repository root (with `uv` synced via `uv sync --locked --no-editable`):

```sh
# Fast smoke check across all 17 CI cases (+ interop@t4) and peers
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
- **No silent bailouts or benchmark special-casing.** Every workload must preserve full CPython 3.15 semantics and `sys.getrefcount` invariance without matching benchmark function names, container schemas, constant ranges, or seed values.
- **Anti-reward-hacking harness invariants.** Every case holds problem size `N` strictly constant across calls for a given `(case_id, seed)` (using only seed moduli coprime to `99990` so `seed=1` and `seed=99991` never collide), warms JIT compilation strictly on negative sequence indices (`seq < 0`), derives its canonical digest from live `seq = 0` execution, and advances a strictly monotonic unseen input sequence (`seq = 1, 2, ...`) across every `restore(batch)` call so cross-call result caches have a 0% hit rate even when `batch == 1`. Post-run `verify(batch)` audits `0`, `batch - 1`, and `os.urandom`-selected call indices against stock CPython under `with v16.disabled():` with exact runtime type + `float.hex()` bit equality; `deltablue` folds all 100 chain propagations and all `n` forward/backward projected destinations; `awfy_json_parser` exercises multi-byte UTF-8, escapes, and full-AST recursive hashing; `keyed_sort` mixes `__slots__`, subclass `__slots__`, and `__dict__` objects with exact key ties (stability check, `fp-contract=off` in C++) and hashes all `15,000` sorted tags; `dict_event_group` mixes `str`, `(str, int)`, and `(int, int)` dict keys; `polybench_jacobi2d` and `pianoroll_or_arrow` mutate caller-allocated buffers in place and verify caller-side writeback; `interop@t4` reuses persistent `Barrier` workers outside the timer; and `cold_compile_gate` patches monotonic non-wrapping `co_consts` per function and enforces `compiled_functions` delta `>= batch`, `native_calls` delta `>= batch`, and `bailouts` delta `== 0`.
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

## Local-only Tier-3 MIDI ecosystem benchmark (`pretty_midi` + `mido` vs `symusic`)

To track real-world third-party Python + C-wheel overhead outside CI without adding heavy external dependencies to `uv.lock`, run the local-only Tier-3 script [`bench/local/bench_pretty_midi_vs_symusic.py`](../../bench/local/bench_pretty_midi_vs_symusic.py) (strictly **local-only**, never run in CI/CD):

- Auto-discovers real-world MIDI fixtures (`Maestro_6.mid`, `Aicha.mid`, or fallback `*.mid`) via `--midi-dir` or a relative sibling `../symusic/tests/testcases` checkout (zero hardcoded host paths).
- Gracefully checks optional local wheels (`pretty_midi`, `mido`, `symusic`) and prints `uv pip install` hints if any are missing.
- Compares Stock CPython 3.15 vs V16 (and `symusic` C++20 `-O3` if installed) on full load + `.write()` roundtrips with output SHA-256 verification, and prints `v16.debug.top_bailouts()` to surface third-party bailouts (`mido.BaseMessage.__setattr__`, NumPy boundaries, etc.).

```sh
# Inspect options (no external wheels required)
uv run python bench/local/bench_pretty_midi_vs_symusic.py --help

# Run locally against real MIDI fixtures (after installing optional local wheels in a scratch venv)
uv run python bench/local/bench_pretty_midi_vs_symusic.py --midi-dir ../symusic/tests/testcases
```

## Local-only dual-baseline C++ reference (`-DV16_BUILD_LOCAL_WALLS_BENCH=ON`)

To verify Three-Walls optimization targets against portable vs SIMD-native C++ locally, Phase 2a introduces an opt-in single-source `nanobind` reference target (`bench/cpp/bench_walls_ref.cpp`) gated behind `-DV16_BUILD_LOCAL_WALLS_BENCH=ON` (default `OFF`, strictly **local-only**, never built or run in CI/CD):

- **x86_64 dual baseline:** portable scalar/SSE2 (`-O2 -march=x86-64 -mno-avx -msse2`) alongside SIMD-native (`-O2 -mavx2 -mfma`).
- **ARM64 dual baseline:** scalar (`-O2 -fno-vectorize`) alongside NEON (`-O2`).
- **Six seed-derived anti-hardcoding workloads:** `wall1_fma4_f64`, `wall1_quad_i64_narrow`, `wall2_bodies_100k_sweep`, `wall2_bodies_100k_post_sort`, `wall3_affine_bitmix_grid`, and `wall3_neg_idx_floordiv`.
