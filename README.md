<h1 align="center">V16</h1>

<p align="center">
  <strong>Native C++20 + Google Highway JIT compiler for stock CPython 3.15+.</strong><br>
  Zero-frame vectorcall steady state, symmetric ARM64/x86_64 codegen, and 100% C-extension wheel ABI compatibility.
</p>

<p align="center">
  <a href="https://github.com/Yikai-Liao/v16/actions/workflows/ci.yml"><img src="https://github.com/Yikai-Liao/v16/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/Yikai-Liao/v16/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/Python-3.15%2B-3776ab.svg" alt="Python 3.15+">
  <img src="https://img.shields.io/badge/C%2B%2B-20-00599C.svg" alt="C++20">
</p>

## Why V16

Alternative Python runtimes trade away the CPython C-API and precompiled wheels to gain native speed, while stock CPython pays interpreter dispatch, boxing, and `_PyInterpreterFrame` overhead on every hot call. V16 compiles hot Python functions in-process inside stock CPython 3.15+ with zero external LLVM dependency and full ABI compatibility.

- **Zero-frame vectorcall steady state.** Uses PEP 523 during warmup to harvest PEP 659 inline caches and PEP 649/749 type-hint priors, then binds `PyFunction_SetVectorcall` directly to native machine code.
- **100% CPython ABI and wheel compatibility.** Calls `METH_NOARGS`, `METH_O`, `METH_FASTCALL`, and `PyObject_Vectorcall` extensions (`numpy`, `orjson`, `xxhash`, `zstandard`, `pyyaml`, `sqlite3`) natively with exact `sys.getrefcount` invariance and exception propagation.
- **Zero-branch watcher invalidation.** Subscribes to `PyDict_AddWatcher`, `PyType_AddWatcher`, and `PyFunction_AddWatcher` to guard globals, builtins, inline-value layouts, and 4-way polymorphic attribute/method caches (`AttrPicSite`, `MethPicSite`).
- **Mandatory Google Highway SIMD + dual-ISA substrate.** Combines L1-tiled Highway micro-kernels, position-independent NEON/AVX2 register stencils (`hwy_splice`), and symmetric `arm64`/`x86_64` emitters (`Unified64`) with W^X `ExecutablePool` pages and zero `nop` instructions.
- **Bedrock runtime integration.** Uses [`dct8::lexical_arena`](https://github.com/Yikai-Liao/dct8) (4 GiB virtual cage, 1-ALU `in_cage` check, 1-store LIFO rewind) and [`unipar`](https://github.com/Yikai-Liao/unipar) work-stealing tasks inside the language-neutral `v16_substrate` layer.
- **Agent-native differential verification.** `v16.verify` cross-compiles to both `arm64` and `x86_64`, verifies IR/register banks and zero `nop`s, checks CPython differential equivalence, and asserts exact `sys.getrefcount` invariance.

## Quick start

```sh
uv sync --locked --no-editable
uv run v16 script.py
```

Or enable V16 programmatically inside any CPython 3.15+ process:

```python
import v16

v16.enable(warmup=4)

def dot(a, b) -> float:
    acc = 0.0
    for i in range(len(a)):
        acc += a[i] * b[i]
    return acc

report = v16.verify(dot, sample_args=([1.0, 2.0, 3.0], [4.0, 5.0, 6.0]))
assert report["ok"] and report["compiled"]
```

| API | Use |
|---|---|
| `v16.enable(warmup=N)` / `v16.disable()` | Toggle global PEP 523 warmup and native vectorcall promotion |
| `@v16.jit` | Mark a specific function for immediate instrumentation |
| `v16.verify(fn, sample_args=...)` | Dual-ISA dry-run + zero-`nop` + CPython oracle + refcount check |
| `v16.inspect(fn)` / `v16.compiled_units()` | Inspect compilation status, call/bailout counts, and lowered intrinsics |
| `v16.compile_dry_run(fn, args, arch=...)` | Dump `FlatSSA`, register allocation, and `arm64`/`x86_64` disassembly |
| `python -m v16.debug bisect -- <cmd>` | Isolate a failing compiled function in O(log N) runs via compile fuel |

See [getting started](docs/guide/getting-started.md) for full CLI flags, environment variables (`V16=4`), and debugging workflows.

## Performance

V16 is measured continuously via [Foundry](https://github.com/Yikai-Liao/foundry) across a multi-regime CI benchmark suite (`bench/python/worker.py`) comparing `v16` against Stock CPython 3.15 and a `nanobind` C++20 `-O3` reference (`bench/cpp/bench_ref.cpp`); see the [benchmarking protocol](docs/development/benchmarking.md) for the full case matrix, physical byte sizes, and local-only Tier-3 runners:

- **AWFY polymorphic OOP & PIC (`awfy_oop`)**: DeltaBlue, PolyScheduler, and Bounce + Towers.
- **CLBG & PolyBench numeric stencils (`numeric_loops`)**: N-Body, Spectral-Norm, and Jacobi-2D.
- **Recursion, allocation & CFG (`control_alloc`)**: BinaryTrees + Storage, Fannkuch-Redux, and Sieve + Queens.
- **PEP 3118 SIMD buffer bandwidth (`simd_buffers`)**: Highway `float64` dot product and narrow-integer `int16`/`uint8` piano-roll rasterization with Arrow validity-bitmap RMW (physical bandwidth in GB/s vs CPython 3.15 & C++20 `-O3`).
- **Data runtime (`data_runtime`)**: AWFY pure-Python JSON parser, slotted keyed sort, pure-Python SMF Format-1 MIDI roundtrip, and dense local + module dict event grouping.
- **Cold compile + warmup gate (`jit_lifecycle`)**: Fresh `FunctionType` compilation + warmup latency per batch.
- **C-extension boundary & free-threading interop (`interop`)**: Hot Python loop interleaved with `memoryview` / C-extension boundary calls and rare `MetaMessage` cold exits (`@serial` in CI; `@t4` for local CPython 3.15t scaling).

[![Main performance trend](https://raw.githubusercontent.com/Yikai-Liao/v16/benchmark-data/v16/preview.svg)](docs/development/benchmarking.md)

Run paired revision comparisons (`bun run --silent tools compare commit HEAD`) or peer comparisons (`bun run --silent tools compare peers --blocks 3`); see the [benchmarking protocol](docs/development/benchmarking.md).

## When to use something else

- **Python < 3.15**: V16 targets CPython 3.15+ PEP 659/649/watcher internals and does not support older CPython releases.
- **Short one-shot scripts with no hot loops or repeated calls**: Cold compilation still pays a small warmup tax; use stock CPython directly.
- **GPU or distributed tensor execution**: Use PyTorch, JAX, or Triton; V16 optimizes CPU-bound Python, PEP 3118 buffers, and C-extension glue.

## Architecture overview

V16 separates its C++20 implementation into two layers with a mechanically enforced dependency boundary (`policy.toml`):

1. **`v16_substrate` (`cpp/include/substrate/`, `cpp/src/substrate/`)** — Zero-`<Python.h>` static library owning `Unified64` IR, backward-loop-aware register allocation, symmetric `arm64`/`x86_64` emitters, W^X `ExecutablePool`, mandatory Google Highway micro-kernels and spliced register stencils, `dct8::lexical_arena`, and `unipar` hooks.
2. **`_v16` (`cpp/include/pyjit/`, `cpp/src/pyjit/`) + `python/v16/`** — CPython 3.15+ extension owning PEP 523/659/649 bytecode analysis, `FlatSSA`, 4-way attribute/method PICs, dict/type/function watchers, vectorcall binding, and the thin Python verification/CLI layer.

## Learn more

| Topic | Document |
|---|---|
| Installation, API, CLI, and `v16.debug` | [`docs/guide/getting-started.md`](docs/guide/getting-started.md) |
| CPython 3.15+ equivalence, ABI, refcount, watcher, and deopt contracts | [`conformance/semantics.md`](conformance/semantics.md) |
| Two-layer engine design (`v16_substrate` + `_v16`) | [`docs/design/engine.md`](docs/design/engine.md) |
| C++20 coding, W^X, Highway, and zero-`<Python.h>` rules | [`cpp/AGENTS.md`](cpp/AGENTS.md) |
| Benchmark regimes, physical units, and Foundry commands | [`docs/development/benchmarking.md`](docs/development/benchmarking.md) |
| All documentation and fact ownership | [`docs/README.md`](docs/README.md) |

## Contributing

Bug reports, C-wheel compatibility cases, and paired benchmark measurements on ARM64 and x86_64 hosts are welcome, including AI-assisted contributions reviewed and owned by a person. Read [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`.agentic-review.md`](.agentic-review.md) first; commits use Conventional Commits and require DCO sign-off (`git commit -s`).

## License

V16 is licensed under the [MIT License](LICENSE).
