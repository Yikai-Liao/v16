# V16

Native C++20 + Google Highway JIT compiler for stock CPython 3.15+/3.15t (`arm64` and `x86_64`), preserving 100% CPython ABI and C-extension wheel compatibility.

[![CI](https://github.com/Yikai-Liao/v16/actions/workflows/ci.yml/badge.svg)](https://github.com/Yikai-Liao/v16/actions/workflows/ci.yml)
[![MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.15+](https://img.shields.io/badge/Python-3.15%2B-3776ab.svg)

## Highlights

- **Stock ABI & 3.15t:** Unmodified `PyObject` layout and C wheels; binds entries via `PyFunction_SetVectorcall` and declares `Py_MOD_GIL_NOT_USED`.
- **Two-layer PrimIR:** `_v16` (`cpp/src/v16/`) lifts bytecode into language-neutral `v16_substrate` (`cpp/include/substrate/`, `cpp/src/substrate/`), isolating `Py_BUILD_CORE` in `cpp/src/v16/cpython_core_island.cpp`.
- **Dual-ISA & W^X:** Symmetric zero-`nop` `arm64`/`x86_64` codegen, Highway SIMD kernels, and W^X slabs (`MAP_JIT` on macOS ARM64; `memfd_create` RW/RX on Linux).
- **Watchers & deopt:** `PyDict_AddWatcher` and `PyFunction_AddWatcher` invalidate units on mutation; `v16_step_cursor` resumes stock CPython with exact `sys.getrefcount` invariance.

## Quick start

```sh
uv sync --locked --no-editable
uv run v16 script.py
```

```python
import v16

v16.enable(warmup=4)

def add_scaled(a: float, b: float) -> float:
    return a * 2.0 + b

assert v16.verify(add_scaled, sample_args=(1.5, 2.5))["ok"]
print(v16.inspect(add_scaled))
```

API: `enable`, `disable`, `is_enabled`, `disabled`, `inspect`, `stats`, `verify`. Diagnostics live in `v16.debug` (`snapshot`, `dry_run`, `prim_schema`, `compiled_units`, `top_bailouts`, `bisect_command`, `memory_report`). See [getting started](docs/guide/getting-started.md).

## Benchmarks

Catalogs and honest attribution: [`bench/py315/catalog.toml`](bench/py315/catalog.toml), [`bench/py315t/catalog.toml`](bench/py315t/catalog.toml), [`honest_leaderboard.py`](bench/tools/honest_leaderboard.py), and [benchmarking](docs/development/benchmarking.md).

[![Main performance trend](https://raw.githubusercontent.com/Yikai-Liao/v16/benchmark-data/v16/preview.svg)](docs/development/benchmarking.md)

## Docs

See [docs/README.md](docs/README.md) for [semantics](conformance/semantics.md), [engine](docs/design/engine.md), [PrimIR](docs/proposals/prim-architecture/prim-ir-and-abi.md), [contributing](CONTRIBUTING.md), and [roadmap](ROADMAP.md). License: [MIT](LICENSE).
