# Getting started

V16 is a native JIT extension for stock CPython 3.15+ built with C++20, Google Highway, [`dct8`](https://github.com/Yikai-Liao/dct8), and [`unipar`](https://github.com/Yikai-Liao/unipar).

## Prerequisites

- **Python 3.15+** managed via [`uv`](https://docs.astral.sh/uv/) (`pyproject.toml` + `uv.lock`).
- **C++20 compiler** (`clang++` recommended) and CMake 3.22+.
- **Google Highway** (`brew install highway` on macOS, `sudo apt-get install libhwy-dev` on Ubuntu/Debian; CMake falls back to `FetchContent` if not installed locally).
- **Bun** (for Foundry governance and benchmark commands).

## Build and verify locally

```sh
git clone https://github.com/Yikai-Liao/v16.git
cd v16
uv sync --locked --no-editable

# Run C++ substrate tests, Python conformance suite, and C-wheel compatibility suite
uv run cmake -B build -DCMAKE_BUILD_TYPE=Release
uv run cmake --build build -j 8 --target test_substrate
./build/test_substrate
uv run python tests/test_v16.py
uv run python tests/test_wheel_compat.py
```

## Enabling V16 in Python

### Programmatic activation

```python
import v16

v16.enable(warmup=4)

def weighted_sum(xs: list[float], scale: float) -> float:
    acc = 0.0
    for x in xs:
        acc += x * scale
    return acc

data = [float(i) * 0.25 for i in range(10_000)]
for _ in range(6):
    total = weighted_sum(data, 1.5)

print(v16.inspect(weighted_sum))
v16.disable()
```

### Zero-intrusion CLI runner

Run an existing script or module with V16 enabled from startup:

```sh
uv run v16 --warmup=4 script.py
uv run v16 -m unittest discover
```

Alternatively, set the `V16` environment variable (`V16=1` or an integer warmup threshold such as `V16=4`) before importing `v16`.

## Public API reference

| API | Use |
|---|---|
| `v16.enable(*, warmup=8, type_hints=True, parallel_loops=False)` | Enable process-wide direct-vectorcall JIT compilation |
| `v16.disable()` / `v16.is_enabled()` | Disable global JIT or query derived active status (`user_enabled and disable_depth == 0`) |
| `with v16.disabled():` | Re-entrant, thread-safe context manager pausing all JIT execution without recompilation |
| `@v16.jit` / `@v16.jit(warmup=N, type_hints=...)` | Strictly function-scoped decorator; never mutates global JIT state |
| `v16.inspect(fn)` | Inspect Schema v2 compilation metadata, vectorcall status, deps, SSA, and assembly |
| `v16.stats(*, reset=False)` | Read aggregated sharded runtime counters (`free_threaded`, `gil_enabled`, `watcher_invalidations`, `native_calls`, `bailouts`) |
| `v16.verify(fn, sample_args=..., runs=6, thorough=False)` | Cross-compile to `arm64` + `x86_64`, assert zero `nop`s, compare against stock CPython under `with v16.disabled():`, and verify `sys.getrefcount` invariance without mutating global config |

## Debugging and fault bisection

Internal diagnostics and CI controls live in `v16.debug` (`snapshot`, `dry_run`, `bisect_command`, `set_compile_fuel`, `set_max_code_bytes`, `set_allocator_mode`, `compiled_units`, `top_bailouts`, `enable_crash_diagnostics`, `memory_report`):

```sh
uv run python -m v16.debug inspect mypkg.mod:hot_fn --args "(1000,)"
uv run python -m v16.debug bisect -- uv run python path/to/workload.py
```
