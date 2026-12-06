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
| `v16.enable(warmup=...)` / `v16.disable()` / `v16.is_enabled()` | Toggle global PEP 523 warmup and native vectorcall promotion |
| `@v16.jit` / `@v16.jit(warmup=N)` | Mark a specific function for immediate instrumentation |
| `v16.verify(fn, sample_args=..., runs=6, check_refcounts=True)` | Cross-compile to `arm64` + `x86_64`, assert zero `nop`s, compare against stock CPython, and verify `sys.getrefcount` invariance |
| `v16.inspect(fn)` / `v16.compiled_units()` | Inspect compilation status, call/bailout counts, and lowered intrinsics |
| `v16.compile_dry_run(fn, sample_args, arch=...)` | Emit `FlatSSA`, register allocation, and disassembly for `arm64` or `x86_64` without mutating runtime state |
| `v16.stats()` / `v16.top_bailouts()` / `v16.reset_stats()` | Read global compiler counters and ranked bailout sites |
| `v16.set_compile_fuel(n)` / `v16.enable_crash_diagnostics()` | Bound compilations for bisection and enable symbolized native crash reports |

## Debugging and fault bisection

Use `v16.debug` to align CPython 3.15 adaptive bytecode, `FlatSSA`, register allocation, and dual-ISA disassembly, or to bisect multi-module workloads in O(log N) runs via `V16_MAX_COMPILES`:

```sh
uv run python -m v16.debug inspect mypkg.mod:hot_fn --args "(1000,)"
uv run python -m v16.debug bisect -- uv run python path/to/workload.py
```
