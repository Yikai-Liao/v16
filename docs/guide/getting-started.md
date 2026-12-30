# Getting started

Requires Python 3.15+ (`uv`), C++20 (`clang++`; Linux GCC 14 hits `-Wnarrowing`), CMake 3.22+, and Google Highway (`libhwy-dev` / `brew install highway`, or `FetchContent`).

```sh
uv sync --locked --no-editable
CC=clang CXX=clang++ cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j && ctest --test-dir build --output-on-failure
```

```python
import v16
v16.enable(warmup=4)
def dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))
assert v16.verify(dot, sample_args=([1.0, 2.0], [3.0, 4.0]))["ok"]
print(v16.inspect(dot))
```

CLI: `uv run v16 [--warmup=N] [--[no-]type-hints] [--[no-]parallel-loops] [-m mod | -c code | script.py]`.
Env vars (`python/v16/_options.py`): `V16`, `V16_TYPE_HINTS`, `V16_PARALLEL_LOOPS`.

| API | Purpose |
|---|---|
| `v16.enable(warmup=8, type_hints=True, parallel_loops=False)` | Enable JIT |
| `v16.disable()` / `is_enabled()` / `with disabled():` | Toggle or pause JIT |
| `v16.inspect(fn)` | `v16.inspect.v2` counters, `compile_metrics`, `prim_ir` |
| `v16.stats(reset=False)` | Process counters |
| `v16.verify(fn, sample_args, runs=6, thorough=False)` | Dual-ISA zero-`nop`, parity, refcounts |

`v16.debug`: `snapshot`, `dry_run`, `prim_schema`, `compiled_units`, `top_bailouts`, `memory_report`, `bisect_command`, `set_compile_fuel`, `set_max_code_bytes`, `set_allocator_mode`, `enable_crash_diagnostics`.
