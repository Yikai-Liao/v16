# Getting started

Requires 64-bit `arm64` or `x86_64`, Python 3.15+ / 3.15t (`uv`), Rust (pinned by [`rust-toolchain.toml`](../../rust-toolchain.toml)), and a C11 compiler for `crates/v16-py/c_island/py315.c`. Built via `maturin` (zero CMake/C++ runtime dependencies).

```sh
uv sync --locked --no-editable
uv run python tools/gate.py
```

Python quick-start example: see [Quick start](../../README.md#quick-start).

CLI (`python/v16/cli.py`):
- `uv run v16 [--stats] [--inspect[=fn1,fn2]] [--json] (-m module | -c code | script.py) [args...]` — `--stats` and `--inspect` may be combined (e.g., `uv run v16 --stats --inspect=worker --json script.py`); top-level `--json` requires `--stats` or `--inspect`, and top-level execution requires a script, `-m module`, or `-c code` target. Reports print to `stderr`, keeping target script output on `stdout`.
- `uv run v16 inspect <mod:fn> [--args "(1, 2)"] [--json]`
- `uv run v16 bisect [--timeout S] [--json] -- <cmd...>`

Env vars:
- Runtime (`python/v16/_options.py`): `V16`, `V16_TYPE_HINTS`, `V16_PARALLEL_LOOPS`.
- Diagnostics (`crates/v16-py/src/dispatch.rs`): `V16_MAX_COMPILES`, `V16_TRACE_COMPILES`, `V16_DEOPT_EVERY_N`, `V16_DEBUG`.

| API | Purpose |
|---|---|
| `v16.enable(*, warmup=8, type_hints=True, parallel_loops=False)` | Enable JIT |
| `v16.disable()` / `is_enabled()` / `with disabled():` | Toggle or pause JIT |
| `v16.inspect(fn)` | `v16.inspect.v2` counters, `compile_metrics`, `prim_ir` |
| `v16.stats(*, reset=False)` | Process counters |
| `v16.verify(fn, sample_args=(), *, runs=6, thorough=False)` | Dual-ISA zero-`nop`, parity, refcounts |

`v16.debug`: `snapshot`, `dry_run`, `prim_schema`, `bisect_command`, `set_compile_fuel`, `set_deopt_every`, `set_max_code_bytes`, `set_allocator_mode`, `compiled_units`, `top_bailouts`, `enable_crash_diagnostics`, `memory_report`.
