# V16

Minimalist, MIT-licensed **C++20 + Google Highway + [`dct8`](https://github.com/Yikai-Liao/dct8) + [`unipar`](https://github.com/Yikai-Liao/unipar)** native JIT compiler for stock **CPython 3.15+** with 100% CPython ABI and precompiled wheel compatibility, dual-ISA native code generation (`arm64`, `x86_64`), and agent-native IR/disassembly/differential verification.

## Architecture

1. **`v16_substrate` (`include/substrate/`, `src/substrate/`)** — Zero-`<Python.h>` C++20 static library:
   - **`Unified64` + `ExecutablePool`**: 64-bit machine IR, backward-loop-aware linear scan register allocator, W^X `MAP_JIT`/`mprotect` code pages, and built-in disassembler/bailout flight recorder.
   - **Google Highway SIMD & Copy-and-Patch**: Fused vector loop splicer (`hwy_splice`) and L1-tiled Highway micro-kernels (`sum_f64`, `dot_f64`, `scale_bias_f64`, SWAR+SIMD `count_byte_u8`, 128-bit `VQSort` `stable_argsort`).
   - **Ecosystem Substrate**: Backed by `dct8::lexical_arena` (4 GiB virtual cage, 1-ALU `in_cage(ptr)` check, 1-store LIFO rewind) and `unipar` work-stealing parallel execution.
2. **`v16` (`src/pyjit/`, `python/v16/`)** — CPython 3.15+ extension:
   - **Zero-Frame Vectorcall Steady State**: Uses PEP 523 during warmup to harvest PEP 659 inline caches, then binds `PyFunction_SetVectorcall` directly to native machine code.
   - **Zero-Branch Watcher Invalidation**: Subscribes to `PyDict_AddWatcher`, `PyType_AddWatcher`, and `PyFunction_AddWatcher`.
   - **Agent Observability (`v16.verify` / `v16.inspect`)**: Cross-verifies `arm64` + `x86_64` codegen, enforces zero `nop` instructions, checks CPython differential equivalence, and verifies `sys.getrefcount` invariance.

## Build, Test & Benchmark (`uv` + `Foundry`)

```bash
# Install Foundry CLI & check governance gates
bun install
bun run --silent tools check

# Build C++20 + nanobind extensions into uv virtualenv & run test suites
uv sync --locked --no-editable
uv run python tests/test_v16.py
uv run python tests/test_wheel_compat.py

# Paired A/B regression gate vs HEAD & 5-regime peer benchmark vs CPython 3.15 + C++20 -O3
bun run --silent tools compare commit HEAD --pairs 10
bun run --silent tools compare peers --blocks 3
```

## Python API

```python
import v16

v16.enable(warmup=8)
report = v16.verify(my_fn, sample_args=(1000,))
print(report)
```

## License

Released under the [MIT License](LICENSE).
