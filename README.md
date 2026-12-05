# fluxjit

Minimalist, MIT-licensed C++20 + Google Highway JIT compiler for stock CPython 3.14+ with 100% CPython ABI and precompiled wheel compatibility, 4-ISA 64-bit native code generation (`arm64`, `x86_64`, `riscv64`, `loongarch64`), and Agent-native IR/disassembly observability.

## Architecture

1. **`jit_substrate` (`include/substrate/`, `src/substrate/`)** — Zero-`<Python.h>` C++20 static library:
   - **`ArchTraits` + `Unified64`**: 64-bit-only machine IR (~30 core scalar/FP/memory/branch ops), single-pass backward-loop-aware linear scan register allocator, PC-relative constant pool (`R_CONST`: `x20` on ARM64, `s1` on RV64, `$s1` via `pcaddi` on LoongArch64, `[rip+disp32]` on x86-64), and hardware/flagless signed int64 overflow branch macros.
   - **`ExecutablePool`**: W^X page allocator (`MAP_JIT` + `pthread_jit_write_protect_np` + `sys_icache_invalidate` on macOS Apple Silicon; `mprotect` transition on Linux) and optional `/tmp/perf-<pid>.map` symbol emission (`FLUXJIT_PERF=1`).
   - **`hwy_kernels`**: Ahead-of-time Google Highway SIMD micro-kernels (`sum_f64`, `sum_i64`, `dot_f64`, `scale_bias_f64`, Velori-style SWAR + SIMD `count_byte_u8`, and `-0.0`/`NaN`-safe 128-bit `VQSort` `stable_argsort_f64`/`stable_argsort_i64`).
   - **`BedrockRegistry` (`bedrock_hooks.hpp`)**: Zero-dependency C function-pointer vtables reserved for drop-in integration with `tessera-order`, `unipar`, `flexser`, and `pulsegc`.
   - **`diag_ledger`**: Built-in 4-ISA disassembler, ASLR-normalized JSONL artifact dumper (`@const[i]` symbolic constant pool references), and lock-free TLS `Bailout` flight recorder.

2. **`fluxjit` (`include/pyjit/`, `src/pyjit/`)** — CPython 3.14+ extension module:
   - **Zero-Frame Steady State**: Uses PEP 523 (`_PyInterpreterState_SetEvalFrameFunc`) only during warmup (`default=32` calls) to harvest PEP 659 inline caches, then binds `PyFunction_SetVectorcall` so steady-state execution bypasses `_PyInterpreterFrame` allocation completely.
   - **Zero-Branch Watcher Invalidation**: Subscribes to `PyDict_AddWatcher`, `PyType_AddWatcher`, and `PyFunction_AddWatcher` to fold module globals and `math.*` C-extension targets without per-iteration dict lookups.
   - **Negative-Overhead Wheel & Buffer Lowering**: Unboxes `math.sin`/`cos`/`sqrt`/`exp`/`fabs`/`pow`/`hypot`/`atan2` directly to `libm` FP registers, dispatches generic `METH_O` wheel functions via `ml_meth`, lowers PEP 3118 1D contiguous buffers to Google Highway SIMD, and accelerates `list.sort(key=lambda ...)` via control-inversion batch key JIT compilation + 128-bit SIMD stable sort with zero refcount churn.

## Build & Test

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8
ctest --test-dir build --output-on-failure -V
PYTHONPATH=build/python python3.14 benchmarks/bench_apple_m4.py
```

## Apple M4 Verified Benchmarks (`Python 3.14.7`, `Highway 1.4 NEON`)

| Workload | CPython 3.14.7 | `fluxjit` | C++20 `-O3` | vs CPython | vs C++20 `-O3` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `bitmix_loop (2M int64)` | 101.60 ms | 2.45 ms | 0.26 ms | **41.44x** | 0.11x |
| `nested_grid (800x800 branch)` | 24.06 ms | 0.95 ms | 0.09 ms | **25.25x** | 0.10x |
| `trig_energy (500K sin/cos/sqrt)` | 38.86 ms | 2.62 ms | 1.68 ms | **14.81x** | 0.64x |
| `dot_buf (200K f64 PEP 3118)` | 8.40 ms | 0.028 ms | 0.114 ms | **300.31x** | **4.06x** |
| `bytes.count (2MB Highway/SWAR)` | 0.54 ms | 0.050 ms | 0.260 ms | **10.78x** | **5.21x** |
| `list.sort (__slots__ 100K key)` | 13.98 ms | 5.52 ms | 11.67 ms | **2.53x** | **2.11x** |
| `list.sort (__dict__ 100K key)` | 13.66 ms | 5.57 ms | 11.67 ms | **2.45x** | **2.10x** |

## Agent Observability API

```python
import fluxjit

fluxjit.enable(warmup=8)

# Inspect live compiled unit (FlatSSA, register allocation, IR<->ASM map, JSONL)
report = fluxjit.inspect(my_fn)
print(report["jsonl"])

# Cross-compile & inspect any of the 4 64-bit ISAs on any host
for arch in ("arm64", "x86_64", "riscv64", "loongarch64"):
    dry = fluxjit.compile_dry_run(my_fn, [1000], arch=arch)
    print(arch, dry["code_bytes"], len(dry["ir_asm_map"]))

# Query runtime telemetry and aggregated bailout hot-spots
print(fluxjit.stats())
print(fluxjit.top_bailouts())
```
