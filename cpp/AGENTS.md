# Working on the C++20 engine and substrate

The C++20 codebase in `cpp/` is split into two strict layers: `v16_substrate` (`cpp/include/substrate/`, `cpp/src/substrate/`), a language-neutral 64-bit native codegen and SIMD runtime, and `_v16` (`cpp/include/v16/`, `cpp/src/v16/`), the CPython 3.15+ speculative SSA compiler and extension module. The repository [instructions](../AGENTS.md) and [semantics](../conformance/semantics.md) apply alongside the rules below. `cpp/CLAUDE.md` is a symlink to this file; edit `cpp/AGENTS.md` directly.

## Layer and substrate rules

- **Zero `<Python.h>` in `v16_substrate`.** Files under `cpp/include/substrate/` and `cpp/src/substrate/` must never include `<Python.h>`, `cpython/*`, or `v16/*`. Enforced mechanically by `policy.toml` (`substrate-zero-python`).
- **Mandatory Google Highway.** Google Highway is an unconditional core dependency discovered via `find_package(hwy)` -> `PkgConfig` -> `find_path` -> `FetchContent` fallback; never introduce an optional-Highway CMake toggle or scalar-only build mode. Hand-written SIMD micro-kernels live in `cpp/src/substrate/tile_kernels.cpp` (`#define HWY_TARGET_INCLUDE "cpp/src/substrate/tile_kernels.cpp"`).
- **Dual-ISA symmetry and zero `nop`s.** Every `MachOp` in `cpp/include/substrate/mach_ir.hpp` must lower identically on `arm64` (`emit_arm64.cpp`) and `x86_64` (`emit_x86_64.cpp`) with exact caller-saved register and frame-pointer preservation, and strictly zero `nop` padding instructions.
- **W^X executable memory discipline.** Executable pages and type-stable `compiled_unit` headers are owned exclusively by `code_pool` (`cpp/src/substrate/runtime/code_pool.cpp`), using per-thread `MAP_JIT` + RAII `pthread_jit_write_protect_np` on macOS ARM64 and `memfd_create` permanent RW/RX dual-mapping on Linux, per-slab `.eh_frame` DWARF registration, and explicit instruction-cache invalidation before execution. Never allocate RWX pages.
- **Bedrock integration.** Scratch consumers include `<dct8/lexical_arena.hpp>` directly via the `dct8::dct8` CMake target (`unipar` discovery in `CMakeLists.txt` is retained only for Foundry baseline build compatibility). Preserve portable CMake discovery without machine-local paths.
- **Single bytecode authority in `_v16`.** Every CPython 3.15+ bytecode scan goes through `rt::for_each_bytecode` (`EXTENDED_ARG`-exact). Never bypass watcher epochs, borrowed-slot refcount invariants, or `verify_mach_program`.
- **Hash containers (`stria` / `ankerl::unordered_dense`).** Never include `<unordered_map>` or `<unordered_set>` under `cpp/include/` or `cpp/src/` (enforced mechanically by `policy.toml` `no-std-unordered-containers`). Use `stria::flat_map` / `stria::ordered_map` (or `ankerl::unordered_dense::map` / `set` / `segmented_map` where still used during migration).
- **Deep-module SLOC discipline.** Prefer clean, cohesive deep modules over artificial per-file line splitting; track net handwritten Core Engine SLOC with `bun run --silent tools code origin/main --text` and generalize passes rather than adding workload-specific special cases.

## Universal C++20 standards

- **Formatting and static analysis.** [`.clang-format`](../.clang-format) owns layout (LLVM-based, 4-space indent, 100 columns, `PointerAlignment: Left`, `SortIncludes: Never`, `Standard: c++20`); [`.clang-tidy`](../.clang-tidy) enforces static safety and naming (`clang-format` / `clang-tidy` with `build/compile_commands.json`). Apply formatting to new and edited code without reformatting unrelated legacy blocks.
- **Compiler floor and warnings.** Target C++20 (`cxx_std_20`, GCC 11+, Clang 15+, MSVC 2022, macOS 13.0+ libc++) with `-Wall -Wextra -Wpedantic -Werror=switch` on GCC/Clang (`/W4 /utf-8 /permissive-` on MSVC; `-Werror` / `/WX` when `V16_WARNINGS_AS_ERRORS=ON`). Never mutate global `CMAKE_CXX_FLAGS_*`.
- **Naming.** `PascalCase` for types, concepts, enums, enumerators, and template parameters; `snake_case` for functions, variables, and public struct fields (no `get_` prefix, no `*_inplace`); `snake_case_` (trailing underscore) for private class members; `UPPER_CASE` for `constexpr`/`static const` constants and tables; `V16_UPPER_CASE` for macros; `snake_case.hpp`/`.cpp` for files; `is_*`/`has_*` for domain predicates. Never use leading `_` + uppercase or `__`.
- **Namespaces and headers.** Use `v16::substrate` / `v16` (and `::detail` for internals). No `using namespace` in headers; no `namespace std` injection. Use `#pragma once` only in C++ headers (strict `#ifndef V16_*_H` in pure C headers). Order includes strictly by IWYU in four blank-line-separated alphabetical groups: (1) own header, (2) C/C++ stdlib `<...>`, (3) third-party `<...>`, (4) project `"..."`. Keep public headers free of private dependencies (`hwy/*`, `<Python.h>`, `nanobind`).
- **Ownership, views, and classes.** Values own; views borrow. Prefer value semantics and Rule of Zero. No raw `new`/`delete`/`malloc` outside encapsulated allocator, arena, or `code_pool` primitives. `std::span`/`std::string_view` are borrowed parameters/locals unless explicitly documented as caller-pinned zero-copy views. Mark single-argument constructors `explicit`; forbid implicit conversion operators. Pass cheap types/views by value, larger inputs by `const&`, consumed sinks by `&&`; return values rather than out-parameters; use aggregate `*Options` structs or `enum class` rather than boolean flag chains.
- **CQS, errors, and `noexcept`.** Follow Command-Query Separation: mutators are plain verbs returning `void` with strong exception safety; producers are `[[nodiscard]] const` returning a new value. Validate at boundaries and trust invariants inside. Core code never prints to `stdout`/`stderr` (route diagnostics through `<substrate/debug.hpp>` and `sym_arena`). Zero C++ exceptions across `extern "C"` or CPython C-API boundaries (`try/catch(...)` + `PyErr_SetString` or status code). Mark `noexcept` only where throwing is impossible (moves, `swap`, destructors, infallible kernels).
- **Integers, casts, macros, and banned features.** Use checked arithmetic / `std::in_range` before narrowing or unsigned subtraction. Use named casts (`static_cast`, `std::bit_cast`); forbid C-style casts and union/`reinterpret_cast` type punning (allow `reinterpret_cast` only at explicit byte/MMU/JIT/CPython-ABI boundaries with alignment and aliasing comments). Prefer templates, concepts, `if constexpr`, and fold expressions over macros; keep macros limited to `V16_*` platform/compiler conditionals. Forbid RTTI/`dynamic_cast`, virtual inheritance, `<iostream>` in core headers, and C++20 modules.
- **Comments.** Write NumPy-style `/** ... */` interface comments (`Parameters`, `Returns`, `Throws`, `Notes`) on public C++ APIs; use `//` body comments for non-obvious invariants, units, ownership, and alignment/aliasing.

## Validation

Run from the repository root:

```sh
uv sync --locked --no-editable
uv run cmake -B build -DCMAKE_BUILD_TYPE=Release
uv run cmake --build build -j 8 --target test_substrate
./build/test_substrate
uv run python tests/test_v16.py
uv run python tests/test_wheel_compat.py
```

When changing `cpp/src/substrate/` or `cpp/src/v16/`, also run `v16.verify(...)` on affected workloads to confirm symmetric `arm64`/`x86_64` dry-run codegen, zero `nop`s, CPython oracle equivalence, and `sys.getrefcount` invariance.
