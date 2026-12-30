# Engine architecture

V16 is transitioning to a Rust workspace plus a thin C11 CPython island, with `python/v16/` as the package shell. Boundaries and ceilings are enforced by [`policy.toml`](../../policy.toml), [`clippy.toml`](../../clippy.toml), and `tools/repo_guard.py`.

## Rust 5-crate DAG & `unsafe` fence

```text
v16-macros -> v16-ir -> v16-codegen -> v16-py <- v16-codepool
```

- **Pure crates (`#![forbid(unsafe_code)]`)**: `v16-macros` (IR/dict proc-macros), `v16-ir` (PrimIR graph, verifier, ownership), `v16-codegen` (MachIR, `regalloc2`, `asmkit-rs`, emitters). Future `v16-simd` joins in Slice 4 only with a live Python caller.
- **Capped `unsafe` crates**: `v16-codepool` (W^X slabs, `.eh_frame`, symbol table) and `v16-py` (`_v16_rs` cdylib), ratcheted by `max_unsafe_codepool` and `max_unsafe_py` in `bench/ratchet.json`.

## PyO3 + C11 island hybrid boundary

- **Cold / control plane (`enable`, `disable`, `inspect`, `dry_run`, `abi_layout`)**: buy `pyo3 0.30` (`Python<'py>`, `Bound<'py, T>`, `PyResult<T>`, `#[pymodule(gil_used = false)]`, `#[pyfunction]`, `#[derive(IntoPyObject)]`).
- **Hot `vectorcall` path**: direct `pyo3::ffi` plus C11 island unboxers (zero PyO3 wrapper overhead); every `#[no_mangle] extern "C" fn` wraps its body in `ffi_guard!` (or marks `// FFI_NO_PANIC_PURE_C`).
- **Multi-version CPython (`3.12`–`3.15` / `3.13t`–`3.15t`) isolation**:
  - Stable ABI header `crates/v16-py/c_island/v16_py_island.h`: `V16CanonicalOp`, `caps` bitmask, and `struct_size` assertion.
  - One C11 TU per minor version (`c_island/py315.c`, replacing current `cpython_core_island.c`; later `py312.c`–`py314.c`), selected by `build.rs` via `pyo3-build-config`. `-DPy_BUILD_CORE=1` is passed **only** to that TU.
  - Safe Rust facade `crates/v16-py/src/island.rs` binds C11 symbols to `pyo3::Python<'py>` (`!Send + !Sync` `ThreadEvalBreaker<'py>`, `CodeIter<'py>`). `lifter.rs`, `v16-ir`, and `v16-codegen` stay 100% version-agnostic.

## Rust idiom conventions

Enforced mechanically by `tools/repo_guard.py` (Traps 1–16) and [`clippy.toml`](../../clippy.toml):

- **Namespaces over C prefixes**: no `v16_` prefix on Rust `macro_rules!` or `#[proc_macro*]` functions (use `v16_macros::define_ops!`, `pyo3::pyfunction`).
- **Collections**: prefer `stria::FlatMap`/`FlatSet` (or `BTreeMap`/`BTreeSet` when ordered) over `std::collections::HashMap`/`HashSet`.
- **Version fence**: zero `#if`/`#ifdef PY_VERSION_HEX` in `c_island/*.c`; zero `internal/pycore_` includes outside `c_island/`; zero raw opcode/version symbols (`PY_VERSION_HEX`, `LOAD_FAST_BORROW`, `LOAD_COMMON_CONSTANT`, `STORE_FAST_STORE_FAST`, `LOAD_SMALL_INT`) in pure compiler/runtime crates.
- **FFI encapsulation**: once `island.rs` exists, no other `.rs` file under `crates/` may declare `extern "C"` `fn v16_*`.
- **Targets & runtime deps**: 64-bit targets only (`x86_64`/`aarch64`, future `riscv64`/`loongarch64`; 32-bit rejected via `compile_error!`). No `mimalloc` global allocator, disk `.v16cache`, or `z3-sys` in Cargo (`leanker` stays optional; SMT validation runs offline in Python nightly).

## Retiring legacy engine

`cpp/` (`_v16` + `v16_substrate`, C++20) is the retiring legacy engine kept for parity until Slice 2 cutover and removal. Semantics, refcounts, and deopt contracts live in [conformance/semantics.md](../../conformance/semantics.md). Core SLOC scope: [`policy.toml`](../../policy.toml) (`tools/repo_guard.py --sloc`).
