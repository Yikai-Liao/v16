# Engine architecture

V16 is a pure-Rust workspace plus a thin C11 CPython island, with `python/v16/` as the package shell and `maturin` as the PEP 517/660 build backend. Boundaries and ceilings are enforced by [`policy.toml`](../../policy.toml), [`clippy.toml`](../../clippy.toml), and `tools/repo_guard.py`.

## Rust 5-crate DAG & `unsafe` fence

```text
v16-macros -> v16-ir -> v16-codegen -> v16-py <- v16-codepool
```

- **Pure crates (`#![forbid(unsafe_code)]`)**: `v16-macros` (IR proc-macros), `v16-ir` (7-op orthogonal PrimIR graph, verifier, oracle), `v16-codegen` (`TargetIsa`, `regalloc2`, `asmkit-rs`, `x86_64`/`aarch64` emitters).
- **Capped `unsafe` crates**: `v16-codepool` (W^X slabs, `.eh_frame`, symbol table) and `v16-py` (`_v16` cdylib exporting `PyInit__v16`), ratcheted by `max_unsafe_codepool` and `max_unsafe_py` in `bench/ratchet.json`.

## PyO3 + C11 island hybrid boundary

- **Cold / control plane (`enable`, `disable`, `inspect`, `compile_dry_run`, `abi_layout`, debug controls)**: buy `pyo3 0.30` (`Python<'py>`, `Bound<'py, T>`, `PyResult<T>`, `#[pymodule(gil_used = false)]`, `#[pyfunction]`).
- **Hot `vectorcall` path**: direct `pyo3::ffi` plus C11 island unboxers (zero PyO3 wrapper overhead); every `#[no_mangle] extern "C" fn` wraps its body in `ffi_guard!` (or marks `// FFI_NO_PANIC_PURE_C`).
- **Multi-version CPython (`3.12`–`3.15` / `3.13t`–`3.15t`) isolation**:
  - Stable ABI header `crates/v16-py/c_island/v16_py_island.h`: `V16CanonicalOp`, `caps` bitmask, and field-by-field ABI parity check.
  - One C11 TU per minor version (`c_island/py315.c`; later `py312.c`–`py314.c`), selected by `build.rs` via `pyo3-build-config`. `-DPy_BUILD_CORE=1` is passed **only** to that TU.
  - Safe Rust facade `crates/v16-py/src/island.rs` binds C11 symbols to `pyo3::Python<'py>` (`!Send + !Sync` `ThreadEvalBreaker<'py>`, `CodeIter<'py>`). `lifter.rs`, `v16-ir`, and `v16-codegen` stay 100% version-agnostic.

## Coexistence requirements for native entry

A vectorcall that returns directly from machine code creates no Python frame for a PEP 523 evaluator to inspect. A clean PEP 669 mask does not prove the default evaluator is active. Check the interpreter's evaluator independently on each entry, including cached calls, wide signatures and explicit dispatch. When a foreign evaluator owns the frame, preserve the original call and let CPython dispatch it. Do not overwrite, chain or identify the evaluator by package name. Recheck eligibility after removal and before any future OSR or poll continuation.

Validate cold install, attachment after warmup, removal and reattachment on both ABIs. Require a recorder to see the frame, no native credit during interception and native recovery afterward. The entry-slice owner must record the Python, ABI, PyTorch wheel, backend and reproduction command for each run. Start with Linux x86-64 CPython 3.15 and a matching CPU wheel; report absent wheels or unsupported backends as unverified. Exercise TorchDynamo on a workload that reaches a target independently witnessed native without the evaluator. Confirm interception of that same target, comparing graph capture, graph breaks, results and gradients to a stock run. Test operator tracing separately: a frame-hook test alone does not establish TorchScript, export, profiling or backend compatibility.

## Rust idiom conventions

Enforced mechanically by `tools/repo_guard.py` (Traps 1–16) and [`clippy.toml`](../../clippy.toml):

- **Namespaces over C prefixes**: no `v16_` prefix on Rust `macro_rules!` or `#[proc_macro*]` functions (use `v16_macros::define_ops!`, `pyo3::pyfunction`).
- **Collections**: prefer `stria::FlatMap`/`FlatSet` (or `BTreeMap`/`BTreeSet` when ordered) over `std::collections::HashMap`/`HashSet`.
- **Version fence**: zero `#if`/`#ifdef PY_VERSION_HEX` in `c_island/*.c`; zero `internal/pycore_` includes outside `c_island/`; zero raw opcode/version symbols in pure compiler/runtime crates.
- **FFI encapsulation**: only `crates/v16-py/src/island.rs` may declare `extern "C"` `fn v16_*`.
- **Targets & runtime deps**: 64-bit targets only (`x86_64`/`aarch64`, future `riscv64`/`loongarch64`; 32-bit rejected via `compile_error!`). No `mimalloc`, disk `.v16cache`, or `z3-sys` in Cargo.

Semantics, refcounts, and deopt contracts live in [conformance/semantics.md](../../conformance/semantics.md); rejected alternatives and pinned dependency pitfalls live in [decisions.md](decisions.md). Core SLOC scope: [`policy.toml`](../../policy.toml) (`tools/repo_guard.py --sloc`).
