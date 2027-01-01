# Reference Counting (RC) Optimization & Borrowed-Ref Safety

## 1. Current V16 Status & Gaps

| Component | Current Code | Concrete Gap / Lagging Design |
|---|---|---|
| Scalar kernels | `crates/v16-ir/src/rep.rs` | Pure unboxed scalars (`I64`, `F64`, `Bool`) elide 100% of RC trivially because no `PyObject*` exists inside the kernel. |
| Object-level RC IR | `crates/v16-py/src/dispatch.rs` | No borrowed-ref vs owned-ref IR distinction or RC-elision pass yet; `ZERO_METRICS` hardcodes `rc_ops_elided = 0` and `rc_ops_survived = 0`. |
| Boundary RC overhead | `crates/v16-py/src/dispatch.rs` | `finish_non_ok_exit` allocates a `Vec` and `INCREF`/`DECREF`s every argument on safepoint exits. |

## 2. Verified 2024–2026 SOTA Targets & Red-Team Corrections

1. **OOPSLA 2026 Morphic Borrow+Lifetime Inference (Supersedes Perceus PLDI 2021)**:
   - **Red-team finding**: *Fully-Automatic Type Inference for Borrows with Lifetimes* (Brandon et al., Morphic, **OOPSLA 2026**) strictly outperforms Perceus (Reinking et al., PLDI 2021) — cutting **75–100% of RC increments** and achieving **1.48× geomean speedup over Perceus**.
   - **Python adaptation constraint**: Unlike pure functional languages, Python has arbitrary aliasing, `__del__` finalizers, weakrefs, and C-API calls. Any borrow inference in V16 **must** enforce conservative escape kills across `SafepointPoll` / `MayRunPython` / `MemWrite` barriers (cf. CPython `GH-138679` where `LOAD_FAST_BORROW` mishandled zero-input opcodes).
2. **Ingest CPython 3.14/3.15 `LOAD_FAST_BORROW` & Stay ABI-Bound to 3.15t BRC/DRC**:
   - CPython 3.14–3.15 emits `LOAD_FAST_BORROW` and uses **biased RC** (non-atomic owner thread), **deferred RC** (functions/modules/methods), and **immortalization** (PEP 683) under `Py_GIL_DISABLED`.
   - `PyObject*` RC in V16 must stay 100% ABI-compatible with CPython 3.15t BRC/DRC/immortalization (`conformance/semantics.md`). Note **CIRC (PLDI 2024, Jung et al.)** only applies to custom unmanaged concurrent RC structures, NOT `PyObject`.
3. **Demote `JITAtlas (2026)` Strictly to Offline CI Verifier**:
   - **Red-team catch**: `JITAtlas` (`arXiv:2611.23715`, Nov 2026) is a **source-level static analyzer** for CPython C rewrites taking **35–42 s per snapshot** (15 bugs found, 47.42% precision on 194 flagged violations) — completely unsuitable as a runtime JIT pass!
   - **Correct use**: Enforce **continuous-borrow provenance invariants** directly inside `crates/v16-ir/src/verify.rs` (fast linear IR verification) and test with `PYTHONMALLOC=debug` + refcount-delta witnesses in CI.

## 3. Open-Source References (`// Ref:`)

- Brandon et al. (OOPSLA 2026), *"Fully-Automatic Type Inference for Borrows with Lifetimes"* (Morphic)
- `python/cpython` (3.14/3.15): `Python/optimizer_analysis.c`, `Python/optimizer_bytecodes.c` (`LOAD_FAST_BORROW`), PEP 683 (immortalization), PEP 703/779 (biased/deferred RC)
- Chen & Li (`arXiv:2611.23715`, Nov 2026), *JITAtlas* (offline continuous-borrow verification properties only)

## 4. Concrete TODO Slices

- [ ] **S9a–S9b / S10**: Land `ValType::Obj` linear `Borrowed`/`Owned` epoch-kill verifier with live Python forwarded-object witness (`S9a`–`S9b`) and in-place `v16_poll` safepoint continuation (`S10`) per [`closed-loop-architecture.md`](../closed-loop-architecture.md#single-mechanism-vertical-slice-pr-plan).
- [ ] **W3-f (requires verified ownership)**: Implement full inter-block Morphic borrow+lifetime RC elision + immortal-constant skip and report genuine `rc_ops_elided` / `rc_ops_survived` metrics.
- [ ] **W3-g (requires sealed frame ownership)**: Eliminate cold side-exit `Vec` allocation + redundant `INCREF`/`DECREF` round-trips on non-in-place exits.
