#pragma once

/**
 * Direct native `fn->vectorcall` thunk builder, atomic vectorcall swap helpers, and
 * CPython vectorcall argument resolution utilities.
 *
 * Hides:
 *   - Per-unit compiled `VectorcallEntry` emission via `MachProgram` + `ExecutablePool`;
 *   - Lock-free `std::atomic_ref<vectorcallfunc>` release/acquire swaps on CPython 3.15t;
 *   - Positional default-argument staging and CPython bytecode eligibility filtering.
 *
 * Caller contract:
 *   `WatcherGraph` owns trampoline dispatch callbacks (`v16_vc_slow_dispatch`,
 *   `v16_vc_slow_return`) and installs `unit.vectorcall_entry` after
 *   `materialize_unit_bundle` succeeds.
 *
 * Failure semantics:
 *   `materialize_unit_bundle` returns `false` on codegen/materialization failure without
 *   modifying `fn->vectorcall`; callers fall back to `orig_vectorcall`.
 */

#ifndef PY_SSIZE_T_CLEAN
#define PY_SSIZE_T_CLEAN
#endif
#include <Python.h>

#include <atomic>
#include <cstddef>
#include <cstdint>

#include "pyjit/flat_ssa.hpp"
#include "substrate/compile_arena.hpp"

namespace v16::pyjit {

/**
 * Emit `VectorcallEntry` into `arena` and materialize the entire co-located bundle
 * `[VectorcallEntry (0), FastEntry/OuterGuard (1)(, InnerUnboxed (2))]` in ONE
 * `ExecutableCode::materialize()` call (1 lock, 1 W^X toggle, 1 icache flush,
 * direct PC-relative `bl`/`call rel32` across entries).
 */
[[nodiscard]] bool materialize_unit_bundle(
    v16::substrate::CompileArena& arena,
    CompiledPyUnit& unit,
    const v16::substrate::CompiledArtifact& fast_art,
    const v16::substrate::CompiledArtifact* inner_art = nullptr,
    const v16::substrate::InspectArtifact* fast_inspect = nullptr,
    const v16::substrate::InspectArtifact* inner_inspect = nullptr) noexcept;

/** Atomically install `vc` and `func_ver` on `fn` (release-ordered on CPython 3.15t). */
void store_fn_vectorcall(PyFunctionObject* fn, vectorcallfunc vc, uint32_t func_ver) noexcept;

/** Read `fn->vectorcall` (acquire-ordered on CPython 3.15t). */
[[nodiscard]] vectorcallfunc load_fn_vectorcall(PyFunctionObject* fn) noexcept;

/** Check whether `co` satisfies V16 signature and bytecode JIT eligibility rules. */
[[nodiscard]] bool is_code_jit_eligible(PyCodeObject* co, bool& out_has_loop, bool explicit_jit) noexcept;

/** Check whether `fn` carries PEP 649/749 or legacy dict annotations. */
[[nodiscard]] bool function_has_annotations(PyFunctionObject* fn) noexcept;

/** Resolve positional arguments (applying `func_defaults` if needed); returns nullptr on kwargs/arity mismatch. */
[[nodiscard]] const PyObject* const* resolve_vectorcall_args(
    PyFunctionObject* fn, PyCodeObject* co, PyObject* const* args,
    Py_ssize_t nargs, PyObject* kwnames, PyObject* buf[16], Py_ssize_t& out_n) noexcept;

} // namespace v16::pyjit

extern "C" {
PyObject* v16_warmup_trampoline(PyObject* callable, PyObject* const* args, size_t nargsf, PyObject* kwnames);
PyObject* v16_invalidated_trampoline(PyObject* callable, PyObject* const* args, size_t nargsf, PyObject* kwnames);
PyObject* v16_vc_slow_dispatch(PyObject* callable, PyObject* const* args, size_t nargsf, PyObject* kwnames, void* unit_raw);
PyObject* v16_vc_slow_return(PyObject* callable, PyObject* const* args, void* unit_raw, int64_t bcode);
} // extern "C"
