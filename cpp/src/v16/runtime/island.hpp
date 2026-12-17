// SPDX-License-Identifier: MIT
#pragma once

// Audited D6 private-header boundary for v16::py on CPython 3.15 / 3.15t, with a zero-private-ABI
// fallback path when compiled under -DV16_PURE_PUBLIC_FALLBACK=1.

#include <cstddef>
#include <cstdint>

#include <Python.h>

namespace v16::py::island {

/// Return true when audited Py_BUILD_CORE capabilities are compiled in.
[[nodiscard]] bool is_active() noexcept;

/// Return whether the current interpreter has the GIL enabled at runtime.
[[nodiscard]] bool is_gil_enabled_runtime() noexcept;

/// Strip PEP 669 INSTRUMENTED_* wrappers to the underlying opcode byte.
[[nodiscard]] uint8_t deinstrument_opcode(uint8_t op) noexcept;

/// Map specialized adaptive opcodes back to base CPython 3.15 opcodes.
[[nodiscard]] uint8_t base_opcode(uint8_t op) noexcept;

/// Return inline cache size in 2-byte code units for raw_op.
[[nodiscard]] uint8_t inline_cache_units(uint8_t raw_op) noexcept;

/// Return direct pointer to 2-byte code units when island is active (nullptr on public fallback).
[[nodiscard]] const uint16_t* direct_code_units(PyCodeObject* co, Py_ssize_t& out_len) noexcept;

/// Return a new strong reference to CPython 3.15 LOAD_COMMON_CONSTANT entry idx (0..11).
[[nodiscard]] PyObject* load_common_constant(uint32_t idx) noexcept;

/// Return pointer to ts->eval_breaker and current quiescent instrumentation_version baseline.
[[nodiscard]] const uintptr_t* eval_breaker_address(PyThreadState* ts,
                                                    uintptr_t& out_clean) noexcept;

/// Service pending signals, GIL/STW requests, and eval-breaker callbacks on ts.
[[nodiscard]] int handle_pending_eval(PyThreadState* ts) noexcept;

/// Return true if c_tracefunc, c_profilefunc, or PEP 669 monitoring is active for (ts, co).
[[nodiscard]] bool has_active_observation(PyThreadState* ts, PyCodeObject* co) noexcept;

/// Load a new strong reference from an unmaterialized inline-values slot (3.15 GIL & 3.15t safe).
[[nodiscard]] PyObject* load_inline_dict_value(PyObject* obj, PyTypeObject* tp,
                                               uint16_t slot_idx) noexcept;

/// Materialize a CPython frame with populated locals/freevars and link it onto the raised error.
[[nodiscard]] bool attach_frame_traceback(PyFunctionObject* func, int lasti_bytes,
                                          PyObject* const* locals_arr, size_t n_locals) noexcept;

} // namespace v16::py::island
