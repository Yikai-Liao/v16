// SPDX-License-Identifier: MIT
#pragma once

// Audited D6 private-header boundary for v16::py on CPython 3.15 / 3.15t, with a zero-private-ABI
// fallback path when compiled under -DV16_PURE_PUBLIC_FALLBACK=1.

#include <cstddef>
#include <cstdint>

#include <Python.h>

namespace v16::py::island {

struct line_cursor {
    alignas(8) std::byte opaque[128]{};
    int32_t ar_start = 0;
    int32_t ar_end   = 0;
    int32_t ar_line  = 0;
    uint8_t valid    = 0;
};

struct attr_ic_info {
    bool     valid       = false;
    bool     is_slot     = false;
    uint32_t tp_version  = 0;
    int32_t  byte_offset = 0;
};

struct method_ic_info {
    bool              valid      = false;
    uint32_t          tp_version = 0;
    PyFunctionObject* fn         = nullptr;
};

struct attr_layout_info {
    bool     found       = false;
    bool     is_slot     = false;
    bool     can_store   = false;
    uint16_t slot_idx    = 0;
    int32_t  byte_offset = 0;
};

/// Return true when audited Py_BUILD_CORE capabilities are compiled in.
[[nodiscard]] bool is_active() noexcept;

/// Strip PEP 669 INSTRUMENTED_* wrappers to the underlying opcode byte.
[[nodiscard]] uint8_t deinstrument_opcode(uint8_t op) noexcept;

/// Map specialized adaptive opcodes back to base CPython 3.15 opcodes.
[[nodiscard]] uint8_t base_opcode(uint8_t op) noexcept;

/// Return inline cache size in 2-byte code units for raw_op.
[[nodiscard]] uint8_t inline_cache_units(uint8_t raw_op) noexcept;

/// Return direct pointer to 2-byte code units when island is active (nullptr on public fallback).
[[nodiscard]] const uint16_t* direct_code_units(PyCodeObject* co, Py_ssize_t& out_len) noexcept;

/// Initialize monotonic line-table cursor for co.
void init_line_cursor(PyCodeObject* co, line_cursor& cur) noexcept;

/// Advance monotonic line-table cursor to byte_off and return source line.
[[nodiscard]] int32_t advance_line_cursor(line_cursor& cur, PyCodeObject* co,
                                          int32_t byte_off, int32_t fallback_line) noexcept;

/// Read PEP 659 attribute inline cache entry following raw_op.
[[nodiscard]] attr_ic_info read_attr_ic(uint8_t raw_op, const uint16_t* cache_units) noexcept;

/// Read PEP 659 method inline cache entry following raw_op.
[[nodiscard]] method_ic_info read_method_ic(uint8_t raw_op, const uint16_t* cache_units) noexcept;

/// Resolve fixed-slot or inline-values attribute layout for (tp, name).
[[nodiscard]] attr_layout_info resolve_type_attr(PyTypeObject* tp, PyObject* name) noexcept;

/// Return a new strong reference to CPython 3.15 LOAD_COMMON_CONSTANT entry idx (0..11).
[[nodiscard]] PyObject* load_common_constant(uint32_t idx) noexcept;

/// Return pointer to ts->eval_breaker and current quiescent instrumentation_version baseline.
[[nodiscard]] const uintptr_t* eval_breaker_address(PyThreadState* ts,
                                                    uintptr_t& out_clean) noexcept;

/// Service pending signals, GIL/STW requests, and eval-breaker callbacks on ts.
[[nodiscard]] int handle_pending_eval(PyThreadState* ts) noexcept;

/// Return true if c_tracefunc, c_profilefunc, or PEP 669 monitoring is active for (ts, co).
[[nodiscard]] bool has_active_observation(PyThreadState* ts, PyCodeObject* co) noexcept;

/// Collect active PEP 669 LINE callbacks (+1 strong refs) registered for (ts, co), up to cap.
size_t collect_line_callbacks(PyThreadState* ts, PyCodeObject* co,
                              PyObject** out_cbs, size_t cap) noexcept;

/// Load a new strong reference from an unmaterialized inline-values slot (3.15 GIL & 3.15t safe).
[[nodiscard]] PyObject* load_inline_dict_value(PyObject* obj, PyTypeObject* tp,
                                               uint16_t slot_idx) noexcept;

/// Store a new value into an unmaterialized inline-values slot (3.15 GIL & 3.15t safe).
[[nodiscard]] bool store_inline_dict_value(PyObject* obj, PyTypeObject* tp,
                                           uint16_t slot_idx, PyObject* val) noexcept;

/// Materialize a plain or slotted heap instance from ordered field names and values.
[[nodiscard]] PyObject* alloc_inline_instance(PyTypeObject* tp,
                                              PyObject* const* field_names,
                                              PyObject* const* field_vals,
                                              size_t n_fields) noexcept;

/// Return stock CPython function vectorcall pointer when available without audit events.
[[nodiscard]] vectorcallfunc stock_vectorcall_ptr() noexcept;

/// Look up and bind CPython 3.15 LOAD_SPECIAL method index (0..3) on type(obj) MRO.
[[nodiscard]] PyObject* lookup_special_method(PyObject* obj, int special_idx) noexcept;

/// Populate locals and closure cells on a trace/traceback PyFrameObject.
void sync_frame_locals(PyFrameObject* frame, PyFunctionObject* func,
                       PyObject* const* locals_arr, size_t n_locals) noexcept;

/// Update a trace frame's instruction pointer so f_lineno and f_lasti track byte_off.
void sync_frame_offset(PyFrameObject* frame, PyCodeObject* co, int lasti_bytes) noexcept;

/// Materialize a CPython frame with populated locals/freevars and link it onto the raised error.
[[nodiscard]] bool attach_frame_traceback(PyFunctionObject* func, int lasti_bytes,
                                          PyObject* const* locals_arr, size_t n_locals) noexcept;

} // namespace v16::py::island
