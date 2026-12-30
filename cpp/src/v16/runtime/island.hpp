// SPDX-License-Identifier: MIT
#pragma once

// Isolated private-header boundary for CPython 3.15 / 3.15t wordcode metadata,
// eval_breaker polling, monitoring dispatch, and internal ABI layout offsets.

#include <cstddef>
#include <cstdint>

#include <Python.h>

namespace v16::py::island {

/// Map instrumented or specialized adaptive opcodes back to base CPython 3.15 opcodes.
[[nodiscard]] uint8_t base_opcode(uint8_t op) noexcept;

/// Return inline cache size in 2-byte code units for raw_op.
[[nodiscard]] uint8_t inline_cache_units(uint8_t raw_op) noexcept;

/// Return direct pointer to 2-byte code units and set out_len in 2-byte code units.
[[nodiscard]] const uint16_t* direct_code_units(PyCodeObject* co, Py_ssize_t& out_len) noexcept;

/// Anchor the interpreter's main-thread eval_breaker pointer so worker-thread compiles never dangle.
void init_eval_breaker_anchor() noexcept;

/// Return a lifetime-safe eval_breaker address, its masked clean baseline, and optional dynamic baseline pointer.
[[nodiscard]] const uintptr_t* eval_breaker_address(
    uintptr_t& out_clean, const uintptr_t** out_clean_addr = nullptr
) noexcept;

/// Advance the shared clean eval_breaker baseline after monitoring detaches completely.
void sync_clean_eval_breaker() noexcept;

/// Run CPython pending signals, GC, GIL drop, and async exception checks on the current thread.
[[nodiscard]] int handle_pending_eval() noexcept;

/// Return true if tracing, profiling, or sys.monitoring events are active globally or on co.
[[nodiscard]] bool has_active_observation(PyCodeObject* co) noexcept;

/// Fire active sys.monitoring.events.LINE callbacks for co at lineno; sets out_disabled if all disable.
[[nodiscard]] int fire_line_event(PyCodeObject* co, int32_t lineno, bool& out_disabled) noexcept;

/// Return actual offsetof(PyDictValues, valid) from CPython 3.15 internal headers.
[[nodiscard]] size_t pydictv_valid_offset() noexcept;

/// Return actual offsetof(PyDictValues, values) from CPython 3.15 internal headers.
[[nodiscard]] size_t pydictv_values_offset() noexcept;

}   // namespace v16::py::island
