// SPDX-License-Identifier: MIT
#pragma once

// Isolated private-header boundary for CPython 3.15 / 3.15t wordcode metadata access.

#include <cstdint>

#include <Python.h>

namespace v16::py::island {

/// Map instrumented or specialized adaptive opcodes back to base CPython 3.15 opcodes.
[[nodiscard]] uint8_t base_opcode(uint8_t op) noexcept;

/// Return inline cache size in 2-byte code units for raw_op.
[[nodiscard]] uint8_t inline_cache_units(uint8_t raw_op) noexcept;

/// Return direct pointer to 2-byte code units and set out_len in 2-byte code units.
[[nodiscard]] const uint16_t* direct_code_units(PyCodeObject* co, Py_ssize_t& out_len) noexcept;

}   // namespace v16::py::island
