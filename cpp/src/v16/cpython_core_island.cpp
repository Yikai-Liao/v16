// SPDX-License-Identifier: MIT
// Sole Py_BUILD_CORE translation unit in V16 isolating internal CPython opcode metadata headers.
#define PY_SSIZE_T_CLEAN
#define Py_BUILD_CORE   // SOLE_CORE_ISLAND

#include "runtime/island.hpp"

#include <algorithm>
#include <cstdint>

#include <Python.h>
#include <opcode_ids.h>
#include <internal/pycore_code.h>
#include <internal/pycore_instruments.h>
#define NEED_OPCODE_METADATA
#include <internal/pycore_opcode_metadata.h>

namespace v16::py::island {

/// Strip PEP 669 monitoring wrappers and adaptive specialization back to base opcode.
uint8_t base_opcode(uint8_t op) noexcept {
    const uint8_t u   = _PyCode_Deinstrument(op);
    const uint8_t raw = u != 0u ? u : op;
    const uint8_t d   = _PyOpcode_Deopt[raw];
    return d != 0u ? d : raw;
}

/// Return inline cache unit count for an instrumented or specialized opcode byte.
uint8_t inline_cache_units(uint8_t raw_op) noexcept {
    const uint8_t u   = _PyCode_Deinstrument(raw_op);
    const uint8_t raw = u != 0u ? u : raw_op;
    return std::max(_PyOpcode_Caches[raw], _PyOpcode_Caches[base_opcode(raw)]);
}

/// Return direct pointer to 2-byte wordcode stream inside PyCodeObject.
const uint16_t* direct_code_units(PyCodeObject* co, Py_ssize_t& out_len) noexcept {
    if (!co) {
        out_len = 0;
        return nullptr;
    }
    out_len = Py_SIZE(co);
    return reinterpret_cast<const uint16_t*>(_PyCode_CODE(co));
}

}   // namespace v16::py::island
