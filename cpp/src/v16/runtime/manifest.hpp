// SPDX-License-Identifier: MIT
#pragma once

#include <vector>

#include <Python.h>

#include "substrate/abi.hpp"

namespace v16::py {

/** A nonzero decref_pmost result leaves the reference for a synchronized decref_cabi. */
[[nodiscard]] const v16_rc_contract& host_rc_contract() noexcept;

/** Probe with an attached thread. Allocation failure leaves a Python error set. */
[[nodiscard]] v16_int_layout_desc probe_int_layout_desc() noexcept;

/** Decode in table order, leaving out unchanged on failure. The lifter maps byte targets to
 * blocks and verifies instruction boundaries and incoming stack shapes before publication.
 */
[[nodiscard]] bool decode_exception_table(PyCodeObject* code, std::vector<v16_exc_range>& out);

}   // namespace v16::py
