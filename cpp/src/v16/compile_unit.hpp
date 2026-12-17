// SPDX-License-Identifier: MIT
#pragma once

#ifndef PY_SSIZE_T_CLEAN
#define PY_SSIZE_T_CLEAN
#endif
#include <Python.h>

#include <cstdint>
#include <span>

#include "registry.hpp"
#include "substrate/prim/ir.hpp"

namespace v16::py {

/// Register a Python function with the native warmup dispatcher after init_registry_watchers.
[[nodiscard]] FnMeta* instrument_function(
    PyFunctionObject* fn, int32_t warmup_override = -1
) noexcept;

/// Compile the requested scalar signature and install it in a free SigSlot.
[[nodiscard]] bool try_compile_and_install_sig(
    FnMeta* meta, std::span<const prim::val_rep> param_reps
) noexcept;

}   // namespace v16::py
