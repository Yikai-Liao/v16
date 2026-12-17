// SPDX-License-Identifier: MIT
#pragma once

#ifndef PY_SSIZE_T_CLEAN
#define PY_SSIZE_T_CLEAN
#endif
#include <Python.h>

#include <cstdint>
#include <span>

#include "substrate/debug.hpp"
#include "substrate/prim/ir.hpp"
#include "substrate/prim/stepper.hpp"
#include "substrate/runtime/arena.hpp"

namespace v16::py {

/// Result code for single-pass CPython 3.15 wordcode lifting.
enum class LiftStatus : uint8_t {
    Ok                   = 0,
    UnsupportedCodeFlags = 1,
    UnsupportedOpcode    = 2,
    StackMismatch        = 3,
    VerifyFailed         = 4,
    ArenaOom             = 5,
};

/// Output bundle from lift_py315_to_prim holding arena-allocated opt_g and frozen resume graph.
struct LiftOutput {
    LiftStatus              status{LiftStatus::Ok};
    bool                    watched_builtins{false};
    uint8_t                 offending_opcode{0};
    uint32_t                offending_bc_offset{0};
    prim::prim_graph*       opt_g{nullptr};
    const prim::prim_graph* frozen_resume_g{nullptr};
    prim::verify_report     verify{};
    prim::compile_metrics   metrics{};
};

/// Lift CPython 3.15 2-byte wordcode directly into slot_ssa_builder, optimize, verify, and freeze.
[[nodiscard]] LiftOutput lift_py315_to_prim(
    PyFunctionObject*              fn,
    std::span<const prim::val_rep> param_reps,
    bool                           is_free_threaded,
    substrate::compile_arena&      arena
) noexcept;

}   // namespace v16::py
