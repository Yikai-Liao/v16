// SPDX-License-Identifier: MIT
#pragma once

#ifndef PY_SSIZE_T_CLEAN
#define PY_SSIZE_T_CLEAN
#endif
#include <Python.h>

#include <cstdint>
#include <span>
#include <vector>

#include "substrate/debug.hpp"
#include "substrate/prim/ir.hpp"
#include "substrate/prim/stepper.hpp"
#include "substrate/runtime/arena.hpp"

namespace v16::py {

struct FnMeta;

/// Result code for single-pass CPython 3.15 wordcode lifting.
enum class LiftStatus : uint8_t {
    Ok                   = 0,
    UnsupportedCodeFlags = 1,
    UnsupportedOpcode    = 2,
    StackMismatch        = 3,
    VerifyFailed         = 4,
    ArenaOom             = 5,
};

struct WatchSubRef {
    PyObject* dict = nullptr;
    PyObject* key = nullptr;
};

/// Output bundle from lift_py315_to_prim holding arena-allocated opt_g and frozen resume graph.
struct LiftOutput {
    LiftStatus              status{LiftStatus::Ok};
    bool                    watched_builtins{false};
    PyObject*               pinned_const{nullptr};
    uint8_t                 offending_opcode{0};
    uint32_t                offending_bc_offset{0};
    prim::prim_graph*       opt_g{nullptr};
    const prim::prim_graph* frozen_resume_g{nullptr};
    prim::verify_report     verify{};
    prim::compile_metrics    metrics{};
    std::vector<WatchSubRef> acquired_watches;
};

using RepSpan = std::span<const prim::val_rep>;

/// Eagerly cache true stdlib math and builtin method identities before user sys.modules mutations.
void init_stdlib_intrinsics() noexcept;

/// Lift CPython 3.15 wordcode into slot_ssa_builder, optimize, verify, and freeze resume_g.
void release_acquired_watches(LiftOutput& out) noexcept;
void rollback_acquired_watches(FnMeta* meta, LiftOutput& out) noexcept;

[[nodiscard]] LiftOutput lift_py315_to_prim(
    PyFunctionObject* fn, RepSpan param_reps, bool is_free_threaded, substrate::compile_arena& arena,
    bool install_watchers = true
) noexcept;

}   // namespace v16::py
