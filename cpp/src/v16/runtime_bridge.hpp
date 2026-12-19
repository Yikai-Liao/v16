// SPDX-License-Identifier: MIT
#pragma once

#ifndef PY_SSIZE_T_CLEAN
#define PY_SSIZE_T_CLEAN
#endif
#include <Python.h>

#include <cstdint>
#include <span>

#include "registry.hpp"
#include "substrate/mach_ir.hpp"
#include "substrate/prim/lower.hpp"

namespace v16::py {

struct PyDeoptContext {
    const prim::prim_graph* frozen_resume_g{nullptr};
    prim::val_rep           ret_rep{prim::val_rep::void_};
};

void                   init_small_int_cache() noexcept;
[[nodiscard]] uint64_t py_box_i64(int64_t v) noexcept;
[[nodiscard]] uint64_t py_box_f64(double v) noexcept;
[[nodiscard]] int64_t  py_unbox_i64(uint64_t raw_obj, int32_t* err_out) noexcept;
[[nodiscard]] double   py_unbox_f64(uint64_t raw_obj, int32_t* err_out) noexcept;
[[nodiscard]] bool     find_return_rep(const prim::prim_graph& g, prim::val_rep& out) noexcept;
[[nodiscard]] prim::lower_env make_py_lower_env(PyDeoptContext* deopt_ctx = nullptr) noexcept;
[[nodiscard]] uint32_t        py_on_deopt_spill_frame(
    const substrate::deopt_spill_frame* frame, void* deopt_ctx
) noexcept;
[[nodiscard]] bool try_compile_and_install_sig(
    FnMeta* meta, std::span<const prim::val_rep> param_reps
) noexcept;

}   // namespace v16::py
