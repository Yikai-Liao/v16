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

[[nodiscard]] bool classify_and_unbox_args(
    PyObject* const*         args,
    size_t                   nargs,
    std::span<prim::val_rep> out_reps,
    std::span<int64_t>       out_i64,
    std::span<double>        out_f64,
    size_t*                  out_fp_mask = nullptr
) noexcept;
[[nodiscard]] uint64_t pack_sig_slot_key(
    std::span<const prim::val_rep> param_reps, prim::val_rep ret_rep
) noexcept;
[[nodiscard]] prim::val_rep unpack_sig_slot_ret_rep(uint64_t key_bits) noexcept;
using WarmupCompileHook = bool (*)(FnMeta*, std::span<const prim::val_rep>) noexcept;
void      set_warmup_compile_hook(WarmupCompileHook hook) noexcept;
PyObject* jit_vectorcall_meta(
    PyObject* callable, PyObject* const* args, size_t nargsf, PyObject* kwnames, FnMeta* meta
) noexcept;
PyObject* py_vectorcall_trampoline(
    PyObject* callable, PyObject* const* args, size_t nargsf, PyObject* kwnames
) noexcept;

}   // namespace v16::py
