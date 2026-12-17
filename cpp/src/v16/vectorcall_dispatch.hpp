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

/// Classify positional Python arguments into unboxed i64/f64 representations and unboxed bit/double
/// payloads. Rejects bool for i64 and rejects >64-bit overflowing ints; returns false if any arg is
/// unsupported.
[[nodiscard]] bool classify_and_unbox_args(
    PyObject* const*         args,
    size_t                   nargs,
    std::span<prim::val_rep> out_reps,
    std::span<int64_t>       out_i64,
    std::span<double>        out_f64
) noexcept;

/// Pack a v16_sig_key into a non-zero 64-bit atomic SigSlot key.
[[nodiscard]] uint64_t pack_sig_slot_key(
    std::span<const prim::val_rep> param_reps, prim::val_rep ret_rep
) noexcept;
/// Unpack the return representation encoded in a packed SigSlot key.
[[nodiscard]] prim::val_rep unpack_sig_slot_ret_rep(uint64_t key_bits) noexcept;
using WarmupCompileHook = bool (*)(FnMeta*, std::span<const prim::val_rep>) noexcept;

/// Configure the optional function warmup compiler callback.
void set_warmup_compile_hook(WarmupCompileHook hook) noexcept;

/// Metadata-specialized PEP 590 vectorcall entry.
PyObject* jit_vectorcall_meta(
    PyObject* callable, PyObject* const* args, size_t nargsf, PyObject* kwnames, FnMeta* meta
) noexcept;

/// Lock-free PEP 590 vectorcall trampoline.
PyObject* py_vectorcall_trampoline(
    PyObject* callable, PyObject* const* args, size_t nargsf, PyObject* kwnames
) noexcept;

}   // namespace v16::py
