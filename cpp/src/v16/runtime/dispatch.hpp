// SPDX-License-Identifier: MIT
#pragma once

// CPython 3.15 vectorcall entrypoints, 4-slot polymorphic sig_table lookup, and callee compilation.

#include <cstdint>

#include <Python.h>

#include "runtime/registry.hpp"

namespace v16::py {

[[nodiscard]] prim::sig_key compute_call_sig_key(PyObject* const* args, Py_ssize_t nargs,
                                                 bool specialize_scalars) noexcept;

PyObject* warmup_vectorcall(PyObject* callable, PyObject* const* args,
                            size_t nargsf, PyObject* kwnames) noexcept;
PyObject* jit_vectorcall(PyObject* callable, PyObject* const* args,
                         size_t nargsf, PyObject* kwnames) noexcept;

[[nodiscard]] substrate::compiled_unit* ensure_callee_unit(
    PyFunctionObject* callee_fn, const prim::val_rep* arg_reps,
    uint8_t arity, uint8_t expected_rets) noexcept;

} // namespace v16::py
