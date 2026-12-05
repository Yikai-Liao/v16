#pragma once

#define PY_SSIZE_T_CLEAN
#include <Python.h>

namespace fulmen::pyjit {

int jit_accelerated_list_sort(PyObject* list_obj, PyObject* key_fn, int reverse);
extern "C" PyObject* fulmen_rt_list_sort(PyObject* list_obj, PyObject* key_fn, int64_t reverse);

} // namespace fulmen::pyjit
