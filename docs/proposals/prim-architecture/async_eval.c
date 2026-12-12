// SPDX-License-Identifier: MIT
// Isolated cost experiment only. Never inspect, retain or advance the frame.
#include <Python.h>

static PyObject *forward(PyThreadState *ts, struct _PyInterpreterFrame *frame, int exc) {
    return _PyEval_EvalFrameDefault(ts, frame, exc);
}

static PyObject *set_forwarding(PyObject *self, PyObject *enabled) {
    (void)self;
    if (!PyBool_Check(enabled)) {
        return PyErr_Format(PyExc_TypeError, "expected bool");
    }
    PyInterpreterState *interp = PyInterpreterState_Get();
    _PyFrameEvalFunction expected = enabled == Py_True ? _PyEval_EvalFrameDefault : forward;
    _PyFrameEvalFunction target = enabled == Py_True ? forward : _PyEval_EvalFrameDefault;
    if (_PyInterpreterState_GetEvalFrameFunc(interp) != expected) {
        return PyErr_Format(PyExc_RuntimeError, "refusing to replace an unexpected evaluator");
    }
    _PyInterpreterState_SetEvalFrameFunc(interp, target);
    if (_PyInterpreterState_GetEvalFrameFunc(interp) != target) {
        return PyErr_Format(PyExc_RuntimeError, "evaluator transition failed");
    }
    Py_RETURN_NONE;
}

static PyMethodDef methods[] = {
    {"set_forwarding", set_forwarding, METH_O, NULL},
    {NULL, NULL, 0, NULL},
};

static PyModuleDef_Slot slots[] = {
#ifdef Py_GIL_DISABLED
    {Py_mod_gil, Py_MOD_GIL_NOT_USED},
#endif
    {0, NULL},
};

static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT,
    .m_name = "async_eval",
    .m_methods = methods,
    .m_slots = slots,
};

PyMODINIT_FUNC PyInit_async_eval(void) {
    return PyModuleDef_Init(&module);
}
