// SPDX-License-Identifier: MIT
// An ordinary full-API extension. It has no access to V16 or interpreter internals.
#include <Python.h>
#include <stdint.h>

// Observe either an escaped frame or the Python caller of this C function.
static PyObject *owner(PyObject *self, PyObject *arg) {
    (void)self;
    PyFrameObject *frame = arg == Py_None ? PyEval_GetFrame() : NULL;
    if (PyFrame_Check(arg)) {
        frame = (PyFrameObject *)arg;
    }
    if (frame == NULL) {
        return PyErr_Format(PyExc_TypeError, "expected a Python frame");
    }
    PyObject *coro = PyFrame_GetGenerator(frame);
    if (coro == NULL || !PyCoro_CheckExact(coro)) {
        Py_XDECREF(coro);
        return PyErr_Format(PyExc_TypeError, "expected a native coroutine owner");
    }
    return coro;
}

// Stand-in for one synchronous region. A miss consumes nothing and runs no Python.
static PyObject *try_sum(PyObject *self, PyObject *arg) {
    (void)self;
    if (!PyBytes_CheckExact(arg)) {
        Py_RETURN_NOTIMPLEMENTED;
    }
    Py_ssize_t size = PyBytes_GET_SIZE(arg);
    if ((uint64_t)size > UINT64_MAX / 255) {
        Py_RETURN_NOTIMPLEMENTED;
    }
    const unsigned char *data = (const unsigned char *)PyBytes_AS_STRING(arg);
    uint64_t total = 0;
    for (Py_ssize_t i = 0; i < size; i++) {
        total += data[i];
    }
    return PyLong_FromUnsignedLongLong(total);
}

static PyMethodDef methods[] = {
    {"owner", owner, METH_O, NULL},
    {"try_sum", try_sum, METH_O, NULL},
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
    .m_name = "async_consumer",
    .m_methods = methods,
    .m_slots = slots,
};

PyMODINIT_FUNC PyInit_async_consumer(void) {
    return PyModuleDef_Init(&module);
}
