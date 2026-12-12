// SPDX-License-Identifier: MIT
// An ordinary full-API extension. It has no access to V16 or interpreter internals.
#include <Python.h>
#include <stdatomic.h>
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

#if PY_VERSION_HEX >= 0x030D0000
// PyRefTracer is runtime-wide. Run this example in an isolated, single-threaded process.
static atomic_bool saw_child;

static int observe_creation(PyObject *obj, PyRefTracerEvent event, void *data) {
    (void)data;
    if (event == PyRefTracer_CREATE && PyCoro_CheckExact(obj)) {
        atomic_store(&saw_child, 1);
    }
    return 0;
}

static int stop_observing(void) {
    void *data;
    if (PyRefTracer_GetTracer(&data) != observe_creation) {
        PyErr_SetString(PyExc_RuntimeError, "reference tracer changed during the call");
        return -1;
    }
    return PyRefTracer_SetTracer(NULL, NULL);
}

// Drive an already-created outer coroutine once, observing only its execution.
static PyObject *observe_immediate(PyObject *self, PyObject *coro) {
    (void)self;
    void *data;
    if (!PyCoro_CheckExact(coro)) {
        return PyErr_Format(PyExc_TypeError, "expected a native coroutine");
    }
    if (PyRefTracer_GetTracer(&data) != NULL) {
        return PyErr_Format(PyExc_RuntimeError, "refusing to replace a reference tracer");
    }
    atomic_store(&saw_child, 0);
    if (PyRefTracer_SetTracer(observe_creation, NULL) < 0) {
        return NULL;
    }
    PyObject *result = NULL;
    PySendResult status = PyIter_Send(coro, Py_None, &result);
    // Save the child's error before unregistering. Removal can itself call the tracer.
    PyObject *error = PyErr_GetRaisedException();
    if (stop_observing() < 0) {
        Py_XDECREF(error);
        Py_XDECREF(result);
        return NULL;
    }
    if (status == PYGEN_ERROR) {
        PyErr_SetRaisedException(error);
        return NULL;
    }
    if (status == PYGEN_NEXT) {
        Py_DECREF(result);
        return PyErr_Format(PyExc_RuntimeError, "expected immediate completion");
    }
    PyObject *pair = PyTuple_Pack(2, result, atomic_load(&saw_child) ? Py_True : Py_False);
    Py_DECREF(result);
    return pair;
}
#endif

static PyMethodDef methods[] = {
    {"owner", owner, METH_O, NULL},
    {"try_sum", try_sum, METH_O, NULL},
#if PY_VERSION_HEX >= 0x030D0000
    {"observe_immediate", observe_immediate, METH_O, NULL},
#endif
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
