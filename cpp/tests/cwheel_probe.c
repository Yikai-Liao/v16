#define PY_SSIZE_T_CLEAN
#include <Python.h>

// Minimal C-wheel probe extension covering all CPython C-API calling conventions,
// heap allocation refcount invariants, C exception propagation, and C->JIT callbacks.

static PyObject* probe_noop_noargs(PyObject* self, PyObject* Py_UNUSED(ignored)) {
    (void)self;
    Py_RETURN_NONE;
}

static PyObject* probe_identity_o(PyObject* self, PyObject* arg) {
    (void)self;
    return Py_NewRef(arg);
}

static PyObject* probe_alloc_pair_o(PyObject* self, PyObject* arg) {
    (void)self;
    return PyTuple_Pack(2, arg, arg);
}

static PyObject* probe_fast_noop0(PyObject* self, PyObject* const* args, Py_ssize_t nargs) {
    (void)self;
    (void)args;
    if (nargs != 0) {
        PyErr_SetString(PyExc_TypeError, "expected 0 args");
        return NULL;
    }
    Py_RETURN_NONE;
}

static PyObject* probe_fast_first1(PyObject* self, PyObject* const* args, Py_ssize_t nargs) {
    (void)self;
    if (nargs != 1) {
        PyErr_SetString(PyExc_TypeError, "expected 1 arg");
        return NULL;
    }
    return Py_NewRef(args[0]);
}

static PyObject* probe_fast_pick2(PyObject* self, PyObject* const* args, Py_ssize_t nargs) {
    (void)self;
    if (nargs != 2) {
        PyErr_SetString(PyExc_TypeError, "expected 2 args");
        return NULL;
    }
    return Py_NewRef(args[1]);
}

static PyObject* probe_raise_if_empty_o(PyObject* self, PyObject* arg) {
    (void)self;
    Py_ssize_t sz = PyObject_Size(arg);
    if (sz < 0) return NULL;
    if (sz == 0) {
        PyErr_SetString(PyExc_ValueError, "cwheel_probe: empty container rejected");
        return NULL;
    }
    return PyLong_FromSsize_t(sz);
}

static PyObject* probe_reenter_o(PyObject* self, PyObject* fn) {
    (void)self;
    PyObject* v = PyLong_FromLong(21);
    if (!v) return NULL;
    PyObject* res = PyObject_CallOneArg(fn, v);
    Py_DECREF(v);
    return res;
}

static PyMethodDef kProbeMethods[] = {
    {"noop_noargs", probe_noop_noargs, METH_NOARGS, "Zero-arg C-wheel baseline"},
    {"identity_o", probe_identity_o, METH_O, "Single-arg METH_O C-wheel baseline"},
    {"alloc_pair_o", probe_alloc_pair_o, METH_O, "Heap-allocating METH_O refcount torture"},
    {"fast_noop0", _PyCFunction_CAST(probe_fast_noop0), METH_FASTCALL, "0-arg METH_FASTCALL"},
    {"fast_first1", _PyCFunction_CAST(probe_fast_first1), METH_FASTCALL, "1-arg METH_FASTCALL"},
    {"fast_pick2", _PyCFunction_CAST(probe_fast_pick2), METH_FASTCALL, "2-arg METH_FASTCALL"},
    {"raise_if_empty_o", probe_raise_if_empty_o, METH_O, "Exception propagation across JIT frame"},
    {"reenter_o", probe_reenter_o, METH_O, "C extension re-entering JITted Python function"},
    {NULL, NULL, 0, NULL},
};

static struct PyModuleDef kProbeModule = {
    PyModuleDef_HEAD_INIT,
    "cwheel_probe",
    "Synthetic precompiled C-wheel ABI & call-overhead probe",
    -1,
    kProbeMethods,
    NULL,
    NULL,
    NULL,
    NULL,
};

PyMODINIT_FUNC PyInit_cwheel_probe(void) {
    return PyModule_Create(&kProbeModule);
}
