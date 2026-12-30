// SPDX-License-Identifier: MIT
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

typedef struct {
    PyObject_HEAD
    PyObject* backing;
    Py_ssize_t len;
    Py_ssize_t itemsize;
    Py_ssize_t stride;
    int readonly;
    int has_format;
    char fmt_buf[16];
    Py_ssize_t shape[1];
    Py_ssize_t strides[1];
} RawPep3118Obj;

static void raw_pep3118_dealloc(RawPep3118Obj* self) {
    Py_XDECREF(self->backing);
    Py_TYPE(self)->tp_free((PyObject*)self);
}

static int raw_pep3118_getbuffer(PyObject* obj, Py_buffer* view, int flags) {
    RawPep3118Obj* self = (RawPep3118Obj*)obj;
    if ((flags & PyBUF_WRITABLE) && self->readonly) {
        PyErr_SetString(PyExc_BufferError, "Object is not writable");
        return -1;
    }
    char* raw_ptr = NULL;
    Py_ssize_t raw_len = 0;
    if (PyByteArray_Check(self->backing)) {
        raw_ptr = PyByteArray_AS_STRING(self->backing);
        raw_len = PyByteArray_GET_SIZE(self->backing);
    } else if (PyBytes_Check(self->backing)) {
        raw_ptr = PyBytes_AS_STRING(self->backing);
        raw_len = PyBytes_GET_SIZE(self->backing);
    } else {
        PyErr_SetString(PyExc_TypeError, "backing must be bytes or bytearray");
        return -1;
    }
    view->obj = Py_NewRef(obj);
    if (self->len > 0 && self->stride < 0) {
        // Point to the last element for negative-stride views.
        view->buf = raw_ptr + (self->len - 1) * (-self->stride);
    } else {
        view->buf = (raw_len > 0) ? (void*)raw_ptr : NULL;
    }
    view->len = self->len * self->itemsize;
    view->readonly = self->readonly;
    view->itemsize = self->itemsize;
    view->format = ((flags & PyBUF_FORMAT) && self->has_format) ? self->fmt_buf : NULL;
    view->ndim = 1;
    self->shape[0] = self->len;
    self->strides[0] = self->stride;
    view->shape = (flags & PyBUF_ND) ? self->shape : NULL;
    view->strides = (flags & PyBUF_STRIDES) ? self->strides : NULL;
    view->suboffsets = NULL;
    view->internal = NULL;
    return 0;
}

static PyBufferProcs kRawPep3118AsBuffer = {
    .bf_getbuffer = raw_pep3118_getbuffer,
    .bf_releasebuffer = NULL,
};

static PyTypeObject kRawPep3118Type = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "cwheel_probe.RawPep3118",
    .tp_basicsize = sizeof(RawPep3118Obj),
    .tp_dealloc = (destructor)raw_pep3118_dealloc,
    .tp_as_buffer = &kRawPep3118AsBuffer,
    .tp_flags = Py_TPFLAGS_DEFAULT,
};

static PyObject* probe_make_pep3118(PyObject* self, PyObject* args, PyObject* kwargs) {
    (void)self;
    static const char* KW[] = {"backing", "length", "itemsize", "stride", "readonly", "fmt", NULL};
    PyObject* backing = NULL;
    Py_ssize_t length = 0;
    Py_ssize_t itemsize = 1;
    Py_ssize_t stride = 1;
    int readonly = 1;
    const char* fmt = NULL;
    if (!PyArg_ParseTupleAndKeywords(
            args, kwargs, "On|nniz", (char**)KW,
            &backing, &length, &itemsize, &stride, &readonly, &fmt)) {
        return NULL;
    }
    if (!PyBytes_Check(backing) && !PyByteArray_Check(backing)) {
        PyErr_SetString(PyExc_TypeError, "backing must be bytes or bytearray");
        return NULL;
    }
    RawPep3118Obj* o = PyObject_New(RawPep3118Obj, &kRawPep3118Type);
    if (!o) return NULL;
    o->backing = Py_NewRef(backing);
    o->len = length;
    o->itemsize = itemsize;
    o->stride = stride;
    o->readonly = readonly ? 1 : 0;
    o->has_format = (fmt != NULL) ? 1 : 0;
    o->fmt_buf[0] = '\0';
    if (fmt) {
        size_t n = strlen(fmt);
        if (n >= sizeof(o->fmt_buf)) n = sizeof(o->fmt_buf) - 1;
        memcpy(o->fmt_buf, fmt, n);
        o->fmt_buf[n] = '\0';
    }
    return (PyObject*)o;
}

static PyObject* probe_capture_vectorcall(PyObject* self, PyObject* fn) {
    (void)self;
    vectorcallfunc vc = PyVectorcall_Function(fn);
    if (!vc) {
        PyErr_SetString(PyExc_TypeError, "object does not expose vectorcall");
        return NULL;
    }
    return PyLong_FromVoidPtr((void*)(uintptr_t)vc);
}

static PyObject* probe_invoke_raw_vectorcall(PyObject* self, PyObject* const* args, Py_ssize_t nargs) {
    (void)self;
    if (nargs < 2) {
        PyErr_SetString(PyExc_TypeError, "expected (vc_addr, callable, *call_args)");
        return NULL;
    }
    void* raw = PyLong_AsVoidPtr(args[0]);
    if (!raw && PyErr_Occurred()) return NULL;
    vectorcallfunc vc = (vectorcallfunc)(uintptr_t)raw;
    return vc(args[1], args + 2, (size_t)(nargs - 2), NULL);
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
    {"make_pep3118", _PyCFunction_CAST(probe_make_pep3118), METH_VARARGS | METH_KEYWORDS, "Create custom PEP 3118 exporter (supports format=NULL, custom strides/itemsize)"},
    {"capture_vectorcall", probe_capture_vectorcall, METH_O, "Return raw vectorcall pointer address of callable"},
    {"invoke_raw_vectorcall", _PyCFunction_CAST(probe_invoke_raw_vectorcall), METH_FASTCALL, "Invoke raw vectorcallfunc address on (callable, *args) to test stale-stub ABA safety"},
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
    if (PyType_Ready(&kRawPep3118Type) < 0) return NULL;
    return PyModule_Create(&kProbeModule);
}
