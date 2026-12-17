// SPDX-License-Identifier: MIT
#include "runtime_bridge.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>

using namespace v16::py;

#define V16_CHECK(cond)                                   \
    do {                                                  \
        if (!(cond)) {                                    \
            PyErr_SetString(PyExc_AssertionError, #cond); \
            return false;                                 \
        }                                                 \
    } while (false)
#define V16_CHECK_PY(cond)                                                       \
    do {                                                                         \
        if (!(cond)) {                                                           \
            if (!PyErr_Occurred()) PyErr_SetString(PyExc_AssertionError, #cond); \
            return nullptr;                                                      \
        }                                                                        \
    } while (false)

namespace {
uint64_t raw(PyObject* obj) { return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(obj)); }

bool test_boxes() {
    PyObject* value = reinterpret_cast<PyObject*>(
        static_cast<uintptr_t>(py_box_i64(INT64_C(-9223372036854775807)))
    );
    V16_CHECK(value);
    int32_t error = 1;
    V16_CHECK(py_unbox_i64(raw(value), &error) == INT64_C(-9223372036854775807) && !error);
    Py_DECREF(value);
    for (PyObject* boolean : {Py_True, Py_False}) {
        const Py_ssize_t refcount = Py_REFCNT(boolean);
        V16_CHECK(py_unbox_i64(raw(boolean), &error) == 0 && error);
        V16_CHECK(Py_REFCNT(boolean) == refcount);
    }
    PyObject* one     = PyLong_FromLong(1);
    PyObject* eighty  = PyLong_FromLong(80);
    PyObject* shifted = PyNumber_Lshift(one, eighty);
    Py_DECREF(one);
    Py_DECREF(eighty);
    V16_CHECK(shifted);
    const Py_ssize_t refcount = Py_REFCNT(shifted);
    V16_CHECK(py_unbox_i64(raw(shifted), &error) == 0 && error);
    V16_CHECK(Py_REFCNT(shifted) == refcount);
    Py_DECREF(shifted);
    value = reinterpret_cast<PyObject*>(static_cast<uintptr_t>(py_box_f64(1.25)));
    V16_CHECK(value && py_unbox_f64(raw(value), &error) == 1.25 && !error);
    Py_DECREF(value);
    V16_CHECK(py_unbox_f64(raw(Py_True), &error) == 0.0 && error);
    return true;
}

bool check_close(double actual, double expected) {
    V16_CHECK(std::abs(actual - expected) < 1e-12);
    return true;
}

bool test_span(PyObject* owner, bool strided) {
    FrameSpanSlot source{};
    V16_CHECK(py_span_acquire_slot(&source, raw(owner), 0, V16_STREAM_READONLY, nullptr) == 0);
    const uint64_t source_arg = raw(reinterpret_cast<PyObject*>(&source));
    const int64_t  sum
        = py_stream_exec(static_cast<uint32_t>(PyStreamOp::SumF64), &source_arg, 1, 0);
    V16_CHECK(check_close(std::bit_cast<double>(sum), strided ? 5.0 : 12.0));
    const uint64_t dot_args[] = {source_arg, source_arg};
    const int64_t  dot = py_stream_exec(static_cast<uint32_t>(PyStreamOp::DotF64), dot_args, 2, 0);
    V16_CHECK(check_close(std::bit_cast<double>(dot), strided ? 14.5 : 41.0));

    PyObject* array_module = PyImport_ImportModule("array");
    V16_CHECK(array_module);
    PyObject* array_type = PyObject_GetAttrString(array_module, "array");
    Py_DECREF(array_module);
    PyObject* format = PyUnicode_FromString("d");
    PyObject* values = PyList_New(strided ? 2 : 4);
    V16_CHECK(array_type && format && values);
    for (Py_ssize_t i = 0; i < PyList_GET_SIZE(values); ++i) {
        PyList_SET_ITEM(values, i, PyFloat_FromDouble(0.0));
    }
    PyObject* output = PyObject_CallFunctionObjArgs(array_type, format, values, nullptr);
    Py_DECREF(array_type);
    Py_DECREF(format);
    Py_DECREF(values);
    V16_CHECK(output);
    const size_t  output_count = strided ? 2 : 4;
    FrameSpanSlot destination{};
    V16_CHECK(py_span_acquire_slot(&destination, raw(output), 0, 0, nullptr) == 0);
    const uint64_t scale_args[]
        = {source_arg, std::bit_cast<uint64_t>(2.0), std::bit_cast<uint64_t>(1.0)};
    V16_CHECK(
        py_stream_exec(
            static_cast<uint32_t>(PyStreamOp::ScaleBiasF64),
            scale_args,
            3,
            raw(reinterpret_cast<PyObject*>(&destination))
        )
        == static_cast<int64_t>(output_count)
    );
    for (size_t i = 0; i < output_count; ++i) {
        PyObject* item = PySequence_GetItem(output, static_cast<Py_ssize_t>(i));
        V16_CHECK(item);
        const double actual = PyFloat_AsDouble(item);
        Py_DECREF(item);
        const double x = strided ? (i == 0 ? 1.5 : 3.5) : (1.5 + i);
        V16_CHECK(check_close(actual, 2.0 * x + 1.0));
    }
    py_span_release_slot(&destination, nullptr);
    Py_DECREF(output);
    py_span_release_slot(&source, nullptr);
    return true;
}

bool test_readonly_rejection() {
    PyObject* bytes = PyBytes_FromStringAndSize(nullptr, 16);
    V16_CHECK(bytes);
    FrameSpanSlot slot{};
    V16_CHECK(py_span_acquire_slot(&slot, raw(bytes), 0, 0, nullptr) == -1);
    V16_CHECK(!PyErr_Occurred());
    Py_DECREF(bytes);
    return true;
}
}   // namespace

static PyObject* cs_worker(PyObject*, PyObject* args) {
    PyObject *dict, *list;
    V16_CHECK_PY(PyArg_ParseTuple(args, "OO", &dict, &list));
    for (int n = 0; n < 1000; ++n) {
        FrameCsSlot one{};
        py_cs_enter_slot(&one, raw(dict), 0, 0);
        py_cs_exit_slot(&one);
        FrameCsSlot two{};
        py_cs_enter_slot(&two, raw(dict), raw(list), 0);
        py_cs_exit_slot(&two);
    }
    Py_RETURN_NONE;
}

static PyObject* run_all_tests(PyObject*, PyObject*) {
    V16_CHECK_PY(test_boxes());
    PyObject* array_module = PyImport_ImportModule("array");
    if (!array_module) return nullptr;
    PyObject* type = PyObject_GetAttrString(array_module, "array");
    Py_DECREF(array_module);
    PyObject* code   = PyUnicode_FromString("d");
    PyObject* values = Py_BuildValue("[dddd]", 1.5, 2.5, 3.5, 4.5);
    PyObject* arr    = PyObject_CallFunctionObjArgs(type, code, values, nullptr);
    Py_DECREF(type);
    Py_DECREF(code);
    Py_DECREF(values);
    if (!arr) return nullptr;
    V16_CHECK_PY(test_span(arr, false));
    PyObject* globals = PyDict_New();
    V16_CHECK_PY(globals && PyDict_SetItemString(globals, "a", arr) == 0);
    PyObject* view = PyRun_String("eval('memoryview(a)[::2]')", Py_eval_input, globals, globals);
    Py_DECREF(globals);
    V16_CHECK_PY(view);
    V16_CHECK_PY(test_span(view, true));
    Py_DECREF(view);
    V16_CHECK_PY(test_readonly_rejection());
    PyObject* append_result = PyObject_CallMethod(arr, "append", "d", 5.0);
    V16_CHECK_PY(append_result);
    Py_DECREF(append_result);
    PyObject* dict = PyDict_New();
    PyObject* list = PyList_New(0);
    V16_CHECK_PY(dict && list);
    PyObject* thread_globals = PyDict_New();
    V16_CHECK_PY(
        thread_globals && PyDict_SetItemString(thread_globals, "dict_obj", dict) == 0
        && PyDict_SetItemString(thread_globals, "list_obj", list) == 0
    );
    PyObject* threaded = PyRun_String(
        "import threading, py_runtime_bridge_probe\n"
        "workers = [threading.Thread(target=py_runtime_bridge_probe._cs_worker, args=(dict_obj, "
        "list_obj)) for _ in range(4)]\n"
        "[worker.start() for worker in workers]\n"
        "[worker.join() for worker in workers]",
        Py_file_input,
        thread_globals,
        thread_globals
    );
    Py_DECREF(thread_globals);
    V16_CHECK_PY(threaded);
    Py_DECREF(threaded);
    Py_DECREF(dict);
    Py_DECREF(list);
    Py_DECREF(arr);
    Py_RETURN_NONE;
}

static PyMethodDef methods[]
    = {{"run_all_tests", run_all_tests, METH_NOARGS, "Run runtime bridge tests."},
       {"_cs_worker", cs_worker, METH_VARARGS, "Exercise critical sections on a Python thread."},
       {nullptr, nullptr, 0, nullptr}};
static PyModuleDef module
    = {PyModuleDef_HEAD_INIT,
       "py_runtime_bridge_probe",
       nullptr,
       -1,
       methods,
       nullptr,
       nullptr,
       nullptr,
       nullptr};
PyMODINIT_FUNC PyInit_py_runtime_bridge_probe() { return PyModule_Create(&module); }
