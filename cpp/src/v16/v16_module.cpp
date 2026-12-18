// SPDX-License-Identifier: MIT
#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <span>
#include <string_view>

#include <dct8/lexical_arena.hpp>

#include "compile_unit.hpp"
#include "lift_py315.hpp"
#include "registry.hpp"
#include "substrate/runtime/arena.hpp"
#include "vectorcall_dispatch.hpp"

namespace v16::py {
namespace {

std::atomic<bool>     enabled{false};
std::atomic<uint32_t> disabled_depth{0};
std::atomic<int64_t>  compile_fuel{-1};
std::atomic<int64_t>  max_code_bytes{-1};
std::atomic<int>      allocator_mode{0};

void sync_process_state() noexcept {
    const bool ok = disabled_depth.load() == 0;
    set_process_jit_enabled(enabled.load() && ok, -1, ok);
}

bool dict_put(PyObject* d, const char* k, PyObject* own) noexcept {
    if (!own) return false;
    const int rc = PyDict_SetItemString(d, k, own);
    Py_DECREF(own);
    return rc == 0;
}

void register_dict_fns(PyObject* dict, int32_t warmup) noexcept {
    if (!dict || !PyDict_Check(dict)) return;
    PyObject * k, *v;
    Py_ssize_t pos = 0;
    while (PyDict_Next(dict, &pos, &k, &v)) {
        if (!PyFunction_Check(v)) continue;
        auto* meta = register_process_function(reinterpret_cast<PyFunctionObject*>(v));
        if (meta && warmup >= 0) meta->warmup_override.store(warmup, std::memory_order_relaxed);
    }
}

PyObject* is_enabled(PyObject*, PyObject*) {
    return PyBool_FromLong(enabled.load() && disabled_depth.load() == 0);
}

PyObject* enable(PyObject*, PyObject* args, PyObject* kwargs) {
    static const char* keys[]
        = {"warmup", "type_hints", "parallel_loops", "caller_globals", nullptr};
    unsigned long long warmup = 8;
    int                hints = 1, par = 0;
    PyObject*          cglob = nullptr;
    if (!PyArg_ParseTupleAndKeywords(
            args, kwargs, "|KppO", const_cast<char**>(keys), &warmup, &hints, &par, &cglob
        ))
        return nullptr;
    const auto w = int32_t(warmup);
    enabled.store(true);
    set_process_jit_enabled(true, w);
    sync_process_state();
    PyObject * k, *mod;
    Py_ssize_t pos = 0;
    while (PyDict_Next(PyImport_GetModuleDict(), &pos, &k, &mod))
        if (PyModule_Check(mod)) register_dict_fns(PyModule_GetDict(mod), w);
    PyObject* g = PyEval_GetGlobals();
    register_dict_fns(g, w);
    if (cglob != g) register_dict_fns(cglob, w);
    Py_RETURN_NONE;
}

PyObject* disable(PyObject*, PyObject*) {
    enabled.store(false);
    sync_process_state();
    Py_RETURN_NONE;
}

PyObject* enter_disabled(PyObject*, PyObject*) {
    disabled_depth.fetch_add(1);
    sync_process_state();
    Py_RETURN_NONE;
}

PyObject* exit_disabled(PyObject*, PyObject*) {
    if (disabled_depth.load() == 0) {
        PyErr_SetString(PyExc_RuntimeError, "unbalanced disabled context");
        return nullptr;
    }
    disabled_depth.fetch_sub(1);
    sync_process_state();
    Py_RETURN_NONE;
}

PyObject* begin_verify(PyObject*, PyObject* fn) {
    if (!PyFunction_Check(fn)) {
        PyErr_SetString(PyExc_TypeError, "expected a Python function");
        return nullptr;
    }
    auto* meta = register_process_function(reinterpret_cast<PyFunctionObject*>(fn));
    if (!meta) return PyErr_NoMemory();
    meta->verifying.store(true, std::memory_order_release);
    return Py_BuildValue("(iiiiL)", 0, 0, -1, -1, 0LL);
}

PyObject* end_verify(PyObject*, PyObject* args) {
    PyObject *fn, *tok;
    if (!PyArg_ParseTuple(args, "OO", &fn, &tok)) return nullptr;
    if (PyFunction_Check(fn))
        if (auto* m = lookup_fn_meta(reinterpret_cast<PyFunctionObject*>(fn)))
            m->verifying.store(false, std::memory_order_release);
    Py_RETURN_NONE;
}

PyObject* inspect(PyObject*, PyObject* fn) {
    if (!PyFunction_Check(fn)) {
        PyErr_SetString(PyExc_TypeError, "inspect expects a Python function");
        return nullptr;
    }
    auto*      m = lookup_fn_meta(reinterpret_cast<PyFunctionObject*>(fn));
    const bool cmp
        = m && std::any_of(std::begin(m->sig_table), std::end(m->sig_table), [](const auto& s) {
              return s.unit.load(std::memory_order_acquire) != nullptr;
          });
    PyObject* out = PyDict_New();
    if (!out) return nullptr;
    (void)dict_put(out, "schema", PyUnicode_FromString("v16.inspect.v2"));
    (void)dict_put(out, "compiled", PyBool_FromLong(cmp));
    (void)dict_put(out, "active", PyBool_FromLong(m != nullptr && process_jit_enabled()));
    (void)dict_put(out, "explicit_jit", PyBool_FromLong(m != nullptr));
    (void)dict_put(out, "vectorcall_bound", PyBool_FromLong(m != nullptr));
    (void)dict_put(
        out, "native_calls", PyLong_FromUnsignedLongLong(m ? m->total_native_calls() : 0)
    );
    (void)dict_put(
        out, "bailout_calls", PyLong_FromUnsignedLongLong(m ? m->bailout_calls.load() : 0)
    );
    (void)dict_put(out, "prim_ir", PyList_New(0));
    return out;
}

PyObject* dry_run(PyObject*, PyObject* args, PyObject* kwargs) {
    static const char* keys[] = {"fn", "args", "arch", "type_hints", nullptr};
    PyObject *         fn = nullptr, *vals = nullptr;
    const char*        arch  = "x86_64";
    int                hints = 1;
    if (!PyArg_ParseTupleAndKeywords(
            args, kwargs, "O|Osp", const_cast<char**>(keys), &fn, &vals, &arch, &hints
        ))
        return nullptr;
    if (!PyFunction_Check(fn)
        || (std::string_view(arch) != "arm64" && std::string_view(arch) != "x86_64")) {
        PyErr_SetString(PyExc_ValueError, "invalid function or target");
        return nullptr;
    }
    const Py_ssize_t n = vals && PyTuple_Check(vals) ? PyTuple_GET_SIZE(vals) : 0;
    if (n > 8) {
        PyErr_SetString(PyExc_TypeError, "at most eight scalar arguments are supported");
        return nullptr;
    }
    std::array<PyObject*, 8>     items{};
    std::array<prim::val_rep, 8> reps{};
    std::array<int64_t, 8>       ints{};
    std::array<double, 8>        fps{};
    for (Py_ssize_t i = 0; i < n; ++i) items[size_t(i)] = PyTuple_GET_ITEM(vals, i);
    if (!classify_and_unbox_args(items.data(), size_t(n), reps, ints, fps)) {
        PyErr_SetString(PyExc_TypeError, "dry-run arguments must be scalar integers or floats");
        return nullptr;
    }
    dct8::lexical_scope      scope;
    substrate::compile_arena arena(scope);
#ifdef Py_GIL_DISABLED
    constexpr bool ft = true;
#else
    constexpr bool ft = false;
#endif
    const auto res = lift_py315_to_prim(
        reinterpret_cast<PyFunctionObject*>(fn), {reps.data(), size_t(n)}, ft, arena
    );
    if (res.frozen_resume_g)
        prim::free_frozen_prim_graph(const_cast<prim::prim_graph*>(res.frozen_resume_g));
    return Py_BuildValue(
        "{s:O,s:s,s:i,s:i}",
        "ok",
        res.status == LiftStatus::Ok ? Py_True : Py_False,
        "arch",
        arch,
        "type_hints",
        hints,
        "code_bytes",
        0
    );
}

PyObject* stats(PyObject*, PyObject* args, PyObject* kwargs) {
    static const char* keys[] = {"reset", nullptr};
    int                reset  = 0;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "|p", const_cast<char**>(keys), &reset))
        return nullptr;
    PyObject* out = PyDict_New();
    if (!out) return nullptr;
    (void)dict_put(out, "enabled", is_enabled(nullptr, nullptr));
    (void)dict_put(out, "gil_enabled", Py_NewRef(Py_True));
    (void)dict_put(out, "compiled_functions", PyLong_FromSize_t(registry_compiled_fn_count()));
    (void)dict_put(out, "native_calls", PyLong_FromLong(0));
    (void)dict_put(out, "bailout_calls", PyLong_FromLong(0));
    return out;
}

PyObject* empty_list(PyObject*, PyObject*) { return PyList_New(0); }

PyObject* memory_report(PyObject*, PyObject*) {
    PyObject* out = PyDict_New();
    if (out)
        (void)dict_put(out, "compiled_functions", PyLong_FromSize_t(registry_compiled_fn_count()));
    return out;
}

PyObject* store_budget(std::atomic<int64_t>& dst, PyObject* val) {
    if (val == Py_None) {
        dst.store(-1);
        Py_RETURN_NONE;
    }
    const long long n = PyLong_AsLongLong(val);
    if (n == -1 && PyErr_Occurred()) return nullptr;
    dst.store(n);
    Py_RETURN_NONE;
}
PyObject* set_compile_fuel(PyObject*, PyObject* v) { return store_budget(compile_fuel, v); }
PyObject* set_max_code_bytes(PyObject*, PyObject* v) { return store_budget(max_code_bytes, v); }

PyObject* set_allocator_mode(PyObject*, PyObject* val) {
    long mode = -1;
    if (PyUnicode_Check(val)) {
        const char* s = PyUnicode_AsUTF8(val);
        if (!s) return nullptr;
        mode = std::strcmp(s, "auto") == 0 ?
                   0 :
                   (std::strcmp(s, "stock") == 0 ? 1 : (std::strcmp(s, "manual") == 0 ? 2 : -1));
    } else {
        mode = PyLong_AsLong(val);
        if (mode == -1 && PyErr_Occurred()) return nullptr;
    }
    if (mode < 0 || mode > 2) {
        PyErr_SetString(PyExc_ValueError, "allocator mode must be auto, stock, or manual");
        return nullptr;
    }
    allocator_mode.store(int(mode));
    Py_RETURN_NONE;
}

PyObject* noop_none(PyObject*, PyObject*) { Py_RETURN_NONE; }

PyObject* abi_layout(PyObject*, PyObject*) {
    PyObject* d = PyDict_New();
    if (!d) return nullptr;
    const bool ok
        = dict_put(d, "swar_prefix_bytes", PyLong_FromSsize_t(48))
          && dict_put(d, "preheader_bytes", PyLong_FromSsize_t(48 - Py_ssize_t(sizeof(PyObject))))
          && dict_put(d, "pyobject_size", PyLong_FromSsize_t(sizeof(PyObject)))
          && dict_put(d, "pydictv_valid_off", PyLong_FromSsize_t(3))
          && dict_put(d, "pydictv_values_off", PyLong_FromSsize_t(8))
          && dict_put(d, "pyfloat_fval_off", PyLong_FromSsize_t(offsetof(PyFloatObject, ob_fval)))
          && dict_put(d, "pyobject_type_off", PyLong_FromSsize_t(offsetof(PyObject, ob_type)));
    if (!ok) {
        Py_DECREF(d);
        return nullptr;
    }
    return d;
}

PyMethodDef methods[] = {
    {"enable", _PyCFunction_CAST(enable), METH_VARARGS | METH_KEYWORDS, "Enable JIT."},
    {"disable", disable, METH_NOARGS, "Disable JIT."},
    {"is_enabled", is_enabled, METH_NOARGS, "Return JIT state."},
    {"_enter_disabled", enter_disabled, METH_NOARGS, "Suspend JIT."},
    {"_exit_disabled", exit_disabled, METH_NOARGS, "Resume JIT."},
    {"_begin_verify", begin_verify, METH_O, "Begin verify."},
    {"_end_verify", end_verify, METH_VARARGS, "End verify."},
    {"inspect", inspect, METH_O, "Inspect function."},
    {"compile_dry_run", _PyCFunction_CAST(dry_run), METH_VARARGS | METH_KEYWORDS, "Dry-run lift."},
    {"stats", _PyCFunction_CAST(stats), METH_VARARGS | METH_KEYWORDS, "Return stats."},
    {"top_bailouts", empty_list, METH_NOARGS, "Return bailouts."},
    {"compiled_units", empty_list, METH_NOARGS, "Return units."},
    {"memory_report", memory_report, METH_NOARGS, "Return memory."},
    {"set_compile_fuel", set_compile_fuel, METH_O, "Set fuel."},
    {"set_max_code_bytes", set_max_code_bytes, METH_O, "Set code budget."},
    {"set_allocator_mode", set_allocator_mode, METH_O, "Set allocator mode."},
    {"enable_crash_diagnostics", noop_none, METH_NOARGS, "Enable diagnostics."},
    {"_abi_layout", abi_layout, METH_NOARGS, "Return ABI layout."},
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef definition
    = {PyModuleDef_HEAD_INIT,
       "_v16",
       "V16 PrimIR compiler.",
       -1,
       methods,
       nullptr,
       nullptr,
       nullptr,
       nullptr};

}   // namespace

/// Initialize the _v16 extension and install CPython mutation watchers.
PyMODINIT_FUNC PyInit__v16() {
    PyObject* m = PyModule_Create(&v16::py::definition);
#ifdef Py_GIL_DISABLED
    if (m && PyUnstable_Module_SetGIL(m, Py_MOD_GIL_NOT_USED) < 0) {
        Py_DECREF(m);
        return nullptr;
    }
#endif
    if (m) {
        v16::py::init_registry_watchers();
        v16::py::set_warmup_compile_hook(&v16::py::try_compile_and_install_sig);
    }
    return m;
}

}   // namespace v16::py
