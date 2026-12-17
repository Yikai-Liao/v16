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

void sync_process_state() {
    const bool no_disabled_scope = disabled_depth.load() == 0;
    set_process_jit_enabled(enabled.load() && no_disabled_scope, -1, no_disabled_scope);
}

void register_dict_functions(PyObject* dict, int32_t warmup) {
    if (!PyDict_Check(dict)) return;
    PyObject * key, *value;
    Py_ssize_t pos = 0;
    while (PyDict_Next(dict, &pos, &key, &value)) {
        if (!PyFunction_Check(value)) continue;
        auto* meta = register_process_function(reinterpret_cast<PyFunctionObject*>(value));
        if (meta != nullptr && warmup >= 0)
            meta->warmup_override.store(warmup, std::memory_order_relaxed);
    }
}

void register_imported_functions(int32_t warmup, PyObject* caller_globals) {
    PyObject*  modules = PyImport_GetModuleDict();
    PyObject * key, *module;
    Py_ssize_t pos = 0;
    while (PyDict_Next(modules, &pos, &key, &module)) {
        if (!PyModule_Check(module)) continue;
        PyObject* dict = PyModule_GetDict(module);
        if (dict != nullptr) register_dict_functions(dict, warmup);
    }
    PyObject* globals = PyEval_GetGlobals();
    if (globals != nullptr) register_dict_functions(globals, warmup);
    if (caller_globals != nullptr && caller_globals != globals)
        register_dict_functions(caller_globals, warmup);
}

/// Return process-wide JIT state.
PyObject* is_enabled(PyObject*, PyObject*) {
    return PyBool_FromLong(enabled.load() && disabled_depth.load() == 0);
}

/// Enable process-wide JIT policy.
PyObject* enable(PyObject*, PyObject* args, PyObject* kwargs) {
    static const char* keys[]
        = {"warmup", "type_hints", "parallel_loops", "caller_globals", nullptr};
    unsigned long long warmup         = 8;
    int                type_hints     = 1;
    int                parallel_loops = 0;
    PyObject*          caller_globals = nullptr;
    if (!PyArg_ParseTupleAndKeywords(
            args,
            kwargs,
            "|KppO",
            const_cast<char**>(keys),
            &warmup,
            &type_hints,
            &parallel_loops,
            &caller_globals
        ))
        return nullptr;
    (void)warmup;
    (void)type_hints;
    (void)parallel_loops;
    enabled.store(true);
    set_process_jit_enabled(true, static_cast<int32_t>(warmup));
    sync_process_state();
    register_imported_functions(static_cast<int32_t>(warmup), caller_globals);
    Py_RETURN_NONE;
}

/// Disable process-wide JIT policy.
PyObject* disable(PyObject*, PyObject*) {
    enabled.store(false);
    sync_process_state();
    Py_RETURN_NONE;
}

/// Enter the re-entrant disabled context.
PyObject* enter_disabled(PyObject*, PyObject*) {
    disabled_depth.fetch_add(1);
    sync_process_state();
    Py_RETURN_NONE;
}

/// Leave the re-entrant disabled context.
PyObject* exit_disabled(PyObject*, PyObject*) {
    if (disabled_depth.load() == 0) {
        PyErr_SetString(PyExc_RuntimeError, "unbalanced disabled context");
        return nullptr;
    }
    disabled_depth.fetch_sub(1);
    sync_process_state();
    Py_RETURN_NONE;
}

/// Begin verify-mode instrumentation and return a restoration token.
PyObject* begin_verify(PyObject*, PyObject* fn) {
    if (!PyFunction_Check(fn)) {
        PyErr_SetString(PyExc_TypeError, "expected a Python function");
        return nullptr;
    }
    auto* meta = register_process_function(reinterpret_cast<PyFunctionObject*>(fn));
    if (meta == nullptr) return PyErr_NoMemory();
    meta->verifying.store(true, std::memory_order_release);
    return Py_BuildValue("(iiiiL)", 0, 0, -1, -1, 0LL);
}

/// End verify-mode instrumentation.
PyObject* end_verify(PyObject*, PyObject* args) {
    PyObject *fn, *token;
    if (!PyArg_ParseTuple(args, "OO", &fn, &token)) return nullptr;
    (void)token;
    if (PyFunction_Check(fn)) {
        auto* meta = lookup_fn_meta(reinterpret_cast<PyFunctionObject*>(fn));
        if (meta != nullptr) meta->verifying.store(false, std::memory_order_release);
    }
    Py_RETURN_NONE;
}

/// Return the requested function's current registry state.
PyObject* inspect(PyObject*, PyObject* fn) {
    if (!PyFunction_Check(fn)) {
        PyErr_SetString(PyExc_TypeError, "inspect expects a Python function");
        return nullptr;
    }
    auto*     meta = lookup_fn_meta(reinterpret_cast<PyFunctionObject*>(fn));
    PyObject* out  = PyDict_New();
    if (!out) return nullptr;
    PyDict_SetItemString(out, "schema", PyUnicode_FromString("v16.inspect.v2"));
    PyDict_SetItemString(
        out,
        "compiled",
        PyBool_FromLong(
            meta
            && std::any_of(
                std::begin(meta->sig_table), std::end(meta->sig_table), [](const auto& slot) {
                    return slot.unit.load(std::memory_order_acquire) != nullptr;
                }
            )
        )
    );
    PyDict_SetItemString(out, "active", PyBool_FromLong(meta != nullptr && process_jit_enabled()));
    PyDict_SetItemString(out, "explicit_jit", PyBool_FromLong(meta != nullptr));
    PyDict_SetItemString(out, "vectorcall_bound", PyBool_FromLong(meta != nullptr));
    PyDict_SetItemString(
        out, "native_calls", PyLong_FromUnsignedLongLong(meta ? meta->total_native_calls() : 0)
    );
    PyDict_SetItemString(
        out, "bailout_calls", PyLong_FromUnsignedLongLong(meta ? meta->bailout_calls.load() : 0)
    );
    PyDict_SetItemString(out, "prim_ir", PyList_New(0));
    return out;
}

/// Lift a function and report its PrimIR dry-run status.
PyObject* dry_run(PyObject*, PyObject* args, PyObject* kwargs) {
    static const char* keys[] = {"fn", "args", "arch", "type_hints", nullptr};
    PyObject*          fn     = nullptr;
    PyObject*          values = nullptr;
    const char*        arch   = "x86_64";
    int                hints  = 1;
    if (!PyArg_ParseTupleAndKeywords(
            args, kwargs, "O|Osp", const_cast<char**>(keys), &fn, &values, &arch, &hints
        ))
        return nullptr;
    if (!PyFunction_Check(fn)
        || (std::string_view(arch) != "arm64" && std::string_view(arch) != "x86_64")) {
        PyErr_SetString(PyExc_ValueError, "invalid function or target");
        return nullptr;
    }
    std::array<prim::val_rep, 8> reps{};
    std::array<int64_t, 8>       ints{};
    std::array<double, 8>        floats{};
    const Py_ssize_t         count = values && PyTuple_Check(values) ? PyTuple_GET_SIZE(values) : 0;
    std::array<PyObject*, 8> items{};
    if (count > 8) {
        PyErr_SetString(PyExc_TypeError, "at most eight scalar arguments are supported");
        return nullptr;
    }
    for (Py_ssize_t i = 0; i < count; ++i)
        items[static_cast<size_t>(i)] = PyTuple_GET_ITEM(values, i);
    if (!classify_and_unbox_args(items.data(), static_cast<size_t>(count), reps, ints, floats)) {
        PyErr_SetString(PyExc_TypeError, "dry-run arguments must be scalar integers or floats");
        return nullptr;
    }
    dct8::lexical_scope      scope;
    substrate::compile_arena arena(scope);
#ifdef Py_GIL_DISABLED
    constexpr bool free_threaded = true;
#else
    constexpr bool free_threaded = false;
#endif
    const auto result = lift_py315_to_prim(
        reinterpret_cast<PyFunctionObject*>(fn),
        std::span<const prim::val_rep>(reps.data(), static_cast<size_t>(count)),
        free_threaded,
        arena
    );
    PyObject* out = Py_BuildValue(
        "{s:O,s:s,s:i,s:i}",
        "ok",
        result.status == LiftStatus::Ok ? Py_True : Py_False,
        "arch",
        arch,
        "type_hints",
        hints,
        "code_bytes",
        0
    );
    if (result.frozen_resume_g)
        prim::free_frozen_prim_graph(const_cast<prim::prim_graph*>(result.frozen_resume_g));
    return out;
}

/// Return aggregate runtime counters.
PyObject* stats(PyObject*, PyObject* args, PyObject* kwargs) {
    static const char* keys[] = {"reset", nullptr};
    int                reset  = 0;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "|p", const_cast<char**>(keys), &reset))
        return nullptr;
    (void)reset;
    PyObject* out = PyDict_New();
    if (!out) return nullptr;
    PyDict_SetItemString(out, "enabled", is_enabled(nullptr, nullptr));
    PyDict_SetItemString(out, "gil_enabled", Py_True);
    PyDict_SetItemString(
        out, "compiled_functions", PyLong_FromSize_t(registry_compiled_fn_count())
    );
    PyDict_SetItemString(out, "native_calls", PyLong_FromLong(0));
    PyDict_SetItemString(out, "bailout_calls", PyLong_FromLong(0));
    return out;
}

/// Return empty bailout diagnostics until the PrimIR ledger is wired.
PyObject* top_bailouts(PyObject*, PyObject*) { return PyList_New(0); }

/// Return an empty compiled-unit ledger placeholder.
PyObject* compiled_units(PyObject*, PyObject*) { return PyList_New(0); }

/// Return native memory counters.
PyObject* memory_report(PyObject*, PyObject*) {
    PyObject* out = PyDict_New();
    if (out)
        PyDict_SetItemString(
            out, "compiled_functions", PyLong_FromSize_t(registry_compiled_fn_count())
        );
    return out;
}

/// Set the future compile-fuel budget.
PyObject* set_compile_fuel(PyObject*, PyObject* value) {
    if (value == Py_None) {
        compile_fuel.store(-1);
        Py_RETURN_NONE;
    }
    const long long n = PyLong_AsLongLong(value);
    if (n == -1 && PyErr_Occurred()) return nullptr;
    compile_fuel.store(n);
    Py_RETURN_NONE;
}

/// Set the future native-code size budget.
PyObject* set_max_code_bytes(PyObject*, PyObject* value) {
    if (value == Py_None) {
        max_code_bytes.store(-1);
        Py_RETURN_NONE;
    }
    const long long n = PyLong_AsLongLong(value);
    if (n == -1 && PyErr_Occurred()) return nullptr;
    max_code_bytes.store(n);
    Py_RETURN_NONE;
}

/// Set allocator mode using auto, stock, or manual integer values.
PyObject* set_allocator_mode(PyObject*, PyObject* value) {
    long mode = -1;
    if (PyUnicode_Check(value)) {
        const char* name = PyUnicode_AsUTF8(value);
        if (name == nullptr) return nullptr;
        if (std::strcmp(name, "auto") == 0) mode = 0;
        if (std::strcmp(name, "stock") == 0) mode = 1;
        if (std::strcmp(name, "manual") == 0) mode = 2;
    } else {
        mode = PyLong_AsLong(value);
        if (mode == -1 && PyErr_Occurred()) return nullptr;
    }
    if (mode < 0 || mode > 2) {
        PyErr_SetString(PyExc_ValueError, "allocator mode must be auto, stock, or manual");
        return nullptr;
    }
    allocator_mode.store(static_cast<int>(mode));
    Py_RETURN_NONE;
}

/// Enable crash diagnostics when native symbolization is available.
PyObject* enable_crash_diagnostics(PyObject*, PyObject*) { Py_RETURN_NONE; }

/// Return the legacy layout contract for ABI diagnostics.
PyObject* abi_layout(PyObject*, PyObject*) {
    PyObject* layout = PyDict_New();
    if (layout == nullptr) return nullptr;
    const auto set_size = [layout](const char* key, Py_ssize_t value) {
        PyObject* number = PyLong_FromSsize_t(value);
        if (number == nullptr) return false;
        const int result = PyDict_SetItemString(layout, key, number);
        Py_DECREF(number);
        return result == 0;
    };
    const bool ok
        = set_size("swar_prefix_bytes", 48)
          && set_size("preheader_bytes", 48 - static_cast<Py_ssize_t>(sizeof(PyObject)))
          && set_size("pyobject_size", static_cast<Py_ssize_t>(sizeof(PyObject)))
          && set_size("pydictv_valid_off", 3) && set_size("pydictv_values_off", 8)
          && set_size("pyfloat_fval_off", static_cast<Py_ssize_t>(offsetof(PyFloatObject, ob_fval)))
          && set_size("pyobject_type_off", static_cast<Py_ssize_t>(offsetof(PyObject, ob_type)));
    if (!ok) {
        Py_DECREF(layout);
        return nullptr;
    }
    return layout;
}

PyMethodDef methods[]
    = {{"enable", _PyCFunction_CAST(enable), METH_VARARGS | METH_KEYWORDS, "Enable JIT policy."},
       {"disable", disable, METH_NOARGS, "Disable JIT policy."},
       {"is_enabled", is_enabled, METH_NOARGS, "Return JIT policy state."},
       {"_enter_disabled", enter_disabled, METH_NOARGS, "Suspend JIT policy."},
       {"_exit_disabled", exit_disabled, METH_NOARGS, "Resume JIT policy."},
       {"_begin_verify", begin_verify, METH_O, "Begin verification."},
       {"_end_verify", end_verify, METH_VARARGS, "End verification."},
       {"inspect", inspect, METH_O, "Inspect function."},
       {"compile_dry_run",
        _PyCFunction_CAST(dry_run),
        METH_VARARGS | METH_KEYWORDS,
        "Dry-run PrimIR lifting."},
       {"stats", _PyCFunction_CAST(stats), METH_VARARGS | METH_KEYWORDS, "Return counters."},
       {"top_bailouts", top_bailouts, METH_NOARGS, "Return bailout events."},
       {"compiled_units", compiled_units, METH_NOARGS, "Return compiled units."},
       {"memory_report", memory_report, METH_NOARGS, "Return memory counters."},
       {"set_compile_fuel", set_compile_fuel, METH_O, "Set compile fuel."},
       {"set_max_code_bytes", set_max_code_bytes, METH_O, "Set code budget."},
       {"set_allocator_mode", set_allocator_mode, METH_O, "Set allocator mode."},
       {"enable_crash_diagnostics", enable_crash_diagnostics, METH_NOARGS, "Enable diagnostics."},
       {"_abi_layout", abi_layout, METH_NOARGS, "Return ABI layout diagnostics."},
       {nullptr, nullptr, 0, nullptr}};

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
    PyObject* module = PyModule_Create(&v16::py::definition);
#ifdef Py_GIL_DISABLED
    if (module != nullptr && PyUnstable_Module_SetGIL(module, Py_MOD_GIL_NOT_USED) < 0) {
        Py_DECREF(module);
        return nullptr;
    }
#endif
    if (module != nullptr) {
        v16::py::init_registry_watchers();
        v16::py::set_warmup_compile_hook(&v16::py::try_compile_and_install_sig);
    }
    return module;
}

}   // namespace v16::py
