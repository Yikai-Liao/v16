// SPDX-License-Identifier: MIT
#include <cstring>
#include <exception>
#include <vector>

#include <Python.h>

#include "lift/py315.hpp"
#include "runtime/registry.hpp"

namespace v16::py {
namespace {

/// Execute a Python C-API body and translate any C++ exception into RuntimeError.
template <typename Fn>
PyObject* guard_py_api(const char* name, Fn&& fn) noexcept {
    try {
        return fn();
    } catch (const std::exception& exc) {
        PyErr_Format(PyExc_RuntimeError, "%s failed: %s", name, exc.what());
        return nullptr;
    } catch (...) {
        PyErr_Format(PyExc_RuntimeError, "%s failed with unknown exception", name);
        return nullptr;
    }
}

/// Parse a non-negative integer budget argument or None (-1).
bool parse_budget(PyObject* arg, const char* name, int64_t& out) noexcept {
    if (arg == Py_None) return out = -1, true;
    const long long v = PyLong_AsLongLong(arg);
    if (v == -1 && PyErr_Occurred()) return false;
    if (v < 0) {
        PyErr_Format(PyExc_ValueError, "%s must be >= 0 or None", name);
        return false;
    }
    return out = v, true;
}

/// Enable process-wide V16 native JIT compilation.
PyObject* py_enable(PyObject*, PyObject* args, PyObject* kwargs) {
    return guard_py_api("_v16.enable", [&]() -> PyObject* {
        static const char* KW[] = {"warmup", "type_hints", "parallel_loops", nullptr};
        unsigned long long warmup = 8ULL;
        int th = 1, pl = 0;
        if (!PyArg_ParseTupleAndKeywords(args, kwargs, "|$Kpp", const_cast<char**>(KW),
                                         &warmup, &th, &pl)) return nullptr;
        enable_runtime(warmup, th != 0, pl != 0);
        Py_RETURN_NONE;
    });
}

/// Disable process-wide V16 native JIT compilation.
PyObject* py_disable(PyObject*, PyObject*) { return disable_runtime(), Py_NewRef(Py_None); }

/// Return True iff global JIT is active.
PyObject* py_is_enabled(PyObject*, PyObject*) {
    return PyBool_FromLong(is_runtime_enabled() ? 1 : 0);
}

/// Increment re-entrant disable depth counter.
PyObject* py_enter_disabled(PyObject*, PyObject*) {
    return enter_runtime_disabled(), Py_NewRef(Py_None);
}

/// Decrement re-entrant disable depth counter.
PyObject* py_exit_disabled(PyObject*, PyObject*) {
    return exit_runtime_disabled(), Py_NewRef(Py_None);
}

/// Instrument a single Python function with explicit JIT options.
PyObject* py_instrument(PyObject*, PyObject* args, PyObject* kwargs) {
    return guard_py_api("_v16.instrument", [&]() -> PyObject* {
        static const char* KW[] = {"fn", "warmup", "type_hints", nullptr};
        PyObject* fn = nullptr;
        long long warmup = -1;
        int th = -1;
        if (!PyArg_ParseTupleAndKeywords(args, kwargs, "O|$Li", const_cast<char**>(KW),
                                         &fn, &warmup, &th)) return nullptr;
        if (!PyFunction_Check(fn)) {
            PyErr_SetString(PyExc_TypeError, "v16.jit requires a Python function");
            return nullptr;
        }
        instrument_py_function(reinterpret_cast<PyFunctionObject*>(fn), warmup,
                               static_cast<int8_t>(th));
        return Py_NewRef(fn);
    });
}

/// Snapshot function state and bind temporary warmup=1 instrumentation for v16.verify().
PyObject* py_begin_verify(PyObject*, PyObject* fn) {
    return guard_py_api("_v16._begin_verify", [&]() -> PyObject* {
        if (!PyFunction_Check(fn)) {
            PyErr_SetString(PyExc_TypeError, "_begin_verify expects a function");
            return nullptr;
        }
        const VerifyRestoreToken tok =
            begin_verify_py_function(reinterpret_cast<PyFunctionObject*>(fn));
        return Py_BuildValue("(iiLiK)", tok.existed ? 1 : 0, tok.prev_explicit ? 1 : 0,
                             static_cast<long long>(tok.prev_warmup),
                             static_cast<int>(tok.prev_hints),
                             static_cast<unsigned long long>(
                                 reinterpret_cast<uintptr_t>(tok.prev_vcall)));
    });
}

/// Restore function state saved by _begin_verify.
PyObject* py_end_verify(PyObject*, PyObject* args) {
    return guard_py_api("_v16._end_verify", [&]() -> PyObject* {
        PyObject *fn = nullptr, *tup = nullptr;
        if (!PyArg_ParseTuple(args, "OO", &fn, &tup)) return nullptr;
        if (!PyFunction_Check(fn) || !PyTuple_Check(tup) || PyTuple_GET_SIZE(tup) != 5)
            Py_RETURN_NONE;
        int ex = 0, pex = 0, ph = -1;
        long long pw = -1;
        unsigned long long pvc = 0ULL;
        if (!PyArg_ParseTuple(tup, "iiLiK", &ex, &pex, &pw, &ph, &pvc)) return nullptr;
        end_verify_py_function(reinterpret_cast<PyFunctionObject*>(fn),
                               VerifyRestoreToken{ex != 0, pex != 0, pw, static_cast<int8_t>(ph),
                                                  reinterpret_cast<vectorcallfunc>(
                                                      static_cast<uintptr_t>(pvc))});
        Py_RETURN_NONE;
    });
}

/// Inspect active compilation metadata and metrics for a Python function.
PyObject* py_inspect(PyObject*, PyObject* fn) {
    return guard_py_api("_v16.inspect", [&]() -> PyObject* {
        if (!PyFunction_Check(fn)) {
            PyErr_SetString(PyExc_TypeError, "inspect() expects a Python function");
            return nullptr;
        }
        return build_inspect_dict(reinterpret_cast<PyFunctionObject*>(fn));
    });
}

/// Cross-compile a Python function to arm64 or x86_64 without installing executable code.
PyObject* py_dry_run(PyObject*, PyObject* args, PyObject* kwargs) {
    return guard_py_api("_v16.compile_dry_run", [&]() -> PyObject* {
        static const char* KW[] = {"fn", "sample_args", "arch", "type_hints", nullptr};
        PyObject *fn = nullptr, *sargs = nullptr;
        const char* arch_s = "arm64";
        int th = 1;
        if (!PyArg_ParseTupleAndKeywords(args, kwargs, "O|Osp", const_cast<char**>(KW),
                                         &fn, &sargs, &arch_s, &th)) return nullptr;
        if (!PyFunction_Check(fn)) {
            PyErr_SetString(PyExc_TypeError, "compile_dry_run() expects a Python function");
            return nullptr;
        }
        substrate::TargetArch arch = substrate::TargetArch::ARM64;
        if (std::strcmp(arch_s, "x86_64") == 0) arch = substrate::TargetArch::X86_64;
        else if (std::strcmp(arch_s, "arm64") != 0) {
            PyErr_SetString(PyExc_ValueError, "arch must be 'arm64' or 'x86_64'");
            return nullptr;
        }
        std::vector<PyObject*> argv;
        PyObject* seq = nullptr;
        if (sargs != nullptr && sargs != Py_None) {
            seq = PySequence_Fast(sargs, "sample_args must be a sequence");
            if (seq == nullptr) return nullptr;
            const Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
            argv.reserve(static_cast<size_t>(n));
            for (Py_ssize_t i = 0; i < n; ++i) argv.push_back(PySequence_Fast_GET_ITEM(seq, i));
        }
        CompileRequest req{};
        req.fn             = reinterpret_cast<PyFunctionObject*>(fn);
        req.sample_args    = argv.empty() ? nullptr : argv.data();
        req.nargs          = static_cast<Py_ssize_t>(argv.size());
        req.use_type_hints = (th != 0);
        req.install_exec   = false;
        req.target_arch    = arch;
        const CompileOutcome out = compile_py315_function(req);
        Py_XDECREF(seq);
        if (out.ud != nullptr && out.reject == V16_REJECT_NONE && out.error.empty())
            return build_unit_dict(*out.ud);
        return build_rejected_dry_run_dict(
            arch_s, out.error.empty() ? "COMPILE_REJECTED" : out.error.c_str());
    });
}

/// Return aggregated runtime counters and active unit metrics.
PyObject* py_stats(PyObject*, PyObject* args, PyObject* kwargs) {
    return guard_py_api("_v16.stats", [&]() -> PyObject* {
        static const char* KW[] = {"reset", nullptr};
        int reset = 0;
        if (!PyArg_ParseTupleAndKeywords(args, kwargs, "|p", const_cast<char**>(KW), &reset))
            return nullptr;
        return build_stats_dict(reset != 0);
    });
}

/// Return top cold-rejection / bailout locations.
PyObject* py_top_bailouts(PyObject*, PyObject*) {
    return guard_py_api("_v16.top_bailouts", []() { return build_top_bailouts_list(); });
}

/// Pre-warm signal-safe symbol arena for native crash diagnostics.
PyObject* py_enable_crash_diag(PyObject*, PyObject*) {
    return substrate::warm_sym_arena(), Py_NewRef(Py_None);
}

/// Set or clear process-wide compile fuel cap.
PyObject* py_set_compile_fuel(PyObject*, PyObject* arg) {
    int64_t v = -1;
    if (!parse_budget(arg, "compile_fuel", v)) return nullptr;
    return set_runtime_compile_fuel(v), Py_NewRef(Py_None);
}

/// Set or clear process-wide live machine-code byte budget.
PyObject* py_set_max_code_bytes(PyObject*, PyObject* arg) {
    int64_t v = -1;
    if (!parse_budget(arg, "max_code_bytes", v)) return nullptr;
    return set_runtime_max_code_bytes(v), Py_NewRef(Py_None);
}

/// Switch allocator diagnostic policy ('auto', 'stock', 'manual', 'quarantine_poison').
PyObject* py_set_allocator_mode(PyObject*, PyObject* arg) {
    if (!PyUnicode_Check(arg)) {
        PyErr_SetString(PyExc_TypeError, "mode must be a str");
        return nullptr;
    }
    const char* s = PyUnicode_AsUTF8(arg);
    if (s == nullptr) return nullptr;
    if (!set_runtime_allocator_mode(s)) {
        PyErr_SetString(PyExc_ValueError, "invalid allocator mode");
        return nullptr;
    }
    Py_RETURN_NONE;
}

/// Return summaries of all live compiled units.
PyObject* py_compiled_units(PyObject*, PyObject*) {
    return guard_py_api("_v16.compiled_units", []() { return build_compiled_units_list(); });
}

/// Return code pool slab and subpage memory report.
PyObject* py_memory_report(PyObject*, PyObject*) {
    return guard_py_api("_v16.memory_report", []() { return build_memory_report_dict(); });
}

/// Reinitialize registry locks in the child process after os.fork().
PyObject* py_after_fork_child(PyObject*, PyObject*) {
    return reinit_registry_after_fork(), Py_NewRef(Py_None);
}

PyMethodDef g_methods[] = {
    {"enable", _PyCFunction_CAST(py_enable), METH_VARARGS | METH_KEYWORDS, nullptr},
    {"disable", &py_disable, METH_NOARGS, nullptr},
    {"is_enabled", &py_is_enabled, METH_NOARGS, nullptr},
    {"_enter_disabled", &py_enter_disabled, METH_NOARGS, nullptr},
    {"_exit_disabled", &py_exit_disabled, METH_NOARGS, nullptr},
    {"instrument", _PyCFunction_CAST(py_instrument), METH_VARARGS | METH_KEYWORDS, nullptr},
    {"_begin_verify", &py_begin_verify, METH_O, nullptr},
    {"_end_verify", &py_end_verify, METH_VARARGS, nullptr},
    {"inspect", &py_inspect, METH_O, nullptr},
    {"compile_dry_run", _PyCFunction_CAST(py_dry_run), METH_VARARGS | METH_KEYWORDS, nullptr},
    {"top_bailouts", &py_top_bailouts, METH_NOARGS, nullptr},
    {"stats", _PyCFunction_CAST(py_stats), METH_VARARGS | METH_KEYWORDS, nullptr},
    {"enable_crash_diagnostics", &py_enable_crash_diag, METH_NOARGS, nullptr},
    {"set_compile_fuel", &py_set_compile_fuel, METH_O, nullptr},
    {"set_max_code_bytes", &py_set_max_code_bytes, METH_O, nullptr},
    {"set_allocator_mode", &py_set_allocator_mode, METH_O, nullptr},
    {"compiled_units", &py_compiled_units, METH_NOARGS, nullptr},
    {"memory_report", &py_memory_report, METH_NOARGS, nullptr},
    {"_after_fork_child", &py_after_fork_child, METH_NOARGS, nullptr},
    {nullptr, nullptr, 0, nullptr},
};

/// Initialize registry watchers and register os.fork child lock recovery.
int v16_mod_exec(PyObject* mod) {
    init_runtime_registry();
    if (PyObject* os_mod = PyImport_ImportModule("os")) {
        PyObject* cb = PyObject_GetAttrString(mod, "_after_fork_child");
        PyObject* reg_fn = PyObject_GetAttrString(os_mod, "register_at_fork");
        PyObject* kw = cb ? Py_BuildValue("{s:O}", "after_in_child", cb) : nullptr;
        PyObject* empty = PyTuple_New(0);
        if (reg_fn && kw && empty) Py_XDECREF(PyObject_Call(reg_fn, empty, kw));
        Py_XDECREF(empty);
        Py_XDECREF(kw);
        Py_XDECREF(reg_fn);
        Py_XDECREF(cb);
        Py_DECREF(os_mod);
    }
    PyErr_Clear();
    return 0;
}

PyModuleDef_Slot g_slots[] = {
    {Py_mod_exec, reinterpret_cast<void*>(&v16_mod_exec)},
#ifdef Py_MOD_GIL_NOT_USED
    {Py_mod_gil, Py_MOD_GIL_NOT_USED},
#endif
    {0, nullptr},
};

PyModuleDef g_v16_module = {
    PyModuleDef_HEAD_INIT,
    "_v16",
    "CPython 3.15/3.15t v16::prim native JIT runtime",
    0,
    g_methods,
    g_slots,
    nullptr,
    nullptr,
    nullptr,
};

} // namespace
} // namespace v16::py

PyMODINIT_FUNC PyInit__v16(void) { return PyModuleDef_Init(&v16::py::g_v16_module); }
