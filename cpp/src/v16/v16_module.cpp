// SPDX-License-Identifier: MIT
#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <concepts>
#include <initializer_list>
#include <type_traits>
#include <cstring>
#include <string_view>

#include <dct8/lexical_arena.hpp>

#include "lift_py315.hpp"
#include "registry.hpp"
#include "runtime_bridge.hpp"
#include "substrate/mach_ir.hpp"
#include "substrate/runtime/arena.hpp"
#include "vectorcall_dispatch.hpp"

namespace v16::py {
namespace {

std::atomic<bool>     enabled{false};
std::atomic<uint32_t> disabled_depth{0};

void sync_state() noexcept {
    const bool ok = disabled_depth.load() == 0;
    set_process_jit_enabled(enabled.load() && ok, -1, ok);
}

PyObject* py_err(PyObject* exc, const char* msg) noexcept {
    PyErr_SetString(exc, msg);
    return nullptr;
}

PyObject* py_value(PyObject* own) noexcept { return own; }
PyObject* py_value(bool v) noexcept { return PyBool_FromLong(v); }
PyObject* py_value(const char* s) noexcept {
    return s ? PyUnicode_FromString(s) : Py_NewRef(Py_None);
}
template<std::integral T>
PyObject* py_value(T v) noexcept {
    return std::is_signed_v<T> ? PyLong_FromLongLong(v) : PyLong_FromUnsignedLongLong(v);
}
struct Field {
    const char* key;
    PyObject*   value;
    template<typename T>
    Field(const char* k, T v) : key(k), value(py_value(v)) {}
};
/// Consume every field, including after allocation or insertion failure.
PyObject* dict(std::initializer_list<Field> fields) noexcept {
    PyObject* d = PyDict_New();
    for (const auto& f : fields) {
        if (!f.value || (d && PyDict_SetItemString(d, f.key, f.value) < 0)) Py_CLEAR(d);
        Py_XDECREF(f.value);
    }
    return d;
}

void reg_dict(PyObject* dict) noexcept {
    if (!dict || !PyDict_Check(dict)) return;
    PyObject *k = nullptr, *v = nullptr;
    for (Py_ssize_t pos = 0; PyDict_Next(dict, &pos, &k, &v);) {
        if (!PyFunction_Check(v)) continue;
        (void)register_process_function(reinterpret_cast<PyFunctionObject*>(v));
    }
}

/// Return process-wide JIT enabled state outside active disabled scopes.
PyObject* is_enabled(PyObject*, PyObject*) {
    return PyBool_FromLong(enabled.load() && disabled_depth.load() == 0);
}

/// Enable process-wide JIT compilation and register currently loaded Python functions.
PyObject* enable(PyObject*, PyObject* args, PyObject* kwargs) {
    static const char* keys[]
        = {"warmup", "type_hints", "parallel_loops", "caller_globals", nullptr};
    unsigned long long warmup = 8;
    int                hints = 1, par = 0;
    PyObject*          cg = nullptr;
    if (!PyArg_ParseTupleAndKeywords(
            args, kwargs, "|KppO", const_cast<char**>(keys), &warmup, &hints, &par, &cg
        ))
        return nullptr;
    const auto w = int32_t(warmup);
    enabled.store(true);
    set_process_jit_enabled(true, w);
    sync_state();
    PyObject *k = nullptr, *mod = nullptr;
    for (Py_ssize_t pos = 0; PyDict_Next(PyImport_GetModuleDict(), &pos, &k, &mod);)
        if (PyModule_Check(mod)) reg_dict(PyModule_GetDict(mod));
    PyObject* g = PyEval_GetGlobals();
    reg_dict(g);
    if (cg != g) reg_dict(cg);
    Py_RETURN_NONE;
}

/// Disable process-wide JIT policy.
PyObject* disable(PyObject*, PyObject*) {
    enabled.store(false);
    sync_state();
    Py_RETURN_NONE;
}

/// Enter re-entrant disabled context.
PyObject* enter_disabled(PyObject*, PyObject*) {
    disabled_depth.fetch_add(1);
    sync_state();
    Py_RETURN_NONE;
}

/// Exit re-entrant disabled context.
PyObject* exit_disabled(PyObject*, PyObject*) {
    if (!disabled_depth.load()) return py_err(PyExc_RuntimeError, "unbalanced disabled context");
    disabled_depth.fetch_sub(1);
    sync_state();
    Py_RETURN_NONE;
}

/// Begin verify-mode instrumentation for a single target function.
PyObject* begin_verify(PyObject*, PyObject* fn) {
    if (!PyFunction_Check(fn)) return py_err(PyExc_TypeError, "expected a Python function");
    auto* m = register_process_function(reinterpret_cast<PyFunctionObject*>(fn));
    if (!m) return PyErr_NoMemory();
    m->verifying.store(true, std::memory_order_release);
    return Py_BuildValue("(iiiiL)", 0, 0, -1, -1, 0LL);
}

/// End verify-mode instrumentation for a target function.
PyObject* end_verify(PyObject*, PyObject* args) {
    PyObject *fn = nullptr, *tok = nullptr;
    if (!PyArg_ParseTuple(args, "OO", &fn, &tok)) return nullptr;
    if (PyFunction_Check(fn))
        if (auto* m = lookup_fn_meta(reinterpret_cast<PyFunctionObject*>(fn)))
            m->verifying.store(false, std::memory_order_release);
    Py_RETURN_NONE;
}

/// Inspect per-function native compilation and dispatch counters.
PyObject* inspect(PyObject*, PyObject* fn) {
    if (!PyFunction_Check(fn)) return py_err(PyExc_TypeError, "inspect expects a Python function");
    auto*      m   = lookup_fn_meta(reinterpret_cast<PyFunctionObject*>(fn));
    const bool cmp = m && std::ranges::any_of(m->sig_table, [](const auto& s) {
                         return s.unit.load(std::memory_order_acquire) != nullptr;
                     });
    return dict(
        {{"schema", "v16.inspect.v2"},
         {"compiled", cmp},
         {"active", m && process_jit_enabled()},
         {"explicit_jit", m != nullptr},
         {"vectorcall_bound", m != nullptr},
         {"native_calls", m ? m->total_native_calls() : 0},
         {"bailout_calls", m ? m->bailout_calls.load() : 0},
         {"prim_ir", PyList_New(0)}}
    );
}

/// Run full PrimIR lift, lowering, and dual-ISA machine compilation without installing the unit.
PyObject* dry_run(PyObject*, PyObject* args, PyObject* kwargs) {
    static const char* keys[] = {"fn", "args", "arch", "type_hints", nullptr};
    PyObject *         fn = nullptr, *vals = nullptr;
    const char*        arch  = "x86_64";
    int                hints = 1;
    if (!PyArg_ParseTupleAndKeywords(
            args, kwargs, "O|Osp", const_cast<char**>(keys), &fn, &vals, &arch, &hints
        ))
        return nullptr;
    const std::string_view av(arch);
    if (!PyFunction_Check(fn) || (av != "arm64" && av != "x86_64"))
        return py_err(PyExc_ValueError, "invalid function or target");
    const Py_ssize_t n = vals && PyTuple_Check(vals) ? PyTuple_GET_SIZE(vals) : 0;
    if (n > 8) return py_err(PyExc_TypeError, "at most eight arguments supported");
    std::array<PyObject*, 8>     items{};
    std::array<prim::val_rep, 8> reps{};
    std::array<int64_t, 8>       ints{};
    std::array<double, 8>        fps{};
    for (Py_ssize_t i = 0; i < n; ++i) items[size_t(i)] = PyTuple_GET_ITEM(vals, i);
    if (!classify_and_unbox_args(items.data(), size_t(n), reps, ints, fps))
        return py_err(PyExc_TypeError, "invalid dry-run arguments");

    dct8::lexical_scope      scope;
    substrate::compile_arena arena(scope);
    auto                     env = make_py_lower_env(nullptr);
    const auto               res = lift_py315_to_prim(
        reinterpret_cast<PyFunctionObject*>(fn),
        {reps.data(), size_t(n)},
        env.rc.is_free_threaded,
        arena
    );
    prim::val_rep              ret_rep = prim::val_rep::void_;
    bool                       ok = res.status == LiftStatus::Ok && res.opt_g && res.frozen_resume_g
                                    && find_return_rep(*res.opt_g, ret_rep);
    const char*                err        = ok ? nullptr : "lift_failed";
    size_t                     code_bytes = 0;
    substrate::InspectArtifact insp{};
    if (ok) {
        PyDeoptContext dctx{res.frozen_resume_g, ret_rep};
        env.deopt_ctx = &dctx;
        prim::lower_config cfg{
            .abi = prim::entry_abi::prim_status_out, .resume_g = res.frozen_resume_g
        };
        substrate::MachProgram prog(arena);
        if (const auto lr = prim::lower_prim_to_mach(*res.opt_g, env, cfg, prog); !lr.ok()) {
            ok  = false;
            err = lr.error ? lr.error : "lower_failed";
        } else {
            const auto ta
                = av == "arm64" ? substrate::TargetArch::ARM64 : substrate::TargetArch::X86_64;
            const auto art = substrate::compile_mach_program(prog, ta, &insp);
            ok             = art.ok();
            err            = art.error;
            code_bytes     = ok ? art.code_size() : 0;
        }
    }
    if (res.frozen_resume_g)
        prim::free_frozen_prim_graph(const_cast<prim::prim_graph*>(res.frozen_resume_g));
    PyObject* amap = PyList_New(ok ? Py_ssize_t(insp.disasm.size()) : 0);
    if (!amap) return nullptr;
    for (size_t i = 0; ok && i < insp.disasm.size(); ++i) {
        const auto& r = insp.disasm[i];
        PyObject*   e = dict(
            {{"offset", r.code_offset},
             {"ssa_id", r.ssa_id},
             {"line", r.py_line},
             {"hex", r.hex_bytes.c_str()},
             {"asm", r.mnemonic.c_str()}}
        );
        if (!e) {
            Py_DECREF(amap);
            return nullptr;
        }
        PyList_SET_ITEM(amap, Py_ssize_t(i), e);
    }
    return dict(
        {{"ok", ok},
         {"arch", arch},
         {"type_hints", hints != 0},
         {"code_bytes", code_bytes},
         {"ir_asm_map", amap},
         {"error", err}}
    );
}

/// Return process-wide runtime statistics and live GIL status.
PyObject* stats(PyObject*, PyObject* args, PyObject* kwargs) {
    static const char* keys[] = {"reset", nullptr};
    int                reset  = 0;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "|p", const_cast<char**>(keys), &reset))
        return nullptr;
    bool gil = true;
    if (PyObject* gf = PySys_GetObject("_is_gil_enabled")) {
        if (PyObject* gr = PyObject_CallNoArgs(gf)) {
            gil = PyObject_IsTrue(gr) > 0;
            Py_DECREF(gr);
        }
    }
    PyErr_Clear();
    const auto st = registry_collect_stats(reset != 0);
    return dict(
        {{"enabled", is_enabled(nullptr, nullptr)},
         {"gil_enabled", gil},
         {"compiled_functions", st.compiled_fns},
         {"native_calls", st.native_calls},
         {"bailout_calls", st.bailout_calls}}
    );
}

PyObject* empty_list(PyObject*, PyObject*) { return PyList_New(0); }
PyObject* noop_none(PyObject*, PyObject*) { Py_RETURN_NONE; }
PyObject* memory_report(PyObject*, PyObject*) {
    return dict({{"compiled_functions", registry_collect_stats().compiled_fns}});
}

PyObject* set_budget(PyObject*, PyObject* val) {
    if (val != Py_None && PyLong_AsLongLong(val) == -1 && PyErr_Occurred()) return nullptr;
    Py_RETURN_NONE;
}

PyObject* set_allocator_mode(PyObject*, PyObject* val) {
    long m = -1;
    if (PyUnicode_Check(val)) {
        const char* s = PyUnicode_AsUTF8(val);
        if (!s) return nullptr;
        constexpr std::string_view modes[] = {"auto", "stock", "manual"};
        const auto                 it      = std::find(std::begin(modes), std::end(modes), s);
        m                                  = it == std::end(modes) ? -1 : it - std::begin(modes);
    } else {
        m = PyLong_AsLong(val);
        if (m == -1 && PyErr_Occurred()) return nullptr;
    }
    return (m < 0 || m > 2) ? py_err(PyExc_ValueError, "invalid allocator mode") :
                              Py_NewRef(Py_None);
}

PyObject* abi_layout(PyObject*, PyObject*) {
    return dict(
        {{"swar_prefix_bytes", 48},
         {"preheader_bytes", 48 - sizeof(PyObject)},
         {"pyobject_size", sizeof(PyObject)},
         {"pydictv_valid_off", 3},
         {"pydictv_values_off", 8},
         {"pyfloat_fval_off", offsetof(PyFloatObject, ob_fval)},
         {"pyobject_type_off", offsetof(PyObject, ob_type)}}
    );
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
    {"set_compile_fuel", set_budget, METH_O, "Set fuel."},
    {"set_max_code_bytes", set_budget, METH_O, "Set code budget."},
    {"set_allocator_mode", set_allocator_mode, METH_O, "Set allocator mode."},
    {"enable_crash_diagnostics", noop_none, METH_NOARGS, "Enable diagnostics."},
    {"_abi_layout", abi_layout, METH_NOARGS, "Return ABI layout."},
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef definition = {
    PyModuleDef_HEAD_INIT, "_v16", "V16 PrimIR.", -1, methods, nullptr, nullptr, nullptr, nullptr
};

}   // namespace

/// Initialize the _v16 CPython 3.15/3.15t native module.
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
