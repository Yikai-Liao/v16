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
#include "runtime/island.hpp"
#include "runtime_bridge.hpp"
#include "substrate/mach_ir.hpp"
#include "substrate/runtime/arena.hpp"
#include "vectorcall_dispatch.hpp"

namespace v16::py {
namespace {

std::atomic<bool>     enabled{false};
std::atomic<uint32_t> disabled_depth{0};
std::atomic<int32_t>  configured_warmup{8};
std::atomic<bool>     configured_type_hints{true};
std::atomic<bool>     configured_parallel_loops{false};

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
    configured_warmup.store(w, std::memory_order_relaxed);
    configured_type_hints.store(hints != 0, std::memory_order_relaxed);
    configured_parallel_loops.store(par != 0, std::memory_order_relaxed);
    enabled.store(true);
    set_process_jit_enabled(true, w, disabled_depth.load() == 0);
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

/// Begin verify-mode instrumentation for a single target function without mutating global policy.
PyObject* begin_verify(PyObject*, PyObject* fn) {
    if (!PyFunction_Check(fn)) return py_err(PyExc_TypeError, "expected a Python function");
    auto*      pfn         = reinterpret_cast<PyFunctionObject*>(fn);
    auto*      existing    = lookup_fn_meta(pfn);
    const bool was_tracked = existing && !existing->untracked.load(std::memory_order_acquire);
    auto*      m           = register_process_function(pfn);
    if (!m) return PyErr_NoMemory();
    const int32_t prev_warmup = m->warmup_override.exchange(1, std::memory_order_acq_rel);
    const bool    prev_ver    = m->verifying.exchange(true, std::memory_order_acq_rel);
    return Py_BuildValue("(iiiiL)", int(was_tracked), int(prev_ver), int(prev_warmup), 0, 0LL);
}

/// End verify-mode instrumentation for a target function and restore pre-verify tracking state.
PyObject* end_verify(PyObject*, PyObject* args) {
    PyObject *fn = nullptr, *tok = nullptr;
    if (!PyArg_ParseTuple(args, "OO", &fn, &tok)) return nullptr;
    int       was_tracked = 1, prev_ver = 0, prev_warmup = -1, unused_i = 0;
    long long unused_ll = 0;
    if (!PyArg_ParseTuple(
            tok, "iiiiL", &was_tracked, &prev_ver, &prev_warmup, &unused_i, &unused_ll
        ))
        return nullptr;
    if (PyFunction_Check(fn)) {
        auto* pfn = reinterpret_cast<PyFunctionObject*>(fn);
        if (auto* m = lookup_fn_meta(pfn)) {
            m->warmup_override.store(prev_warmup, std::memory_order_release);
            m->verifying.store(prev_ver != 0, std::memory_order_release);
        }
        if (!was_tracked) detach_fn_meta_for_verify(pfn);
    }
    Py_RETURN_NONE;
}

/// Inspect per-function native compilation and dispatch counters.
PyObject* inspect(PyObject*, PyObject* fn) {
    if (!PyFunction_Check(fn)) return py_err(PyExc_TypeError, "inspect expects a Python function");
    auto*      pfn      = reinterpret_cast<PyFunctionObject*>(fn);
    auto*      m        = lookup_fn_meta(pfn);
    const bool tracked  = m && !m->untracked.load(std::memory_order_acquire);
    const bool vc_bound = tracked && is_vectorcall_bound(pfn, m);
    const bool cmp      = tracked && std::ranges::any_of(m->sig_table, [](const auto& s) {
                         return s.unit.load(std::memory_order_acquire) != nullptr;
                          });
    const bool active
        = cmp && vc_bound
          && (process_jit_enabled()
              || (m->verifying.load(std::memory_order_acquire) && process_verification_allowed()));
    const auto cm     = registry_collect_fn_metrics(m);
    PyObject*  cm_obj = dict(
        {{"compile_ns", cm.compile_ns},
         {"frame_bytes", cm.frame_bytes},
         {"prim_nodes_initial", cm.prim_nodes_initial},
         {"prim_nodes_final", cm.prim_nodes_final},
         {"rc_ops_elided", cm.rc_ops_elided},
         {"rc_ops_survived", cm.rc_ops_survived},
         {"virt_allocs_elided", cm.virt_allocs_elided},
         {"virt_commits_emitted", cm.virt_commits_emitted},
         {"guards_hoisted_licm", cm.guards_hoisted_licm},
         {"guards_in_loop", cm.guards_in_loop},
         {"hot_code_bytes", cm.hot_code_bytes},
         {"cold_code_bytes", cm.cold_code_bytes},
         {"pc_loc_count", cm.pc_loc_count},
         {"spilled_vregs", cm.spilled_vregs},
         {"cutpoint_count", cm.cutpoint_count},
         {"cutpoint_hits", m ? m->cutpoint_hits.load(std::memory_order_relaxed) : 0},
         {"resume_steps", m ? m->resume_steps.load(std::memory_order_relaxed) : 0},
         {"strip_mode", cm.strip_mode},
         {"recompile_epoch", cm.recompile_epoch}}
    );
    if (!cm_obj) return nullptr;
    const auto ops = registry_collect_fn_ops(m);
    PyObject*  ir  = PyList_New(Py_ssize_t(ops.size()));
    if (!ir) {
        Py_DECREF(cm_obj);
        return nullptr;
    }
    for (size_t i = 0; i < ops.size(); ++i) {
        PyObject* s = PyUnicode_FromString(prim::prim_op_name(prim::prim_op(ops[i])));
        if (!s) {
            Py_DECREF(ir);
            Py_DECREF(cm_obj);
            return nullptr;
        }
        PyList_SET_ITEM(ir, Py_ssize_t(i), s);
    }
    const uint64_t ok_rets = m ? m->total_native_calls() : 0;
    return dict(
        {{"schema", "v16.inspect.v2"},
         {"compiled", cmp},
         {"active", active},
         {"compile_metrics", cm_obj},
         {"explicit_jit", tracked},
         {"vectorcall_bound", vc_bound},
         {"native_calls", ok_rets},
         {"native_ok_returns", ok_rets},
         {"deopt_exits", m ? m->deopt_exits.load(std::memory_order_relaxed) : 0},
         {"stock_fallbacks", m ? m->stock_fallbacks.load(std::memory_order_relaxed) : 0},
         {"bailout_calls", m ? m->bailout_calls.load(std::memory_order_relaxed) : 0},
         {"prim_ir", ir}}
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
    if (n >= substrate::kMaxCallArgs) return py_err(PyExc_TypeError, "too many arguments");
    std::array<PyObject*, substrate::kMaxCallArgs>     items{};
    std::array<prim::val_rep, substrate::kMaxCallArgs> reps{};
    std::array<int64_t, substrate::kMaxCallArgs>       ints{};
    std::array<double, substrate::kMaxCallArgs>        fps{};
    for (Py_ssize_t i = 0; i < n; ++i) items[size_t(i)] = PyTuple_GET_ITEM(vals, i);
    if (!classify_and_unbox_args(items.data(), size_t(n), reps, ints, fps))
        return py_err(PyExc_TypeError, "invalid dry-run arguments");

    dct8::lexical_scope      scope;
    substrate::compile_arena arena(scope);
    auto                     env = make_py_lower_env(nullptr);
    auto                     res = lift_py315_to_prim(
        reinterpret_cast<PyFunctionObject*>(fn),
        {reps.data(), size_t(n)},
        env.rc.is_free_threaded,
        arena,
        false
    );
    Py_CLEAR(res.pinned_const);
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
    PyObject* ssa_list = PyList_New(0);
    if (!ssa_list) {
        if (res.frozen_resume_g)
            prim::free_frozen_prim_graph(const_cast<prim::prim_graph*>(res.frozen_resume_g));
        return nullptr;
    }
    if (ok && res.opt_g) {
        for (const auto& blk : res.opt_g->blocks) {
            for (uint32_t nid : blk.insts.span()) {
                const auto& nd = res.opt_g->nodes[nid];
                PyObject*   row
                    = dict({{"id", nid}, {"op", prim::prim_op_name(prim::prim_op(nd.op))}});
                if (!row || PyList_Append(ssa_list, row) < 0) {
                    Py_XDECREF(row);
                    Py_DECREF(ssa_list);
                    if (res.frozen_resume_g)
                        prim::free_frozen_prim_graph(
                            const_cast<prim::prim_graph*>(res.frozen_resume_g)
                        );
                    return nullptr;
                }
                Py_DECREF(row);
            }
        }
    }
    if (res.frozen_resume_g)
        prim::free_frozen_prim_graph(const_cast<prim::prim_graph*>(res.frozen_resume_g));
    std::string jsonl = std::string(R"({"target":")") + arch + R"(","ok":)"
                        + (ok ? "true" : "false") + R"(,"code_bytes":)" + std::to_string(code_bytes)
                        + "}";
    PyObject*   amap  = PyList_New(ok ? Py_ssize_t(insp.disasm.size()) : 0);
    if (!amap) {
        Py_DECREF(ssa_list);
        return nullptr;
    }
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
            Py_DECREF(ssa_list);
            return nullptr;
        }
        PyList_SET_ITEM(amap, Py_ssize_t(i), e);
    }
    return dict(
        {{"ok", ok},
         {"arch", arch},
         {"target", arch},
         {"jsonl", jsonl.c_str()},
         {"flat_ssa", ssa_list},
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
#ifdef Py_GIL_DISABLED
    constexpr bool free_threaded = true;
#else
    constexpr bool free_threaded = false;
#endif
    const auto& cm = st.metrics;
    return dict(
        {{"enabled", is_enabled(nullptr, nullptr)},
         {"disable_depth", disabled_depth.load(std::memory_order_acquire)},
         {"gil_enabled", gil},
         {"free_threaded", free_threaded},
         {"warmup_threshold", configured_warmup.load(std::memory_order_relaxed)},
         {"type_hints", configured_type_hints.load(std::memory_order_relaxed)},
         {"parallel_loops", configured_parallel_loops.load(std::memory_order_relaxed)},
         {"compiled_functions", st.compiled_fns},
         {"compiled_fns", st.compiled_fns},
         {"tracked_functions", st.tracked_fns},
         {"fn_meta_allocs", st.fn_meta_allocs},
         {"unit_allocs", st.unit_allocs},
         {"unit_reclaims", st.unit_reclaims},
         {"cutpoint_hits", st.cutpoint_hits},
         {"resume_steps", st.resume_steps},
         {"retired_units_pending", st.retired_units_pending},
         {"watcher_invalidations", st.watcher_invalidations},
         {"native_calls", st.native_calls},
         {"bailout_calls", st.bailout_calls},
         {"bailouts", st.bailout_calls},
         {"compile_ns", cm.compile_ns},
         {"frame_bytes", cm.frame_bytes},
         {"prim_nodes_initial", cm.prim_nodes_initial},
         {"prim_nodes_final", cm.prim_nodes_final},
         {"rc_ops_elided", cm.rc_ops_elided},
         {"rc_ops_survived", cm.rc_ops_survived},
         {"virt_allocs_elided", cm.virt_allocs_elided},
         {"virt_commits_emitted", cm.virt_commits_emitted},
         {"guards_hoisted_licm", cm.guards_hoisted_licm},
         {"guards_in_loop", cm.guards_in_loop},
         {"hot_code_bytes", cm.hot_code_bytes},
         {"cold_code_bytes", cm.cold_code_bytes},
         {"pc_loc_count", cm.pc_loc_count},
         {"spilled_vregs", cm.spilled_vregs},
         {"cutpoint_count", cm.cutpoint_count},
         {"strip_mode", cm.strip_mode},
         {"recompile_epoch", cm.recompile_epoch}}
    );
}

PyObject* compiled_units_fn(PyObject*, PyObject*) {
    const auto units = registry_list_compiled_units();
    PyObject*  list  = PyList_New(Py_ssize_t(units.size()));
    if (!list) return nullptr;
    for (size_t i = 0; i < units.size(); ++i) {
        const auto& u = units[i];
        PyObject*   e = dict(
            {{"name", u.name},
             {"code_bytes", u.code_bytes},
             {"native_calls", u.native_calls},
             {"bailout_calls", u.bailout_calls},
             {"deopt_count", u.deopt_count}}
        );
        if (!e) {
            Py_DECREF(list);
            return nullptr;
        }
        PyList_SET_ITEM(list, Py_ssize_t(i), e);
    }
    return list;
}

PyObject* top_bailouts_fn(PyObject*, PyObject*) {
    const auto rows = registry_top_bailouts();
    PyObject*  list = PyList_New(Py_ssize_t(rows.size()));
    if (!list) return nullptr;
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& r = rows[i];
        PyObject*   e = dict(
            {{"name", r.name},
             {"bailout_calls", r.bailout_calls},
             {"deopt_count", r.deopt_count},
             {"native_calls", r.native_calls}}
        );
        if (!e) {
            Py_DECREF(list);
            return nullptr;
        }
        PyList_SET_ITEM(list, Py_ssize_t(i), e);
    }
    return list;
}

PyObject* enable_crash_diagnostics_fn(PyObject*, PyObject*) {
    PyObject* fh = PyImport_ImportModule("faulthandler");
    if (!fh) return nullptr;
    PyObject* res = PyObject_CallMethod(fh, "enable", nullptr);
    Py_DECREF(fh);
    if (!res) return nullptr;
    Py_DECREF(res);
    Py_RETURN_NONE;
}
PyObject* memory_report(PyObject*, PyObject*) {
    const auto st = registry_collect_stats();
    return dict(
        {{"compiled_functions", st.compiled_fns},
         {"tracked_functions", st.tracked_fns},
         {"retired_units_pending", st.retired_units_pending}}
    );
}

PyObject* set_compile_fuel_fn(PyObject*, PyObject* val) {
    if (val == Py_None) {
        set_compile_fuel_limit(-1);
        Py_RETURN_NONE;
    }
    const long long n = PyLong_AsLongLong(val);
    if (n == -1 && PyErr_Occurred()) return nullptr;
    if (n < 0) return py_err(PyExc_ValueError, "compile fuel must be non-negative");
    set_compile_fuel_limit(int64_t(n));
    Py_RETURN_NONE;
}

PyObject* set_max_code_bytes_fn(PyObject*, PyObject* val) {
    if (val == Py_None) {
        set_max_code_bytes_limit(-1);
        Py_RETURN_NONE;
    }
    const long long n = PyLong_AsLongLong(val);
    if (n == -1 && PyErr_Occurred()) return nullptr;
    if (n < 0) return py_err(PyExc_ValueError, "max code bytes must be non-negative");
    set_max_code_bytes_limit(int64_t(n));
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

PyObject* prim_schema_fn(PyObject*, PyObject*) {
    PyObject* ops  = PyList_New(prim::PRIM_OP_COUNT);
    PyObject* reps = PyList_New(prim::K_VAL_REP_COUNT);
    if (!ops || !reps) {
        Py_XDECREF(ops);
        Py_XDECREF(reps);
        return nullptr;
    }
    for (uint8_t i = 0; i < prim::PRIM_OP_COUNT; ++i) {
        PyObject* s = PyUnicode_FromString(prim::K_PRIM_OP_INFO[i].name);
        if (!s) {
            Py_DECREF(ops);
            Py_DECREF(reps);
            return nullptr;
        }
        PyList_SET_ITEM(ops, Py_ssize_t(i), s);
    }
    for (uint8_t i = 0; i < prim::K_VAL_REP_COUNT; ++i) {
        PyObject* s = PyUnicode_FromString(prim::K_VAL_REP_NAMES[i]);
        if (!s) {
            Py_DECREF(ops);
            Py_DECREF(reps);
            return nullptr;
        }
        PyList_SET_ITEM(reps, Py_ssize_t(i), s);
    }
    return dict({{"ops", ops}, {"val_reps", reps}});
}

PyObject* abi_layout(PyObject*, PyObject*) {
    constexpr size_t kSwarPrefix = 48u;
    return dict(
        {{"swar_prefix_bytes", kSwarPrefix},
         {"preheader_bytes", kSwarPrefix - sizeof(PyObject)},
         {"pyobject_size", sizeof(PyObject)},
         {"pydictv_valid_off", island::pydictv_valid_offset()},
         {"pydictv_values_off", island::pydictv_values_offset()},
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
    {"top_bailouts", top_bailouts_fn, METH_NOARGS, "Return bailouts."},
    {"compiled_units", compiled_units_fn, METH_NOARGS, "Return units."},
    {"memory_report", memory_report, METH_NOARGS, "Return memory."},
    {"set_compile_fuel", set_compile_fuel_fn, METH_O, "Set fuel."},
    {"set_max_code_bytes", set_max_code_bytes_fn, METH_O, "Set code budget."},
    {"set_allocator_mode", set_allocator_mode, METH_O, "Set allocator mode."},
    {"enable_crash_diagnostics", enable_crash_diagnostics_fn, METH_NOARGS, "Enable diagnostics."},
    {"_prim_schema", prim_schema_fn, METH_NOARGS, "Return PrimIR schema."},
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
