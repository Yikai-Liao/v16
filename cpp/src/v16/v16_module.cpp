#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <cstdlib>
#include <exception>
#include <string>

#include "substrate/diag_ledger.hpp"
#include "substrate/executable_pool.hpp"
#include "substrate/external_span_view.hpp"
#include "substrate/simd_witness.hpp"
#include "entry_stub_table.hpp"
#include "external_span.hpp"
#include "ic_recipe.hpp"
#include "swar_object.hpp"
#include "v16/abi_layout.hpp"
#include "v16/flat_ssa.hpp"
#include "v16/runtime_stats.hpp"
#include "v16/watcher_graph.hpp"

namespace {

using v16::AllocatorMode;
using v16::CompiledPyUnit;
using v16::EnableConfig;
using v16::InspectSnapshot;
using v16::InstrumentOptions;
using v16::RuntimeStatsSnapshot;
using v16::VerifyToken;
using v16::WatcherGraph;
using v16::substrate::TargetArch;

bool g_ic_verified = false;
std::string g_ic_detail = "uninitialized";

inline void dset(PyObject* d, const char* k, PyObject* v) noexcept {
    if (v) {
        PyDict_SetItemString(d, k, v);
        Py_DECREF(v);
    }
}

inline const char* active_local_gc_label() noexcept {
#if defined(V16_HAS_DCT8)
    return "dct8::lexical_arena";
#else
    return "fallback::malloc";
#endif
}

PyObject* unit_to_dict(const CompiledPyUnit& u) {
    PyObject* d = PyDict_New();
    if (!d) return nullptr;
    const auto* ins = u.inspect_data.get();
    dset(d, "qualname", PyUnicode_FromString(u.qualname.c_str()));
    dset(d, "target", PyUnicode_FromString(std::string(v16::substrate::arch_name(u.target_arch)).c_str()));
    dset(d, "ok", PyBool_FromLong(u.compile_ok));
    dset(d, "used_type_hints", PyBool_FromLong(u.used_type_hints));
    dset(d, "code_bytes", PyLong_FromSize_t(u.native_code_bytes));
    dset(d, "native_calls", PyLong_FromUnsignedLongLong(u.total_native_calls()));
    dset(d, "bailout_calls", PyLong_FromUnsignedLongLong(u.total_bailout_calls()));
    if (!u.compile_ok) {
        dset(d, "error", PyUnicode_FromString(u.error.c_str()));
    }

    const size_t cp_n = ins ? ins->const_pool.size() : 0u;
    PyObject* cp = PyList_New(static_cast<Py_ssize_t>(cp_n));
    for (size_t i = 0; i < cp_n; ++i) {
        PyList_SET_ITEM(
            cp, static_cast<Py_ssize_t>(i),
            PyUnicode_FromString(("@const[" + std::to_string(i) + "]:" + ins->const_pool[i].sym_label).c_str()));
    }
    dset(d, "const_pool", cp);

    const size_t ssa_n = ins ? ins->ssa_dump.size() : 0u;
    PyObject* ssa = PyList_New(static_cast<Py_ssize_t>(ssa_n));
    for (size_t i = 0; i < ssa_n; ++i) {
        PyList_SET_ITEM(ssa, static_cast<Py_ssize_t>(i), PyUnicode_FromString(ins->ssa_dump[i].c_str()));
    }
    dset(d, "flat_ssa", ssa);

    PyObject* ra = PyList_New(0);
    if (ins) {
        for (const auto& r : ins->reg_alloc) {
            if (r.live_start > r.live_end) continue;
            PyObject* it = PyDict_New();
            std::string loc = r.spilled
                                  ? ("spill[" + std::to_string(r.spill_offset) + "]")
                                  : std::string(r.is_float
                                                    ? v16::substrate::fpr_name(u.target_arch, r.phys_reg)
                                                    : v16::substrate::gpr_name(u.target_arch, r.phys_reg));
            dset(it, "vreg", PyLong_FromUnsignedLong(r.vreg));
            dset(it, "spilled", PyBool_FromLong(r.spilled));
            dset(it, "location", PyUnicode_FromString(loc.c_str()));
            dset(it, "live_range", Py_BuildValue("(II)", r.live_start, r.live_end));
            PyList_Append(ra, it);
            Py_DECREF(it);
        }
    }
    dset(d, "reg_alloc", ra);

    const size_t am_n = ins ? ins->disasm.size() : 0u;
    PyObject* am = PyList_New(static_cast<Py_ssize_t>(am_n));
    for (size_t i = 0; i < am_n; ++i) {
        const auto& a = ins->disasm[i];
        PyObject* row = PyDict_New();
        dset(row, "offset", PyLong_FromUnsignedLong(a.code_offset));
        dset(row, "ssa_id", PyLong_FromUnsignedLong(a.ssa_id));
        dset(row, "py_line", PyLong_FromUnsignedLong(a.py_line));
        dset(row, "bytes", PyUnicode_FromString(a.hex_bytes.c_str()));
        dset(row, "asm", PyUnicode_FromString(a.mnemonic.c_str()));
        PyList_SET_ITEM(am, static_cast<Py_ssize_t>(i), row);
    }
    dset(d, "ir_asm_map", am);

    PyObject* il = PyList_New(static_cast<Py_ssize_t>(u.intrinsics.size()));
    for (size_t i = 0; i < u.intrinsics.size(); ++i) {
        PyObject* row = PyDict_New();
        dset(row, "py_line", PyLong_FromUnsignedLong(u.intrinsics[i].py_line));
        dset(row, "kind", PyUnicode_FromString(u.intrinsics[i].kind.c_str()));
        dset(row, "kernel", PyUnicode_FromString(u.intrinsics[i].kernel_symbol.c_str()));
        PyList_SET_ITEM(il, static_cast<Py_ssize_t>(i), row);
    }
    dset(d, "lowered_intrinsics", il);

    const size_t ml_n = ins ? ins->missed_opts.size() : 0u;
    PyObject* ml = PyList_New(static_cast<Py_ssize_t>(ml_n));
    for (size_t i = 0; i < ml_n; ++i) {
        PyObject* row = PyDict_New();
        dset(row, "py_line", PyLong_FromUnsignedLong(ins->missed_opts[i].py_line));
        dset(row, "pass", PyUnicode_FromString(ins->missed_opts[i].pass.c_str()));
        dset(row, "reason", PyUnicode_FromString(ins->missed_opts[i].reason_code.c_str()));
        dset(row, "detail", PyUnicode_FromString(ins->missed_opts[i].detail.c_str()));
        PyList_SET_ITEM(ml, static_cast<Py_ssize_t>(i), row);
    }
    dset(d, "missed_optimizations", ml);
    dset(
        d, "jsonl",
        PyUnicode_FromString(
            v16::substrate::format_inspect_jsonl(
                u.qualname, u.target_arch, u.native_code_bytes,
                ins ? std::span<const v16::substrate::InspectConstEntry>(ins->const_pool)
                    : std::span<const v16::substrate::InspectConstEntry>{},
                ins ? std::span<const std::string>(ins->ssa_dump)
                    : std::span<const std::string>{},
                ins ? std::span<const v16::substrate::AsmLineRecord>(ins->disasm)
                    : std::span<const v16::substrate::AsmLineRecord>{},
                u.intrinsics,
                ins ? std::span<const v16::substrate::MissedOptRecord>(ins->missed_opts)
                    : std::span<const v16::substrate::MissedOptRecord>{})
                .c_str()));
    return d;
}

PyObject* py_enable(PyObject*, PyObject* args, PyObject* kwargs) {
    static const char* kw[] = {"warmup", "type_hints", "parallel_loops", nullptr};
    unsigned long long warmup = 8;
    int type_hints = 1;
    int parallel_loops = 0;
    if (!PyArg_ParseTupleAndKeywords(
            args, kwargs, "|Kpp", const_cast<char**>(kw), &warmup, &type_hints, &parallel_loops)) {
        return nullptr;
    }
    try {
        WatcherGraph::instance().enable(EnableConfig{warmup, type_hints != 0, parallel_loops != 0});
        Py_RETURN_NONE;
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return nullptr;
    } catch (...) {
        PyErr_SetString(PyExc_RuntimeError, "unexpected C++ exception in _v16.enable");
        return nullptr;
    }
}

PyObject* py_disable(PyObject*, PyObject*) {
    WatcherGraph::instance().disable();
    Py_RETURN_NONE;
}

PyObject* py_is_enabled(PyObject*, PyObject*) {
    return PyBool_FromLong(WatcherGraph::instance().is_enabled() ? 1 : 0);
}

PyObject* py_enter_disabled(PyObject*, PyObject*) {
    WatcherGraph::instance().enter_disabled();
    Py_RETURN_NONE;
}

PyObject* py_exit_disabled(PyObject*, PyObject*) {
    WatcherGraph::instance().exit_disabled();
    Py_RETURN_NONE;
}

PyObject* py_instrument(PyObject*, PyObject* args, PyObject* kwargs) {
    static const char* kw[] = {"fn", "warmup", "type_hints", nullptr};
    PyObject* fn_obj = nullptr;
    long long warmup = -1;
    int type_hints = -1;
    if (!PyArg_ParseTupleAndKeywords(
            args, kwargs, "O|Li", const_cast<char**>(kw), &fn_obj, &warmup, &type_hints)) {
        return nullptr;
    }
    if (!PyFunction_Check(fn_obj)) {
        PyErr_SetString(PyExc_TypeError, "jit() expects a Python function");
        return nullptr;
    }
    try {
        InstrumentOptions opts{};
        opts.explicit_jit = true;
        opts.warmup = warmup;
        opts.type_hints = (type_hints < 0) ? int8_t(-1) : int8_t(type_hints != 0 ? 1 : 0);
        WatcherGraph::instance().instrument_function(reinterpret_cast<PyFunctionObject*>(fn_obj), opts);
        return Py_NewRef(fn_obj);
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return nullptr;
    } catch (...) {
        PyErr_SetString(PyExc_RuntimeError, "unexpected C++ exception in _v16.instrument");
        return nullptr;
    }
}

PyObject* py_begin_verify(PyObject*, PyObject* fn_obj) {
    if (!PyFunction_Check(fn_obj)) {
        PyErr_SetString(PyExc_TypeError, "verify() expects a Python function");
        return nullptr;
    }
    try {
        const VerifyToken tok =
            WatcherGraph::instance().begin_verify_function(reinterpret_cast<PyFunctionObject*>(fn_obj));
        return Py_BuildValue(
            "(iiLi)",
            tok.existed ? 1 : 0,
            tok.was_explicit ? 1 : 0,
            static_cast<long long>(tok.prev_warmup),
            static_cast<int>(tok.prev_type_hints));
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return nullptr;
    } catch (...) {
        PyErr_SetString(PyExc_RuntimeError, "unexpected C++ exception in _v16._begin_verify");
        return nullptr;
    }
}

PyObject* py_end_verify(PyObject*, PyObject* args) {
    PyObject* fn_obj = nullptr;
    int existed = 0;
    int was_explicit = 0;
    long long prev_warmup = -1;
    int prev_type_hints = -1;
    if (!PyArg_ParseTuple(args, "O(iiLi)", &fn_obj, &existed, &was_explicit, &prev_warmup, &prev_type_hints)) {
        return nullptr;
    }
    if (!PyFunction_Check(fn_obj)) {
        PyErr_SetString(PyExc_TypeError, "verify() expects a Python function");
        return nullptr;
    }
    VerifyToken tok{};
    tok.existed = (existed != 0);
    tok.was_explicit = (was_explicit != 0);
    tok.prev_warmup = static_cast<int64_t>(prev_warmup);
    tok.prev_type_hints = static_cast<int8_t>(prev_type_hints);
    WatcherGraph::instance().end_verify_function(reinterpret_cast<PyFunctionObject*>(fn_obj), tok);
    Py_RETURN_NONE;
}

PyObject* py_inspect(PyObject*, PyObject* fn_obj) {
    if (!PyFunction_Check(fn_obj)) {
        PyErr_SetString(PyExc_TypeError, "inspect() expects a Python function");
        return nullptr;
    }
    try {
        const InspectSnapshot snap =
            WatcherGraph::instance().inspect_function(reinterpret_cast<PyFunctionObject*>(fn_obj));
        PyObject* d = snap.unit ? unit_to_dict(*snap.unit) : PyDict_New();
        if (!d) return nullptr;
        dset(d, "schema", PyUnicode_FromString("v16.inspect.v2"));
        dset(d, "compiled", PyBool_FromLong(snap.compiled ? 1 : 0));
        dset(d, "active", PyBool_FromLong(snap.active ? 1 : 0));
        dset(d, "explicit_jit", PyBool_FromLong(snap.explicit_jit ? 1 : 0));
        dset(d, "vectorcall_bound", PyBool_FromLong(snap.vectorcall_bound ? 1 : 0));
        dset(d, "invalidated", PyBool_FromLong(snap.invalidated ? 1 : 0));
        dset(d, "calls", PyLong_FromUnsignedLongLong(snap.warmup_calls));
        dset(d, "trusted_hint_mask", PyLong_FromUnsignedLongLong(snap.trusted_hint_mask));
        dset(d, "param_poly_mask", PyLong_FromUnsignedLongLong(snap.param_poly_mask));
        dset(d, "warmup_profile_samples", PyLong_FromUnsignedLong(snap.warmup_profile_samples));
        dset(d, "poly_site_count", PyLong_FromUnsignedLong(snap.poly_site_count));
        if (!snap.unit) {
            dset(d, "native_calls", PyLong_FromUnsignedLongLong(0));
            dset(d, "bailout_calls", PyLong_FromUnsignedLongLong(0));
        }

        PyObject* entries = PyDict_New();
        dset(entries, "vectorcall_thunk_bytes", PyLong_FromSize_t(snap.vectorcall_thunk_bytes));
        dset(entries, "native_code_bytes", PyLong_FromSize_t(snap.unit ? snap.unit->native_code_bytes : 0));
        dset(entries, "has_inner_exec", PyBool_FromLong(snap.unit && snap.unit->has_inner_exec ? 1 : 0));
        dset(d, "entries", entries);

        PyObject* deps = PyDict_New();
        dset(deps, "watched_dicts", PyLong_FromSize_t(snap.watched_dicts_count));
        dset(deps, "watched_types", PyLong_FromSize_t(snap.watched_types_count));
        dset(d, "deps", deps);
        return d;
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return nullptr;
    } catch (...) {
        PyErr_SetString(PyExc_RuntimeError, "unexpected C++ exception in _v16.inspect");
        return nullptr;
    }
}

PyObject* py_dry_run(PyObject*, PyObject* args, PyObject* kwargs) {
    static const char* kw[] = {"fn", "sample_args", "arch", "type_hints", nullptr};
    PyObject* fn_obj = nullptr;
    PyObject* seq = nullptr;
    const char* as = "arm64";
    int type_hints = 1;
    if (!PyArg_ParseTupleAndKeywords(
            args, kwargs, "OO|sp", const_cast<char**>(kw), &fn_obj, &seq, &as, &type_hints)) {
        return nullptr;
    }
    if (!PyFunction_Check(fn_obj)) {
        PyErr_SetString(PyExc_TypeError, "fn must be a function");
        return nullptr;
    }
    TargetArch arch = TargetArch::ARM64;
    std::string sv(as);
    for (char& ch : sv) {
        if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
    }
    if (sv == "arm64" || sv == "aarch64") {
        arch = TargetArch::ARM64;
    } else if (sv == "x86_64" || sv == "x64" || sv == "amd64") {
        arch = TargetArch::X86_64;
    } else {
        PyErr_SetString(PyExc_ValueError, "arch must be arm64 or x86_64");
        return nullptr;
    }
    PyObject* tup = PySequence_Fast(seq, "sample_args must be a sequence");
    if (!tup) return nullptr;
    try {
        auto u = WatcherGraph::instance().compile_dry_run(
            reinterpret_cast<PyFunctionObject*>(fn_obj),
            PySequence_Fast_ITEMS(tup),
            PySequence_Fast_GET_SIZE(tup),
            arch,
            type_hints != 0);
        Py_DECREF(tup);
        return unit_to_dict(*u);
    } catch (const std::exception& e) {
        Py_DECREF(tup);
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return nullptr;
    } catch (...) {
        Py_DECREF(tup);
        PyErr_SetString(PyExc_RuntimeError, "unexpected C++ exception in _v16.compile_dry_run");
        return nullptr;
    }
}

PyObject* py_top_bailouts(PyObject*, PyObject*) {
    auto evs = v16::substrate::get_top_bailouts(32);
    PyObject* lst = PyList_New(static_cast<Py_ssize_t>(evs.size()));
    for (size_t i = 0; i < evs.size(); ++i) {
        PyObject* r = PyDict_New();
        dset(r, "qualname", PyUnicode_FromString(evs[i].qualname.c_str()));
        dset(r, "py_line", PyLong_FromUnsignedLong(evs[i].py_line));
        dset(r, "reason", PyUnicode_FromString(std::string(v16::substrate::bailout_reason_name(evs[i].reason)).c_str()));
        dset(r, "observed_type", PyUnicode_FromString(evs[i].observed_type.c_str()));
        dset(r, "count", PyLong_FromUnsignedLongLong(evs[i].count));
        PyList_SET_ITEM(lst, static_cast<Py_ssize_t>(i), r);
    }
    return lst;
}

PyObject* py_stats(PyObject*, PyObject* args, PyObject* kwargs) {
    static const char* kw[] = {"reset", nullptr};
    int reset = 0;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "|p", const_cast<char**>(kw), &reset)) {
        return nullptr;
    }
    try {
        const RuntimeStatsSnapshot st = WatcherGraph::instance().stats(reset != 0);
        PyObject* d = PyDict_New();
        if (!d) return nullptr;
        dset(d, "enabled", PyBool_FromLong(st.enabled ? 1 : 0));
        dset(d, "user_enabled", PyBool_FromLong(st.user_enabled ? 1 : 0));
        dset(d, "disable_depth", PyLong_FromUnsignedLong(st.disable_depth));
        dset(d, "warmup_threshold", PyLong_FromUnsignedLongLong(st.warmup_threshold));
        dset(d, "type_hints", PyBool_FromLong(st.type_hints ? 1 : 0));
        dset(d, "parallel_loops", PyBool_FromLong(st.parallel_loops ? 1 : 0));
        dset(d, "compiled_functions", PyLong_FromUnsignedLongLong(st.compiled_functions));
        dset(d, "tracked_functions", PyLong_FromSize_t(st.tracked_functions));
        dset(d, "active_functions", PyLong_FromSize_t(st.active_functions));
        dset(d, "retired_units_pending", PyLong_FromSize_t(st.retired_units_pending));
        dset(d, "watched_dicts", PyLong_FromSize_t(st.watched_dicts));
        dset(d, "watched_types", PyLong_FromSize_t(st.watched_types));
        dset(d, "compile_fuel", PyLong_FromLongLong(st.compile_fuel));
        dset(d, "max_code_bytes", PyLong_FromLongLong(st.max_code_bytes));
        dset(d, "total_code_bytes", PyLong_FromSize_t(st.total_code_bytes));
        dset(d, "allocator_mode", PyUnicode_FromString(v16::allocator_mode_name(st.allocator_mode)));
        dset(d, "native_calls", PyLong_FromUnsignedLongLong(st.native_calls));
        dset(d, "bailouts", PyLong_FromUnsignedLongLong(st.bailouts));
        dset(d, "watcher_invalidations", PyLong_FromUnsignedLongLong(st.watcher_invalidations));
        dset(d, "free_threaded", PyBool_FromLong(st.free_threaded ? 1 : 0));
        dset(d, "gil_enabled", PyBool_FromLong(st.gil_enabled ? 1 : 0));
        dset(d, "ic_contract_verified", PyBool_FromLong(g_ic_verified ? 1 : 0));
        dset(d, "ic_contract_detail", PyUnicode_FromString(g_ic_detail.c_str()));
        dset(d, "host_arch", PyUnicode_FromString(std::string(v16::substrate::arch_name(v16::substrate::host_arch())).c_str()));
        const auto& sw = v16::substrate::host_simd_witness();
        dset(d, "simd_target", PyUnicode_FromString(sw.select_reduction_kernels().target_name));
        dset(d, "simd_tier", PyUnicode_FromString(std::string(v16::substrate::simd_tier_name(sw.tier)).c_str()));
        dset(d, "simd_lanes_f64", PyLong_FromUnsignedLong(sw.lanes_f64));
        dset(d, "simd_unroll", PyLong_FromUnsignedLong(sw.unroll_factor));
        dset(d, "simd_step_f64", PyLong_FromSize_t(sw.step_f64()));
        dset(d, "simd_wide_threshold", PyLong_FromUnsignedLong(sw.wide_threshold));
        dset(d, "local_gc", PyUnicode_FromString(active_local_gc_label()));
#if defined(V16_HAS_UNIPAR)
        constexpr const char* kParallelBackend = "unipar::executor[v4.0]";
#else
        constexpr const char* kParallelBackend = "inline::serial";
#endif
        dset(d, "parallel_backend", PyUnicode_FromString(kParallelBackend));
        return d;
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return nullptr;
    } catch (...) {
        PyErr_SetString(PyExc_RuntimeError, "unexpected C++ exception in _v16.stats");
        return nullptr;
    }
}

PyObject* py_enable_crash_diag(PyObject*, PyObject*) {
    v16::substrate::install_jit_crash_handler();
    Py_RETURN_NONE;
}

PyObject* py_set_compile_fuel(PyObject*, PyObject* arg) {
    if (arg == Py_None) {
        WatcherGraph::instance().set_compile_fuel(-1);
        Py_RETURN_NONE;
    }
    const long long v = PyLong_AsLongLong(arg);
    if (v == -1 && PyErr_Occurred()) return nullptr;
    WatcherGraph::instance().set_compile_fuel(static_cast<int64_t>(v));
    Py_RETURN_NONE;
}

PyObject* py_set_max_code_bytes(PyObject*, PyObject* arg) {
    if (arg == Py_None) {
        WatcherGraph::instance().set_max_code_bytes(-1);
        Py_RETURN_NONE;
    }
    const long long v = PyLong_AsLongLong(arg);
    if (v == -1 && PyErr_Occurred()) return nullptr;
    if (v < 0) {
        PyErr_SetString(PyExc_ValueError, "max_code_bytes must be >= 0 or None");
        return nullptr;
    }
    WatcherGraph::instance().set_max_code_bytes(static_cast<int64_t>(v));
    Py_RETURN_NONE;
}

PyObject* py_set_allocator_mode(PyObject*, PyObject* arg) {
    if (!PyUnicode_Check(arg)) {
        PyErr_SetString(PyExc_TypeError, "allocator mode must be a string ('auto', 'stock', or 'manual')");
        return nullptr;
    }
    const char* s = PyUnicode_AsUTF8(arg);
    AllocatorMode mode = AllocatorMode::Auto;
    if (!v16::parse_allocator_mode(s, mode)) {
        PyErr_SetString(PyExc_ValueError, "allocator mode must be 'auto', 'stock', or 'manual'");
        return nullptr;
    }
    WatcherGraph::instance().set_allocator_mode(mode);
    Py_RETURN_NONE;
}

PyObject* py_compiled_units(PyObject*, PyObject*) {
    try {
        const auto log = WatcherGraph::instance().compiled_units();
        PyObject* lst = PyList_New(static_cast<Py_ssize_t>(log.size()));
        for (size_t i = 0; i < log.size(); ++i) {
            const auto& e = log[i];
            PyObject* r = PyDict_New();
            dset(r, "seq", PyLong_FromUnsignedLongLong(e.seq));
            dset(r, "qualname", PyUnicode_FromString(e.qualname.c_str()));
            dset(r, "filename", PyUnicode_FromString(e.filename.c_str()));
            dset(r, "lineno", PyLong_FromUnsignedLong(e.lineno));
            dset(r, "code_bytes", PyLong_FromSize_t(e.code_bytes));
            dset(r, "used_type_hints", PyBool_FromLong(e.used_hints ? 1 : 0));
            PyList_SET_ITEM(lst, static_cast<Py_ssize_t>(i), r);
        }
        return lst;
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return nullptr;
    } catch (...) {
        PyErr_SetString(PyExc_RuntimeError, "unexpected C++ exception in _v16.compiled_units");
        return nullptr;
    }
}

PyObject* py_memory_report(PyObject*, PyObject*) {
    try {
        const RuntimeStatsSnapshot st = WatcherGraph::instance().stats(false);
        PyObject* d = PyDict_New();
        if (!d) return nullptr;
        dset(d, "allocator_mode", PyUnicode_FromString(v16::allocator_mode_name(st.allocator_mode)));
        dset(d, "local_gc", PyUnicode_FromString(active_local_gc_label()));
        dset(d, "total_code_bytes", PyLong_FromSize_t(st.total_code_bytes));
        dset(d, "max_code_bytes", PyLong_FromLongLong(st.max_code_bytes));
        dset(d, "compiled_functions", PyLong_FromUnsignedLongLong(st.compiled_functions));
        dset(d, "tracked_functions", PyLong_FromSize_t(st.tracked_functions));
        dset(d, "active_functions", PyLong_FromSize_t(st.active_functions));
        dset(d, "retired_units_pending", PyLong_FromSize_t(st.retired_units_pending));
        dset(d, "watched_dicts", PyLong_FromSize_t(st.watched_dicts));
        dset(d, "watched_types", PyLong_FromSize_t(st.watched_types));
        dset(d, "free_threaded", PyBool_FromLong(st.free_threaded ? 1 : 0));
        dset(d, "gil_enabled", PyBool_FromLong(st.gil_enabled ? 1 : 0));
        return d;
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return nullptr;
    } catch (...) {
        PyErr_SetString(PyExc_RuntimeError, "unexpected C++ exception in _v16.memory_report");
        return nullptr;
    }
}

PyObject* py_abi_layout(PyObject*, PyObject*) {
    namespace abi = v16::abi;
    PyObject* d = PyDict_New();
    if (!d) return nullptr;
    dset(d, "free_threaded", PyBool_FromLong(abi::IS_FREE_THREADED ? 1 : 0));
    dset(d, "pyobject_size", PyLong_FromLong(abi::PYOBJECT_SIZE));
    dset(d, "pyobject_type_off", PyLong_FromLong(abi::PYOBJECT_TYPE_OFF));
    dset(d, "pyvar_size_off", PyLong_FromLong(abi::PYVAR_SIZE_OFF));
    dset(d, "preheader_bytes", PyLong_FromLong(abi::PREHEADER_BYTES));
    dset(d, "swar_prefix_bytes", PyLong_FromLong(abi::SWAR_PREFIX_BYTES));
    dset(d, "managed_dict_off", PyLong_FromLong(abi::MANAGED_DICT_OFF));
    dset(d, "managed_weakref_off", PyLong_FromLong(abi::MANAGED_WEAKREF_OFF));
    dset(d, "pytype_basicsize_off", PyLong_FromLong(abi::PYTYPE_BASICSIZE_OFF));
    dset(d, "pytype_flags_off", PyLong_FromLong(abi::PYTYPE_FLAGS_OFF));
    dset(d, "pytype_version_tag_off", PyLong_FromLong(abi::PYTYPE_VERSION_TAG_OFF));
    dset(d, "pydictv_valid_off", PyLong_FromLong(abi::PYDICTV_VALID_OFF));
    dset(d, "pydictv_values_off", PyLong_FromLong(abi::PYDICTV_VALUES_OFF));
    dset(d, "pytstate_eval_breaker_off", PyLong_FromLong(abi::PYTSTATE_EVAL_BREAKER_OFF));
    dset(d, "pyfloat_fval_off", PyLong_FromLong(abi::PYFLOAT_FVAL_OFF));
    dset(d, "pylist_item_off", PyLong_FromLong(abi::PYLIST_ITEM_OFF));
    dset(d, "pytuple_item_off", PyLong_FromLong(abi::PYTUPLE_ITEM_OFF));
    dset(d, "swar_header_offset", PyLong_FromLong(abi::SWAR_HEADER_OFFSET));
    dset(d, "swar_slot_tags_offset", PyLong_FromLong(abi::SWAR_SLOT_TAGS_OFFSET));
    dset(d, "swar_raw_slots_offset", PyLong_FromLong(abi::SWAR_RAW_SLOTS_OFFSET));
    dset(d, "swar_max_slots", PyLong_FromUnsignedLong(abi::SWAR_MAX_SLOTS));
    return d;
}

const char* span_dtype_name(v16::substrate::SpanDType dt) noexcept {
    using v16::substrate::SpanDType;
    switch (dt) {
        case SpanDType::Invalid: return "invalid";
        case SpanDType::F64: return "f64";
        case SpanDType::F32: return "f32";
        case SpanDType::I64: return "i64";
        case SpanDType::I32: return "i32";
        case SpanDType::I16: return "i16";
        case SpanDType::I8: return "i8";
        case SpanDType::U64: return "u64";
        case SpanDType::U32: return "u32";
        case SpanDType::U16: return "u16";
        case SpanDType::U8: return "u8";
        case SpanDType::BoolByte: return "bool_byte";
        case SpanDType::BoolBitArrow: return "bool_bit_arrow";
        case SpanDType::Utf8Arrow32: return "utf8_arrow32";
        case SpanDType::Utf8Arrow64: return "utf8_arrow64";
    }
    return "invalid";
}

bool read_bitmap_bit(const uint8_t* bits, uint8_t bit_off, int64_t idx) noexcept {
    if (!bits) return true;
    const uint64_t b = static_cast<uint64_t>(bit_off) + static_cast<uint64_t>(idx);
    return ((bits[b >> 3u] >> (b & 7u)) & 1u) != 0u;
}

template <typename T>
inline T read_span_scalar(const uint8_t* raw, int64_t idx, int64_t byte_stride) noexcept {
    T x{};
    std::memcpy(&x, raw + idx * byte_stride, sizeof(T));
    return x;
}

template <typename OffT>
inline PyObject* read_arrow_utf8(const void* offs_raw, const void* chars_raw, int64_t idx) {
    const auto* offs = static_cast<const OffT*>(offs_raw);
    const OffT a = offs[idx];
    const OffT b = offs[idx + 1];
    if (a < 0 || b < a) {
        PyErr_SetString(PyExc_ValueError, "malformed Arrow UTF-8 offsets");
        return nullptr;
    }
    if (b == a) return PyUnicode_FromStringAndSize("", 0);
    const char* chars = static_cast<const char*>(chars_raw);
    if (!chars) {
        PyErr_SetString(PyExc_ValueError, "null Arrow UTF-8 char buffer with non-empty span");
        return nullptr;
    }
    return PyUnicode_FromStringAndSize(chars + a, static_cast<Py_ssize_t>(b - a));
}

PyObject* decode_span_view_dict(const v16::substrate::ExternalSpanView& v) {
    using v16::substrate::SpanDType;
    PyObject* d = PyDict_New();
    if (!d) return nullptr;
    dset(d, "ok", PyBool_FromLong(v.ok() ? 1 : 0));
    dset(d, "dtype", PyUnicode_FromString(span_dtype_name(v.dtype)));
    dset(d, "len", PyLong_FromLongLong(v.len));
    dset(d, "byte_stride", PyLong_FromLongLong(v.byte_stride));
    dset(d, "total_elem_offset", PyLong_FromLongLong(v.total_elem_offset));
    dset(d, "bit_offset", PyLong_FromUnsignedLong(v.bit_offset));
    dset(d, "parent_bit_offset", PyLong_FromUnsignedLong(v.parent_bit_offset));
    dset(d, "flags", PyLong_FromUnsignedLong(v.flags));
    dset(d, "writable", PyBool_FromLong(v.is_writable() ? 1 : 0));
    dset(d, "has_nulls", PyBool_FromLong(v.has_nulls() ? 1 : 0));
    dset(d, "has_validity", PyBool_FromLong(v.validity_bits != nullptr ? 1 : 0));
    dset(d, "has_parent_validity", PyBool_FromLong(v.parent_validity_bits != nullptr ? 1 : 0));
    dset(d, "data_is_null", PyBool_FromLong(v.data == nullptr ? 1 : 0));
    dset(d, "aux_data_is_null", PyBool_FromLong(v.aux_data == nullptr ? 1 : 0));

    PyObject* vals = PyList_New(static_cast<Py_ssize_t>(v.len));
    if (!vals) {
        Py_DECREF(d);
        return nullptr;
    }
    const auto* raw = static_cast<const uint8_t*>(v.data);
    for (int64_t i = 0; i < v.len; ++i) {
        if (!read_bitmap_bit(v.parent_validity_bits, v.parent_bit_offset, i) ||
            !read_bitmap_bit(v.validity_bits, v.bit_offset, i)) {
            PyList_SET_ITEM(vals, static_cast<Py_ssize_t>(i), Py_NewRef(Py_None));
            continue;
        }
        PyObject* item = nullptr;
        switch (v.dtype) {
            case SpanDType::F64: item = PyFloat_FromDouble(read_span_scalar<double>(raw, i, v.byte_stride)); break;
            case SpanDType::F32: item = PyFloat_FromDouble(static_cast<double>(read_span_scalar<float>(raw, i, v.byte_stride))); break;
            case SpanDType::I64: item = PyLong_FromLongLong(read_span_scalar<int64_t>(raw, i, v.byte_stride)); break;
            case SpanDType::I32: item = PyLong_FromLong(read_span_scalar<int32_t>(raw, i, v.byte_stride)); break;
            case SpanDType::I16: item = PyLong_FromLong(read_span_scalar<int16_t>(raw, i, v.byte_stride)); break;
            case SpanDType::I8: item = PyLong_FromLong(read_span_scalar<int8_t>(raw, i, v.byte_stride)); break;
            case SpanDType::U64: item = PyLong_FromUnsignedLongLong(read_span_scalar<uint64_t>(raw, i, v.byte_stride)); break;
            case SpanDType::U32: item = PyLong_FromUnsignedLong(read_span_scalar<uint32_t>(raw, i, v.byte_stride)); break;
            case SpanDType::U16: item = PyLong_FromUnsignedLong(read_span_scalar<uint16_t>(raw, i, v.byte_stride)); break;
            case SpanDType::U8: item = PyLong_FromUnsignedLong(read_span_scalar<uint8_t>(raw, i, v.byte_stride)); break;
            case SpanDType::BoolByte: item = PyBool_FromLong(read_span_scalar<uint8_t>(raw, i, v.byte_stride) != 0u ? 1 : 0); break;
            case SpanDType::BoolBitArrow: item = PyBool_FromLong(read_bitmap_bit(raw, v.bit_offset, i) ? 1 : 0); break;
            case SpanDType::Utf8Arrow32: item = read_arrow_utf8<int32_t>(v.data, v.aux_data, i); break;
            case SpanDType::Utf8Arrow64: item = read_arrow_utf8<int64_t>(v.data, v.aux_data, i); break;
            case SpanDType::Invalid: item = Py_NewRef(Py_None); break;
        }
        if (!item) {
            Py_DECREF(vals);
            Py_DECREF(d);
            return nullptr;
        }
        PyList_SET_ITEM(vals, static_cast<Py_ssize_t>(i), item);
    }
    dset(d, "values", vals);
    return d;
}

PyObject* py_probe_external_span(PyObject*, PyObject* args, PyObject* kwargs) {
    static const char* KW[] = {"obj", "req_flags", "struct_field_idx", nullptr};
    PyObject* obj = nullptr;
    unsigned int req_flags = 0;
    int struct_field_idx = -1;
    if (!PyArg_ParseTupleAndKeywords(
            args, kwargs, "O|Ii", const_cast<char**>(KW), &obj, &req_flags, &struct_field_idx)) {
        return nullptr;
    }
    const uint64_t mark = v16_span_nursery_enter();
    v16::substrate::ExternalSpanView view{};
    const int64_t ok = v16_acquire_external_span(obj, req_flags, struct_field_idx, &view);
    PyObject* out = nullptr;
    if (ok == 0 || !view.ok()) {
        out = PyDict_New();
        if (out) {
            dset(out, "ok", PyBool_FromLong(0));
            dset(out, "nursery_depth_inside", PyLong_FromUnsignedLongLong(v16::span_nursery_depth()));
        }
    } else {
        out = decode_span_view_dict(view);
        if (out) {
            dset(out, "nursery_depth_inside", PyLong_FromUnsignedLongLong(v16::span_nursery_depth()));
        }
    }
    v16_release_external_span(mark);
    return out;
}

PyObject* py_probe_arrow_stream(PyObject*, PyObject* args, PyObject* kwargs) {
    static const char* KW[] = {"obj", "req_flags", "struct_field_idx", "raise_on_batch", nullptr};
    PyObject* obj = nullptr;
    unsigned int req_flags = 0;
    int struct_field_idx = -1;
    int raise_on_batch = -1;
    if (!PyArg_ParseTupleAndKeywords(
            args, kwargs, "O|Iii", const_cast<char**>(KW), &obj, &req_flags, &struct_field_idx,
            &raise_on_batch)) {
        return nullptr;
    }
    v16::SpanScopeGuard guard;
    v16::ArrowStreamHandle* handle = v16::acquire_arrow_stream(obj, req_flags);
    if (!handle) {
        PyObject* d = PyDict_New();
        if (d) dset(d, "ok", PyBool_FromLong(0));
        return d;
    }
    PyObject* batches = PyList_New(0);
    if (!batches) return nullptr;
    int batch_idx = 0;
    while (true) {
        v16::substrate::ExternalSpanView view{};
        const int64_t rc = v16::advance_arrow_stream_batch(handle, &view, struct_field_idx);
        if (rc == 0) break;
        if (rc < 0) {
            PyObject* d = PyDict_New();
            if (d) {
                dset(d, "ok", PyBool_FromLong(0));
                dset(d, "batches", batches);
            } else {
                Py_DECREF(batches);
            }
            return d;
        }
        if (raise_on_batch >= 0 && batch_idx == raise_on_batch) {
            Py_DECREF(batches);
            PyErr_SetString(PyExc_RuntimeError, "simulated_mid_loop_exception");
            return nullptr;
        }
        PyObject* bdict = decode_span_view_dict(view);
        if (!bdict) {
            Py_DECREF(batches);
            return nullptr;
        }
        if (PyList_Append(batches, bdict) < 0) {
            Py_DECREF(bdict);
            Py_DECREF(batches);
            return nullptr;
        }
        Py_DECREF(bdict);
        ++batch_idx;
    }
    PyObject* d = PyDict_New();
    if (!d) {
        Py_DECREF(batches);
        return nullptr;
    }
    dset(d, "ok", PyBool_FromLong(1));
    dset(d, "batches", batches);
    return d;
}

PyObject* py_span_nursery_depth(PyObject*, PyObject*) {
    return PyLong_FromUnsignedLongLong(v16::span_nursery_depth());
}

PyObject* py_probe_entry_stub_page(PyObject*, PyObject* arg) {
    if (!PyUnicode_Check(arg)) {
        PyErr_SetString(PyExc_TypeError, "arch must be a string ('arm64' or 'x86_64')");
        return nullptr;
    }
    const char* s = PyUnicode_AsUTF8(arg);
    if (!s) return nullptr;
    TargetArch arch = TargetArch::ARM64;
    if (std::strcmp(s, "arm64") == 0) arch = TargetArch::ARM64;
    else if (std::strcmp(s, "x86_64") == 0) arch = TargetArch::X86_64;
    else {
        PyErr_SetString(PyExc_ValueError, "arch must be 'arm64' or 'x86_64'");
        return nullptr;
    }
    std::vector<uint8_t> page(v16::STUB_PAGE_BYTES, 0u);
    v16::EntryStubPageHeader hdr{};
    v16::EntryStubOffsets offs = v16::host_entry_stub_offsets();
    if (arch == TargetArch::ARM64 && offs.tid_mode != v16::FAST_TID_MODE_ARM64_TPIDRRO &&
        offs.tid_mode != v16::FAST_TID_MODE_ARM64_TPIDR) {
        offs.tid_mode = v16::FAST_TID_MODE_ARM64_TPIDR;
    } else if (arch == TargetArch::X86_64 && offs.tid_mode != v16::FAST_TID_MODE_X64_FS0) {
        offs.tid_mode = v16::FAST_TID_MODE_X64_FS0;
    }
    if (!v16::emit_entry_stub_page(arch, page.data(), hdr, offs)) {
        PyErr_SetString(PyExc_RuntimeError, "emit_entry_stub_page failed");
        return nullptr;
    }
    return PyBytes_FromStringAndSize(
        reinterpret_cast<const char*>(page.data()), static_cast<Py_ssize_t>(v16::STUB_HEADER_BYTES + v16::STUB_SLOT_BYTES));
}

PyObject* py_swar_register_type(PyObject*, PyObject* args, PyObject* kwargs) {
    static const char* KW[] = {"cls", "slots", "pure_scalar", nullptr};
    PyObject* cls_obj = nullptr;
    PyObject* slots_obj = Py_None;
    int pure_scalar = 0;
    if (!PyArg_ParseTupleAndKeywords(
            args, kwargs, "O|Op", const_cast<char**>(KW), &cls_obj, &slots_obj, &pure_scalar)) {
        return nullptr;
    }
    if (!PyType_Check(cls_obj)) {
        PyErr_SetString(PyExc_TypeError, "cls must be a type object");
        return nullptr;
    }
    auto* tp = reinterpret_cast<PyTypeObject*>(cls_obj);
    if (slots_obj == Py_None) {
        return PyBool_FromLong(v16::swar::register_type(tp, pure_scalar != 0) ? 1 : 0);
    }
    PyObject* seq = PySequence_Fast(slots_obj, "slots must be a sequence of attribute names");
    if (!seq) return nullptr;
    const Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
    bool ok = false;
    if (n >= 1 && n <= static_cast<Py_ssize_t>(v16::abi::SWAR_MAX_SLOTS)) {
        ok = v16::swar::register_type_with_slots(
            tp, PySequence_Fast_ITEMS(seq), static_cast<uint8_t>(n), pure_scalar != 0);
    }
    Py_DECREF(seq);
    return PyBool_FromLong(ok ? 1 : 0);
}

PyObject* py_swar_inspect_obj(PyObject*, PyObject* obj) {
    const v16::swar::SwarInspectInfo info = v16::swar::inspect_object(obj);
    PyObject* d = PyDict_New();
    if (!d) return nullptr;
    dset(d, "is_swar_type", PyBool_FromLong(info.is_swar_type ? 1 : 0));
    dset(d, "is_swar_instance", PyBool_FromLong(info.is_swar_instance ? 1 : 0));
    dset(d, "inline_active", PyBool_FromLong(info.inline_active ? 1 : 0));
    dset(d, "dct8_manual", PyBool_FromLong(info.dct8_manual ? 1 : 0));
    dset(d, "has_managed_dict", PyBool_FromLong(info.has_managed_dict ? 1 : 0));
    dset(d, "gc_tracked", PyBool_FromLong(info.gc_tracked ? 1 : 0));
    dset(d, "shape_id", PyLong_FromUnsignedLong(info.shape_id));
    dset(d, "fast_gate", PyLong_FromUnsignedLong(info.fast_gate));
    dset(d, "num_slots", PyLong_FromUnsignedLong(info.num_slots));
    dset(d, "dv_embedded", PyLong_FromUnsignedLong(info.dv_embedded));
    dset(d, "dv_valid", PyLong_FromUnsignedLong(info.dv_valid));
    dset(d, "slot_tags", PyLong_FromUnsignedLongLong(info.slot_tags));
    return d;
}

PyObject* py_probe_ic_recipe(PyObject*, PyObject* args, PyObject* kwargs) {
    static const char* KW[] = {"cls", "name", "kind", "obj", "val", nullptr};
    PyObject* cls_obj = nullptr;
    PyObject* name_obj = nullptr;
    const char* kind_s = "getattr";
    PyObject* inst_obj = Py_None;
    PyObject* val_obj = Py_None;
    if (!PyArg_ParseTupleAndKeywords(
            args, kwargs, "OO|sOO", const_cast<char**>(KW), &cls_obj, &name_obj, &kind_s,
            &inst_obj, &val_obj)) {
        return nullptr;
    }
    if (!PyType_Check(cls_obj)) {
        PyErr_SetString(PyExc_TypeError, "cls must be a type object");
        return nullptr;
    }
    if (!PyUnicode_Check(name_obj)) {
        PyErr_SetString(PyExc_TypeError, "name must be a str");
        return nullptr;
    }
    auto* tp = reinterpret_cast<PyTypeObject*>(cls_obj);
    v16::ic::IcRecipe r{};
    if (std::strcmp(kind_s, "getattr") == 0) {
        r = v16::ic::build_getattr_recipe(tp, name_obj);
    } else if (std::strcmp(kind_s, "setattr") == 0) {
        r = v16::ic::build_setattr_recipe(tp, name_obj);
    } else if (std::strcmp(kind_s, "method") == 0) {
        r = v16::ic::build_method_recipe(tp, name_obj);
    } else {
        PyErr_SetString(PyExc_ValueError, "kind must be 'getattr', 'setattr', or 'method'");
        return nullptr;
    }

    PyObject* d = PyDict_New();
    if (!d) return nullptr;
    dset(d, "valid", PyBool_FromLong(r.valid() ? 1 : 0));
    dset(d, "storage", PyLong_FromUnsignedLong(static_cast<unsigned long>(r.storage)));
    dset(d, "shadow_mode", PyLong_FromUnsignedLong(static_cast<unsigned long>(r.shadow_mode)));
    dset(d, "can_store", PyBool_FromLong(r.can_store ? 1 : 0));
    dset(d, "slot_idx", PyLong_FromUnsignedLong(r.slot_idx));
    const auto ops = r.ic_recipe_ops();
    PyObject* ops_list = PyList_New(static_cast<Py_ssize_t>(ops.size()));
    if (!ops_list) {
        Py_DECREF(d);
        return nullptr;
    }
    for (size_t i = 0; i < ops.size(); ++i) {
        PyList_SET_ITEM(ops_list, static_cast<Py_ssize_t>(i),
                        PyUnicode_FromString(v16::ic::ic_op_name(ops[i].op)));
    }
    dset(d, "ops", ops_list);

    if (inst_obj != Py_None && r.valid()) {
        if (r.kind == v16::ic::IcKind::GetAttr) {
            PyObject* fb_slot = nullptr;
            bool hit = false;
            PyObject* res = v16::ic::exec_getattr_recipe(r, inst_obj, &fb_slot, hit);
            dset(d, "exec_hit", PyBool_FromLong(hit ? 1 : 0));
            if (hit && res) {
                dset(d, "exec_value", Py_NewRef(res));
            }
            Py_XDECREF(fb_slot);
            if (!res && PyErr_Occurred()) {
                Py_DECREF(d);
                return nullptr;
            }
        } else if (r.kind == v16::ic::IcKind::SetAttr) {
            const int rc = v16::ic::exec_setattr_recipe(r, inst_obj, val_obj);
            dset(d, "exec_rc", PyLong_FromLong(rc));
            if (rc == 0 && PyErr_Occurred()) {
                Py_DECREF(d);
                return nullptr;
            }
        } else if (r.kind == v16::ic::IcKind::CallMethod) {
            const bool unshadowed = v16::ic::eval_method_guards(r, inst_obj, name_obj);
            dset(d, "exec_unshadowed", PyBool_FromLong(unshadowed ? 1 : 0));
        }
    }
    return d;
}

static PyMethodDef kMethods[] = {
    {"enable", _PyCFunction_CAST(py_enable), METH_VARARGS | METH_KEYWORDS, "Enable direct-vectorcall JIT"},
    {"disable", &py_disable, METH_NOARGS, "Disable global JIT"},
    {"is_enabled", &py_is_enabled, METH_NOARGS, "Check derived global JIT active status"},
    {"_enter_disabled", &py_enter_disabled, METH_NOARGS, "Increment process-wide disable_depth"},
    {"_exit_disabled", &py_exit_disabled, METH_NOARGS, "Decrement process-wide disable_depth"},
    {"instrument", _PyCFunction_CAST(py_instrument), METH_VARARGS | METH_KEYWORDS, "Instrument a single function for @v16.jit"},
    {"_begin_verify", &py_begin_verify, METH_O, "Temporarily instrument one function for verify()"},
    {"_end_verify", &py_end_verify, METH_VARARGS, "Restore function binding state after verify()"},
    {"inspect", &py_inspect, METH_O, "Inspect compiled function metadata, SSA, and assembly"},
    {"compile_dry_run", _PyCFunction_CAST(py_dry_run), METH_VARARGS | METH_KEYWORDS, "Cross-compile to symmetric arm64/x86_64"},
    {"top_bailouts", &py_top_bailouts, METH_NOARGS, "Get aggregated bailout events"},
    {"stats", _PyCFunction_CAST(py_stats), METH_VARARGS | METH_KEYWORDS, "Get aggregated runtime JIT counters"},
    {"enable_crash_diagnostics", &py_enable_crash_diag, METH_NOARGS, "Install signal-safe JIT PC/ASM crash symbolizer"},
    {"set_compile_fuel", &py_set_compile_fuel, METH_O, "Cap total native compilations for O(log N) fault bisection"},
    {"set_max_code_bytes", &py_set_max_code_bytes, METH_O, "Cap total materialized native code bytes"},
    {"set_allocator_mode", &py_set_allocator_mode, METH_O, "Set runtime allocator policy ('auto', 'stock', or 'manual')"},
    {"compiled_units", &py_compiled_units, METH_NOARGS, "Return ordered ledger of compiled Python functions"},
    {"memory_report", &py_memory_report, METH_NOARGS, "Return native code and watcher memory telemetry"},
    {"_abi_layout", &py_abi_layout, METH_NOARGS, "Return compile-time verified CPython 3.15/3.15t ABI offsets"},
    {"_probe_external_span", _PyCFunction_CAST(py_probe_external_span), METH_VARARGS | METH_KEYWORDS, "Probe ExternalSpan PEP 3118 / Arrow PyCapsule adapter"},
    {"_probe_arrow_stream", _PyCFunction_CAST(py_probe_arrow_stream), METH_VARARGS | METH_KEYWORDS, "Probe ExternalSpan Arrow C Stream adapter"},
    {"_span_nursery_depth", &py_span_nursery_depth, METH_NOARGS, "Return active TlsSpanNursery depth on current thread"},
    {"_probe_entry_stub_page", &py_probe_entry_stub_page, METH_O, "Dry-emit EntryStubPage header and slot 0 bytes for arm64 or x86_64"},
    {"_swar_register_type", _PyCFunction_CAST(py_swar_register_type), METH_VARARGS | METH_KEYWORDS, "Register an eligible heap class for 48 B SWAR_UNIFIED_RC layout"},
    {"_swar_inspect_obj", &py_swar_inspect_obj, METH_O, "Inspect internal 48 B SWAR_UNIFIED_RC header, tags, and GC state"},
    {"_probe_ic_recipe", _PyCFunction_CAST(py_probe_ic_recipe), METH_VARARGS | METH_KEYWORDS, "Build and optionally execute a unified CacheIR-Lite IcRecipe"},
    {nullptr, nullptr, 0, nullptr},
};

static struct PyModuleDef kMod = {
    PyModuleDef_HEAD_INIT,
    "_v16",
    "V16 Python 3.15+ native JIT core",
    -1,
    kMethods,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
};

} // namespace

PyMODINIT_FUNC PyInit__v16(void) {
    g_ic_verified = v16::verify_cpython_ic_contract(g_ic_detail);
    if (!g_ic_verified) {
        if (const char* strict = std::getenv("V16_STRICT_ABI"); strict && strict[0] && strict[0] != '0') {
            PyErr_Format(PyExc_RuntimeError, "V16 CPython 3.15 IC contract drift detected: %s", g_ic_detail.c_str());
            return nullptr;
        }
    }
    if (const char* mf = std::getenv("V16_MAX_COMPILES"); mf && mf[0]) {
        WatcherGraph::instance().set_compile_fuel(std::strtoll(mf, nullptr, 10));
    }
    PyObject* m = PyModule_Create(&kMod);
    if (!m) return nullptr;
#if defined(Py_GIL_DISABLED)
    if (PyUnstable_Module_SetGIL(m, Py_MOD_GIL_NOT_USED) < 0) {
        Py_DECREF(m);
        return nullptr;
    }
#endif
    WatcherGraph::instance().install_cpython_watchers();
    return m;
}
