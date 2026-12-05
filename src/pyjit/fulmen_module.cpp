#define PY_SSIZE_T_CLEAN
#define Py_BUILD_CORE
#include <Python.h>
#include <opcode_ids.h>
#include <internal/pycore_ceval.h>
#include <internal/pycore_code.h>
#include <internal/pycore_opcode_metadata.h>

#include "pyjit/fast_sort.hpp"
#include "pyjit/flat_ssa.hpp"
#include "substrate/bedrock_hooks.hpp"
#include "substrate/diag_ledger.hpp"
#include "substrate/hwy_kernels.hpp"

#include <atomic>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

namespace {

using fulmen::pyjit::CompiledPyUnit;
using fulmen::pyjit::JitNativeEntryFn;
using fulmen::substrate::BailoutReason;
using fulmen::substrate::TargetArch;

struct JitCodeExtra {
    uint64_t calls = 0;
    bool compile_attempted = false, has_loop = false;
    uint32_t orig_func_version = 0;
    vectorcallfunc orig_vectorcall = nullptr;
    std::shared_ptr<std::atomic<uint64_t>> globals_ver, builtins_ver;
    uint64_t globals_epoch = 0, builtins_epoch = 0;
    std::shared_ptr<CompiledPyUnit> unit;
};

static Py_ssize_t g_extra_idx = -1;
static bool g_enabled = false;
static uint64_t g_warmup = 8;
static thread_local bool g_in_compile = false;

static std::atomic<uint64_t> g_type_epoch{1}, g_compiled_cnt{0}, g_native_calls{0}, g_bailouts{0};
static int g_dict_wid = -1, g_type_wid = -1, g_func_wid = -1;
static std::mutex g_dict_mu;
static std::unordered_map<PyObject*, std::shared_ptr<std::atomic<uint64_t>>> g_dicts;

extern "C" void free_code_extra(void* p) { delete static_cast<JitCodeExtra*>(p); }

inline void restore_vectorcall(PyFunctionObject* fn, const JitCodeExtra* ex) noexcept {
    if (fn && ex && ex->orig_vectorcall) {
        PyFunction_SetVectorcall(fn, ex->orig_vectorcall);
        if (ex->orig_func_version) fn->func_version = ex->orig_func_version;
    }
}

JitCodeExtra* get_extra(PyCodeObject* co) {
    if (g_extra_idx < 0) return nullptr;
    void* raw = nullptr;
    if (PyUnstable_Code_GetExtra(reinterpret_cast<PyObject*>(co), g_extra_idx, &raw) < 0) { PyErr_Clear(); return nullptr; }
    if (!raw) {
        auto* ex = new JitCodeExtra();
        if (PyUnstable_Code_SetExtra(reinterpret_cast<PyObject*>(co), g_extra_idx, ex) < 0) { PyErr_Clear(); delete ex; return nullptr; }
        return ex;
    }
    return static_cast<JitCodeExtra*>(raw);
}

bool can_jit(PyCodeObject* co, bool& has_loop) noexcept {
    has_loop = false;
    if (!co || co->co_argcount > 8 || co->co_kwonlyargcount != 0 || co->co_nfreevars > 0 || co->co_ncellvars > 0) return false;
    if (co->co_flags & (CO_VARARGS | CO_VARKEYWORDS | CO_GENERATOR | CO_COROUTINE | CO_ASYNC_GENERATOR)) return false;
    if (co->co_filename && PyUnicode_Check(co->co_filename)) {
        const char* fnm = PyUnicode_AsUTF8(co->co_filename);
        if (fnm && std::strncmp(fnm, "<frozen", 7) == 0) return false;
    }
    _Py_CODEUNIT* bc = _PyCode_CODE(co);
    bool work = false;
    for (Py_ssize_t pc = 0; pc < Py_SIZE(co);) {
        const uint8_t b = _PyOpcode_Deopt[bc[pc].op.code];
        if (b == FOR_ITER || b == JUMP_BACKWARD || b == JUMP_BACKWARD_NO_INTERRUPT) { has_loop = true; work = true; }
        else if (b == BINARY_OP || b == COMPARE_OP || b == UNARY_NEGATIVE || b == UNARY_NOT || b == UNARY_INVERT ||
                 b == CALL || b == CALL_KW || b == LOAD_ATTR || b == STORE_ATTR || b == STORE_SUBSCR || b == STORE_SLICE) work = true;
        else if (b == PUSH_EXC_INFO || b == WITH_EXCEPT_START || b == YIELD_VALUE || b == SEND ||
                 b == IMPORT_NAME || b == STORE_GLOBAL || b == DELETE_SUBSCR || b == DELETE_ATTR || b == DELETE_FAST) return false;
        pc += 1 + _PyOpcode_Caches[b];
    }
    return work;
}

inline const PyObject* const* resolve_args(
    PyFunctionObject* fn, PyCodeObject* co, PyObject* const* args,
    Py_ssize_t nargs, PyObject* kwnames, PyObject* buf[8], Py_ssize_t& out_n) noexcept {
    if (kwnames) return nullptr;
    const Py_ssize_t exp = co->co_argcount;
    if (nargs == exp) { out_n = exp; return args; }
    if (nargs > exp || exp > 8 || !fn->func_defaults || !PyTuple_Check(fn->func_defaults)) return nullptr;
    const Py_ssize_t ndef = PyTuple_GET_SIZE(fn->func_defaults), min_a = exp - ndef;
    if (nargs < min_a) return nullptr;
    for (Py_ssize_t i = 0; i < nargs; ++i) buf[i] = args[i];
    for (Py_ssize_t i = nargs; i < exp; ++i) buf[i] = PyTuple_GET_ITEM(fn->func_defaults, i - min_a);
    out_n = exp;
    return buf;
}

std::shared_ptr<std::atomic<uint64_t>> watch_dict(PyObject* d) {
    if (!d || !PyDict_CheckExact(d) || g_dict_wid < 0) return nullptr;
    std::lock_guard<std::mutex> lk(g_dict_mu);
    if (auto it = g_dicts.find(d); it != g_dicts.end()) return it->second;
    auto ver = std::make_shared<std::atomic<uint64_t>>(1);
    if (PyDict_Watch(g_dict_wid, d) == 0) { g_dicts[d] = ver; return ver; }
    PyErr_Clear(); return nullptr;
}

extern "C" PyObject* jit_trampoline(PyObject*, PyObject* const*, size_t, PyObject*);
extern "C" PyObject* warmup_trampoline(PyObject*, PyObject* const*, size_t, PyObject*);

void instrument_fn(PyFunctionObject* fn) {
    if (!fn || !fn->func_code || !PyCode_Check(fn->func_code)) return;
    if (fn->func_closure && PyTuple_Check(fn->func_closure) && PyTuple_GET_SIZE(fn->func_closure) > 0) return;
    auto* co = reinterpret_cast<PyCodeObject*>(fn->func_code);
    bool has_loop = false;
    if (!can_jit(co, has_loop)) return;
    JitCodeExtra* ex = get_extra(co);
    if (!ex) return;
    ex->has_loop = has_loop;
    if (!ex->orig_vectorcall && fn->vectorcall != &warmup_trampoline && fn->vectorcall != &jit_trampoline) {
        ex->orig_vectorcall = fn->vectorcall;
        ex->orig_func_version = fn->func_version;
    }
    if (!ex->orig_vectorcall) return;
    if (ex->compile_attempted) {
        if (ex->unit && ex->unit->exec_handle.valid() && fn->func_globals == ex->unit->compiled_globals) {
            PyFunction_SetVectorcall(fn, &jit_trampoline); fn->func_version = 0;
        }
    } else {
        PyFunction_SetVectorcall(fn, &warmup_trampoline); fn->func_version = 0;
    }
}

extern "C" int on_dict_event(PyDict_WatchEvent ev, PyObject* d, PyObject*, PyObject*) {
    if (ev == PyDict_EVENT_CLONED) return 0;
    std::lock_guard<std::mutex> lk(g_dict_mu);
    if (auto it = g_dicts.find(d); it != g_dicts.end()) {
        it->second->fetch_add(1, std::memory_order_release);
        if (ev == PyDict_EVENT_DEALLOCATED) g_dicts.erase(it);
    }
    return 0;
}
extern "C" int on_type_event(PyTypeObject*) { g_type_epoch.fetch_add(1, std::memory_order_release); return 0; }
extern "C" int on_func_event(PyFunction_WatchEvent ev, PyFunctionObject* fn, PyObject*) {
    if (ev == PyFunction_EVENT_CREATE) { if (g_enabled && !g_in_compile) instrument_fn(fn); return 0; }
    if (ev == PyFunction_EVENT_MODIFY_CODE || ev == PyFunction_EVENT_MODIFY_DEFAULTS || ev == PyFunction_EVENT_MODIFY_KWDEFAULTS) {
        if (ev == PyFunction_EVENT_MODIFY_CODE) g_type_epoch.fetch_add(1, std::memory_order_release);
        if (fn && fn->func_code && PyCode_Check(fn->func_code)) {
            if (auto* ex = get_extra(reinterpret_cast<PyCodeObject*>(fn->func_code))) {
                if (ex->unit) g_type_epoch.fetch_add(1, std::memory_order_release);
                ex->unit.reset(); ex->compile_attempted = false; ex->calls = 0;
                if (g_enabled && !g_in_compile) instrument_fn(fn); else restore_vectorcall(fn, ex);
            }
        }
    }
    return 0;
}

bool try_compile_now(PyFunctionObject* fn, PyCodeObject* co, JitCodeExtra* ex, const PyObject* const* eff_args, Py_ssize_t eff_nargs) {
    ex->compile_attempted = true;
    ex->globals_ver = watch_dict(fn->func_globals);
    ex->builtins_ver = watch_dict(fn->func_builtins);
    ex->globals_epoch = ex->globals_ver ? ex->globals_ver->load(std::memory_order_acquire) : 0;
    ex->builtins_epoch = ex->builtins_ver ? ex->builtins_ver->load(std::memory_order_acquire) : 0;
    const uint64_t ep = g_type_epoch.load(std::memory_order_acquire);
    g_in_compile = true;
    ex->unit = fulmen::pyjit::compile_python_function(fn, co, const_cast<PyObject* const*>(eff_args), eff_nargs, ep, fulmen::substrate::host_arch(), true);
    g_in_compile = false;
    if (ex->unit && ex->unit->exec_handle.valid()) {
        ++g_compiled_cnt;
        PyFunction_SetVectorcall(fn, &jit_trampoline);
        fn->func_version = 0;
        return true;
    }
    return false;
}

extern "C" PyObject* warmup_trampoline(PyObject* callable, PyObject* const* args, size_t nargsf, PyObject* kwnames) {
    auto* fn = reinterpret_cast<PyFunctionObject*>(callable);
    auto* co = reinterpret_cast<PyCodeObject*>(fn->func_code);
    JitCodeExtra* ex = get_extra(co);
    if (!ex || !ex->orig_vectorcall) return PyVectorcall_Function(callable)(callable, args, nargsf, kwnames);
    if (!g_enabled || (fn->func_closure && PyTuple_Check(fn->func_closure) && PyTuple_GET_SIZE(fn->func_closure) > 0)) {
        restore_vectorcall(fn, ex);
        return ex->orig_vectorcall(callable, args, nargsf, kwnames);
    }
    if (g_in_compile) return ex->orig_vectorcall(callable, args, nargsf, kwnames);

    PyObject* buf[8]; Py_ssize_t eff_n = 0;
    const PyObject* const* eff_a = resolve_args(fn, co, args, PyVectorcall_NARGS(nargsf), kwnames, buf, eff_n);
    if (!eff_a) return ex->orig_vectorcall(callable, args, nargsf, kwnames);

    const uint64_t cno = ++ex->calls;
    const uint64_t thr = ex->has_loop ? 1ULL : (g_warmup > 0 ? g_warmup : 1ULL);
    if (cno <= thr) return ex->orig_vectorcall(callable, args, nargsf, kwnames);

    if (!ex->compile_attempted && try_compile_now(fn, co, ex, eff_a, eff_n))
        return jit_trampoline(callable, args, nargsf, kwnames);
    restore_vectorcall(fn, ex);
    return ex->orig_vectorcall(callable, args, nargsf, kwnames);
}

extern "C" PyObject* jit_trampoline(PyObject* callable, PyObject* const* args, size_t nargsf, PyObject* kwnames) {
    auto* fn = reinterpret_cast<PyFunctionObject*>(callable);
    auto* co = reinterpret_cast<PyCodeObject*>(fn->func_code);
    JitCodeExtra* ex = get_extra(co);
    if (!ex || !ex->orig_vectorcall) return PyVectorcall_Function(callable)(callable, args, nargsf, kwnames);
    if (!g_enabled || !ex->unit || !ex->unit->exec_handle.valid()) {
        restore_vectorcall(fn, ex);
        return ex->orig_vectorcall(callable, args, nargsf, kwnames);
    }
    auto& u = ex->unit;
    if ((g_type_epoch.load(std::memory_order_acquire) != u->compile_watcher_epoch) ||
        (ex->globals_ver && ex->globals_ver->load(std::memory_order_acquire) != ex->globals_epoch) ||
        (ex->builtins_ver && ex->builtins_ver->load(std::memory_order_acquire) != ex->builtins_epoch)) {
        fulmen::substrate::record_bailout_event(u->code_id, u->qualname, uint32_t(co->co_firstlineno), BailoutReason::WatcherInvalidated, "globals_or_type_mutated");
        ++g_bailouts; u->bailout_calls.fetch_add(1, std::memory_order_relaxed);
        PyFunction_SetVectorcall(fn, &warmup_trampoline); fn->func_version = 0;
        ex->unit.reset(); ex->compile_attempted = false; ex->calls = g_warmup;
        return warmup_trampoline(callable, args, nargsf, kwnames);
    }

    PyObject* buf[8]; Py_ssize_t eff_n = 0;
    const PyObject* const* eff_a = resolve_args(fn, co, args, PyVectorcall_NARGS(nargsf), kwnames, buf, eff_n);
    if (!eff_a || eff_n != u->expected_nargs || fn->func_globals != u->compiled_globals) {
        fulmen::substrate::record_bailout_event(u->code_id, u->qualname, uint32_t(co->co_firstlineno), BailoutReason::KeywordOrVarargsFallback, "kwargs_or_arity");
        ++g_bailouts; u->bailout_calls.fetch_add(1, std::memory_order_relaxed);
        return ex->orig_vectorcall(callable, args, nargsf, kwnames);
    }

    int64_t bcode = 0;
    PyObject* res = u->exec_handle.entry_as<JitNativeEntryFn>()(const_cast<PyObject* const*>(eff_a), int64_t(eff_n), u.get(), &bcode);
    if (res) { u->native_calls.fetch_add(1, std::memory_order_relaxed); g_native_calls.fetch_add(1, std::memory_order_relaxed); return res; }
    if (bcode != 0) {
        fulmen::substrate::record_bailout_event(u->code_id, u->qualname, uint32_t((bcode >> 8) ? (bcode >> 8) : co->co_firstlineno),
                                                static_cast<BailoutReason>(bcode & 0xFF), (eff_n > 0 && eff_a[0]) ? Py_TYPE(eff_a[0])->tp_name : "scalar_ovf");
        ++g_bailouts;
        uint64_t nb = u->bailout_calls.fetch_add(1, std::memory_order_relaxed) + 1;
        if (nb >= 16 && nb > u->native_calls.load(std::memory_order_relaxed) * 2) restore_vectorcall(fn, ex);
        PyErr_Clear();
        return ex->orig_vectorcall(callable, args, nargsf, kwnames);
    }
    return nullptr;
}

inline void dset(PyObject* d, const char* k, PyObject* v) { if (v) { PyDict_SetItemString(d, k, v); Py_DECREF(v); } }

PyObject* unit_to_dict(const CompiledPyUnit& u) {
    PyObject* d = PyDict_New();
    dset(d, "qualname", PyUnicode_FromString(u.qualname.c_str()));
    dset(d, "target", PyUnicode_FromString(std::string(fulmen::substrate::arch_name(u.artifact.arch)).c_str()));
    dset(d, "ok", PyBool_FromLong(u.artifact.ok()));
    dset(d, "code_bytes", PyLong_FromSize_t(u.artifact.code_size()));
    dset(d, "native_calls", PyLong_FromUnsignedLongLong(u.native_calls.load()));
    dset(d, "bailout_calls", PyLong_FromUnsignedLongLong(u.bailout_calls.load()));
    if (!u.artifact.ok()) dset(d, "error", PyUnicode_FromString(u.artifact.error.c_str()));

    PyObject* cp = PyList_New(Py_ssize_t(u.const_pool.size()));
    for (size_t i = 0; i < u.const_pool.size(); ++i) PyList_SET_ITEM(cp, Py_ssize_t(i), PyUnicode_FromString(("@const[" + std::to_string(i) + "]:" + u.const_pool[i].sym_label).c_str()));
    dset(d, "const_pool", cp);

    PyObject* ssa = PyList_New(Py_ssize_t(u.ssa_dump.size()));
    for (size_t i = 0; i < u.ssa_dump.size(); ++i) PyList_SET_ITEM(ssa, Py_ssize_t(i), PyUnicode_FromString(u.ssa_dump[i].c_str()));
    dset(d, "flat_ssa", ssa);

    PyObject* ra = PyList_New(0);
    for (const auto& r : u.artifact.reg_alloc) {
        if (r.live_start > r.live_end) continue;
        PyObject* it = PyDict_New();
        std::string loc = r.spilled ? ("spill[" + std::to_string(r.spill_offset) + "]")
                                    : std::string(r.is_float ? fulmen::substrate::fpr_name(u.artifact.arch, r.phys_reg) : fulmen::substrate::gpr_name(u.artifact.arch, r.phys_reg));
        dset(it, "vreg", PyLong_FromUnsignedLong(r.vreg));
        dset(it, "spilled", PyBool_FromLong(r.spilled));
        dset(it, "location", PyUnicode_FromString(loc.c_str()));
        dset(it, "live_range", Py_BuildValue("(II)", r.live_start, r.live_end));
        PyList_Append(ra, it); Py_DECREF(it);
    }
    dset(d, "reg_alloc", ra);

    PyObject* am = PyList_New(Py_ssize_t(u.artifact.disasm.size()));
    for (size_t i = 0; i < u.artifact.disasm.size(); ++i) {
        const auto& a = u.artifact.disasm[i]; PyObject* row = PyDict_New();
        dset(row, "offset", PyLong_FromUnsignedLong(a.code_offset)); dset(row, "ssa_id", PyLong_FromUnsignedLong(a.ssa_id));
        dset(row, "py_line", PyLong_FromUnsignedLong(a.py_line)); dset(row, "bytes", PyUnicode_FromString(a.hex_bytes.c_str()));
        dset(row, "asm", PyUnicode_FromString(a.mnemonic.c_str())); PyList_SET_ITEM(am, Py_ssize_t(i), row);
    }
    dset(d, "ir_asm_map", am);

    PyObject* il = PyList_New(Py_ssize_t(u.intrinsics.size()));
    for (size_t i = 0; i < u.intrinsics.size(); ++i) {
        PyObject* row = PyDict_New();
        dset(row, "py_line", PyLong_FromUnsignedLong(u.intrinsics[i].py_line));
        dset(row, "kind", PyUnicode_FromString(u.intrinsics[i].kind.c_str()));
        dset(row, "kernel", PyUnicode_FromString(u.intrinsics[i].kernel_symbol.c_str()));
        PyList_SET_ITEM(il, Py_ssize_t(i), row);
    }
    dset(d, "lowered_intrinsics", il);

    PyObject* ml = PyList_New(Py_ssize_t(u.missed_opts.size()));
    for (size_t i = 0; i < u.missed_opts.size(); ++i) {
        PyObject* row = PyDict_New();
        dset(row, "py_line", PyLong_FromUnsignedLong(u.missed_opts[i].py_line));
        dset(row, "pass", PyUnicode_FromString(u.missed_opts[i].pass.c_str()));
        dset(row, "reason", PyUnicode_FromString(u.missed_opts[i].reason_code.c_str()));
        dset(row, "detail", PyUnicode_FromString(u.missed_opts[i].detail.c_str()));
        PyList_SET_ITEM(ml, Py_ssize_t(i), row);
    }
    dset(d, "missed_optimizations", ml);
    dset(d, "jsonl", PyUnicode_FromString(fulmen::substrate::format_inspect_jsonl(u.qualname, u.artifact, u.const_pool, u.ssa_dump, u.intrinsics, u.missed_opts).c_str()));
    return d;
}

PyObject* py_enable(PyObject*, PyObject* args, PyObject* kwargs) {
    static const char* kw[] = {"warmup", nullptr};
    unsigned long long w = 8;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "|K", const_cast<char**>(kw), &w)) return nullptr;
    g_warmup = w; g_enabled = true;
    _PyInterpreterState_SetEvalFrameFunc(PyInterpreterState_Get(), nullptr);
    if (PyObject* gc_mod = PyImport_ImportModule("gc")) {
        if (PyObject* objs = PyObject_CallMethod(gc_mod, "get_objects", nullptr)) {
            if (PyList_Check(objs))
                for (Py_ssize_t i = 0; i < PyList_GET_SIZE(objs); ++i)
                    if (PyFunction_Check(PyList_GET_ITEM(objs, i))) instrument_fn(reinterpret_cast<PyFunctionObject*>(PyList_GET_ITEM(objs, i)));
            Py_DECREF(objs);
        }
        Py_DECREF(gc_mod);
    } else PyErr_Clear();
    Py_RETURN_NONE;
}

PyObject* py_disable(PyObject*, PyObject*) { g_enabled = false; _PyInterpreterState_SetEvalFrameFunc(PyInterpreterState_Get(), nullptr); Py_RETURN_NONE; }
PyObject* py_is_enabled(PyObject*, PyObject*) { return PyBool_FromLong(g_enabled); }
PyObject* py_instrument_one(PyObject*, PyObject* fn_obj) {
    if (!PyFunction_Check(fn_obj)) { PyErr_SetString(PyExc_TypeError, "jit() expects a Python function"); return nullptr; }
    g_enabled = true;
    instrument_fn(reinterpret_cast<PyFunctionObject*>(fn_obj));
    return Py_NewRef(fn_obj);
}

PyObject* py_sort(PyObject*, PyObject* args, PyObject* kwargs) {
    static const char* kw[] = {"lst", "key", "reverse", nullptr};
    PyObject* lst = nullptr, *key = Py_None; int rev = 0;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "O|Op", const_cast<char**>(kw), &lst, &key, &rev)) return nullptr;
    return fulmen::pyjit::jit_accelerated_list_sort(lst, key, rev) == 0 ? Py_NewRef(Py_None) : nullptr;
}

PyObject* py_inspect(PyObject*, PyObject* fn_obj) {
    if (!PyFunction_Check(fn_obj)) { PyErr_SetString(PyExc_TypeError, "inspect() expects a Python function"); return nullptr; }
    auto* ex = get_extra(reinterpret_cast<PyCodeObject*>(reinterpret_cast<PyFunctionObject*>(fn_obj)->func_code));
    if (!ex || !ex->unit) { PyObject* d = PyDict_New(); PyDict_SetItemString(d, "compiled", Py_False); dset(d, "calls", PyLong_FromUnsignedLongLong(ex ? ex->calls : 0)); return d; }
    PyObject* d = unit_to_dict(*ex->unit);
    dset(d, "compiled", PyBool_FromLong(ex->unit->exec_handle.valid()));
    return d;
}

PyObject* py_dry_run(PyObject*, PyObject* args, PyObject* kwargs) {
    static const char* kw[] = {"fn", "sample_args", "arch", nullptr};
    PyObject* fn_obj = nullptr, *seq = nullptr; const char* as = "arm64";
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OO|s", const_cast<char**>(kw), &fn_obj, &seq, &as)) return nullptr;
    if (!PyFunction_Check(fn_obj)) { PyErr_SetString(PyExc_TypeError, "fn must be a function"); return nullptr; }
    TargetArch arch = TargetArch::ARM64;
    std::string_view sv(as);
    if (sv == "arm64" || sv == "aarch64") arch = TargetArch::ARM64;
    else if (sv == "x86_64" || sv == "x64" || sv == "amd64") arch = TargetArch::X86_64;
    else if (sv == "riscv64" || sv == "rv64") arch = TargetArch::RISCV64;
    else if (sv == "loongarch64" || sv == "la64") arch = TargetArch::LoongArch64;
    else { PyErr_SetString(PyExc_ValueError, "arch must be arm64, x86_64, riscv64, or loongarch64"); return nullptr; }
    PyObject* tup = PySequence_Fast(seq, "sample_args must be a sequence");
    if (!tup) return nullptr;
    auto* fn = reinterpret_cast<PyFunctionObject*>(fn_obj);
    auto* co = reinterpret_cast<PyCodeObject*>(fn->func_code);
    PyObject* buf[8]; Py_ssize_t eff_n = 0;
    const PyObject* const* eff_a = resolve_args(fn, co, PySequence_Fast_ITEMS(tup), PySequence_Fast_GET_SIZE(tup), nullptr, buf, eff_n);
    g_in_compile = true;
    auto u = fulmen::pyjit::compile_python_function(fn, co, eff_a ? const_cast<PyObject* const*>(eff_a) : PySequence_Fast_ITEMS(tup), eff_a ? eff_n : PySequence_Fast_GET_SIZE(tup), g_type_epoch.load(), arch, false);
    g_in_compile = false; Py_DECREF(tup);
    return unit_to_dict(*u);
}

PyObject* py_top_bailouts(PyObject*, PyObject*) {
    auto evs = fulmen::substrate::get_top_bailouts(32);
    PyObject* lst = PyList_New(Py_ssize_t(evs.size()));
    for (size_t i = 0; i < evs.size(); ++i) {
        PyObject* r = PyDict_New();
        dset(r, "qualname", PyUnicode_FromString(evs[i].qualname.c_str())); dset(r, "py_line", PyLong_FromUnsignedLong(evs[i].py_line));
        dset(r, "reason", PyUnicode_FromString(std::string(fulmen::substrate::bailout_reason_name(evs[i].reason)).c_str()));
        dset(r, "observed_type", PyUnicode_FromString(evs[i].observed_type.c_str())); dset(r, "count", PyLong_FromUnsignedLongLong(evs[i].count));
        PyList_SET_ITEM(lst, Py_ssize_t(i), r);
    }
    return lst;
}

PyObject* py_stats(PyObject*, PyObject*) {
    PyObject* d = PyDict_New();
    dset(d, "enabled", PyBool_FromLong(g_enabled)); dset(d, "warmup_threshold", PyLong_FromUnsignedLongLong(g_warmup));
    dset(d, "compiled_functions", PyLong_FromUnsignedLongLong(g_compiled_cnt.load()));
    dset(d, "native_calls", PyLong_FromUnsignedLongLong(g_native_calls.load()));
    dset(d, "bailouts", PyLong_FromUnsignedLongLong(g_bailouts.load()));
    dset(d, "host_arch", PyUnicode_FromString(std::string(fulmen::substrate::arch_name(fulmen::substrate::host_arch())).c_str()));
    dset(d, "simd_target", PyUnicode_FromString(fulmen::substrate::hwy_kernels::active_simd_target_name()));
    dset(d, "local_gc", PyUnicode_FromString(fulmen::substrate::active_local_gc_name()));
    return d;
}

PyObject* py_reset_stats(PyObject*, PyObject*) { g_native_calls.store(0); g_bailouts.store(0); fulmen::substrate::reset_bailouts(); Py_RETURN_NONE; }

static PyMethodDef kMethods[] = {
    {"enable", _PyCFunction_CAST(py_enable), METH_VARARGS | METH_KEYWORDS, "Enable zero-eval-frame vectorcall JIT"},
    {"disable", &py_disable, METH_NOARGS, "Disable JIT hook"},
    {"is_enabled", &py_is_enabled, METH_NOARGS, "Check JIT status"},
    {"instrument", &py_instrument_one, METH_O, "Instrument single function for @fulmen.jit"},
    {"sort", _PyCFunction_CAST(py_sort), METH_VARARGS | METH_KEYWORDS, "Control-inversion key + Highway VQSort"},
    {"inspect", &py_inspect, METH_O, "Inspect FlatSSA, reg_alloc, and assembly ledger"},
    {"compile_dry_run", _PyCFunction_CAST(py_dry_run), METH_VARARGS | METH_KEYWORDS, "Cross-compile to Unified64 arch"},
    {"top_bailouts", &py_top_bailouts, METH_NOARGS, "Get aggregated bailout events"},
    {"stats", &py_stats, METH_NOARGS, "Get runtime JIT counters"},
    {"reset_stats", &py_reset_stats, METH_NOARGS, "Reset JIT counters"},
    {nullptr, nullptr, 0, nullptr},
};

static struct PyModuleDef kMod = { PyModuleDef_HEAD_INIT, "_fulmen", "Fulmen native C++20 + Highway + PulseGC JIT core", -1, kMethods, nullptr, nullptr, nullptr, nullptr };

} // namespace

PyMODINIT_FUNC PyInit__fulmen(void) {
    PyObject* m = PyModule_Create(&kMod);
    if (!m) return nullptr;
    if (g_extra_idx < 0) g_extra_idx = PyUnstable_Eval_RequestCodeExtraIndex(&free_code_extra);
    if (g_dict_wid < 0) { g_dict_wid = PyDict_AddWatcher(&on_dict_event); PyErr_Clear(); }
    if (g_type_wid < 0) { g_type_wid = PyType_AddWatcher(&on_type_event); PyErr_Clear(); }
    if (g_func_wid < 0) { g_func_wid = PyFunction_AddWatcher(&on_func_event); PyErr_Clear(); }
    return m;
}
