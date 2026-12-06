#define PY_SSIZE_T_CLEAN
#define Py_BUILD_CORE
#include <Python.h>
#include <internal/pycore_ceval.h>
#include <internal/pycore_function.h>

#include "pyjit/flat_ssa.hpp"
#include "substrate/diag_ledger.hpp"
#include "substrate/executable_pool.hpp"
#include "substrate/parallel_exec.hpp"
#include "substrate/simd_witness.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>

#include <ankerl/unordered_dense.h>

namespace {

using v16::pyjit::CompiledPyUnit;
using v16::pyjit::JitNativeEntryFn;
using v16::substrate::BailoutReason;
using v16::substrate::TargetArch;

struct JitCodeExtra {
    uint64_t calls = 0;
    uint8_t hint_strikes = 0, watcher_recompiles = 0;
    bool compile_attempted = false, has_loop = false, distrust_hints = false, explicit_jit = false, is_stdlib = false;
    uint32_t orig_func_version = 0;
    vectorcallfunc orig_vectorcall = nullptr;
    std::shared_ptr<std::atomic<uint64_t>> globals_ver, builtins_ver;
    uint64_t globals_epoch = 0, builtins_epoch = 0;
    std::vector<std::pair<std::shared_ptr<std::atomic<uint64_t>>, uint64_t>> extra_epochs;
    std::shared_ptr<CompiledPyUnit> unit;
};

static Py_ssize_t g_extra_idx = -1;
static bool g_enabled = false;
static uint64_t g_warmup = 8;
static thread_local bool g_in_compile = false;

static std::atomic<uint64_t> g_type_epoch{1}, g_compiled_cnt{0}, g_native_calls{0}, g_bailouts{0};
static std::atomic<int64_t> g_compile_fuel{-1};
static bool g_ic_verified = false;
static std::string g_ic_detail = "uninitialized";
static int g_dict_wid = -1, g_type_wid = -1, g_func_wid = -1;
static std::mutex g_dict_mu;
static ankerl::unordered_dense::map<PyObject*, std::shared_ptr<std::atomic<uint64_t>>> g_dicts;

struct CompiledLogEntry {
    uint64_t seq = 0;
    std::string qualname;
    std::string filename;
    uint32_t lineno = 0;
    size_t code_bytes = 0;
    bool used_hints = false;
};
static std::mutex g_log_mu;
static std::vector<CompiledLogEntry> g_compiled_log;
static std::vector<std::shared_ptr<CompiledPyUnit>> g_retired_units;

inline void retire_unit(JitCodeExtra* ex) noexcept {
    if (ex && ex->unit) {
        ex->unit->retired = true;
        g_retired_units.push_back(std::move(ex->unit));
    }
}

inline std::string json_esc(const std::string& s) {
    std::string o;
    o.reserve(s.size() + 4);
    for (char c : s) {
        if (c == '"' || c == '\\') { o.push_back('\\'); o.push_back(c); }
        else if (c == '\n') o += "\\n";
        else o.push_back(c);
    }
    return o;
}

extern "C" void free_code_extra(void* p) { delete static_cast<JitCodeExtra*>(p); }

inline void restore_vectorcall(PyFunctionObject* fn, const JitCodeExtra* ex) noexcept {
    if (fn && ex && ex->orig_vectorcall) {
        PyFunction_SetVectorcall(fn, ex->orig_vectorcall);
        fn->func_version = (ex->orig_func_version >= FUNC_VERSION_FIRST_VALID) ? ex->orig_func_version : FUNC_VERSION_UNSET;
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

bool can_jit(PyCodeObject* co, bool& has_loop, bool explicit_jit = false) noexcept {
    has_loop = false;
    if (!co || co->co_argcount > 16 || co->co_kwonlyargcount != 0 || co->co_ncellvars > 0) return false;
    if (co->co_flags & (CO_VARARGS | CO_VARKEYWORDS | CO_GENERATOR | CO_COROUTINE | CO_ASYNC_GENERATOR)) return false;
    if (co->co_filename && PyUnicode_Check(co->co_filename)) {
        const char* fnm = PyUnicode_AsUTF8(co->co_filename);
        if (fnm && std::strncmp(fnm, "<frozen", 7) == 0) return false;
    }
    if (co->co_name && PyUnicode_Check(co->co_name)) {
        const char* cnm = PyUnicode_AsUTF8(co->co_name);
        if (cnm && std::strcmp(cnm, "__annotate__") == 0) return false;
    }
    return v16::pyjit::can_jit_bytecode(co, has_loop, explicit_jit);
}

[[maybe_unused]] inline bool fn_has_annotations(PyFunctionObject* fn) noexcept {
    if (fn->func_annotate != nullptr) return true;
    return fn->func_annotations && PyDict_Check(fn->func_annotations) && PyDict_Size(fn->func_annotations) > 0;
}

inline const PyObject* const* resolve_args(
    PyFunctionObject* fn, PyCodeObject* co, PyObject* const* args,
    Py_ssize_t nargs, PyObject* kwnames, PyObject* buf[16], Py_ssize_t& out_n) noexcept {
    if (kwnames) return nullptr;
    const Py_ssize_t exp = co->co_argcount;
    if (nargs == exp) { out_n = exp; return args; }
    if (nargs > exp || exp > 16 || !fn->func_defaults || !PyTuple_Check(fn->func_defaults)) return nullptr;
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

void instrument_fn(PyFunctionObject* fn, bool explicit_jit = false) {
    if (!fn || !fn->func_code || !PyCode_Check(fn->func_code)) return;
    if (!explicit_jit && fn->func_module && PyUnicode_Check(fn->func_module)) {
        const char* mn = PyUnicode_AsUTF8(fn->func_module);
        if (mn && (std::strcmp(mn, "v16") == 0 || std::strncmp(mn, "v16.", 7) == 0)) return;
    }
    auto* co = reinterpret_cast<PyCodeObject*>(fn->func_code);
    bool has_loop = false;
    if (!can_jit(co, has_loop, explicit_jit)) return;
    JitCodeExtra* ex = get_extra(co);
    if (!ex) return;
    ex->has_loop = has_loop;
    if (explicit_jit) {
        if (!ex->explicit_jit && (!ex->unit || !ex->unit->exec_handle.valid())) {
            ex->compile_attempted = false;
            retire_unit(ex);
        }
        ex->explicit_jit = true;
    }
    if (co->co_filename && PyUnicode_Check(co->co_filename)) {
        if (const char* fnm = PyUnicode_AsUTF8(co->co_filename))
            ex->is_stdlib = (std::strstr(fnm, "/lib/python3.") != nullptr);
    }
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
    if (ev == PyDict_EVENT_CLONED || g_in_compile) return 0;
    std::lock_guard<std::mutex> lk(g_dict_mu);
    if (auto it = g_dicts.find(d); it != g_dicts.end()) {
        it->second->fetch_add(1, std::memory_order_release);
        if (ev == PyDict_EVENT_DEALLOCATED) g_dicts.erase(it);
    }
    return 0;
}
extern "C" int on_type_event(PyTypeObject*) { if (!g_in_compile) g_type_epoch.fetch_add(1, std::memory_order_release); return 0; }
extern "C" int on_func_event(PyFunction_WatchEvent ev, PyFunctionObject* fn, PyObject*) {
    if (ev == PyFunction_EVENT_CREATE) { if (g_enabled && !g_in_compile) instrument_fn(fn); return 0; }
    if (ev == PyFunction_EVENT_MODIFY_CODE || ev == PyFunction_EVENT_MODIFY_DEFAULTS || ev == PyFunction_EVENT_MODIFY_KWDEFAULTS) {
        if (ev == PyFunction_EVENT_MODIFY_CODE) g_type_epoch.fetch_add(1, std::memory_order_release);
        if (fn && fn->func_code && PyCode_Check(fn->func_code)) {
            if (auto* ex = get_extra(reinterpret_cast<PyCodeObject*>(fn->func_code))) {
                if (ex->unit) g_type_epoch.fetch_add(1, std::memory_order_release);
                retire_unit(ex); ex->compile_attempted = false; ex->calls = 0;
                if (g_enabled && !g_in_compile) instrument_fn(fn); else restore_vectorcall(fn, ex);
            }
        }
    }
    return 0;
}

bool try_compile_now(PyFunctionObject* fn, PyCodeObject* co, JitCodeExtra* ex, const PyObject* const* eff_args, Py_ssize_t eff_nargs) {
    const int64_t fuel = g_compile_fuel.load(std::memory_order_relaxed);
    if (fuel >= 0 && int64_t(g_compiled_cnt.load(std::memory_order_relaxed)) >= fuel) {
        ex->compile_attempted = true;
        return false;
    }
    ex->compile_attempted = true;
    ex->globals_ver = watch_dict(fn->func_globals);
    ex->builtins_ver = watch_dict(fn->func_builtins);
    ex->globals_epoch = ex->globals_ver ? ex->globals_ver->load(std::memory_order_acquire) : 0;
    ex->builtins_epoch = ex->builtins_ver ? ex->builtins_ver->load(std::memory_order_acquire) : 0;
    retire_unit(ex);
    const uint64_t ep = g_type_epoch.load(std::memory_order_acquire);
    g_in_compile = true;
    ex->unit = v16::pyjit::compile_python_function(
        fn, co, const_cast<PyObject* const*>(eff_args), eff_nargs, ep,
        v16::substrate::host_arch(), true, !ex->distrust_hints,
        !ex->explicit_jit);
    g_in_compile = false;
    if (ex->unit && ex->unit->exec_handle.valid()) {
        ex->unit->compile_watcher_epoch = g_type_epoch.load(std::memory_order_acquire);
        ex->globals_epoch = ex->globals_ver ? ex->globals_ver->load(std::memory_order_acquire) : 0;
        ex->builtins_epoch = ex->builtins_ver ? ex->builtins_ver->load(std::memory_order_acquire) : 0;
        if (!ex->unit->self_native_fn)
            ex->unit->self_native_fn = ex->unit->exec_handle.entry_as<void*>();
        ex->extra_epochs.clear();
        for (PyObject* wd : ex->unit->watched_dicts) if (auto v = watch_dict(wd)) ex->extra_epochs.push_back({v, v->load(std::memory_order_acquire)});
        const uint64_t seq = ++g_compiled_cnt;
        const char* fnm = (co->co_filename && PyUnicode_Check(co->co_filename)) ? PyUnicode_AsUTF8(co->co_filename) : "<unknown>";
        CompiledLogEntry ent{seq, ex->unit->qualname, fnm ? fnm : "<unknown>", uint32_t(co->co_firstlineno), ex->unit->artifact.code_size(), ex->unit->used_type_hints};
        {
            std::lock_guard<std::mutex> lk(g_log_mu);
            g_compiled_log.push_back(ent);
            if (const char* tr = std::getenv("V16_TRACE_COMPILES"); tr && tr[0]) {
                if (std::FILE* fp = std::fopen(tr, "a")) {
                    std::fprintf(fp, "{\"seq\":%llu,\"qualname\":\"%s\",\"filename\":\"%s\",\"lineno\":%u,\"code_bytes\":%zu,\"used_type_hints\":%s}\n",
                                 (unsigned long long)ent.seq, json_esc(ent.qualname).c_str(), json_esc(ent.filename).c_str(),
                                 ent.lineno, ent.code_bytes, ent.used_hints ? "true" : "false");
                    std::fflush(fp);
                    std::fclose(fp);
                }
            }
        }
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
    if (!g_enabled) { restore_vectorcall(fn, ex); return ex->orig_vectorcall(callable, args, nargsf, kwnames); }
    if (g_in_compile) return ex->orig_vectorcall(callable, args, nargsf, kwnames);

    PyObject* buf[16]; Py_ssize_t eff_n = 0;
    const PyObject* const* eff_a = resolve_args(fn, co, args, PyVectorcall_NARGS(nargsf), kwnames, buf, eff_n);
    if (!eff_a) return ex->orig_vectorcall(callable, args, nargsf, kwnames);

    const uint64_t cno = ++ex->calls;
    // PEP 649 Type-Hint Cold-Start: compile BEFORE Call #1 ONLY when loop function carries explicit annotations!
    // Unannotated loop functions run Call #1 in CPython so PEP 659 inline caches & dynamic container types warm up,
    // and one-shot startup/CLI functions never pay compilation cost.
    const bool cold_start_loop = ex->has_loop && fn_has_annotations(fn) && !ex->distrust_hints && !ex->is_stdlib;
    const uint64_t thr = cold_start_loop ? 0ULL
                       : ((ex->is_stdlib && g_warmup >= 8 && !ex->explicit_jit) ? 64ULL
                       : (ex->has_loop ? 1ULL : (g_warmup > 0 ? g_warmup : 1ULL)));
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
    if (__builtin_expect(!ex || !ex->orig_vectorcall, 0)) return PyVectorcall_Function(callable)(callable, args, nargsf, kwnames);
    if (__builtin_expect(!g_enabled || !ex->unit || !ex->unit->exec_handle.valid(), 0)) {
        restore_vectorcall(fn, ex);
        return ex->orig_vectorcall(callable, args, nargsf, kwnames);
    }
#if defined(Py_GIL_DISABLED)
    std::shared_ptr<CompiledPyUnit> u_hold = ex->unit;
    CompiledPyUnit* u = u_hold.get();
#else
    CompiledPyUnit* u = ex->unit.get();
#endif
    bool extra_dirty = false;
    if (__builtin_expect(!ex->extra_epochs.empty(), 0)) {
        for (const auto& kv : ex->extra_epochs) if (kv.first->load(std::memory_order_relaxed) != kv.second) { extra_dirty = true; break; }
    }
    if (__builtin_expect(extra_dirty || (g_type_epoch.load(std::memory_order_relaxed) != u->compile_watcher_epoch) ||
        (ex->globals_ver && ex->globals_ver->load(std::memory_order_relaxed) != ex->globals_epoch) ||
        (ex->builtins_ver && ex->builtins_ver->load(std::memory_order_relaxed) != ex->builtins_epoch), 0)) {
        std::shared_ptr<CompiledPyUnit> u_keep = ex->unit;
        v16::substrate::record_bailout_event(u_keep->code_id, u_keep->qualname, uint32_t(co->co_firstlineno), BailoutReason::WatcherInvalidated, "globals_or_type_mutated");
        ++g_bailouts; u_keep->bailout_calls.fetch_add(1, std::memory_order_relaxed);
        if (++ex->watcher_recompiles > 2) {
            retire_unit(ex);
            restore_vectorcall(fn, ex);
            return ex->orig_vectorcall(callable, args, nargsf, kwnames);
        }
        PyFunction_SetVectorcall(fn, &warmup_trampoline); fn->func_version = 0;
        retire_unit(ex); ex->compile_attempted = false; ex->calls = g_warmup;
        return warmup_trampoline(callable, args, nargsf, kwnames);
    }

    const Py_ssize_t raw_nargs = PyVectorcall_NARGS(nargsf);
    PyObject* buf[16]; Py_ssize_t eff_n = raw_nargs;
    const PyObject* const* eff_a = (__builtin_expect(!kwnames && raw_nargs == u->expected_nargs, 1))
        ? args
        : resolve_args(fn, co, args, raw_nargs, kwnames, buf, eff_n);
    if (__builtin_expect(!eff_a || eff_n != u->expected_nargs || fn->func_globals != u->compiled_globals, 0)) {
        v16::substrate::record_bailout_event(u->code_id, u->qualname, uint32_t(co->co_firstlineno), BailoutReason::KeywordOrVarargsFallback, "kwargs_or_arity");
        ++g_bailouts; u->bailout_calls.fetch_add(1, std::memory_order_relaxed);
        return ex->orig_vectorcall(callable, args, nargsf, kwnames);
    }

    int64_t bcode = 0;
    PyObject* res = reinterpret_cast<JitNativeEntryFn>(u->self_native_fn)(const_cast<PyObject* const*>(eff_a), int64_t(eff_n), callable, &bcode);
    if (__builtin_expect(res != nullptr, 1)) {
#if defined(Py_GIL_DISABLED)
        u->native_calls.fetch_add(1, std::memory_order_relaxed);
        g_native_calls.fetch_add(1, std::memory_order_relaxed);
#else
        u->native_calls.store(u->native_calls.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
        g_native_calls.store(g_native_calls.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
#endif
        return res;
    }
    if (bcode != 0) {
        std::shared_ptr<CompiledPyUnit> u_keep = ex->unit;
        const auto reason = static_cast<BailoutReason>(bcode & 0xFF);
        v16::substrate::record_bailout_event(u_keep->code_id, u_keep->qualname, uint32_t((bcode >> 8) ? (bcode >> 8) : co->co_firstlineno),
                                                reason, (eff_n > 0 && eff_a[0]) ? Py_TYPE(eff_a[0])->tp_name : "scalar_ovf");
        ++g_bailouts;
        uint64_t nb = u_keep->bailout_calls.fetch_add(1, std::memory_order_relaxed) + 1;
        PyErr_Clear();
        // 3-Strike Speculative Guard Distrust: if optimistic type-hint OR empirical base-class guard fails >3 times, recompile polymorphically!
        if (reason == BailoutReason::TypeGuardMismatch && !ex->distrust_hints && ++ex->hint_strikes > 3) {
            ex->distrust_hints = true;
            retire_unit(ex); ex->compile_attempted = false; ex->calls = g_warmup;
            PyFunction_SetVectorcall(fn, &warmup_trampoline); fn->func_version = 0;
            return ex->orig_vectorcall(callable, args, nargsf, kwnames);
        }
        if (nb >= 16 && (nb >= 64 || nb * 4 >= u_keep->native_calls.load(std::memory_order_relaxed))) { retire_unit(ex); restore_vectorcall(fn, ex); }
        return ex->orig_vectorcall(callable, args, nargsf, kwnames);
    }
    return nullptr;
}

inline void dset(PyObject* d, const char* k, PyObject* v) { if (v) { PyDict_SetItemString(d, k, v); Py_DECREF(v); } }

PyObject* unit_to_dict(const CompiledPyUnit& u) {
    PyObject* d = PyDict_New();
    dset(d, "qualname", PyUnicode_FromString(u.qualname.c_str()));
    dset(d, "target", PyUnicode_FromString(std::string(v16::substrate::arch_name(u.artifact.arch)).c_str()));
    dset(d, "ok", PyBool_FromLong(u.artifact.ok()));
    dset(d, "used_type_hints", PyBool_FromLong(u.used_type_hints));
    dset(d, "code_bytes", PyLong_FromSize_t(u.artifact.code_size()));
    dset(d, "native_calls", PyLong_FromUnsignedLongLong(u.native_calls.load()));
    dset(d, "bailout_calls", PyLong_FromUnsignedLongLong(u.bailout_calls.load()));
    if (!u.artifact.ok()) dset(d, "error", PyUnicode_FromString(u.artifact.error.c_str()));

    PyObject* cp = PyList_New(Py_ssize_t(u.const_pool.size()));
    for (size_t i = 0; i < u.const_pool.size(); ++i)
        PyList_SET_ITEM(cp, Py_ssize_t(i), PyUnicode_FromString(("@const[" + std::to_string(i) + "]:" + u.const_pool[i].sym_label).c_str()));
    dset(d, "const_pool", cp);

    PyObject* ssa = PyList_New(Py_ssize_t(u.ssa_dump.size()));
    for (size_t i = 0; i < u.ssa_dump.size(); ++i) PyList_SET_ITEM(ssa, Py_ssize_t(i), PyUnicode_FromString(u.ssa_dump[i].c_str()));
    dset(d, "flat_ssa", ssa);

    PyObject* ra = PyList_New(0);
    for (const auto& r : u.artifact.reg_alloc) {
        if (r.live_start > r.live_end) continue;
        PyObject* it = PyDict_New();
        std::string loc = r.spilled ? ("spill[" + std::to_string(r.spill_offset) + "]")
                                    : std::string(r.is_float ? v16::substrate::fpr_name(u.artifact.arch, r.phys_reg) : v16::substrate::gpr_name(u.artifact.arch, r.phys_reg));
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
    dset(d, "jsonl", PyUnicode_FromString(v16::substrate::format_inspect_jsonl(u.qualname, u.artifact, u.const_pool, u.ssa_dump, u.intrinsics, u.missed_opts).c_str()));
    return d;
}

void scan_dict_functions(PyObject* d, int depth) {
    if (!d || !PyDict_Check(d) || depth > 1) return;
    Py_ssize_t pos = 0; PyObject *k = nullptr, *v = nullptr;
    while (PyDict_Next(d, &pos, &k, &v)) {
        if (PyFunction_Check(v)) instrument_fn(reinterpret_cast<PyFunctionObject*>(v));
        else if (depth == 0 && PyType_Check(v) && (reinterpret_cast<PyTypeObject*>(v)->tp_flags & Py_TPFLAGS_HEAPTYPE))
            scan_dict_functions(reinterpret_cast<PyTypeObject*>(v)->tp_dict, 1);
    }
}

PyObject* py_enable(PyObject*, PyObject* args, PyObject* kwargs) {
    static const char* kw[] = {"warmup", nullptr};
    unsigned long long w = 8;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "|K", const_cast<char**>(kw), &w)) return nullptr;
    g_warmup = w; g_enabled = true;
    _PyInterpreterState_SetEvalFrameFunc(PyInterpreterState_Get(), nullptr);
    // Zero-GC-scan fast module walk: inspect only already-loaded non-builtin module dicts (< 30 us)
    if (PyObject* mods = PyImport_GetModuleDict()) {
        Py_ssize_t pos = 0; PyObject *mk = nullptr, *mv = nullptr;
        while (PyDict_Next(mods, &pos, &mk, &mv)) {
            if (!mk || !PyUnicode_Check(mk) || !mv || !PyModule_Check(mv)) continue;
            const char* mn = PyUnicode_AsUTF8(mk);
            if (!mn || (mn[0] == '_' && std::strcmp(mn, "__main__") != 0) || !std::strncmp(mn, "sys", 3) || !std::strncmp(mn, "importlib", 9) ||
                !std::strncmp(mn, "os", 2) || !std::strncmp(mn, "typing", 6) || !std::strncmp(mn, "annotationlib", 13))
                continue;
            scan_dict_functions(PyModule_GetDict(mv), 0);
        }
    }
    // Also scan active caller frames (up to 8 deep) so local functions defined before `enable()` get instrumented!
    PyFrameObject* cur_f = PyEval_GetFrame();
    Py_XINCREF(cur_f);
    for (int depth = 0; cur_f && depth < 8; ++depth) {
        if (PyObject* loc = PyFrame_GetLocals(cur_f)) {
            if (PyObject* vals = PyMapping_Values(loc)) {
                Py_ssize_t nv = PySequence_Fast_GET_SIZE(vals);
                for (Py_ssize_t i = 0; i < nv; ++i) {
                    PyObject* it = PySequence_Fast_GET_ITEM(vals, i);
                    if (it && PyFunction_Check(it)) instrument_fn(reinterpret_cast<PyFunctionObject*>(it));
                }
                Py_DECREF(vals);
            } else PyErr_Clear();
            Py_DECREF(loc);
        } else PyErr_Clear();
        PyFrameObject* prev = PyFrame_GetBack(cur_f);
        Py_DECREF(cur_f);
        cur_f = prev;
    }
    Py_XDECREF(cur_f);
    Py_RETURN_NONE;
}

PyObject* py_disable(PyObject*, PyObject*) { g_enabled = false; _PyInterpreterState_SetEvalFrameFunc(PyInterpreterState_Get(), nullptr); Py_RETURN_NONE; }
PyObject* py_is_enabled(PyObject*, PyObject*) { return PyBool_FromLong(g_enabled); }
PyObject* py_instrument_one(PyObject*, PyObject* fn_obj) {
    if (!PyFunction_Check(fn_obj)) { PyErr_SetString(PyExc_TypeError, "jit() expects a Python function"); return nullptr; }
    g_enabled = true;
    instrument_fn(reinterpret_cast<PyFunctionObject*>(fn_obj), true);
    return Py_NewRef(fn_obj);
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
    std::string sv(as);
    for (char& ch : sv) if (ch >= 'A' && ch <= 'Z') ch = char(ch - 'A' + 'a');
    if (sv == "arm64" || sv == "aarch64") arch = TargetArch::ARM64;
    else if (sv == "x86_64" || sv == "x64" || sv == "amd64") arch = TargetArch::X86_64;
    else { PyErr_SetString(PyExc_ValueError, "arch must be arm64 or x86_64"); return nullptr; }
    PyObject* tup = PySequence_Fast(seq, "sample_args must be a sequence");
    if (!tup) return nullptr;
    auto* fn = reinterpret_cast<PyFunctionObject*>(fn_obj);
    auto* co = reinterpret_cast<PyCodeObject*>(fn->func_code);
    PyObject* buf[16]; Py_ssize_t eff_n = 0;
    const PyObject* const* eff_a = resolve_args(fn, co, PySequence_Fast_ITEMS(tup), PySequence_Fast_GET_SIZE(tup), nullptr, buf, eff_n);
    g_in_compile = true;
    auto u = v16::pyjit::compile_python_function(fn, co, eff_a ? const_cast<PyObject* const*>(eff_a) : PySequence_Fast_ITEMS(tup), eff_a ? eff_n : PySequence_Fast_GET_SIZE(tup), g_type_epoch.load(), arch, false, true);
    g_in_compile = false; Py_DECREF(tup);
    return unit_to_dict(*u);
}

PyObject* py_top_bailouts(PyObject*, PyObject*) {
    auto evs = v16::substrate::get_top_bailouts(32);
    PyObject* lst = PyList_New(Py_ssize_t(evs.size()));
    for (size_t i = 0; i < evs.size(); ++i) {
        PyObject* r = PyDict_New();
        dset(r, "qualname", PyUnicode_FromString(evs[i].qualname.c_str())); dset(r, "py_line", PyLong_FromUnsignedLong(evs[i].py_line));
        dset(r, "reason", PyUnicode_FromString(std::string(v16::substrate::bailout_reason_name(evs[i].reason)).c_str()));
        dset(r, "observed_type", PyUnicode_FromString(evs[i].observed_type.c_str())); dset(r, "count", PyLong_FromUnsignedLongLong(evs[i].count));
        PyList_SET_ITEM(lst, Py_ssize_t(i), r);
    }
    return lst;
}

PyObject* py_stats(PyObject*, PyObject*) {
    PyObject* d = PyDict_New();
    dset(d, "enabled", PyBool_FromLong(g_enabled)); dset(d, "warmup_threshold", PyLong_FromUnsignedLongLong(g_warmup));
    dset(d, "compiled_functions", PyLong_FromUnsignedLongLong(g_compiled_cnt.load()));
    dset(d, "compile_fuel", PyLong_FromLongLong(g_compile_fuel.load()));
    dset(d, "native_calls", PyLong_FromUnsignedLongLong(g_native_calls.load()));
    dset(d, "bailouts", PyLong_FromUnsignedLongLong(g_bailouts.load()));
    dset(d, "ic_contract_verified", PyBool_FromLong(g_ic_verified));
    dset(d, "ic_contract_detail", PyUnicode_FromString(g_ic_detail.c_str()));
    dset(d, "host_arch", PyUnicode_FromString(std::string(v16::substrate::arch_name(v16::substrate::host_arch())).c_str()));
    const auto& sw = v16::substrate::host_simd_witness();
    dset(d, "simd_target", PyUnicode_FromString(sw.select_reduction_kernels().target_name));
    dset(d, "simd_tier", PyUnicode_FromString(std::string(v16::substrate::simd_tier_name(sw.tier)).c_str()));
    dset(d, "simd_lanes_f64", PyLong_FromUnsignedLong(sw.lanes_f64));
    dset(d, "simd_unroll", PyLong_FromUnsignedLong(sw.unroll_factor));
    dset(d, "simd_step_f64", PyLong_FromSize_t(sw.step_f64()));
    dset(d, "simd_wide_threshold", PyLong_FromUnsignedLong(sw.wide_threshold));
#if defined(V16_HAS_DCT8)
    dset(d, "local_gc", PyUnicode_FromString("dct8::lexical_arena"));
#else
    dset(d, "local_gc", PyUnicode_FromString("fallback::malloc"));
#endif
    dset(d, "parallel_backend", PyUnicode_FromString(v16::substrate::active_parallel_name()));
    return d;
}

PyObject* py_enable_crash_diag(PyObject*, PyObject*) { v16::substrate::install_jit_crash_handler(); Py_RETURN_NONE; }
PyObject* py_reset_stats(PyObject*, PyObject*) {
    g_native_calls.store(0);
    g_bailouts.store(0);
    v16::substrate::reset_bailouts();
    Py_RETURN_NONE;
}

PyObject* py_set_compile_fuel(PyObject*, PyObject* arg) {
    if (arg == Py_None) { g_compile_fuel.store(-1, std::memory_order_relaxed); Py_RETURN_NONE; }
    long long v = PyLong_AsLongLong(arg);
    if (v == -1 && PyErr_Occurred()) return nullptr;
    g_compile_fuel.store(int64_t(v), std::memory_order_relaxed);
    Py_RETURN_NONE;
}

PyObject* py_compiled_units(PyObject*, PyObject*) {
    std::lock_guard<std::mutex> lk(g_log_mu);
    PyObject* lst = PyList_New(Py_ssize_t(g_compiled_log.size()));
    for (size_t i = 0; i < g_compiled_log.size(); ++i) {
        const auto& e = g_compiled_log[i];
        PyObject* r = PyDict_New();
        dset(r, "seq", PyLong_FromUnsignedLongLong(e.seq));
        dset(r, "qualname", PyUnicode_FromString(e.qualname.c_str()));
        dset(r, "filename", PyUnicode_FromString(e.filename.c_str()));
        dset(r, "lineno", PyLong_FromUnsignedLong(e.lineno));
        dset(r, "code_bytes", PyLong_FromSize_t(e.code_bytes));
        dset(r, "used_type_hints", PyBool_FromLong(e.used_hints));
        PyList_SET_ITEM(lst, Py_ssize_t(i), r);
    }
    return lst;
}

static PyMethodDef kMethods[] = {
    {"enable", _PyCFunction_CAST(py_enable), METH_VARARGS | METH_KEYWORDS, "Enable zero-eval-frame vectorcall JIT"},
    {"disable", &py_disable, METH_NOARGS, "Disable JIT hook"},
    {"is_enabled", &py_is_enabled, METH_NOARGS, "Check JIT status"},
    {"instrument", &py_instrument_one, METH_O, "Instrument single function for @v16.jit"},
    {"inspect", &py_inspect, METH_O, "Inspect FlatSSA, reg_alloc, and assembly ledger"},
    {"compile_dry_run", _PyCFunction_CAST(py_dry_run), METH_VARARGS | METH_KEYWORDS, "Cross-compile to symmetric arm64/x86_64"},
    {"top_bailouts", &py_top_bailouts, METH_NOARGS, "Get aggregated bailout events"},
    {"stats", &py_stats, METH_NOARGS, "Get runtime JIT counters"},
    {"reset_stats", &py_reset_stats, METH_NOARGS, "Reset JIT counters"},
    {"enable_crash_diagnostics", &py_enable_crash_diag, METH_NOARGS, "Install signal-safe JIT PC/ASM crash symbolizer"},
    {"set_compile_fuel", &py_set_compile_fuel, METH_O, "Cap total native compilations for O(log N) fault bisection"},
    {"compiled_units", &py_compiled_units, METH_NOARGS, "Return ordered ledger of compiled Python functions"},
    {nullptr, nullptr, 0, nullptr},
};

static struct PyModuleDef kMod = { PyModuleDef_HEAD_INIT, "_v16", "V16 Python 3.15+ native JIT core", -1, kMethods, nullptr, nullptr, nullptr, nullptr };

} // namespace

namespace v16::pyjit {

uint64_t current_type_watcher_epoch() noexcept {
    return g_type_epoch.load(std::memory_order_relaxed);
}

bool query_direct_jit_callee(
    PyFunctionObject* fn, int32_t total_args,
    JitNativeEntryFn& out_entry, const CompiledPyUnit*& out_unit, int32_t& out_state, uint64_t& out_type_epoch,
    const std::atomic<uint64_t>*& out_glob_ver, uint64_t& out_glob_epoch,
    const std::atomic<uint64_t>*& out_built_ver, uint64_t& out_built_epoch) noexcept {
    out_state = 0;
    if (!g_enabled || !fn || !fn->func_code || !PyCode_Check(fn->func_code) || g_extra_idx < 0) {
        out_state = -2;
        return false;
    }
    void* raw = nullptr;
    if (PyUnstable_Code_GetExtra(fn->func_code, g_extra_idx, &raw) < 0 || !raw) {
        PyErr_Clear();
        return false;
    }
    auto* ex = static_cast<JitCodeExtra*>(raw);
    if (!ex->compile_attempted) return false;
    if (!ex->unit || !ex->unit->exec_handle.valid() || !ex->unit->self_native_fn ||
        !ex->extra_epochs.empty() || ex->unit->expected_nargs != total_args ||
        fn->func_globals != ex->unit->compiled_globals) {
        out_state = -2;
        return false;
    }
    out_entry = reinterpret_cast<JitNativeEntryFn>(ex->unit->self_native_fn);
    out_unit = ex->unit.get();
    out_type_epoch = ex->unit->compile_watcher_epoch;
    out_glob_ver = ex->globals_ver.get();
    out_glob_epoch = ex->globals_epoch;
    out_built_ver = ex->builtins_ver.get();
    out_built_epoch = ex->builtins_epoch;
    out_state = 1;
    return true;
}

} // namespace v16::pyjit

PyMODINIT_FUNC PyInit__v16(void) {
    g_ic_verified = v16::pyjit::verify_cpython_ic_contract(g_ic_detail);
    if (!g_ic_verified) {
        if (const char* strict = std::getenv("V16_STRICT_ABI"); strict && strict[0] && strict[0] != '0') {
            PyErr_Format(PyExc_RuntimeError, "V16 CPython 3.15 IC contract drift detected: %s", g_ic_detail.c_str());
            return nullptr;
        }
    }
    if (const char* mf = std::getenv("V16_MAX_COMPILES"); mf && mf[0])
        g_compile_fuel.store(std::strtoll(mf, nullptr, 10), std::memory_order_relaxed);
    PyObject* m = PyModule_Create(&kMod);
    if (!m) return nullptr;
    if (g_extra_idx < 0) g_extra_idx = PyUnstable_Eval_RequestCodeExtraIndex(&free_code_extra);
    if (g_dict_wid < 0) { g_dict_wid = PyDict_AddWatcher(&on_dict_event); PyErr_Clear(); }
    if (g_type_wid < 0) { g_type_wid = PyType_AddWatcher(&on_type_event); PyErr_Clear(); }
    if (g_func_wid < 0) { g_func_wid = PyFunction_AddWatcher(&on_func_event); PyErr_Clear(); }
    return m;
}
