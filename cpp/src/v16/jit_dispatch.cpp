#define PY_SSIZE_T_CLEAN

#include "watcher_graph_internal.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "substrate/diag_ledger.hpp"
#include "v16/abi_layout.hpp"
#include "v16/direct_dispatch.hpp"
#include "v16/flat_ssa.hpp"
#include "v16/runtime_stats.hpp"

namespace v16 {

namespace {

using v16::substrate::BailoutReason;
using v16::substrate::TargetArch;

thread_local uint32_t g_tls_compile_depth = 0;

constexpr size_t kMaxCompiledLogEntries = 4096;

inline const std::string& trace_compiles_path() noexcept {
    static const std::string path = []() {
        const char* tr = std::getenv("V16_TRACE_COMPILES");
        return (tr && tr[0]) ? std::string(tr) : std::string();
    }();
    return path;
}

inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (char c : s) {
        if (c == '"' || c == '\\') { out.push_back('\\'); out.push_back(c); }
        else if (c == '\n') out += "\\n";
        else out.push_back(c);
    }
    return out;
}

} // namespace

namespace detail {

uint32_t& tls_compile_depth() noexcept { return g_tls_compile_depth; }

std::shared_ptr<CompiledPyUnit> WatcherGraphImpl::compile_and_bind(
    PyFunctionObject* fn, PyCodeObject* co,
    const PyObject* const* eff_args, Py_ssize_t eff_nargs) {

    bool allow_hints = true;
    bool explicit_jit = false;
    bool need_watch_globals = false;
    bool need_watch_builtins = false;
    PyObject* globals = fn->func_globals;
    PyObject* builtins = fn->func_builtins;

    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = funcs_.find(fn);
        if (it == funcs_.end() || !it->second->profile) return nullptr;
        FuncBinding& b = *it->second;
        CodeProfile& p = *b.profile;
        if (!slot_active_locked(b.explicit_jit)) return nullptr;

        explicit_jit = b.explicit_jit;
        const bool policy_hints = (b.type_hints_override >= 0) ? (b.type_hints_override != 0) : config_.type_hints;
        allow_hints = policy_hints && !p.distrust_hints;

        UnitSlot& s = p.slots[explicit_jit ? 1 : 0];
        if (s.unit && !s.invalidated && s.unit->vectorcall_entry != nullptr &&
            s.unit->compiled_globals == globals && s.unit->expected_nargs == int(eff_nargs)) {
            apply_binding_vectorcall_locked(b);
            return s.unit;
        }
        const int64_t fuel = compile_fuel_.load(std::memory_order_relaxed);
        if (fuel >= 0 && static_cast<int64_t>(compiled_count_.load(std::memory_order_relaxed)) >= fuel) {
            s.attempted = true;
            apply_profile_funcs_locked(p);
            return nullptr;
        }
        if (dict_wid_ < 0 || !globals) {
            s.attempted = true;
            apply_profile_funcs_locked(p);
            return nullptr;
        }
        s.attempted = true;
        need_watch_globals = (!PyDict_CheckExact(globals) || !watched_dicts_.contains(globals));
        need_watch_builtins = (builtins && builtins != globals && PyDict_Check(builtins) &&
                               (!PyDict_CheckExact(builtins) || !watched_dicts_.contains(builtins)));
    }

    if ((need_watch_globals && !ensure_dict_watched(globals)) ||
        (need_watch_builtins && !ensure_dict_watched(builtins))) {
        std::lock_guard<std::mutex> lk(mu_);
        if (auto it = code_profiles_.find(co); it != code_profiles_.end()) {
            it->second->slots[explicit_jit ? 1 : 0].attempted = true;
            apply_profile_funcs_locked(*it->second);
        }
        return nullptr;
    }

    const uint64_t start_inv_ep = global_invalidation_epoch_.load(std::memory_order_acquire);
    const uint64_t ep = type_epoch_.load(std::memory_order_acquire);
    std::shared_ptr<CompiledPyUnit> unit;
    {
        CompileDepthGuard cg;
        unit = compile_python_function(
            fn, co, const_cast<PyObject* const*>(eff_args), eff_nargs, ep,
            v16::substrate::host_arch(), true, allow_hints, !explicit_jit);
    }

    if (!unit || !unit->exec_handle.valid() || !unit->vectorcall_entry || !unit->self_native_fn) {
        std::lock_guard<std::mutex> lk(mu_);
        if (auto it = code_profiles_.find(co); it != code_profiles_.end()) {
            it->second->slots[explicit_jit ? 1 : 0].attempted = true;
            apply_profile_funcs_locked(*it->second);
        }
        return nullptr;
    }

    unit->compile_watcher_epoch = type_epoch_.load(std::memory_order_acquire);
    unit->is_explicit_jit = explicit_jit;

    bool watchers_ok = true;
    for (PyObject* wd : unit->watched_dicts) {
        if (!ensure_dict_watched(wd)) {
            watchers_ok = false;
            break;
        }
    }
    std::vector<PyTypeObject*> unit_types;
    if (watchers_ok) {
        for (PyObject* ref : unit->owned_py_refs) {
            if (ref && PyType_Check(ref)) {
                auto* tp = reinterpret_cast<PyTypeObject*>(ref);
                if (tp->tp_flags & Py_TPFLAGS_HEAPTYPE) {
                    if (!ensure_type_watched(tp)) {
                        watchers_ok = false;
                        break;
                    }
                    unit_types.push_back(tp);
                }
            }
        }
    }
    if (!watchers_ok) {
        std::lock_guard<std::mutex> lk(mu_);
        if (auto it = code_profiles_.find(co); it != code_profiles_.end()) {
            it->second->slots[explicit_jit ? 1 : 0].attempted = true;
            apply_profile_funcs_locked(*it->second);
        }
        return nullptr;
    }

    const std::string& trace_path = trace_compiles_path();
    const bool trace_enabled = !trace_path.empty();
    const char* fnm = (co->co_filename && PyUnicode_Check(co->co_filename))
                          ? PyUnicode_AsUTF8(co->co_filename) : "<unknown>";
    const char* safe_fnm = fnm ? fnm : "<unknown>";
    const uint32_t lineno = static_cast<uint32_t>(co->co_firstlineno);

    std::vector<std::shared_ptr<CompiledPyUnit>> to_drop;
    CompiledLogEntry log_entry{};
    bool installed = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        collect_reclaimable_locked(to_drop);
        auto pit = code_profiles_.find(co);
        if (pit == code_profiles_.end()) { to_drop.push_back(std::move(unit)); return nullptr; }
        CodeProfile& p = *pit->second;
        UnitSlot& s = p.slots[explicit_jit ? 1 : 0];

        // Concurrent 3.15t dict/type/code mutation during compilation: discard stale unit and retry next call.
        if (global_invalidation_epoch_.load(std::memory_order_acquire) != start_inv_ep) {
            s.attempted = false;
            s.invalidated = false;
            apply_profile_funcs_locked(p);
            to_drop.push_back(std::move(unit));
            return nullptr;
        }

        const size_t new_bytes = unit_total_code_bytes(*unit);
        const int64_t max_bytes = max_code_bytes_.load(std::memory_order_relaxed);
        const int64_t fuel = compile_fuel_.load(std::memory_order_relaxed);
        if ((max_bytes >= 0 && total_code_bytes_ + new_bytes > static_cast<size_t>(max_bytes)) ||
            (fuel >= 0 && static_cast<int64_t>(compiled_count_.load(std::memory_order_relaxed)) >= fuel)) {
            s.attempted = true;
            apply_profile_funcs_locked(p);
            to_drop.push_back(std::move(unit));
            return nullptr;
        }

        retire_slot_locked(s);
        s.unit = unit;
        s.invalidated = false;
        s.attempted = true;
        active_unit_bytes_[unit.get()] = new_bytes;
        total_code_bytes_ += new_bytes;

        auto sub_dict = [&](PyObject* d) {
            if (d && PyDict_CheckExact(d) && dict_subscribers_[d].insert(&p).second) {
                p.subscribed_dicts.push_back(d);
            }
        };
        sub_dict(globals);
        sub_dict(builtins);
        for (PyObject* wd : unit->watched_dicts) sub_dict(wd);
        for (PyTypeObject* tp : unit_types) {
            if (type_subscribers_[tp].insert(&p).second) p.subscribed_types.push_back(tp);
        }

        const uint64_t seq = compiled_count_.fetch_add(1, std::memory_order_relaxed) + 1u;
        const bool record_log = compiled_log_.size() < kMaxCompiledLogEntries;
        if (record_log || trace_enabled) {
            log_entry = {seq, unit->qualname, std::string(safe_fnm), lineno, unit->native_code_bytes, unit->used_type_hints};
            if (record_log) compiled_log_.push_back(log_entry);
        }
        apply_profile_funcs_locked(p);
        installed = slot_active_locked(explicit_jit);
    }

    if (trace_enabled) {
        if (std::FILE* fp = std::fopen(trace_path.c_str(), "a")) {
            std::fprintf(
                fp,
                "{\"seq\":%llu,\"qualname\":\"%s\",\"filename\":\"%s\",\"lineno\":%u,\"code_bytes\":%zu,\"used_type_hints\":%s}\n",
                static_cast<unsigned long long>(log_entry.seq), json_escape(log_entry.qualname).c_str(),
                json_escape(log_entry.filename).c_str(), log_entry.lineno, log_entry.code_bytes,
                log_entry.used_hints ? "true" : "false");
            std::fflush(fp);
            std::fclose(fp);
        }
    }
    return installed ? unit : nullptr;
}

PyObject* WatcherGraphImpl::handle_warmup(
    PyObject* callable, PyObject* const* args, size_t nargsf, PyObject* kwnames) {
    auto* fn = reinterpret_cast<PyFunctionObject*>(callable);
    auto* co = reinterpret_cast<PyCodeObject*>(fn->func_code);

    vectorcallfunc orig_vc = nullptr;
    bool active = false, has_loop = false, is_stdlib = false, explicit_jit = false;
    bool distrust_hints = false, attempted = false;
    uint64_t eff_warmup = 8, call_no = 0;
    std::shared_ptr<CompiledPyUnit> ready_unit;

    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = funcs_.find(fn);
        if (it == funcs_.end() || !it->second->orig_vectorcall || !it->second->profile) {
            return PyVectorcall_Function(callable)(callable, args, nargsf, kwnames);
        }
        FuncBinding& b = *it->second;
        CodeProfile& p = *b.profile;
        orig_vc = b.orig_vectorcall;
        active = slot_active_locked(b.explicit_jit);
        if (!active) {
            apply_binding_vectorcall_locked(b);
        } else {
            const UnitSlot& s = p.slots[b.explicit_jit ? 1 : 0];
            if (s.unit && !s.invalidated && s.unit->vectorcall_entry != nullptr &&
                fn->func_globals == s.unit->compiled_globals) {
                ready_unit = s.unit;
                apply_binding_vectorcall_locked(b);
            } else {
                has_loop = p.has_loop;
                is_stdlib = p.is_stdlib;
                explicit_jit = b.explicit_jit;
                const bool policy_hints =
                    (b.type_hints_override >= 0) ? (b.type_hints_override != 0) : config_.type_hints;
                distrust_hints = p.distrust_hints || !policy_hints;
                attempted = s.attempted;
                eff_warmup = (b.warmup_override >= 0) ? static_cast<uint64_t>(b.warmup_override) : config_.warmup;
                if (g_tls_compile_depth == 0) call_no = p.calls.fetch_add(1, std::memory_order_relaxed) + 1u;
            }
        }
    }

    if (!active || g_tls_compile_depth > 0) return orig_vc(callable, args, nargsf, kwnames);
    if (ready_unit) return ready_unit->vectorcall_entry(callable, args, nargsf, kwnames);

    PyObject* buf[16];
    Py_ssize_t eff_n = 0;
    const PyObject* const* eff_a = resolve_vectorcall_args(fn, co, args, PyVectorcall_NARGS(nargsf), kwnames, buf, eff_n);
    if (!eff_a) return orig_vc(callable, args, nargsf, kwnames);

    const bool cold_start_loop = has_loop && function_has_annotations(fn) && !distrust_hints && !is_stdlib;
    const uint64_t thr = cold_start_loop ? 0ULL
                       : ((is_stdlib && eff_warmup >= 8 && !explicit_jit) ? 64ULL
                       : (has_loop ? 1ULL : (eff_warmup > 0 ? eff_warmup : 1ULL)));
    if (call_no <= thr) return orig_vc(callable, args, nargsf, kwnames);

    if (!attempted) {
        if (auto compiled = compile_and_bind(fn, co, eff_a, eff_n)) {
            return compiled->vectorcall_entry(callable, args, nargsf, kwnames);
        }
    }
    return orig_vc(callable, args, nargsf, kwnames);
}

PyObject* WatcherGraphImpl::handle_invalidated(
    PyObject* callable, PyObject* const* args, size_t nargsf, PyObject* kwnames) {
    auto* fn = reinterpret_cast<PyFunctionObject*>(callable);
    auto* co = reinterpret_cast<PyCodeObject*>(fn->func_code);
    vectorcallfunc orig_vc = nullptr;
    bool should_rewarm = false;
    std::shared_ptr<CompiledPyUnit> old_unit;
    std::vector<std::shared_ptr<CompiledPyUnit>> to_drop;

    {
        std::lock_guard<std::mutex> lk(mu_);
        collect_reclaimable_locked(to_drop);
        auto it = funcs_.find(fn);
        if (it == funcs_.end() || !it->second->orig_vectorcall || !it->second->profile) {
            return PyVectorcall_Function(callable)(callable, args, nargsf, kwnames);
        }
        FuncBinding& b = *it->second;
        CodeProfile& p = *b.profile;
        orig_vc = b.orig_vectorcall;
        if (!slot_active_locked(b.explicit_jit)) {
            apply_binding_vectorcall_locked(b);
            return orig_vc(callable, args, nargsf, kwnames);
        }
        UnitSlot& s = p.slots[b.explicit_jit ? 1 : 0];
        old_unit = s.unit;
        retire_slot_locked(s);
        if (!p.slots[0].unit && !p.slots[1].unit) unsubscribe_profile_locked(p);
        s.invalidated = false;
        if (++p.watcher_recompiles > 2) {
            s.attempted = true;
        } else {
            const uint64_t eff_w = (b.warmup_override >= 0) ? static_cast<uint64_t>(b.warmup_override) : config_.warmup;
            s.attempted = false;
            p.calls.store(eff_w, std::memory_order_relaxed);
            should_rewarm = true;
        }
        apply_profile_funcs_locked(p);
    }

    if (old_unit) {
        v16::substrate::record_bailout_event(
            old_unit->code_id, old_unit->qualname, static_cast<uint32_t>(co->co_firstlineno),
            BailoutReason::WatcherInvalidated, "globals_or_type_mutated");
        record_tls_bailout();
        old_unit->hot.bailout_calls.fetch_add(1, std::memory_order_relaxed);
    }
    return should_rewarm ? handle_warmup(callable, args, nargsf, kwnames) : orig_vc(callable, args, nargsf, kwnames);
}

PyObject* WatcherGraphImpl::handle_slow_dispatch(
    PyObject* callable, PyObject* const* args, size_t nargsf, PyObject* kwnames, CompiledPyUnit* unit) {
    ActiveJitCallGuard call_guard;
    auto* fn = reinterpret_cast<PyFunctionObject*>(callable);
    auto* co = reinterpret_cast<PyCodeObject*>(fn->func_code);

    if (!unit || !unit->is_valid()) {
        vectorcallfunc orig_vc = nullptr;
        bool active = false, was_inv = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = funcs_.find(fn);
            if (it == funcs_.end() || !it->second->orig_vectorcall || !it->second->profile) {
                return PyVectorcall_Function(callable)(callable, args, nargsf, kwnames);
            }
            FuncBinding& b = *it->second;
            orig_vc = b.orig_vectorcall;
            active = slot_active_locked(b.explicit_jit);
            was_inv = b.profile->slots[b.explicit_jit ? 1 : 0].invalidated;
            if (!active) apply_binding_vectorcall_locked(b);
        }
        return (active && was_inv) ? handle_invalidated(callable, args, nargsf, kwnames)
                                   : orig_vc(callable, args, nargsf, kwnames);
    }

    PyObject* buf[16];
    Py_ssize_t eff_n = 0;
    const PyObject* const* eff_a = resolve_vectorcall_args(fn, co, args, PyVectorcall_NARGS(nargsf), kwnames, buf, eff_n);
    if (!eff_a || eff_n != unit->expected_nargs || fn->func_globals != unit->compiled_globals) {
        v16::substrate::record_bailout_event(
            unit->code_id, unit->qualname, static_cast<uint32_t>(co->co_firstlineno),
            BailoutReason::KeywordOrVarargsFallback, "kwargs_or_arity");
        record_tls_bailout();
        unit->hot.bailout_calls.fetch_add(1, std::memory_order_relaxed);
        vectorcallfunc orig_vc = nullptr;
        { std::lock_guard<std::mutex> lk(mu_); if (auto it = funcs_.find(fn); it != funcs_.end()) orig_vc = it->second->orig_vectorcall; }
        return orig_vc ? orig_vc(callable, args, nargsf, kwnames) : nullptr;
    }

    int64_t bcode = 0;
    PyObject* res = reinterpret_cast<JitNativeEntryFn>(unit->self_native_fn)(
        const_cast<PyObject* const*>(eff_a), int64_t(eff_n), callable, &bcode);
    if (__builtin_expect(res != nullptr, 1)) {
#if !defined(Py_GIL_DISABLED)
        ++unit->hot.fast_calls_gil;
#else
        record_tls_native_call();
        unit->hot.fast_calls_ft.fetch_add(1, std::memory_order_relaxed);
#endif
        return res;
    }
    return (bcode == 0) ? nullptr : handle_bailout_common(fn, co, args, nargsf, kwnames, eff_a, eff_n, unit, bcode);
}

PyObject* WatcherGraphImpl::handle_bailout_common(
    PyFunctionObject* fn, PyCodeObject* co,
    PyObject* const* orig_args, size_t orig_nargsf, PyObject* orig_kwnames,
    const PyObject* const* eff_a, Py_ssize_t eff_n,
    CompiledPyUnit* unit, int64_t bcode) {
    const auto reason = static_cast<BailoutReason>(bcode & 0xFF);
    const uint32_t bline = static_cast<uint32_t>((bcode >> 8) ? (bcode >> 8) : co->co_firstlineno);
    const char* obs_tp = (eff_n > 0 && eff_a && eff_a[0]) ? Py_TYPE(eff_a[0])->tp_name : "scalar_ovf";
    v16::substrate::record_bailout_event(unit->code_id, unit->qualname, bline, reason, obs_tp);
    record_tls_bailout();
    const uint64_t nb = unit->hot.bailout_calls.fetch_add(1, std::memory_order_relaxed) + 1u;
    PyErr_Clear();

    vectorcallfunc orig_vc = nullptr;
    std::vector<std::shared_ptr<CompiledPyUnit>> to_drop;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (auto it = funcs_.find(fn); it != funcs_.end()) {
            FuncBinding& b = *it->second;
            orig_vc = b.orig_vectorcall;
            if (CodeProfile* p = b.profile) {
                UnitSlot& s = p->slots[b.explicit_jit ? 1 : 0];
                if (reason == BailoutReason::TypeGuardMismatch && unit->used_type_hints &&
                    !p->distrust_hints && ++p->hint_strikes > 3) {
                    p->distrust_hints = true;
                    retire_slot_locked(s);
                    s.invalidated = false;
                    s.attempted = false;
                    const uint64_t eff_w = (b.warmup_override >= 0) ? static_cast<uint64_t>(b.warmup_override) : config_.warmup;
                    p->calls.store(eff_w, std::memory_order_relaxed);
                    apply_profile_funcs_locked(*p);
                } else if (nb >= 16 && nb * 8 >= unit->total_native_calls()) {
                    retire_slot_locked(s);
                    if (!p->slots[0].unit && !p->slots[1].unit) unsubscribe_profile_locked(*p);
                    s.invalidated = false;
                    s.attempted = true;
                    apply_profile_funcs_locked(*p);
                }
            }
        }
        collect_reclaimable_locked(to_drop);
    }
    return orig_vc ? orig_vc(reinterpret_cast<PyObject*>(fn), orig_args, orig_nargsf, orig_kwnames) : nullptr;
}

} // namespace detail

extern "C" {

PyObject* v16_warmup_trampoline(PyObject* callable, PyObject* const* args, size_t nargsf, PyObject* kwnames) {
    return detail::watcher_graph_impl_ptr()->handle_warmup(callable, args, nargsf, kwnames);
}

PyObject* v16_invalidated_trampoline(PyObject* callable, PyObject* const* args, size_t nargsf, PyObject* kwnames) {
    return detail::watcher_graph_impl_ptr()->handle_invalidated(callable, args, nargsf, kwnames);
}

PyObject* v16_vc_slow_dispatch(
    PyObject* callable, PyObject* const* args, size_t nargsf, PyObject* kwnames, void* unit_raw) {
    return detail::watcher_graph_impl_ptr()->handle_slow_dispatch(
        callable, args, nargsf, kwnames, static_cast<CompiledPyUnit*>(unit_raw));
}

PyObject* v16_vc_slow_return(PyObject* callable, PyObject* const* args, void* unit_raw, int64_t bcode) {
    if (bcode == 0) return nullptr;
    auto* fn = reinterpret_cast<PyFunctionObject*>(callable);
    auto* co = reinterpret_cast<PyCodeObject*>(fn->func_code);
    auto* unit = static_cast<CompiledPyUnit*>(unit_raw);
    const Py_ssize_t eff_n = unit ? static_cast<Py_ssize_t>(unit->expected_nargs) : 0;
    return detail::watcher_graph_impl_ptr()->handle_bailout_common(
        fn, co, args, static_cast<size_t>(eff_n), nullptr, args, eff_n, unit, bcode);
}

} // extern "C"

VerifyToken WatcherGraph::begin_verify_function(PyFunctionObject* fn) {
    VerifyToken tok{};
    if (!fn || !fn->func_code || !PyCode_Check(fn->func_code)) return tok;
    {
        std::lock_guard<std::mutex> lk(impl_->mu_);
        if (auto it = impl_->funcs_.find(fn); it != impl_->funcs_.end()) {
            const detail::FuncBinding& b = *it->second;
            tok = {true, b.explicit_jit, b.warmup_override, b.type_hints_override};
        }
    }
    impl_->register_function(fn, InstrumentOptions{1, tok.existed ? tok.prev_type_hints : int8_t(-1), true});
    return tok;
}

void WatcherGraph::end_verify_function(PyFunctionObject* fn, const VerifyToken& token) noexcept {
    if (!fn) return;
    std::vector<std::shared_ptr<CompiledPyUnit>> to_drop;
    {
        std::lock_guard<std::mutex> lk(impl_->mu_);
        if (auto it = impl_->funcs_.find(fn); it != impl_->funcs_.end()) {
            detail::FuncBinding& b = *it->second;
            detail::CodeProfile* prof = b.profile;
            if (!token.existed) {
                if (b.orig_vectorcall) {
                    store_fn_vectorcall(fn, b.orig_vectorcall, abi::FUNC_VERSION_UNSET_VAL);
                }
                if (prof) prof->live_funcs.erase(fn);
                impl_->funcs_.erase(it);
            } else {
                b.explicit_jit = token.was_explicit;
                b.warmup_override = token.prev_warmup;
                b.type_hints_override = token.prev_type_hints;
            }
            if (prof && !token.was_explicit) {
                bool any_explicit = false;
                for (PyFunctionObject* lf : prof->live_funcs) {
                    if (auto fit = impl_->funcs_.find(lf); fit != impl_->funcs_.end() && fit->second->explicit_jit) {
                        any_explicit = true;
                        break;
                    }
                }
                if (!any_explicit) {
                    impl_->retire_slot_locked(prof->slots[1]);
                    prof->slots[1].attempted = false;
                    prof->slots[1].invalidated = false;
                    if (!prof->slots[0].unit) impl_->unsubscribe_profile_locked(*prof);
                }
                impl_->sync_profile_valid_flags_locked(*prof);
            }
            if (token.existed) {
                if (auto fit = impl_->funcs_.find(fn); fit != impl_->funcs_.end()) {
                    impl_->apply_binding_vectorcall_locked(*fit->second);
                }
            }
        }
        impl_->collect_reclaimable_locked(to_drop);
    }
}

InspectSnapshot WatcherGraph::inspect_function(PyFunctionObject* fn) {
    InspectSnapshot snap{};
    if (!fn) return snap;
    std::vector<std::shared_ptr<CompiledPyUnit>> to_drop;
    {
        std::lock_guard<std::mutex> lk(impl_->mu_);
        impl_->collect_reclaimable_locked(to_drop);
        detail::CodeProfile* prof = nullptr;
        bool explicit_jit = false;
        if (auto fit = impl_->funcs_.find(fn); fit != impl_->funcs_.end()) {
            snap.found = true;
            explicit_jit = fit->second->explicit_jit;
            snap.explicit_jit = explicit_jit;
            prof = fit->second->profile;
        } else if (fn->func_code && PyCode_Check(fn->func_code)) {
            if (auto pit = impl_->code_profiles_.find(reinterpret_cast<PyCodeObject*>(fn->func_code));
                pit != impl_->code_profiles_.end()) {
                prof = pit->second.get();
            }
        }
        if (!prof) return snap;

        snap.warmup_calls = prof->calls.load(std::memory_order_relaxed);
        snap.watched_dicts_count = prof->subscribed_dicts.size();
        snap.watched_types_count = prof->subscribed_types.size();
        const int pref = explicit_jit ? 1 : 0;
        const detail::UnitSlot& s = prof->slots[pref].unit ? prof->slots[pref] : prof->slots[1 - pref];
        snap.invalidated = s.invalidated;
        snap.unit = s.unit;
        if (s.unit && s.unit->exec_handle.valid()) {
            snap.compiled = true;
            snap.vectorcall_thunk_bytes = s.unit->vectorcall_code_bytes;
            snap.vectorcall_bound = (load_fn_vectorcall(fn) == s.unit->vectorcall_entry && s.unit->vectorcall_entry != nullptr);
            snap.active = s.unit->is_valid() && snap.vectorcall_bound;
        }
    }
    return snap;
}

std::shared_ptr<CompiledPyUnit> WatcherGraph::compile_dry_run(
    PyFunctionObject* fn, PyObject* const* args, Py_ssize_t nargs, TargetArch arch, bool allow_type_hints) {
    auto* co = reinterpret_cast<PyCodeObject*>(fn->func_code);
    PyObject* buf[16];
    Py_ssize_t eff_n = 0;
    const PyObject* const* eff_a = resolve_vectorcall_args(fn, co, args, nargs, nullptr, buf, eff_n);
    const uint64_t ep = impl_->type_epoch_.load(std::memory_order_acquire);
    detail::CompileDepthGuard cg;
    return compile_python_function(
        fn, co,
        eff_a ? const_cast<PyObject* const*>(eff_a) : const_cast<PyObject* const*>(args),
        eff_a ? eff_n : nargs, ep, arch, false, allow_type_hints, false);
}

bool WatcherGraph::query_direct_callee(
    PyFunctionObject* fn, int32_t total_args,
    JitNativeEntryFn& out_entry, std::shared_ptr<CompiledPyUnit>& out_unit, int32_t& out_state) noexcept {
    out_state = 0;
    if (!fn || !fn->func_code || !PyCode_Check(fn->func_code)) { out_state = -2; return false; }
    std::lock_guard<std::mutex> lk(impl_->mu_);
    auto it = impl_->funcs_.find(fn);
    if (it == impl_->funcs_.end() || !it->second->profile) {
        if (!impl_->slot_active_locked(false)) out_state = -2;
        return false;
    }
    const detail::FuncBinding& b = *it->second;
    if (!impl_->slot_active_locked(b.explicit_jit)) { out_state = -2; return false; }
    const detail::UnitSlot& s = b.profile->slots[b.explicit_jit ? 1 : 0];
    if (!s.attempted) return false;
    if (!s.unit || !s.unit->is_valid() || !s.unit->self_native_fn ||
        s.unit->expected_nargs != total_args || fn->func_globals != s.unit->compiled_globals) {
        out_state = -2;
        return false;
    }
    out_entry = reinterpret_cast<JitNativeEntryFn>(s.unit->self_native_fn);
    out_unit = s.unit;
    out_state = 1;
    return true;
}

uint64_t current_type_watcher_epoch() noexcept { return WatcherGraph::instance().type_watcher_epoch(); }

bool query_direct_jit_callee(
    PyFunctionObject* fn, int32_t total_args,
    JitNativeEntryFn& out_entry, std::shared_ptr<CompiledPyUnit>& out_unit, int32_t& out_state) noexcept {
    return WatcherGraph::instance().query_direct_callee(fn, total_args, out_entry, out_unit, out_state);
}

} // namespace v16
