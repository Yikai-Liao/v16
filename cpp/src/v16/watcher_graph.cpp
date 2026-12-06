#define PY_SSIZE_T_CLEAN

#include "watcher_graph_internal.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

#include <Python.h>

#include "substrate/diag_ledger.hpp"
#include "v16/abi_layout.hpp"
#include "v16/direct_dispatch.hpp"
#include "v16/runtime_stats.hpp"

namespace v16 {

const char* allocator_mode_name(AllocatorMode mode) noexcept {
    switch (mode) {
        case AllocatorMode::Auto: return "auto";
        case AllocatorMode::Stock: return "stock";
        case AllocatorMode::Manual: return "manual";
    }
    return "auto";
}

bool parse_allocator_mode(const char* name, AllocatorMode& out_mode) noexcept {
    if (!name) return false;
    if (std::strcmp(name, "auto") == 0) { out_mode = AllocatorMode::Auto; return true; }
    if (std::strcmp(name, "stock") == 0) { out_mode = AllocatorMode::Stock; return true; }
    if (std::strcmp(name, "manual") == 0) { out_mode = AllocatorMode::Manual; return true; }
    return false;
}

namespace {

detail::WatcherGraphImpl* g_impl_ptr = nullptr;

inline bool runtime_gil_enabled() noexcept {
#if defined(Py_GIL_DISABLED)
    PyObject* fn = nullptr;
    if (PySys_GetOptionalAttrString("_is_gil_enabled", &fn) > 0 && fn) {
        PyObject* res = PyCallable_Check(fn) ? PyObject_CallNoArgs(fn) : nullptr;
        Py_DECREF(fn);
        if (res) {
            const bool enabled = (PyObject_IsTrue(res) == 1);
            Py_DECREF(res);
            return enabled;
        }
        PyErr_Clear();
    } else {
        PyErr_Clear();
    }
    return false;
#else
    return true;
#endif
}

extern "C" {

void v16_free_code_extra(void* p) {
    auto* tag = static_cast<detail::CodeExtraTag*>(p);
    if (tag) {
        if (g_impl_ptr) g_impl_ptr->on_code_deallocated(tag->code);
        delete tag;
    }
}

int v16_on_dict_event(PyDict_WatchEvent ev, PyObject* d, PyObject*, PyObject*) {
    return g_impl_ptr ? g_impl_ptr->handle_dict_event(ev, d) : 0;
}

int v16_on_type_event(PyTypeObject* tp) {
    return g_impl_ptr ? g_impl_ptr->handle_type_event(tp) : 0;
}

int v16_on_func_event(PyFunction_WatchEvent ev, PyFunctionObject* fn, PyObject* new_val) {
    return g_impl_ptr ? g_impl_ptr->handle_func_event(ev, fn, new_val) : 0;
}

} // extern "C"

} // namespace

namespace detail {

WatcherGraphImpl* watcher_graph_impl_ptr() noexcept { return g_impl_ptr; }

bool WatcherGraphImpl::slot_active_locked(bool explicit_jit) const noexcept {
    return (disable_depth_ == 0) && (explicit_jit || user_enabled_);
}

bool WatcherGraphImpl::is_our_vectorcall_locked(vectorcallfunc vc, const CodeProfile* prof) const noexcept {
    if (!vc) return false;
    if (vc == &v16_warmup_trampoline || vc == &v16_invalidated_trampoline) return true;
    if (prof) {
        for (const auto& s : prof->slots) {
            if (s.unit && s.unit->vectorcall_entry == vc) return true;
        }
    }
    return false;
}

size_t WatcherGraphImpl::unit_total_code_bytes(const CompiledPyUnit& u) const noexcept {
    size_t total = u.exec_handle.valid() ? u.exec_handle.code_bytes() : u.native_code_bytes;
    for (const auto& vk : u.vec_kernels) total += vk.code_bytes();
    return total;
}

void WatcherGraphImpl::update_fast_flags_locked() noexcept {
    user_enabled_fast_.store(user_enabled_, std::memory_order_release);
    derived_global_active_.store(slot_active_locked(false), std::memory_order_release);
}

void WatcherGraphImpl::sync_profile_valid_flags_locked(CodeProfile& p) noexcept {
    for (int idx = 0; idx < 2; ++idx) {
        if (p.slots[idx].unit) {
            const uint8_t v = (slot_active_locked(idx == 1) && !p.slots[idx].invalidated) ? 1u : 0u;
            p.slots[idx].unit->hot.valid_flag.store(v, std::memory_order_release);
        }
    }
}

void WatcherGraphImpl::apply_binding_vectorcall_locked(FuncBinding& b) noexcept {
    if (!b.fn || !b.orig_vectorcall || !b.profile) return;
    CodeProfile& p = *b.profile;
    if (!p.can_jit || !slot_active_locked(b.explicit_jit)) {
        store_fn_vectorcall(b.fn, b.orig_vectorcall, abi::FUNC_VERSION_UNSET_VAL);
        return;
    }
    const UnitSlot& s = p.slots[b.explicit_jit ? 1 : 0];
    if (s.unit && !s.invalidated && s.unit->vectorcall_entry != nullptr &&
        b.fn->func_globals == s.unit->compiled_globals) {
        s.unit->hot.valid_flag.store(1, std::memory_order_release);
        store_fn_vectorcall(b.fn, s.unit->vectorcall_entry, abi::FUNC_VERSION_UNSET_VAL);
        return;
    }
    if (s.invalidated) {
        vectorcallfunc target = (p.watcher_recompiles <= 2) ? &v16_invalidated_trampoline : b.orig_vectorcall;
        store_fn_vectorcall(b.fn, target, abi::FUNC_VERSION_UNSET_VAL);
        return;
    }
    store_fn_vectorcall(b.fn, s.attempted ? b.orig_vectorcall : &v16_warmup_trampoline, abi::FUNC_VERSION_UNSET_VAL);
}

void WatcherGraphImpl::apply_profile_funcs_locked(CodeProfile& p) noexcept {
    sync_profile_valid_flags_locked(p);
    for (PyFunctionObject* fn : p.live_funcs) {
        if (auto it = funcs_.find(fn); it != funcs_.end()) {
            apply_binding_vectorcall_locked(*it->second);
        }
    }
}

void WatcherGraphImpl::reconcile_all_locked() noexcept {
    for (auto& [co, pptr] : code_profiles_) {
        (void)co;
        sync_profile_valid_flags_locked(*pptr);
    }
    for (auto& [fn, bptr] : funcs_) {
        (void)fn;
        apply_binding_vectorcall_locked(*bptr);
    }
}

void WatcherGraphImpl::unsubscribe_profile_locked(CodeProfile& p) noexcept {
    for (PyObject* d : p.subscribed_dicts) {
        if (auto it = dict_subscribers_.find(d); it != dict_subscribers_.end()) {
            it->second.erase(&p);
            if (it->second.empty()) dict_subscribers_.erase(it);
        }
    }
    p.subscribed_dicts.clear();
    for (PyTypeObject* tp : p.subscribed_types) {
        if (auto it = type_subscribers_.find(tp); it != type_subscribers_.end()) {
            it->second.erase(&p);
            if (it->second.empty()) type_subscribers_.erase(it);
        }
    }
    p.subscribed_types.clear();
}

void WatcherGraphImpl::retire_slot_locked(UnitSlot& s) noexcept {
    if (!s.unit) return;
    s.unit->hot.valid_flag.store(0, std::memory_order_seq_cst);
#if defined(Py_GIL_DISABLED)
    const CompiledPyUnit* raw = s.unit.get();
    if (auto bit = active_unit_bytes_.find(raw); bit != active_unit_bytes_.end()) {
        total_code_bytes_ = (total_code_bytes_ >= bit->second) ? (total_code_bytes_ - bit->second) : 0;
        active_unit_bytes_.erase(bit);
    }
#endif
    retired_units_.push_back(RetiredUnit{advance_qsbr_epoch(), std::move(s.unit)});
}

void WatcherGraphImpl::collect_reclaimable_locked(std::vector<std::shared_ptr<CompiledPyUnit>>& out_drop) noexcept {
#if defined(Py_GIL_DISABLED)
    // On 3.15t, a concurrent caller may have already loaded `fn->vectorcall` before swap-out
    // and be preempted before `v16_rt_ft_enter()`. Retain retired units safely without
    // unmapping executable code until process teardown / a future CPython STW barrier.
    (void)out_drop;
    return;
#else
    if (retired_units_.empty() || current_gil_jit_depth() != 0) return;
    for (auto& entry : retired_units_) {
        if (entry.unit) {
            const CompiledPyUnit* raw = entry.unit.get();
            if (auto bit = active_unit_bytes_.find(raw); bit != active_unit_bytes_.end()) {
                dead_units_native_calls_ += raw->hot.fast_calls_gil;
                total_code_bytes_ = (total_code_bytes_ >= bit->second) ? (total_code_bytes_ - bit->second) : 0;
                active_unit_bytes_.erase(bit);
            }
            out_drop.push_back(std::move(entry.unit));
        }
    }
    retired_units_.clear();
#endif
}

bool WatcherGraphImpl::ensure_dict_watched(PyObject* d) noexcept {
    if (!d || !PyDict_CheckExact(d) || dict_wid_ < 0) return false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (watched_dicts_.contains(d)) return true;
    }
    if (PyDict_Watch(dict_wid_, d) == 0) {
        std::lock_guard<std::mutex> lk(mu_);
        watched_dicts_.insert(d);
        return true;
    }
    PyErr_Clear();
    return false;
}

bool WatcherGraphImpl::ensure_type_watched(PyTypeObject* tp) noexcept {
    if (!tp || !(tp->tp_flags & Py_TPFLAGS_HEAPTYPE) || type_wid_ < 0) return false;
    // Assign a non-zero `tp_version_tag` before checking `watched_types_` so both
    // fresh classes and re-mutated classes always notify type watchers on modification.
    if (PyUnstable_Type_AssignVersionTag(tp) == 0) return false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (watched_types_.contains(tp)) return true;
    }
    if (PyType_Watch(type_wid_, reinterpret_cast<PyObject*>(tp)) == 0) {
        std::lock_guard<std::mutex> lk(mu_);
        watched_types_.insert(tp);
        return true;
    }
    PyErr_Clear();
    return false;
}

void WatcherGraphImpl::ensure_code_destroy_hook(PyCodeObject* co) noexcept {
    if (!co || code_extra_idx_ < 0) return;
    void* raw = nullptr;
    if (PyUnstable_Code_GetExtra(reinterpret_cast<PyObject*>(co), code_extra_idx_, &raw) < 0) {
        PyErr_Clear();
        return;
    }
    if (!raw) {
        auto* tag = new CodeExtraTag{co};
        if (PyUnstable_Code_SetExtra(reinterpret_cast<PyObject*>(co), code_extra_idx_, tag) < 0) {
            PyErr_Clear();
            delete tag;
        }
    }
}

void WatcherGraphImpl::on_code_deallocated(PyCodeObject* co) noexcept {
    if (!co) return;
    std::vector<std::shared_ptr<CompiledPyUnit>> to_drop;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (auto it = code_profiles_.find(co); it != code_profiles_.end()) {
            CodeProfile& p = *it->second;
            unsubscribe_profile_locked(p);
            retire_slot_locked(p.slots[0]);
            retire_slot_locked(p.slots[1]);
            for (PyFunctionObject* fn : p.live_funcs) {
                if (auto fit = funcs_.find(fn); fit != funcs_.end()) fit->second->profile = nullptr;
            }
            code_profiles_.erase(it);
        }
        collect_reclaimable_locked(to_drop);
    }
}

CodeProfile* WatcherGraphImpl::get_or_create_profile(PyCodeObject* co, bool explicit_jit) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (auto it = code_profiles_.find(co); it != code_profiles_.end()) return it->second.get();
    }
    bool has_loop = false;
    const bool ok = is_code_jit_eligible(co, has_loop, explicit_jit);
    bool is_stdlib = false;
    if (ok && co->co_filename && PyUnicode_Check(co->co_filename)) {
        if (const char* fnm = PyUnicode_AsUTF8(co->co_filename)) {
            is_stdlib = (std::strstr(fnm, "/lib/python3.") != nullptr);
        }
    }
    ensure_code_destroy_hook(co);
    std::lock_guard<std::mutex> lk(mu_);
    auto& pptr = code_profiles_[co];
    if (!pptr) {
        pptr = std::make_unique<CodeProfile>();
        pptr->code = co;
        pptr->can_jit = ok;
        pptr->has_loop = has_loop;
        pptr->is_stdlib = is_stdlib;
    }
    return pptr.get();
}

void WatcherGraphImpl::register_function(PyFunctionObject* fn, const InstrumentOptions& opts) {
    if (!fn || !fn->func_code || !PyCode_Check(fn->func_code)) return;
    if (!opts.explicit_jit && fn->func_module && PyUnicode_Check(fn->func_module)) {
        const char* mn = PyUnicode_AsUTF8(fn->func_module);
        if (mn && (std::strcmp(mn, "v16") == 0 || std::strncmp(mn, "v16.", 4) == 0)) return;
    }
    auto* co = reinterpret_cast<PyCodeObject*>(fn->func_code);
    CodeProfile* prof = get_or_create_profile(co, opts.explicit_jit);
    if (!prof || !prof->can_jit) return;

    std::vector<std::shared_ptr<CompiledPyUnit>> to_drop;
    {
        std::lock_guard<std::mutex> lk(mu_);
        collect_reclaimable_locked(to_drop);

        auto& bptr = funcs_[fn];
        if (!bptr) {
            bptr = std::make_unique<FuncBinding>();
            bptr->fn = fn;
            bptr->profile = prof;
        } else if (bptr->profile != prof) {
            if (bptr->profile) bptr->profile->live_funcs.erase(fn);
            bptr->profile = prof;
        }
        prof->live_funcs.insert(fn);

        FuncBinding& b = *bptr;
        if (!b.orig_vectorcall) {
            vectorcallfunc cur_vc = load_fn_vectorcall(fn);
            if (!is_our_vectorcall_locked(cur_vc, prof)) {
                b.orig_vectorcall = cur_vc;
                b.orig_func_version = fn->func_version;
            }
        }
        if (!b.orig_vectorcall) return;

        if (opts.explicit_jit) {
            b.explicit_jit = true;
            if (opts.warmup >= 0) b.warmup_override = opts.warmup;
            if (opts.type_hints >= 0) {
                b.type_hints_override = opts.type_hints;
                if (opts.type_hints == 0 && prof->slots[1].unit && prof->slots[1].unit->used_type_hints) {
                    retire_slot_locked(prof->slots[1]);
                    prof->slots[1].attempted = false;
                    prof->slots[1].invalidated = false;
                }
            }
            if (!prof->slots[1].unit || !prof->slots[1].unit->exec_handle.valid()) {
                prof->slots[1].attempted = false;
                prof->slots[1].invalidated = false;
            }
        }
        apply_binding_vectorcall_locked(b);
    }
}

void WatcherGraphImpl::scan_dict_functions(PyObject* d, int depth) {
    if (!d || !PyDict_Check(d) || depth > 1) return;
    std::vector<PyObject*> funcs_to_reg;
    std::vector<PyObject*> dicts_to_scan;
    Py_BEGIN_CRITICAL_SECTION(d);
    Py_ssize_t pos = 0;
    PyObject *k = nullptr, *v = nullptr;
    while (PyDict_Next(d, &pos, &k, &v)) {
        if (PyFunction_Check(v)) {
            funcs_to_reg.push_back(Py_NewRef(v));
        } else if (depth == 0 && PyType_Check(v) &&
                   (reinterpret_cast<PyTypeObject*>(v)->tp_flags & Py_TPFLAGS_HEAPTYPE)) {
            PyObject* td = reinterpret_cast<PyTypeObject*>(v)->tp_dict;
            if (td && PyDict_Check(td)) dicts_to_scan.push_back(Py_NewRef(td));
        }
    }
    Py_END_CRITICAL_SECTION();
    for (PyObject* fn_obj : funcs_to_reg) {
        register_function(reinterpret_cast<PyFunctionObject*>(fn_obj), InstrumentOptions{});
        Py_DECREF(fn_obj);
    }
    for (PyObject* td : dicts_to_scan) {
        scan_dict_functions(td, 1);
        Py_DECREF(td);
    }
}

void WatcherGraphImpl::scan_loaded_modules_and_frames() {
    if (PyObject* mods = PyImport_GetModuleDict()) {
        std::vector<PyObject*> mod_dicts;
        Py_BEGIN_CRITICAL_SECTION(mods);
        Py_ssize_t pos = 0;
        PyObject *mk = nullptr, *mv = nullptr;
        while (PyDict_Next(mods, &pos, &mk, &mv)) {
            if (!mk || !PyUnicode_Check(mk) || !mv || !PyModule_Check(mv)) continue;
            const char* mn = PyUnicode_AsUTF8(mk);
            if (!mn || (mn[0] == '_' && std::strcmp(mn, "__main__") != 0) ||
                std::strncmp(mn, "sys", 3) == 0 || std::strncmp(mn, "importlib", 9) == 0 ||
                std::strncmp(mn, "os", 2) == 0 || std::strncmp(mn, "typing", 6) == 0 ||
                std::strncmp(mn, "annotationlib", 13) == 0) {
                continue;
            }
            if (PyObject* md = PyModule_GetDict(mv); md && PyDict_Check(md)) {
                mod_dicts.push_back(Py_NewRef(md));
            }
        }
        Py_END_CRITICAL_SECTION();
        for (PyObject* md : mod_dicts) {
            scan_dict_functions(md, 0);
            Py_DECREF(md);
        }
    }
    PyFrameObject* cur_f = PyEval_GetFrame();
    Py_XINCREF(cur_f);
    for (int depth = 0; cur_f && depth < 8; ++depth) {
        if (PyObject* loc = PyFrame_GetLocals(cur_f)) {
            if (PyObject* vals = PyMapping_Values(loc)) {
                const Py_ssize_t nv = PySequence_Fast_GET_SIZE(vals);
                for (Py_ssize_t i = 0; i < nv; ++i) {
                    PyObject* it = PySequence_Fast_GET_ITEM(vals, i);
                    if (it && PyFunction_Check(it)) {
                        register_function(reinterpret_cast<PyFunctionObject*>(it), InstrumentOptions{});
                    }
                }
                Py_DECREF(vals);
            } else {
                PyErr_Clear();
            }
            Py_DECREF(loc);
        } else {
            PyErr_Clear();
        }
        PyFrameObject* prev = PyFrame_GetBack(cur_f);
        Py_DECREF(cur_f);
        cur_f = prev;
    }
    Py_XDECREF(cur_f);
}

void WatcherGraphImpl::invalidate_profiles_locked(
    const std::vector<CodeProfile*>& subs, PyObject* dead_dict, bool& any_inv) noexcept {
    for (CodeProfile* p : subs) {
        if (dead_dict) {
            auto& sd = p->subscribed_dicts;
            sd.erase(std::remove(sd.begin(), sd.end(), dead_dict), sd.end());
        }
        bool changed = false;
        for (auto& s : p->slots) {
            if (s.unit && !s.invalidated) {
                s.unit->hot.valid_flag.store(0, std::memory_order_release);
                s.invalidated = true;
                changed = true;
            }
        }
        if (changed) {
            any_inv = true;
            apply_profile_funcs_locked(*p);
        }
    }
}

int WatcherGraphImpl::handle_dict_event(PyDict_WatchEvent ev, PyObject* d) noexcept {
    if (ev == PyDict_EVENT_CLONED) return 0;
    const bool is_dealloc = (ev == PyDict_EVENT_DEALLOCATED);
    if (!is_dealloc && tls_compile_depth() > 0) return 0;
    if (!is_dealloc) global_invalidation_epoch_.fetch_add(1, std::memory_order_release);
    bool any_inv = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (is_dealloc) watched_dicts_.erase(d);
        auto it = dict_subscribers_.find(d);
        if (it == dict_subscribers_.end()) return 0;
        std::vector<CodeProfile*> subs(it->second.begin(), it->second.end());
        if (is_dealloc) dict_subscribers_.erase(it);
        invalidate_profiles_locked(subs, is_dealloc ? d : nullptr, any_inv);
    }
    if (any_inv) record_tls_watcher_invalidation();
    return 0;
}

int WatcherGraphImpl::handle_type_event(PyTypeObject* tp) noexcept {
    if (tls_compile_depth() > 0) return 0;
    type_epoch_.fetch_add(1, std::memory_order_release);
    global_invalidation_epoch_.fetch_add(1, std::memory_order_release);
    bool any_inv = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = type_subscribers_.find(tp);
        if (it == type_subscribers_.end()) return 0;
        std::vector<CodeProfile*> subs(it->second.begin(), it->second.end());
        invalidate_profiles_locked(subs, nullptr, any_inv);
    }
    if (any_inv) record_tls_watcher_invalidation();
    return 0;
}

int WatcherGraphImpl::handle_func_event(PyFunction_WatchEvent ev, PyFunctionObject* fn, PyObject* new_value) noexcept {
    if (ev == PyFunction_EVENT_DESTROY) {
        std::vector<std::shared_ptr<CompiledPyUnit>> to_drop;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (auto it = funcs_.find(fn); it != funcs_.end()) {
                if (it->second->profile) it->second->profile->live_funcs.erase(fn);
                funcs_.erase(it);
            }
            collect_reclaimable_locked(to_drop);
        }
        return 0;
    }
    if (ev == PyFunction_EVENT_CREATE) {
        if (tls_compile_depth() == 0 && user_enabled_fast_.load(std::memory_order_acquire)) {
            register_function(fn, InstrumentOptions{});
        }
        return 0;
    }
    if (ev == PyFunction_EVENT_MODIFY_CODE || ev == PyFunction_EVENT_MODIFY_DEFAULTS ||
        ev == PyFunction_EVENT_MODIFY_KWDEFAULTS) {
        global_invalidation_epoch_.fetch_add(1, std::memory_order_release);
        if (ev == PyFunction_EVENT_MODIFY_CODE) type_epoch_.fetch_add(1, std::memory_order_release);
        bool had_unit = false;
        bool was_explicit = false;
        std::vector<std::shared_ptr<CompiledPyUnit>> to_drop;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (auto it = funcs_.find(fn); it != funcs_.end()) {
                FuncBinding& b = *it->second;
                was_explicit = b.explicit_jit;
                if (CodeProfile* p = b.profile) {
                    if (p->slots[0].unit || p->slots[1].unit) {
                        had_unit = true;
                        type_epoch_.fetch_add(1, std::memory_order_release);
                    }
                    if (ev == PyFunction_EVENT_MODIFY_CODE) {
                        p->live_funcs.erase(fn);
                        b.profile = nullptr;
                        store_fn_vectorcall(fn, b.orig_vectorcall, abi::FUNC_VERSION_UNSET_VAL);
                        // Invalidate old profile slots so no PIC direct call can target stale code.
                        for (auto& s : p->slots) {
                            if (s.unit && !s.invalidated) {
                                s.unit->hot.valid_flag.store(0, std::memory_order_release);
                                s.invalidated = true;
                            }
                        }
                        apply_profile_funcs_locked(*p);
                    } else {
                        unsubscribe_profile_locked(*p);
                        for (auto& s : p->slots) { retire_slot_locked(s); s.attempted = false; s.invalidated = false; }
                        p->calls.store(0, std::memory_order_relaxed);
                        p->hint_strikes = 0;
                        p->watcher_recompiles = 0;
                        apply_profile_funcs_locked(*p);
                    }
                }
            }
            collect_reclaimable_locked(to_drop);
        }
        if (ev == PyFunction_EVENT_MODIFY_CODE && new_value && PyCode_Check(new_value)) {
            CodeProfile* new_prof = get_or_create_profile(reinterpret_cast<PyCodeObject*>(new_value), was_explicit);
            std::lock_guard<std::mutex> lk(mu_);
            if (auto it = funcs_.find(fn); it != funcs_.end() && new_prof) {
                it->second->profile = new_prof;
                new_prof->live_funcs.insert(fn);
                apply_binding_vectorcall_locked(*it->second);
            }
        }
        if (had_unit) record_tls_watcher_invalidation();
    }
    return 0;
}

} // namespace detail

WatcherGraph::WatcherGraph() : impl_(new detail::WatcherGraphImpl()) { g_impl_ptr = impl_; }

WatcherGraph& WatcherGraph::instance() noexcept {
    static auto* inst = new WatcherGraph();
    return *inst;
}

void WatcherGraph::install_cpython_watchers() noexcept {
    std::lock_guard<std::mutex> lk(impl_->mu_);
    if (impl_->code_extra_idx_ < 0) {
        impl_->code_extra_idx_ = PyUnstable_Eval_RequestCodeExtraIndex(&v16_free_code_extra);
        if (impl_->code_extra_idx_ < 0) PyErr_Clear();
    }
    if (impl_->dict_wid_ < 0) {
        impl_->dict_wid_ = PyDict_AddWatcher(&v16_on_dict_event);
        if (impl_->dict_wid_ < 0) PyErr_Clear();
    }
    if (impl_->type_wid_ < 0) {
        impl_->type_wid_ = PyType_AddWatcher(&v16_on_type_event);
        if (impl_->type_wid_ < 0) PyErr_Clear();
    }
    if (impl_->func_wid_ < 0) {
        impl_->func_wid_ = PyFunction_AddWatcher(&v16_on_func_event);
        if (impl_->func_wid_ < 0) PyErr_Clear();
    }
}

void WatcherGraph::enable(const EnableConfig& cfg) {
    std::vector<std::shared_ptr<CompiledPyUnit>> to_drop;
    {
        std::lock_guard<std::mutex> lk(impl_->mu_);
        const bool was_global = impl_->slot_active_locked(false);
        const bool hints_off = impl_->config_.type_hints && !cfg.type_hints;
        impl_->config_ = cfg;
        impl_->user_enabled_ = true;
        impl_->update_fast_flags_locked();
        if (hints_off) {
            for (auto& [co, pptr] : impl_->code_profiles_) {
                (void)co;
                auto& s = pptr->slots[0];
                if (s.unit && s.unit->used_type_hints) {
                    impl_->retire_slot_locked(s);
                    s.attempted = false;
                    s.invalidated = false;
                    pptr->calls.store(0, std::memory_order_relaxed);
                }
            }
        }
        if (was_global != impl_->slot_active_locked(false) || hints_off) impl_->reconcile_all_locked();
        impl_->collect_reclaimable_locked(to_drop);
    }
    impl_->scan_loaded_modules_and_frames();
}

void WatcherGraph::disable() noexcept {
    std::vector<std::shared_ptr<CompiledPyUnit>> to_drop;
    {
        std::lock_guard<std::mutex> lk(impl_->mu_);
        const bool was_global = impl_->slot_active_locked(false);
        impl_->user_enabled_ = false;
        impl_->update_fast_flags_locked();
        if (was_global != impl_->slot_active_locked(false)) impl_->reconcile_all_locked();
        impl_->collect_reclaimable_locked(to_drop);
    }
}

bool WatcherGraph::is_enabled() const noexcept {
    return impl_->derived_global_active_.load(std::memory_order_acquire);
}

void WatcherGraph::enter_disabled() noexcept {
    std::vector<std::shared_ptr<CompiledPyUnit>> to_drop;
    {
        std::lock_guard<std::mutex> lk(impl_->mu_);
        const bool was_zero = (impl_->disable_depth_ == 0);
        ++impl_->disable_depth_;
        impl_->update_fast_flags_locked();
        if (was_zero) impl_->reconcile_all_locked();
        impl_->collect_reclaimable_locked(to_drop);
    }
}

void WatcherGraph::exit_disabled() noexcept {
    std::vector<std::shared_ptr<CompiledPyUnit>> to_drop;
    {
        std::lock_guard<std::mutex> lk(impl_->mu_);
        if (impl_->disable_depth_ == 0) return;
        --impl_->disable_depth_;
        impl_->update_fast_flags_locked();
        if (impl_->disable_depth_ == 0) impl_->reconcile_all_locked();
        impl_->collect_reclaimable_locked(to_drop);
    }
}

void WatcherGraph::instrument_function(PyFunctionObject* fn, const InstrumentOptions& opts) {
    impl_->register_function(fn, opts);
}

RuntimeStatsSnapshot WatcherGraph::stats(bool reset) {
    RuntimeStatsSnapshot out{};
    std::vector<std::shared_ptr<CompiledPyUnit>> to_drop;
    const ThreadStatsTotals shards = read_sharded_stats_totals();
    const bool gil_now = runtime_gil_enabled();
    {
        std::lock_guard<std::mutex> lk(impl_->mu_);
        impl_->collect_reclaimable_locked(to_drop);

        out.user_enabled = impl_->user_enabled_;
        out.disable_depth = impl_->disable_depth_;
        out.enabled = impl_->slot_active_locked(false);
        out.warmup_threshold = impl_->config_.warmup;
        out.type_hints = impl_->config_.type_hints;
        out.parallel_loops = impl_->config_.parallel_loops;
        out.compiled_functions = impl_->compiled_count_.load(std::memory_order_relaxed);
        out.tracked_functions = impl_->funcs_.size();
        out.retired_units_pending = impl_->retired_units_.size();
        out.watched_dicts = impl_->watched_dicts_.size();
        out.watched_types = impl_->watched_types_.size();
        out.compile_fuel = impl_->compile_fuel_.load(std::memory_order_relaxed);
        out.max_code_bytes = impl_->max_code_bytes_.load(std::memory_order_relaxed);
        out.total_code_bytes = impl_->total_code_bytes_;
        out.allocator_mode = impl_->allocator_mode_;
        out.free_threaded = abi::IS_FREE_THREADED;
        out.gil_enabled = gil_now;

        for (const auto& [fn_ptr, bptr] : impl_->funcs_) {
            if (!bptr->profile) continue;
            const auto& u = bptr->profile->slots[bptr->explicit_jit ? 1 : 0].unit;
            if (u && u->is_valid() && u->vectorcall_entry != nullptr && load_fn_vectorcall(fn_ptr) == u->vectorcall_entry) {
                ++out.active_functions;
            }
        }

#if !defined(Py_GIL_DISABLED)
        uint64_t live_gil_calls = 0;
        for (const auto& [co, pptr] : impl_->code_profiles_) {
            (void)co;
            for (const auto& s : pptr->slots) if (s.unit) live_gil_calls += s.unit->hot.fast_calls_gil;
        }
        for (const auto& ru : impl_->retired_units_) if (ru.unit) live_gil_calls += ru.unit->hot.fast_calls_gil;
        const uint64_t total_native = live_gil_calls + impl_->dead_units_native_calls_ + shards.native_calls;
#else
        const uint64_t total_native = shards.native_calls;
#endif
        out.native_calls = (total_native >= impl_->reset_offset_native_calls_) ? (total_native - impl_->reset_offset_native_calls_) : 0;
        out.bailouts = (shards.bailouts >= impl_->reset_offset_bailouts_) ? (shards.bailouts - impl_->reset_offset_bailouts_) : 0;
        out.watcher_invalidations = (shards.watcher_invalidations >= impl_->reset_offset_invalidations_)
                                        ? (shards.watcher_invalidations - impl_->reset_offset_invalidations_) : 0;

        if (reset) {
            impl_->reset_offset_native_calls_ = total_native;
            impl_->reset_offset_bailouts_ = shards.bailouts;
            impl_->reset_offset_invalidations_ = shards.watcher_invalidations;
        }
    }
    if (reset) v16::substrate::reset_bailouts();
    return out;
}

std::vector<CompiledLogEntry> WatcherGraph::compiled_units() const {
    std::lock_guard<std::mutex> lk(impl_->mu_);
    return impl_->compiled_log_;
}

void WatcherGraph::set_compile_fuel(int64_t limit) noexcept { impl_->compile_fuel_.store(limit, std::memory_order_relaxed); }
void WatcherGraph::set_max_code_bytes(int64_t limit) noexcept { impl_->max_code_bytes_.store(limit, std::memory_order_relaxed); }
void WatcherGraph::set_allocator_mode(AllocatorMode mode) noexcept { std::lock_guard<std::mutex> lk(impl_->mu_); impl_->allocator_mode_ = mode; }
AllocatorMode WatcherGraph::allocator_mode() const noexcept { std::lock_guard<std::mutex> lk(impl_->mu_); return impl_->allocator_mode_; }
uint64_t WatcherGraph::type_watcher_epoch() const noexcept { return impl_->type_epoch_.load(std::memory_order_relaxed); }

void WatcherGraph::try_reclaim_retired() noexcept {
    std::vector<std::shared_ptr<CompiledPyUnit>> to_drop;
    { std::lock_guard<std::mutex> lk(impl_->mu_); impl_->collect_reclaimable_locked(to_drop); }
}

} // namespace v16
