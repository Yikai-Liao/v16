// SPDX-License-Identifier: MIT
#define PY_SSIZE_T_CLEAN

#include "watcher_graph_internal.hpp"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstring>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

#include <Python.h>

#include "substrate/diag_ledger.hpp"
#include "v16/abi_layout.hpp"
#include "v16/direct_dispatch.hpp"
#include "entry_stub_table.hpp"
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
    if (std::strcmp(name, "auto") == 0) {
        out_mode = AllocatorMode::Auto;
        return true;
    }
    if (std::strcmp(name, "stock") == 0) {
        out_mode = AllocatorMode::Stock;
        return true;
    }
    if (std::strcmp(name, "manual") == 0) {
        out_mode = AllocatorMode::Manual;
        return true;
    }
    return false;
}

namespace {

detail::WatcherGraphImpl* g_impl_ptr = nullptr;
thread_local uint32_t g_tls_watcher_depth = 0;

struct WatcherCallbackGuard {
    WatcherCallbackGuard() noexcept { ++g_tls_watcher_depth; }
    ~WatcherCallbackGuard() noexcept { --g_tls_watcher_depth; }
    WatcherCallbackGuard(const WatcherCallbackGuard&) = delete;
    WatcherCallbackGuard& operator=(const WatcherCallbackGuard&) = delete;
};

struct CodeExtraTag {
    PyCodeObject* code = nullptr;
};

struct ReclaimGuard {
    std::atomic<bool>& flag;
    bool acquired = false;

    explicit ReclaimGuard(std::atomic<bool>& f) noexcept
        : flag(f), acquired(!f.exchange(true, std::memory_order_acq_rel)) {}
    ~ReclaimGuard() noexcept {
        if (acquired) flag.store(false, std::memory_order_release);
    }
    ReclaimGuard(const ReclaimGuard&) = delete;
    ReclaimGuard& operator=(const ReclaimGuard&) = delete;
};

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

} // namespace

namespace detail {

static void invalidate_profile_locked(
    WatcherGraphImpl& impl, CodeProfile& p, PyObject* dead_dict, PyObject* dead_dict_key,
    PyTypeObject* dead_type, PyFunctionObject* dead_func, uint64_t poison_bit_mask,
    bool& any_inv) noexcept;
static void on_type_weakref_dead(WatcherGraphImpl& impl, PyObject* wr) noexcept;
static int handle_dict_event(
    WatcherGraphImpl& impl, PyDict_WatchEvent ev, PyObject* d, PyObject* key,
    PyObject* new_val) noexcept;
static int handle_type_event(WatcherGraphImpl& impl, PyTypeObject* tp) noexcept;
static int handle_func_event(
    WatcherGraphImpl& impl, PyFunction_WatchEvent ev, PyFunctionObject* fn,
    PyObject* new_value) noexcept;

} // namespace detail

namespace {

PyObject* py_on_type_weakref_dead(PyObject*, PyObject* wr) {
    if (g_impl_ptr) {
        detail::on_type_weakref_dead(*g_impl_ptr, wr);
    }
    Py_RETURN_NONE;
}

PyMethodDef TYPE_DEAD_CB_DEF = {
    "_v16_on_type_dead",
    &py_on_type_weakref_dead,
    METH_O,
    "Internal heap-type weakref cleanup callback",
};

extern "C" {

void v16_free_code_extra(void* p) {
    auto* tag = static_cast<CodeExtraTag*>(p);
    if (tag) {
        if (g_impl_ptr) g_impl_ptr->on_code_deallocated(tag->code);
        delete tag;
    }
}

int v16_on_dict_event(
    PyDict_WatchEvent ev, PyObject* d, PyObject* key, PyObject* new_val) {
    return g_impl_ptr ? detail::handle_dict_event(*g_impl_ptr, ev, d, key, new_val) : 0;
}

int v16_on_type_event(PyTypeObject* tp) {
    return g_impl_ptr ? detail::handle_type_event(*g_impl_ptr, tp) : 0;
}

int v16_on_func_event(PyFunction_WatchEvent ev, PyFunctionObject* fn, PyObject* new_val) {
    return g_impl_ptr ? detail::handle_func_event(*g_impl_ptr, ev, fn, new_val) : 0;
}

} // extern "C"

} // namespace

namespace detail {

WatcherGraphImpl* watcher_graph_impl_ptr() noexcept { return g_impl_ptr; }

bool WatcherGraphImpl::slot_active_locked(bool explicit_jit) const noexcept {
    return (disable_depth_ == 0u) && (explicit_jit || user_enabled_);
}

static bool is_our_vectorcall(vectorcallfunc vc) noexcept {
    if (!vc) return false;
    if (vc == &v16_warmup_trampoline || vc == &v16_invalidated_trampoline) return true;
    return EntryStubTable::instance().is_stub_address(vc);
}

size_t WatcherGraphImpl::unit_total_code_bytes(const CompiledPyUnit& u) const noexcept {
    return u.exec_handle.valid() ? u.exec_handle.code_bytes() : u.native_code_bytes;
}

static void update_fast_flags_locked(WatcherGraphImpl& impl) noexcept {
    impl.user_enabled_fast_.store(impl.user_enabled_, std::memory_order_release);
    impl.derived_global_active_.store(impl.slot_active_locked(false), std::memory_order_release);
}

void WatcherGraphImpl::sync_profile_valid_flags_locked(CodeProfile& p) noexcept {
    for (int idx = 0; idx < 2; ++idx) {
        if (p.slots[idx].unit) {
            const uint8_t v =
                (slot_active_locked(idx == 1) && !p.slots[idx].invalidated) ? 1u : 0u;
            p.slots[idx].unit->hot.valid_flag.store(v, std::memory_order_release);
        }
    }
}

void WatcherGraphImpl::apply_binding_vectorcall_locked(
    PyFunctionObject* fn, FuncBinding& b) noexcept {
    if (!fn || !b.orig_vectorcall || !b.profile) return;
    CodeProfile& p = *b.profile;
    const bool is_explicit = (b.explicit_jit != 0u);
    if (!p.can_jit || !slot_active_locked(is_explicit)) {
        if (b.stub_slot != ENTRY_STUB_INVALID) {
            EntryStubTable::instance().store_slot(
                b.stub_slot, nullptr, std::memory_order_seq_cst);
        }
        store_fn_vectorcall(fn, b.orig_vectorcall, abi::FUNC_VERSION_UNSET_VAL);
        return;
    }

    const UnitSlot& s = p.slots[is_explicit ? 1 : 0];
    if (s.unit && !s.invalidated && s.unit->self_native_fn != nullptr &&
        fn->func_code == s.unit->code_obj &&
        fn->func_globals == s.unit->compiled_globals &&
        fn->func_builtins == s.unit->compiled_builtins) {
        if (b.stub_slot == ENTRY_STUB_INVALID) {
            b.stub_slot = EntryStubTable::instance().alloc_slot();
        }
        if (b.stub_slot != ENTRY_STUB_INVALID) {
            s.unit->hot.valid_flag.store(1u, std::memory_order_release);
            EntryStubTable::instance().store_slot(
                b.stub_slot, s.unit.get(), std::memory_order_release);
            store_fn_vectorcall(
                fn, EntryStubTable::instance().stub_fn(b.stub_slot), abi::FUNC_VERSION_UNSET_VAL);
            return;
        }
    }

    if (b.stub_slot != ENTRY_STUB_INVALID) {
        EntryStubTable::instance().store_slot(b.stub_slot, nullptr, std::memory_order_seq_cst);
    }
    if (s.invalidated) {
        vectorcallfunc target =
            (p.watcher_recompiles <= 2u) ? &v16_invalidated_trampoline : b.orig_vectorcall;
        store_fn_vectorcall(fn, target, abi::FUNC_VERSION_UNSET_VAL);
        return;
    }
    store_fn_vectorcall(
        fn, s.attempted ? b.orig_vectorcall : &v16_warmup_trampoline, abi::FUNC_VERSION_UNSET_VAL);
}

void WatcherGraphImpl::apply_profile_funcs_locked(CodeProfile& p) noexcept {
    sync_profile_valid_flags_locked(p);
    p.live_funcs.for_each([&](PyFunctionObject* fn) {
        if (auto it = funcs_.find(fn); it != funcs_.end()) {
            apply_binding_vectorcall_locked(fn, it->second);
        }
    });
}

static void reconcile_all_locked(WatcherGraphImpl& impl) noexcept {
    for (auto [co, prof] : impl.code_profiles_) {
        (void)co;
        if (prof) impl.sync_profile_valid_flags_locked(*prof);
    }
    for (auto [fn, binding] : impl.funcs_) {
        impl.apply_binding_vectorcall_locked(fn, binding);
    }
}

void WatcherGraphImpl::unsubscribe_profile_locked(CodeProfile& p) noexcept {
    for (const auto& sub : p.subscribed_dict_keys) {
        if (auto dit = dict_buckets_.find(sub.dict); dit != dict_buckets_.end()) {
            DictWatchBucket& bucket = dit->second;
            if (!sub.interned_key) {
                bucket.wildcard_subs.erase(&p);
            } else if (auto kit = bucket.key_parts.find(sub.interned_key);
                       kit != bucket.key_parts.end()) {
                BindingPartition& part = kit->second;
                part.subs.erase(&p);
                if (part.state == WatchpointState::Watched && part.subs.empty()) {
                    part.state = WatchpointState::Clear;
                    part.expected_val = nullptr;
                }
            }
        }
    }
    p.subscribed_dict_keys.clear();

    p.subscribed_types.for_each([&](PyTypeObject* tp) {
        if (auto tit = type_buckets_.find(tp); tit != type_buckets_.end()) {
            tit->second.subs.erase(&p);
            if (tit->second.state == WatchpointState::Watched && tit->second.subs.empty()) {
                tit->second.state = WatchpointState::Clear;
            }
        }
    });
    p.subscribed_types.clear();

    p.subscribed_funcs.for_each([&](PyFunctionObject* dep_fn) {
        if (auto fit = func_subscribers_.find(dep_fn); fit != func_subscribers_.end()) {
            fit->second.erase(&p);
            if (fit->second.empty()) {
                func_subscribers_.erase(fit);
            }
        }
    });
    p.subscribed_funcs.clear();
}

void WatcherGraphImpl::add_func_dependency_locked(
    CodeProfile& p, PyFunctionObject* dep_fn) noexcept {
    if (!dep_fn) return;
    if (func_subscribers_[dep_fn].insert(&p)) {
        p.subscribed_funcs.insert(dep_fn);
    }
}

void WatcherGraphImpl::retire_slot_locked(CodeProfile& p, int slot_idx) noexcept {
    UnitSlot& s = p.slots[slot_idx];
    if (!s.unit) return;
    CompiledPyUnit* old_raw = s.unit.get();
    old_raw->hot.valid_flag.store(0u, std::memory_order_release);

    // Clear every EntrySlotData referencing `old_raw` with `seq_cst` BEFORE stamping retire epoch!
    p.live_funcs.for_each([&](PyFunctionObject* lf) {
        if (auto fit = funcs_.find(lf); fit != funcs_.end()) {
            const uint32_t sid = fit->second.stub_slot;
            if (sid != ENTRY_STUB_INVALID &&
                EntryStubTable::instance().load_slot(sid) == old_raw) {
                EntryStubTable::instance().store_slot(sid, nullptr, std::memory_order_seq_cst);
            }
        }
    });

    const uint64_t retire_ep = stamp_retire_epoch();
    size_t unit_bytes = 0;
    if (auto bit = active_unit_bytes_.find(old_raw); bit != active_unit_bytes_.end()) {
        unit_bytes = bit->second;
    } else {
        unit_bytes = unit_total_code_bytes(*old_raw);
    }
    retired_units_.push_back(RetiredUnit{retire_ep, unit_bytes, std::move(s.unit)});
    retired_units_count_.store(retired_units_.size(), std::memory_order_relaxed);
    retired_code_bytes_.fetch_add(unit_bytes, std::memory_order_relaxed);
}

void WatcherGraphImpl::queue_stub_slot_retire_locked(uint32_t slot_id) noexcept {
    if (slot_id == ENTRY_STUB_INVALID) return;
    EntryStubTable::instance().store_slot(slot_id, nullptr, std::memory_order_seq_cst);
    const uint64_t retire_ep = stamp_retire_epoch();
    try {
        retired_stub_slots_.push_back(RetiredStubSlot{retire_ep, slot_id});
        retired_slots_count_.store(retired_stub_slots_.size(), std::memory_order_relaxed);
    } catch (...) {
        // Leave slot cleared on OOM; safe leak of one 64 B slot ID.
    }
}

void WatcherGraphImpl::maybe_reclaim_retired_unlocked(bool force) noexcept {
    // Never reclaim inside CPython watcher / dealloc / GC callbacks.
    if (g_tls_watcher_depth > 0u) return;

    const size_t n_units = retired_units_count_.load(std::memory_order_relaxed);
    const size_t n_slots = retired_slots_count_.load(std::memory_order_relaxed);
    const size_t r_bytes = retired_code_bytes_.load(std::memory_order_relaxed);
    if (n_units == 0u && n_slots == 0u) return;
    if (!force && n_units < RECLAIM_BATCH_UNITS && r_bytes < RECLAIM_BATCH_BYTES &&
        n_slots < RECLAIM_BATCH_SLOTS) {
        return;
    }

    ReclaimGuard guard(reclaim_in_progress_);
    if (!guard.acquired) return;

    // Zero-STW Batch EBR: advance epoch -> global membarrier (or seq_cst fence) -> wait-free scan.
    const uint64_t pre_barrier_ep = take_pre_barrier_epoch();
    ebr_global_barrier();
    const uint64_t min_ep = min_active_qsbr_epoch();

    std::vector<std::shared_ptr<CompiledPyUnit>> to_drop;
    std::vector<uint32_t> slots_to_recycle;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!retired_units_.empty()) {
            size_t keep = 0u;
            size_t dropped_bytes = 0u;
            for (size_t i = 0; i < retired_units_.size(); ++i) {
                auto& ru = retired_units_[i];
                if (ru.retire_epoch < min_ep && ru.retire_epoch <= pre_barrier_ep) {
                    if (ru.unit) {
                        const CompiledPyUnit* raw = ru.unit.get();
                        if (auto bit = active_unit_bytes_.find(raw);
                            bit != active_unit_bytes_.end()) {
                            total_code_bytes_ = (total_code_bytes_ >= bit->second)
                                                    ? (total_code_bytes_ - bit->second)
                                                    : 0u;
                            active_unit_bytes_.erase(bit);
                        }
                        to_drop.push_back(std::move(ru.unit));
                    }
                    dropped_bytes += ru.code_bytes;
                } else {
                    if (keep != i) retired_units_[keep] = std::move(ru);
                    ++keep;
                }
            }
            retired_units_.resize(keep);
            retired_units_count_.store(retired_units_.size(), std::memory_order_relaxed);
            size_t rem_bytes = 0u;
            for (const auto& ru : retired_units_) rem_bytes += ru.code_bytes;
            (void)dropped_bytes;
            retired_code_bytes_.store(rem_bytes, std::memory_order_relaxed);
        }

        if (!retired_stub_slots_.empty()) {
            size_t keep = 0u;
            for (size_t i = 0; i < retired_stub_slots_.size(); ++i) {
                const auto& rs = retired_stub_slots_[i];
                if (rs.retire_epoch < min_ep && rs.retire_epoch <= pre_barrier_ep) {
                    slots_to_recycle.push_back(rs.slot_id);
                } else {
                    if (keep != i) retired_stub_slots_[keep] = rs;
                    ++keep;
                }
            }
            retired_stub_slots_.resize(keep);
            retired_slots_count_.store(retired_stub_slots_.size(), std::memory_order_relaxed);
        }
    }

    for (uint32_t sid : slots_to_recycle) {
        EntryStubTable::instance().recycle_slot(sid);
    }

    if (!to_drop.empty()) {
        // Protect caller Python exception state while `~CompiledPyUnit()` runs `Py_XDECREF`.
        PyObject* saved_exc = PyErr_GetRaisedException();
        to_drop.clear();
        PyErr_SetRaisedException(saved_exc);
    }
}

void WatcherGraphImpl::register_pending_watch_locked(PendingCompileWatch* tx) noexcept {
    if (!tx) return;
    tx->prev = nullptr;
    tx->next = active_compiles_;
    if (active_compiles_) active_compiles_->prev = tx;
    active_compiles_ = tx;
}

void WatcherGraphImpl::unregister_pending_watch_locked(PendingCompileWatch* tx) noexcept {
    if (!tx) return;
    if (tx->prev) tx->prev->next = tx->next;
    else if (active_compiles_ == tx) active_compiles_ = tx->next;
    if (tx->next) tx->next->prev = tx->prev;
    tx->prev = nullptr;
    tx->next = nullptr;
}

static bool ensure_dict_watched(WatcherGraphImpl& impl, PyObject* d) noexcept {
    if (!d || !PyDict_CheckExact(d) || impl.dict_wid_ < 0) return false;
    {
        std::lock_guard<std::mutex> lk(impl.mu_);
        if (impl.watched_dicts_.contains(d)) return true;
    }
    if (PyDict_Watch(impl.dict_wid_, d) == 0) {
        std::lock_guard<std::mutex> lk(impl.mu_);
        impl.watched_dicts_.insert(d);
        return true;
    }
    PyErr_Clear();
    return false;
}

static bool ensure_type_watched(WatcherGraphImpl& impl, PyTypeObject* tp) noexcept {
    if (!tp || !(tp->tp_flags & Py_TPFLAGS_HEAPTYPE) || impl.type_wid_ < 0 || !impl.type_dead_cb_) {
        return false;
    }
    // Bug #1 fix: always assign a non-zero `tp_version_tag` BEFORE checking `watched_types_`
    // so both fresh classes and re-mutated watched classes always notify type watchers!
    if (PyUnstable_Type_AssignVersionTag(tp) == 0 || tp->tp_version_tag == 0u) {
        return false;
    }
    {
        std::lock_guard<std::mutex> lk(impl.mu_);
        if (impl.watched_types_.contains(tp)) return true;
    }

    // Bug #2 fix: install weakref cleanup BEFORE watching; fail-closed if metaclass forbids weakrefs!
    PyObject* wr = PyWeakref_NewRef(reinterpret_cast<PyObject*>(tp), impl.type_dead_cb_);
    if (!wr) {
        PyErr_Clear();
        return false;
    }

    if (PyType_Watch(impl.type_wid_, reinterpret_cast<PyObject*>(tp)) != 0) {
        PyErr_Clear();
        Py_DECREF(wr);
        return false;
    }

    bool duplicate = false;
    {
        std::lock_guard<std::mutex> lk(impl.mu_);
        if (impl.watched_types_.contains(tp)) {
            duplicate = true;
        } else {
            impl.watched_types_.emplace(tp, wr);
            impl.weakref_to_type_.emplace(wr, tp);
        }
    }
    if (duplicate) {
        Py_DECREF(wr);
    }
    return true;
}

static void ensure_code_destroy_hook(const WatcherGraphImpl& impl, PyCodeObject* co) noexcept {
    if (!co || impl.code_extra_idx_ < 0) return;
    void* raw = nullptr;
    if (PyUnstable_Code_GetExtra(reinterpret_cast<PyObject*>(co), impl.code_extra_idx_, &raw) < 0) {
        PyErr_Clear();
        return;
    }
    if (!raw) {
        auto* tag = new CodeExtraTag{co};
        if (PyUnstable_Code_SetExtra(reinterpret_cast<PyObject*>(co), impl.code_extra_idx_, tag) <
            0) {
            PyErr_Clear();
            delete tag;
        }
    }
}

void WatcherGraphImpl::on_code_deallocated(PyCodeObject* co) noexcept {
    WatcherCallbackGuard wg;
    if (!co) return;
    std::lock_guard<std::mutex> lk(mu_);
    if (auto it = code_profiles_.find(co); it != code_profiles_.end()) {
        CodeProfile* p = it->second;
        if (p) {
            unsubscribe_profile_locked(*p);
            retire_slot_locked(*p, 0);
            retire_slot_locked(*p, 1);
            p->live_funcs.for_each([&](PyFunctionObject* fn) {
                if (auto fit = funcs_.find(fn); fit != funcs_.end()) {
                    fit->second.profile = nullptr;
                }
            });
            profile_pool_.destroy(p);
        }
        code_profiles_.erase(it);
    }
}

static void on_type_weakref_dead(WatcherGraphImpl& impl, PyObject* wr) noexcept {
    WatcherCallbackGuard wg;
    if (!wr) return;
    PyObject* wr_to_decref = nullptr;
    bool any_inv = false;
    {
        std::lock_guard<std::mutex> lk(impl.mu_);
        auto wit = impl.weakref_to_type_.find(wr);
        if (wit == impl.weakref_to_type_.end()) return;
        PyTypeObject* dead_tp = wit->second;
        impl.weakref_to_type_.erase(wit);

        if (auto wtit = impl.watched_types_.find(dead_tp); wtit != impl.watched_types_.end()) {
            wr_to_decref = wtit->second;
            impl.watched_types_.erase(wtit);
        }

        for (PendingCompileWatch* tx = impl.active_compiles_; tx != nullptr; tx = tx->next) {
            if (tx->watched_types.contains(dead_tp)) {
                tx->dirty.store(true, std::memory_order_release);
            }
        }

        if (auto tit = impl.type_buckets_.find(dead_tp); tit != impl.type_buckets_.end()) {
            const uint64_t pmask =
                1ULL << ((reinterpret_cast<uintptr_t>(dead_tp) >> 4u) & 63u);
            tit->second.subs.for_each([&](CodeProfile* p) {
                invalidate_profile_locked(
                    impl, *p, nullptr, nullptr, dead_tp, nullptr, pmask, any_inv);
            });
            impl.type_buckets_.erase(tit);
        }
    }
    if (wr_to_decref) {
        PyObject* saved_exc = PyErr_GetRaisedException();
        Py_DECREF(wr_to_decref);
        PyErr_SetRaisedException(saved_exc);
    }
    if (any_inv) {
        impl.type_epoch_.fetch_add(1u, std::memory_order_release);
        record_tls_watcher_invalidation();
    }
}

static CodeProfile* get_or_create_profile(
    WatcherGraphImpl& impl, PyCodeObject* co, bool explicit_jit) {
    {
        std::lock_guard<std::mutex> lk(impl.mu_);
        if (auto it = impl.code_profiles_.find(co); it != impl.code_profiles_.end()) {
            return it->second;
        }
    }
    bool has_loop = false;
    const bool ok = is_code_jit_eligible(co, has_loop, explicit_jit);
    bool is_stdlib = false;
    if (ok && co->co_filename && PyUnicode_Check(co->co_filename)) {
        if (const char* fnm = PyUnicode_AsUTF8(co->co_filename)) {
            is_stdlib = (std::strstr(fnm, "/lib/python3.") != nullptr);
        } else {
            PyErr_Clear();
        }
    }
    ensure_code_destroy_hook(impl, co);
    std::lock_guard<std::mutex> lk(impl.mu_);
    if (auto it = impl.code_profiles_.find(co); it != impl.code_profiles_.end()) return it->second;
    CodeProfile* prof = impl.profile_pool_.emplace();
    prof->code = co;
    prof->can_jit = ok;
    prof->has_loop = has_loop;
    prof->is_stdlib = is_stdlib;
    impl.code_profiles_.emplace(co, prof);
    return prof;
}

void WatcherGraphImpl::register_function(PyFunctionObject* fn, const InstrumentOptions& opts) {
    if (!fn || !fn->func_code || !PyCode_Check(fn->func_code)) return;
    if (!opts.explicit_jit && fn->func_module && PyUnicode_Check(fn->func_module)) {
        const char* mn = PyUnicode_AsUTF8(fn->func_module);
        if (mn && (std::strcmp(mn, "v16") == 0 || std::strncmp(mn, "v16.", 4) == 0)) return;
        if (!mn) PyErr_Clear();
    }
    auto* co = reinterpret_cast<PyCodeObject*>(fn->func_code);
    CodeProfile* prof = get_or_create_profile(*this, co, opts.explicit_jit);
    if (!prof || !prof->can_jit) return;

    {
        std::lock_guard<std::mutex> lk(mu_);
        auto [it, inserted] = funcs_.try_emplace(fn);
        FuncBinding& b = it->second;
        if (inserted) {
            b.profile = prof;
        } else if (b.profile != prof) {
            if (b.profile) b.profile->live_funcs.erase(fn);
            b.profile = prof;
        }
        prof->live_funcs.insert(fn);

        if (!b.orig_vectorcall) {
            vectorcallfunc cur_vc = load_fn_vectorcall(fn);
            if (!is_our_vectorcall(cur_vc)) {
                b.orig_vectorcall = cur_vc;
                b.orig_func_version = fn->func_version;
            }
        }
        if (!b.orig_vectorcall) return;

        bool retired_slot = false;
        if (opts.explicit_jit) {
            b.explicit_jit = 1u;
            if (opts.warmup >= 0) {
                b.warmup_override = static_cast<int32_t>(
                    std::min<int64_t>(opts.warmup, static_cast<int64_t>(INT32_MAX)));
            }
            if (opts.type_hints >= 0) {
                b.type_hints_override = opts.type_hints;
                if (opts.type_hints == 0 && prof->slots[1].unit &&
                    prof->slots[1].unit->used_type_hints) {
                    retire_slot_locked(*prof, 1);
                    prof->slots[1].attempted = false;
                    prof->slots[1].invalidated = false;
                    retired_slot = true;
                }
            }
            if (!prof->slots[1].unit || !prof->slots[1].unit->exec_handle.valid()) {
                prof->slots[1].attempted = false;
                prof->slots[1].invalidated = false;
            }
        }
        if (retired_slot) {
            // Sibling-closure UAF fix: update ALL live closures sharing `prof`!
            apply_profile_funcs_locked(*prof);
        } else {
            apply_binding_vectorcall_locked(fn, b);
        }
    }
    maybe_reclaim_retired_unlocked(false);
}

static void scan_dict_functions(WatcherGraphImpl& impl, PyObject* d, int depth) {
    if (!d || !PyDict_Check(d) || depth > 1) return;
    std::vector<PyObject*> funcs_to_reg;
    std::vector<PyObject*> dicts_to_scan;
    Py_BEGIN_CRITICAL_SECTION(d);
    Py_ssize_t pos = 0;
    PyObject* k = nullptr;
    PyObject* v = nullptr;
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
        impl.register_function(reinterpret_cast<PyFunctionObject*>(fn_obj), InstrumentOptions{});
        Py_DECREF(fn_obj);
    }
    for (PyObject* td : dicts_to_scan) {
        scan_dict_functions(impl, td, 1);
        Py_DECREF(td);
    }
}

static void scan_loaded_modules_and_frames(WatcherGraphImpl& impl) {
    if (PyObject* mods = PyImport_GetModuleDict()) {
        std::vector<PyObject*> mod_dicts;
        Py_BEGIN_CRITICAL_SECTION(mods);
        Py_ssize_t pos = 0;
        PyObject* mk = nullptr;
        PyObject* mv = nullptr;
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
            scan_dict_functions(impl, md, 0);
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
                        impl.register_function(
                            reinterpret_cast<PyFunctionObject*>(it), InstrumentOptions{});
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

static void invalidate_profile_locked(
    WatcherGraphImpl& impl, CodeProfile& p, PyObject* dead_dict, PyObject* dead_dict_key,
    PyTypeObject* dead_type, PyFunctionObject* dead_func, uint64_t poison_bit_mask,
    bool& any_inv) noexcept {
    if (poison_bit_mask != 0u) {
        p.poisoned_mask.fetch_or(poison_bit_mask, std::memory_order_release);
    }
    if (dead_dict) {
        auto& sd = p.subscribed_dict_keys;
        sd.erase(
            std::remove_if(
                sd.begin(), sd.end(),
                [dead_dict, dead_dict_key](const ProfileDictSub& s) {
                    return s.dict == dead_dict &&
                           (dead_dict_key == nullptr || s.interned_key == dead_dict_key);
                }),
            sd.end());
    }
    if (dead_type) {
        p.subscribed_types.erase(dead_type);
    }
    if (dead_func) {
        p.subscribed_funcs.erase(dead_func);
    }
    bool changed = false;
    for (auto& s : p.slots) {
        if (s.unit && !s.invalidated) {
            s.unit->hot.valid_flag.store(0u, std::memory_order_release);
            s.invalidated = true;
            changed = true;
        }
    }
    if (changed) {
        any_inv = true;
        impl.apply_profile_funcs_locked(p);
    }
}

static int handle_dict_event(
    WatcherGraphImpl& impl, PyDict_WatchEvent ev, PyObject* d, PyObject* key,
    PyObject* new_val) noexcept {
    WatcherCallbackGuard wg;
    if (ev == PyDict_EVENT_CLONED) return 0;
    const bool is_dealloc = (ev == PyDict_EVENT_DEALLOCATED);
    const bool is_clear = (ev == PyDict_EVENT_CLEARED);

    bool any_inv = false;
    std::vector<PyObject*> keys_to_decref;
    {
        std::lock_guard<std::mutex> lk(impl.mu_);

        // Step 3 of Watch-Before-Read: mark any concurrent compile watching `d` dirty.
        for (PendingCompileWatch* tx = impl.active_compiles_; tx != nullptr; tx = tx->next) {
            if (tx->watched_dicts.contains(d)) {
                tx->dirty.store(true, std::memory_order_release);
            }
        }

        if (is_dealloc) impl.watched_dicts_.erase(d);
        auto dit = impl.dict_buckets_.find(d);
        if (dit == impl.dict_buckets_.end()) return 0;

        DictWatchBucket& bucket = dit->second;
        if (is_dealloc || is_clear) {
            // Zero-copy in-place iteration BEFORE erasing on DEALLOCATED/CLEARED; prune
            // `{d, *}` from `p.subscribed_dict_keys` so no dangling `{d, key}` survives clear!
            bucket.wildcard_subs.for_each([&](CodeProfile* p) {
                invalidate_profile_locked(impl, *p, d, nullptr, nullptr, nullptr, 0u, any_inv);
            });
            bucket.key_parts.for_each([&](PyObject* const&, BindingPartition& part) {
                if (!is_dealloc) {
                    part.state = WatchpointState::Invalidated;
                    part.expected_val = nullptr;
                }
                const uint64_t pmask =
                    1ULL << ((reinterpret_cast<uintptr_t>(part.interned_key) >> 4u) & 63u);
                part.subs.for_each([&](CodeProfile* p) {
                    invalidate_profile_locked(
                        impl, *p, d, nullptr, nullptr, nullptr, pmask, any_inv);
                });
                part.subs.clear();
                if (is_dealloc && part.interned_key) {
                    keys_to_decref.push_back(part.interned_key);
                    part.interned_key = nullptr;
                }
            });
            bucket.wildcard_subs.clear();
            if (is_dealloc) {
                impl.dict_buckets_.erase(dit);
            }
        } else {
            // Wildcard whole-dict subscribers always fire on any mutation.
            if (!bucket.wildcard_subs.empty()) {
                bucket.wildcard_subs.for_each([&](CodeProfile* p) {
                    invalidate_profile_locked(
                        impl, *p, nullptr, nullptr, nullptr, nullptr, 0u, any_inv);
                });
            }

            if (!key || !PyUnicode_CheckExact(key)) {
                // Fail closed for `str` subclasses (`StrEnum`, `MyStr`) or custom-`__eq__` keys:
                // invalidate every `(d, key)` partition so no shadowed string key is missed.
                bucket.key_parts.for_each([&](PyObject* const&, BindingPartition& part) {
                    part.state = WatchpointState::Invalidated;
                    part.expected_val = nullptr;
                    const uint64_t pmask =
                        1ULL << ((reinterpret_cast<uintptr_t>(part.interned_key) >> 4u) & 63u);
                    part.subs.for_each([&](CodeProfile* p) {
                        invalidate_profile_locked(
                            impl, *p, d, part.interned_key, nullptr, nullptr, pmask, any_inv);
                    });
                    part.subs.clear();
                });
            } else {
                // Julia 1.12 `(dict, key)` BindingPartition lookup (O(1) interned ptr + non-interned fallback).
                BindingPartition* part = nullptr;
                if (auto kit = bucket.key_parts.find(key); kit != bucket.key_parts.end()) {
                    part = &kit->second;
                } else if (!PyUnicode_CHECK_INTERNED(key)) {
                    bucket.key_parts.for_each([&](PyObject* const&, BindingPartition& cand) {
                        if (!part && cand.interned_key &&
                            PyUnicode_Compare(cand.interned_key, key) == 0) {
                            part = &cand;
                        }
                    });
                }

                if (part) {
                    const bool is_identity_noop =
                        (ev == PyDict_EVENT_MODIFIED || ev == PyDict_EVENT_ADDED) &&
                        new_val != nullptr && part->expected_val != nullptr &&
                        new_val == part->expected_val;
                    if (!is_identity_noop) {
                        part->state = WatchpointState::Invalidated;
                        part->expected_val = nullptr;
                        const uint64_t pmask =
                            1ULL << ((reinterpret_cast<uintptr_t>(part->interned_key) >> 4u) & 63u);
                        part->subs.for_each([&](CodeProfile* p) {
                            invalidate_profile_locked(
                                impl, *p, d, part->interned_key, nullptr, nullptr, pmask, any_inv);
                        });
                        part->subs.clear();
                    }
                }
            }
        }
    }

    if (!keys_to_decref.empty()) {
        PyObject* saved_exc = PyErr_GetRaisedException();
        for (PyObject* k : keys_to_decref) Py_DECREF(k);
        PyErr_SetRaisedException(saved_exc);
    }
    if (any_inv) record_tls_watcher_invalidation();
    return 0;
}

static int handle_type_event(WatcherGraphImpl& impl, PyTypeObject* tp) noexcept {
    WatcherCallbackGuard wg;
    impl.type_epoch_.fetch_add(1u, std::memory_order_release);
    bool any_inv = false;
    {
        std::lock_guard<std::mutex> lk(impl.mu_);
        for (PendingCompileWatch* tx = impl.active_compiles_; tx != nullptr; tx = tx->next) {
            if (tx->watched_types.contains(tp)) {
                tx->dirty.store(true, std::memory_order_release);
            }
        }
        auto it = impl.type_buckets_.find(tp);
        if (it == impl.type_buckets_.end()) return 0;
        it->second.state = WatchpointState::Invalidated;
        const uint64_t pmask = 1ULL << ((reinterpret_cast<uintptr_t>(tp) >> 4u) & 63u);
        it->second.subs.for_each([&](CodeProfile* p) {
            invalidate_profile_locked(impl, *p, nullptr, nullptr, nullptr, nullptr, pmask, any_inv);
        });
    }
    if (any_inv) record_tls_watcher_invalidation();
    return 0;
}

static int handle_func_event(
    WatcherGraphImpl& impl, PyFunction_WatchEvent ev, PyFunctionObject* fn,
    PyObject* new_value) noexcept {
    WatcherCallbackGuard wg;
    if (ev == PyFunction_EVENT_DESTROY) {
        bool any_sub_inv = false;
        {
            std::lock_guard<std::mutex> lk(impl.mu_);
            for (PendingCompileWatch* tx = impl.active_compiles_; tx != nullptr; tx = tx->next) {
                if (tx->watched_funcs.contains(fn)) {
                    tx->dirty.store(true, std::memory_order_release);
                }
            }
            if (auto it = impl.funcs_.find(fn); it != impl.funcs_.end()) {
                const uint32_t sid = it->second.stub_slot;
                if (it->second.profile) it->second.profile->live_funcs.erase(fn);
                impl.funcs_.erase(it);
                if (sid != ENTRY_STUB_INVALID) {
                    impl.queue_stub_slot_retire_locked(sid);
                }
            }
            if (auto sit = impl.func_subscribers_.find(fn); sit != impl.func_subscribers_.end()) {
                const uint64_t pmask = 1ULL << ((reinterpret_cast<uintptr_t>(fn) >> 4u) & 63u);
                sit->second.for_each([&](CodeProfile* sub) {
                    invalidate_profile_locked(
                        impl, *sub, nullptr, nullptr, nullptr, fn, pmask, any_sub_inv);
                });
                impl.func_subscribers_.erase(sit);
            }
        }
        if (any_sub_inv) record_tls_watcher_invalidation();
        return 0;
    }
    if (ev == PyFunction_EVENT_CREATE) {
        if (tls_compile_depth() == 0u && impl.user_enabled_fast_.load(std::memory_order_acquire)) {
            impl.register_function(fn, InstrumentOptions{});
        }
        return 0;
    }
    const bool is_modify =
        ev == PyFunction_EVENT_MODIFY_CODE || ev == PyFunction_EVENT_MODIFY_DEFAULTS ||
        ev == PyFunction_EVENT_MODIFY_KWDEFAULTS;
    if (is_modify) {
        if (ev == PyFunction_EVENT_MODIFY_CODE) {
            impl.type_epoch_.fetch_add(1u, std::memory_order_release);
        }
        bool had_unit = false;
        bool was_explicit = false;
        {
            std::lock_guard<std::mutex> lk(impl.mu_);
            for (PendingCompileWatch* tx = impl.active_compiles_; tx != nullptr; tx = tx->next) {
                tx->dirty.store(true, std::memory_order_release);
            }
            if (auto it = impl.funcs_.find(fn); it != impl.funcs_.end()) {
                FuncBinding& b = it->second;
                was_explicit = (b.explicit_jit != 0u);
                if (CodeProfile* p = b.profile) {
                    if (p->slots[0].unit || p->slots[1].unit) {
                        had_unit = true;
                        impl.type_epoch_.fetch_add(1u, std::memory_order_release);
                    }
                    if (ev == PyFunction_EVENT_MODIFY_CODE) {
                        p->live_funcs.erase(fn);
                        b.profile = nullptr;
                        if (b.stub_slot != ENTRY_STUB_INVALID) {
                            EntryStubTable::instance().store_slot(
                                b.stub_slot, nullptr, std::memory_order_seq_cst);
                        }
                        store_fn_vectorcall(fn, b.orig_vectorcall, abi::FUNC_VERSION_UNSET_VAL);
                        for (auto& s : p->slots) {
                            if (s.unit && !s.invalidated) {
                                s.unit->hot.valid_flag.store(0u, std::memory_order_release);
                                s.invalidated = true;
                            }
                        }
                        impl.apply_profile_funcs_locked(*p);
                    } else {
                        impl.unsubscribe_profile_locked(*p);
                        for (int idx = 0; idx < 2; ++idx) {
                            impl.retire_slot_locked(*p, idx);
                            p->slots[idx].attempted = false;
                            p->slots[idx].invalidated = false;
                        }
                        p->calls.store(0u, std::memory_order_relaxed);
                        p->trusted_hint_mask = ~0ULL;
                        std::memset(p->param_hint_strikes, 0, sizeof(p->param_hint_strikes));
                        p->fallback_hint_strikes = 0u;
                        p->poly_recompiles = 0u;
                        p->watcher_recompiles = 0u;
                        impl.apply_profile_funcs_locked(*p);
                    }
                }
            }
            // F-05: invalidate every caller CodeProfile that inlined or depended on `fn`.
            if (auto sit = impl.func_subscribers_.find(fn); sit != impl.func_subscribers_.end()) {
                const uint64_t pmask = 1ULL << ((reinterpret_cast<uintptr_t>(fn) >> 4u) & 63u);
                sit->second.for_each([&](CodeProfile* sub) {
                    invalidate_profile_locked(
                        impl, *sub, nullptr, nullptr, nullptr, fn, pmask, had_unit);
                });
                impl.func_subscribers_.erase(sit);
            }
        }
        if (ev == PyFunction_EVENT_MODIFY_CODE && new_value && PyCode_Check(new_value)) {
            CodeProfile* new_prof = get_or_create_profile(
                impl, reinterpret_cast<PyCodeObject*>(new_value), was_explicit);
            std::lock_guard<std::mutex> lk(impl.mu_);
            if (auto it = impl.funcs_.find(fn); it != impl.funcs_.end() && new_prof) {
                it->second.profile = new_prof;
                new_prof->live_funcs.insert(fn);
                impl.apply_binding_vectorcall_locked(fn, it->second);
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
    if (!impl_->type_dead_cb_) {
        impl_->type_dead_cb_ = PyCFunction_New(&TYPE_DEAD_CB_DEF, nullptr);
        if (!impl_->type_dead_cb_) PyErr_Clear();
    }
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
    {
        std::lock_guard<std::mutex> lk(impl_->mu_);
        const bool was_global = impl_->slot_active_locked(false);
        const bool hints_off = impl_->config_.type_hints && !cfg.type_hints;
        impl_->config_ = cfg;
        impl_->user_enabled_ = true;
        detail::update_fast_flags_locked(*impl_);
        if (hints_off) {
            for (auto [co, prof] : impl_->code_profiles_) {
                (void)co;
                if (!prof) continue;
                auto& s = prof->slots[0];
                if (s.unit && s.unit->used_type_hints) {
                    impl_->retire_slot_locked(*prof, 0);
                    s.attempted = false;
                    s.invalidated = false;
                    prof->calls.store(0u, std::memory_order_relaxed);
                }
            }
        }
        if (was_global != impl_->slot_active_locked(false) || hints_off) {
            detail::reconcile_all_locked(*impl_);
        }
    }
    impl_->maybe_reclaim_retired_unlocked(false);
    detail::scan_loaded_modules_and_frames(*impl_);
}

void WatcherGraph::disable() noexcept {
    {
        std::lock_guard<std::mutex> lk(impl_->mu_);
        const bool was_global = impl_->slot_active_locked(false);
        impl_->user_enabled_ = false;
        detail::update_fast_flags_locked(*impl_);
        if (was_global != impl_->slot_active_locked(false)) detail::reconcile_all_locked(*impl_);
    }
    impl_->maybe_reclaim_retired_unlocked(true);
}

bool WatcherGraph::is_enabled() const noexcept {
    return impl_->derived_global_active_.load(std::memory_order_acquire);
}

void WatcherGraph::enter_disabled() noexcept {
    {
        std::lock_guard<std::mutex> lk(impl_->mu_);
        const bool was_zero = (impl_->disable_depth_ == 0u);
        ++impl_->disable_depth_;
        detail::update_fast_flags_locked(*impl_);
        if (was_zero) detail::reconcile_all_locked(*impl_);
    }
    impl_->maybe_reclaim_retired_unlocked(false);
}

void WatcherGraph::exit_disabled() noexcept {
    {
        std::lock_guard<std::mutex> lk(impl_->mu_);
        if (impl_->disable_depth_ == 0u) return;
        --impl_->disable_depth_;
        detail::update_fast_flags_locked(*impl_);
        if (impl_->disable_depth_ == 0u) detail::reconcile_all_locked(*impl_);
    }
    impl_->maybe_reclaim_retired_unlocked(false);
}

void WatcherGraph::instrument_function(PyFunctionObject* fn, const InstrumentOptions& opts) {
    impl_->register_function(fn, opts);
}

RuntimeStatsSnapshot WatcherGraph::stats(bool reset) {
    impl_->maybe_reclaim_retired_unlocked(true);

    RuntimeStatsSnapshot out{};
    const ThreadStatsTotals shards = read_sharded_stats_totals();
    const bool gil_now = runtime_gil_enabled();
    {
        std::lock_guard<std::mutex> lk(impl_->mu_);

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

        impl_->funcs_.for_each([&](PyFunctionObject* const& fn_ptr, const detail::FuncBinding& b) {
            if (!b.profile || b.stub_slot == ENTRY_STUB_INVALID) return;
            const auto& u = b.profile->slots[b.explicit_jit ? 1 : 0].unit;
            if (u && u->is_valid() &&
                EntryStubTable::instance().load_slot(b.stub_slot) == u.get() &&
                load_fn_vectorcall(fn_ptr) == EntryStubTable::instance().stub_fn(b.stub_slot)) {
                ++out.active_functions;
            }
        });

        const uint64_t total_native = shards.native_calls;
        out.native_calls = (total_native >= impl_->reset_offset_native_calls_)
                               ? (total_native - impl_->reset_offset_native_calls_)
                               : 0u;
        out.bailouts = (shards.bailouts >= impl_->reset_offset_bailouts_)
                           ? (shards.bailouts - impl_->reset_offset_bailouts_)
                           : 0u;
        out.watcher_invalidations =
            (shards.watcher_invalidations >= impl_->reset_offset_invalidations_)
                ? (shards.watcher_invalidations - impl_->reset_offset_invalidations_)
                : 0u;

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

void WatcherGraph::set_compile_fuel(int64_t limit) noexcept {
    impl_->compile_fuel_.store(limit, std::memory_order_relaxed);
}
void WatcherGraph::set_max_code_bytes(int64_t limit) noexcept {
    impl_->max_code_bytes_.store(limit, std::memory_order_relaxed);
}
void WatcherGraph::set_allocator_mode(AllocatorMode mode) noexcept {
    std::lock_guard<std::mutex> lk(impl_->mu_);
    impl_->allocator_mode_ = mode;
}
AllocatorMode WatcherGraph::allocator_mode() const noexcept {
    std::lock_guard<std::mutex> lk(impl_->mu_);
    return impl_->allocator_mode_;
}
uint64_t WatcherGraph::type_watcher_epoch() const noexcept {
    return impl_->type_epoch_.load(std::memory_order_relaxed);
}

bool WatcherGraph::watch_before_read_dict(PyObject* d) noexcept {
    if (!d || !PyDict_CheckExact(d)) return false;
    detail::PendingCompileWatch* tx = detail::tls_pending_compile_watch();
    if (!tx) {
        // Dry-run compilation: do not mutate live watcher subscriptions.
        return true;
    }
    if (impl_->dict_wid_ < 0) return false;
    {
        std::lock_guard<std::mutex> lk(impl_->mu_);
        tx->watched_dicts.insert(d);
    }
    return detail::ensure_dict_watched(*impl_, d);
}

bool WatcherGraph::watch_before_read_type(PyTypeObject* tp) noexcept {
    if (!tp) return false;
    if (!(tp->tp_flags & Py_TPFLAGS_HEAPTYPE)) return true;
    detail::PendingCompileWatch* tx = detail::tls_pending_compile_watch();
    if (!tx) {
        if (tp->tp_version_tag == 0u) {
            (void)PyUnstable_Type_AssignVersionTag(tp);
        }
        return true;
    }
    if (impl_->type_wid_ < 0) return false;
    {
        std::lock_guard<std::mutex> lk(impl_->mu_);
        tx->watched_types.insert(tp);
    }
    return detail::ensure_type_watched(*impl_, tp);
}

bool WatcherGraph::watch_before_read_func(PyFunctionObject* fn) noexcept {
    if (!fn) return false;
    detail::PendingCompileWatch* tx = detail::tls_pending_compile_watch();
    if (!tx) return true;
    if (impl_->func_wid_ < 0) return false;
    {
        std::lock_guard<std::mutex> lk(impl_->mu_);
        tx->watched_funcs.insert(fn);
    }
    return true;
}

static bool is_dict_key_invalidated(
    const detail::WatcherGraphImpl& impl, PyObject* d, PyObject* key) noexcept {
    if (!d || !key) return false;
    if (!PyUnicode_CheckExact(key)) return true;
    std::lock_guard<std::mutex> lk(impl.mu_);
    auto dit = impl.dict_buckets_.find(d);
    if (dit == impl.dict_buckets_.end()) return false;
    const auto& parts = dit->second.key_parts;
    if (auto kit = parts.find(key); kit != parts.end()) {
        return kit->second.state == detail::WatchpointState::Invalidated;
    }
    if (PyUnicode_CheckExact(key) && !PyUnicode_CHECK_INTERNED(key)) {
        bool inv = false;
        parts.for_each([&](PyObject* const&, const detail::BindingPartition& part) {
            if (!inv && part.interned_key && PyUnicode_Compare(part.interned_key, key) == 0) {
                inv = (part.state == detail::WatchpointState::Invalidated);
            }
        });
        return inv;
    }
    return false;
}

bool WatcherGraph::watched_dict_lookup(
    PyObject* d, PyObject* key, PyObject*& out_strong_val) noexcept {
    out_strong_val = nullptr;
    if (!d || !key || !PyDict_CheckExact(d)) return false;
    // Step 1: register dirty-bit placeholder + install watcher BEFORE reading!
    if (!watch_before_read_dict(d)) return false;
    // Sticky JSC WatchpointSet: do not re-fold a mutable global key once invalidated!
    if (is_dict_key_invalidated(*impl_, d, key)) return false;
    // Step 2: read under Py_BEGIN_CRITICAL_SECTION(d) with strong ref (3.15t-safe!).
    int rc = 0;
    Py_BEGIN_CRITICAL_SECTION(d);
    rc = PyDict_GetItemRef(d, key, &out_strong_val);
    Py_END_CRITICAL_SECTION();
    if (rc < 0) {
        PyErr_Clear();
        out_strong_val = nullptr;
        return false;
    }
    return true;
}

} // namespace v16
