// SPDX-License-Identifier: MIT
#include "runtime/registry.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <utility>

#include "runtime/dispatch.hpp"
#include "runtime/island.hpp"
#include "runtime/manifest.hpp"
#include "stria/flat_map.hpp"

namespace v16::py {

/// Release pinned Python objects, direct-callee unit pins, and frozen arena on unit reclamation.
UnitRuntimeData::~UnitRuntimeData() noexcept {
    for (substrate::compiled_unit* cu : pinned_callees) {
        if (cu != nullptr) substrate::release_unit_pin(cu);
    }
    pinned_callees.clear();
    if (Py_IsInitialized()) {
        for (PyObject* obj : pinned_objs) Py_XDECREF(obj);
    }
    pinned_objs.clear();
    frozen_arena.reset();
    if (frozen_buf != nullptr) {
        ::operator delete(frozen_buf, std::align_val_t(64));
        frozen_buf = nullptr;
    }
}

void UnitRuntimeData::pin_object(PyObject* obj) {
    if (obj == nullptr) return;
    Py_INCREF(obj);
    pinned_objs.push_back(obj);
}

namespace {

struct BailoutEntry {
    std::string         qualname;
    prim::reject_reason reason = V16_REJECT_NONE;
    uint64_t            count  = 0;
};

struct MetaShard {
    Mutex                               mutex_lock{};
    std::deque<FnMeta>                  pool;
    stria::flat_map<uintptr_t, FnMeta*> table;
};

using UnitMap = stria::flat_map<uintptr_t, std::vector<substrate::compiled_unit*>>;

struct RegistryState {
    std::atomic<bool>     initialized{false};
    std::atomic<bool>     user_enabled{false};
    std::atomic<uint32_t> disable_depth{0};
    std::atomic<uint64_t> warmup_threshold{8};
    std::atomic<bool>     type_hints{true};
    std::atomic<bool>     parallel_loops{false};
    std::atomic<int64_t>  compile_fuel{-1};
    std::atomic<int64_t>  max_code_bytes{-1};
    std::atomic<uint32_t> compile_seq{0};
    std::atomic<uint64_t> fn_meta_allocs{0};
    std::atomic<int>      alloc_mode{0};
    vectorcallfunc        stock_vcall     = nullptr;
    int                   fn_watcher_id   = -1;
    int                   dict_watcher_id = -1;
    int                   type_watcher_id = -1;
    MetaShard             shards[16]{};

    Mutex                                  watch_lock{};
    UnitMap                                dict_subs;
    UnitMap                                type_subs;
    UnitMap                                fn_subs;
    UnitMap                                unit_subs;
    std::vector<substrate::compiled_unit*> live_units;

    Mutex                     metrics_lock{};
    std::atomic<uint64_t>     native_calls{0};
    std::atomic<uint64_t>     bailout_calls{0};
    std::atomic<uint64_t>     cutpoint_hits{0};
    std::atomic<uint64_t>     resume_steps{0};
    std::atomic<uint64_t>     invalidations{0};
    std::atomic<uint64_t>     cold_rejects[16]{};
    prim::compile_metrics     window_metrics{};
    uint32_t                  window_recomp{0};
    prim::strip_mode          last_strip{V16_STRIP_MODE_NONE};
    std::vector<BailoutEntry> bailouts;
};

/// Return process-lifetime registry singleton.
RegistryState& reg() noexcept {
    static auto* s = new RegistryState();
    return *s;
}

/// Map a PyFunctionObject address to one of 16 metadata shards.
size_t shard_index(uintptr_t addr) noexcept { return (addr >> 4u) & 15u; }

/// Format strip_mode enum as its diagnostic constant string.
const char* strip_mode_label(prim::strip_mode m) noexcept {
    switch (m) {
        case V16_STRIP_MODE_FULL_SIMD:      return "V16_STRIP_MODE_FULL_SIMD";
        case V16_STRIP_MODE_INPLACE_SIMD:   return "V16_STRIP_MODE_INPLACE_SIMD";
        case V16_STRIP_MODE_STRIDED_GATHER: return "V16_STRIP_MODE_STRIDED_GATHER";
        case V16_STRIP_MODE_HAZARD_SCALAR:  return "V16_STRIP_MODE_HAZARD_SCALAR";
        default:                            return "V16_STRIP_MODE_NONE";
    }
}

/// Format reject_reason enum as its snake_case diagnostic label.
const char* reject_reason_label(prim::reject_reason r) noexcept {
    switch (r) {
        case V16_REJECT_WARMUP_PENDING:        return "short_leaf";
        case V16_REJECT_GENERATOR_OR_CORO:     return "generator_or_coro";
        case V16_REJECT_VARARGS_OR_KW:         return "varargs_or_kw";
        case V16_REJECT_FRAME_INTROSPECTION:   return "frame_introspection";
        case V16_REJECT_NON_INDEXABLE_ITER:    return "non_indexable_iter";
        case V16_REJECT_UNINLINED_LOOP_CALL:   return "unspecialized_body";
        case V16_REJECT_STREAM_LIMIT_EXCEEDED: return "stream_limit_exceeded";
        case V16_REJECT_LOCALS_OR_BC_TOO_BIG:  return "locals_or_bc_too_big";
        case V16_REJECT_UNSUPPORTED_OPCODE:    return "unsupported_opcode";
        case V16_REJECT_EPOCH_THRASH_DEMOTED:  return "epoch_thrash_demoted";
        default:                               return "none";
    }
}

/// Insert value into dict and steal reference cleanly even on error.
void dict_set_steal(PyObject* d, const char* key, PyObject* val) noexcept {
    if (val == nullptr) { PyErr_Clear(); return; }
    if (PyDict_SetItemString(d, key, val) < 0) PyErr_Clear();
    Py_DECREF(val);
}

/// Populate unsigned integer key-value pairs into a Python dict.
void dict_set_u64_rows(PyObject* d,
                       std::initializer_list<std::pair<const char*, uint64_t>> rows) {
    for (const auto& [k, v] : rows) dict_set_steal(d, k, PyLong_FromUnsignedLongLong(v));
}

/// Remove all occurrences of u from vec.
void erase_unit_vec(std::vector<substrate::compiled_unit*>& vec,
                    substrate::compiled_unit* u) noexcept {
    vec.erase(std::remove(vec.begin(), vec.end(), u), vec.end());
}

/// Remove u from every subscriber list in map and erase empty keys.
void scrub_unit_map(UnitMap& mp, substrate::compiled_unit* u) noexcept {
    std::vector<uintptr_t> empty_keys;
    for (auto&& kv : mp) {
        erase_unit_vec(kv.second, u);
        if (kv.second.empty()) empty_keys.push_back(kv.first);
    }
    for (uintptr_t k : empty_keys) mp.erase(k);
}

/// Scrub all watcher subscriptions referencing u while holding watch_lock.
void scrub_unit_subscriptions_locked(RegistryState& st, substrate::compiled_unit* u) noexcept {
    erase_unit_vec(st.live_units, u);
    scrub_unit_map(st.dict_subs, u);
    scrub_unit_map(st.type_subs, u);
    scrub_unit_map(st.fn_subs, u);
    scrub_unit_map(st.unit_subs, u);
    st.unit_subs.erase(reinterpret_cast<uintptr_t>(u));
}

/// Detach seed units and transitively detach all direct-call callers via BFS.
void invalidate_unit_list(std::vector<substrate::compiled_unit*> queue,
                          bool count_invalidation) noexcept {
    if (queue.empty()) return;
    auto& st = reg();
    std::vector<substrate::compiled_unit*> seen;
    for (size_t qi = 0; qi < queue.size(); ++qi) {
        substrate::compiled_unit* u = queue[qi];
        if (u == nullptr || std::find(seen.begin(), seen.end(), u) != seen.end()) continue;
        seen.push_back(u);
        const bool was_live = (u->detached.exchange(1u, std::memory_order_acq_rel) == 0u);
        auto* ud = static_cast<UnitRuntimeData*>(u->reclaim_ctx);
        if (ud == nullptr) continue;
        ud->detached_byte  = 1u;
        ud->safepoint_trip = 1u;
        if (count_invalidation && was_live)
            st.invalidations.fetch_add(1u, std::memory_order_relaxed);
        if (FnMeta* m = ud->owner_meta) {
            if (count_invalidation && was_live) {
                m->ever_invalidated.store(true, std::memory_order_relaxed);
                m->dep_epoch.fetch_add(1u, std::memory_order_acq_rel);
            }
            for (auto& sl : m->slots) {
                substrate::compiled_unit* cur = sl.unit.load(std::memory_order_acquire);
                if (cur == u &&
                    sl.unit.compare_exchange_strong(cur, nullptr, std::memory_order_acq_rel)) {
                    sl.occupied.store(false, std::memory_order_release);
                    {
                        LockGuard wg(st.watch_lock);
                        erase_unit_vec(st.live_units, u);
                    }
                    substrate::release_unit_pin(u);
                }
            }
        }
        {
            LockGuard wg(st.watch_lock);
            if (auto uit = st.unit_subs.find(reinterpret_cast<uintptr_t>(u));
                uit != st.unit_subs.end()) {
                for (auto* caller : uit->second) queue.push_back(caller);
                st.unit_subs.erase(uit);
            }
            if (count_invalidation && ud->owner_fn != nullptr) {
                if (auto fit = st.fn_subs.find(reinterpret_cast<uintptr_t>(ud->owner_fn));
                    fit != st.fn_subs.end()) {
                    for (auto* caller : fit->second) queue.push_back(caller);
                }
            }
            scrub_unit_subscriptions_locked(st, u);
        }
    }
}

/// Detach a slot's compiled unit, release its slot pin, and cascade-detach unit callers.
void retire_unit_slot(std::atomic<substrate::compiled_unit*>& slot) noexcept {
    substrate::compiled_unit* old = slot.exchange(nullptr, std::memory_order_acq_rel);
    if (old == nullptr) return;
    old->detached.store(1u, std::memory_order_release);
    if (auto* ud = static_cast<UnitRuntimeData*>(old->reclaim_ctx)) {
        ud->detached_byte  = 1u;
        ud->safepoint_trip = 1u;
    }
    std::vector<substrate::compiled_unit*> callers;
    {
        auto& st = reg();
        LockGuard g(st.watch_lock);
        if (auto it = st.unit_subs.find(reinterpret_cast<uintptr_t>(old));
            it != st.unit_subs.end()) {
            callers = std::move(it->second);
            st.unit_subs.erase(it);
        }
        scrub_unit_subscriptions_locked(st, old);
    }
    substrate::release_unit_pin(old);
    if (!callers.empty()) invalidate_unit_list(std::move(callers), false);
}

/// Handle CPython dict watcher events, skipping identity writes to the expected binding.
int dict_watcher_cb(PyDict_WatchEvent event, PyObject* dict, PyObject* key,
                    PyObject* new_value) noexcept {
    if (dict == nullptr) return 0;
    auto& st = reg();
    std::vector<substrate::compiled_unit*> targets;
    {
        LockGuard g(st.watch_lock);
        if (auto it = st.dict_subs.find(reinterpret_cast<uintptr_t>(dict));
            it != st.dict_subs.end()) {
            for (substrate::compiled_unit* u : it->second) {
                auto* ud = static_cast<UnitRuntimeData*>(u->reclaim_ctx);
                if (ud == nullptr || u->detached.load(std::memory_order_relaxed) != 0u) continue;
                bool hit = (key == nullptr || !PyUnicode_CheckExact(key) ||
                            event == PyDict_EVENT_CLEARED || event == PyDict_EVENT_DEALLOCATED);
                for (size_t i = 0; !hit && i < ud->dict_deps.size(); ++i) {
                    const auto& dep = ud->dict_deps[i];
                    if (dep.dict != dict) continue;
                    const bool match =
                        dep.key == key ||
                        (PyUnicode_CheckExact(dep.key) && PyUnicode_CheckExact(key) &&
                         PyUnicode_Compare(dep.key, key) == 0);
                    if (!match) continue;
                    if ((event == PyDict_EVENT_MODIFIED || event == PyDict_EVENT_ADDED) &&
                        dep.expected != nullptr && new_value == dep.expected) {
                        continue;
                    }
                    hit = true;
                }
                PyErr_Clear();
                if (hit) targets.push_back(u);
            }
        }
        if (event == PyDict_EVENT_DEALLOCATED)
            st.dict_subs.erase(reinterpret_cast<uintptr_t>(dict));
    }
    invalidate_unit_list(std::move(targets), true);
    return 0;
}

/// Handle CPython type modification events and invalidate dependent units.
int type_watcher_cb(PyTypeObject* tp) noexcept {
    if (tp == nullptr) return 0;
    auto& st = reg();
    std::vector<substrate::compiled_unit*> targets;
    {
        LockGuard g(st.watch_lock);
        if (auto it = st.type_subs.find(reinterpret_cast<uintptr_t>(tp));
            it != st.type_subs.end()) {
            targets = std::move(it->second);
            st.type_subs.erase(it);
        }
    }
    invalidate_unit_list(std::move(targets), true);
    return 0;
}

/// Install warmup vectorcall hook on an eligible function when global JIT is active.
void maybe_hook_function(PyFunctionObject* fn) noexcept {
    if (fn == nullptr || !PyFunction_Check(fn) || fn->func_code == nullptr ||
        !PyCode_Check(fn->func_code) || fn->vectorcall == nullptr ||
        fn->vectorcall == &warmup_vectorcall || fn->vectorcall == &jit_vectorcall) {
        return;
    }
    if (fn->func_module != nullptr && PyUnicode_Check(fn->func_module)) {
        if (const char* mn = PyUnicode_AsUTF8(fn->func_module)) {
            if (std::strcmp(mn, "v16") == 0 || std::strncmp(mn, "v16.", 4) == 0) return;
        } else {
            PyErr_Clear();
        }
    }
    auto& st = reg();
    if (st.stock_vcall == nullptr) st.stock_vcall = fn->vectorcall;
    if (fn->vectorcall != st.stock_vcall) return;
    prim::reject_reason rj = V16_REJECT_NONE;
    if (!check_code_eligible(reinterpret_cast<PyCodeObject*>(fn->func_code), false, rj)) return;
    fn->vectorcall = &warmup_vectorcall;
}

/// Handle CPython function lifecycle and mutation events.
int function_watcher_cb(PyFunction_WatchEvent event, PyFunctionObject* fn, PyObject*) noexcept {
    if (fn == nullptr) return 0;
    auto& st = reg();
    if (event == PyFunction_EVENT_CREATE) {
        if (is_runtime_enabled()) maybe_hook_function(fn);
        return 0;
    }
    if (event == PyFunction_EVENT_MODIFY_CODE || event == PyFunction_EVENT_MODIFY_DEFAULTS ||
        event == PyFunction_EVENT_MODIFY_KWDEFAULTS || event == PyFunction_EVENT_DESTROY) {
        std::vector<substrate::compiled_unit*> fn_callers;
        {
            LockGuard wg(st.watch_lock);
            if (auto it = st.fn_subs.find(reinterpret_cast<uintptr_t>(fn));
                it != st.fn_subs.end()) {
                fn_callers = std::move(it->second);
                st.fn_subs.erase(it);
            }
        }
        invalidate_unit_list(std::move(fn_callers), true);

        const uintptr_t key = reinterpret_cast<uintptr_t>(fn);
        auto& sh = st.shards[shard_index(key)];
        FnMeta* m = nullptr;
        {
            LockGuard g(sh.mutex_lock);
            if (auto it = sh.table.find(key); it != sh.table.end()) {
                m = it->second;
                if (event == PyFunction_EVENT_DESTROY) {
                    m->destroyed.store(true, std::memory_order_release);
                    sh.table.erase(it);
                }
            }
        }
        if (m != nullptr) {
            if (event != PyFunction_EVENT_DESTROY) {
                for (const auto& sl : m->slots) {
                    if (sl.occupied.load(std::memory_order_relaxed)) {
                        st.invalidations.fetch_add(1u, std::memory_order_relaxed);
                        break;
                    }
                }
            }
            m->ever_invalidated.store(true, std::memory_order_relaxed);
            detach_all_meta_units(m);
            if (event == PyFunction_EVENT_MODIFY_CODE && fn->func_code != nullptr) {
                m->watched_code = reinterpret_cast<PyCodeObject*>(fn->func_code);
                m->demoted.store(false, std::memory_order_release);
                m->distrust_hints.store(false, std::memory_order_relaxed);
                m->hint_misses.store(0u, std::memory_order_relaxed);
                m->total_deopts.store(0u, std::memory_order_relaxed);
                m->widened_local_mask.store(0ULL, std::memory_order_relaxed);
            }
        }
    }
    return 0;
}

/// Collect live PyFunctionObject instances during GC traversal without mutating inside callback.
int gc_collect_fns_cb(PyObject* obj, void* arg) noexcept {
    if (obj != nullptr && PyFunction_Check(obj)) {
        Py_INCREF(obj);
        static_cast<std::vector<PyFunctionObject*>*>(arg)->push_back(
            reinterpret_cast<PyFunctionObject*>(obj));
    }
    return 1;
}

/// Convert compile_metrics and strip_mode into a Python telemetry dictionary.
PyObject* metrics_to_pydict(const prim::compile_metrics& m, prim::strip_mode sm) {
    PyObject* d = PyDict_New();
    if (d == nullptr) return nullptr;
    dict_set_u64_rows(d, {
        {"compile_ns", m.compile_ns},
        {"frame_bytes", m.frame_bytes},
        {"prim_nodes_initial", m.prim_nodes_initial},
        {"prim_nodes_final", m.prim_nodes_final},
        {"rc_ops_elided", m.rc_ops_elided},
        {"rc_ops_survived", m.rc_ops_survived},
        {"virt_allocs_elided", m.virt_allocs_elided},
        {"virt_commits_emitted", m.virt_commits_emitted},
        {"guards_hoisted_licm", m.guards_hoisted_licm},
        {"guards_in_loop", m.guards_in_loop},
        {"hot_code_bytes", m.hot_code_bytes},
        {"cold_code_bytes", m.cold_code_bytes},
        {"pc_loc_count", m.pc_loc_count},
        {"spilled_vregs", m.spilled_vregs},
        {"cutpoint_count", m.cutpoint_count},
    });
    dict_set_steal(d, "strip_mode", PyUnicode_FromString(strip_mode_label(sm)));
    return d;
}

} // namespace

void on_compiled_unit_reclaim(void* raw_ctx) noexcept {
    auto* ud = static_cast<UnitRuntimeData*>(raw_ctx);
    if (ud != nullptr && ud->self_unit != nullptr) {
        auto& st = reg();
        LockGuard wg(st.watch_lock);
        scrub_unit_subscriptions_locked(st, ud->self_unit);
    }
    delete ud;
}

bool check_code_eligible(PyCodeObject* co, bool allow_short_leaf,
                         prim::reject_reason& out_reason) noexcept {
    out_reason = V16_REJECT_NONE;
    if (co == nullptr) return out_reason = V16_REJECT_UNSUPPORTED_OPCODE, false;
    if ((co->co_flags & (CO_GENERATOR | CO_COROUTINE | CO_ASYNC_GENERATOR | 0x0100)) != 0)
        return out_reason = V16_REJECT_GENERATOR_OR_CORO, false;
    if ((co->co_flags & (CO_VARARGS | CO_VARKEYWORDS)) != 0 || co->co_kwonlyargcount > 0)
        return out_reason = V16_REJECT_VARARGS_OR_KW, false;
    if (co->co_names != nullptr && PyTuple_Check(co->co_names)) {
        static constexpr const char* BLOCKED[] = {
            "globals", "locals", "vars", "eval", "exec", "breakpoint", "setprofile"};
        for (Py_ssize_t ni = 0; ni < PyTuple_GET_SIZE(co->co_names); ++ni) {
            PyObject* nm = PyTuple_GET_ITEM(co->co_names, ni);
            if (!PyUnicode_Check(nm)) continue;
            for (const char* b : BLOCKED) {
                if (PyUnicode_CompareWithASCIIString(nm, b) == 0)
                    return out_reason = V16_REJECT_FRAME_INTROSPECTION, false;
            }
        }
    }
    if (co->co_nlocalsplus < 0 || static_cast<uint32_t>(co->co_nlocalsplus) > V16_MAX_LOCALS ||
        Py_SIZE(co) <= 0 || Py_SIZE(co) > 32768) {
        return out_reason = V16_REJECT_LOCALS_OR_BC_TOO_BIG, false;
    }
    if (!allow_short_leaf && co->co_filename != nullptr && PyUnicode_Check(co->co_filename)) {
        if (const char* fnm = PyUnicode_AsUTF8(co->co_filename)) {
            if (std::strncmp(fnm, "<frozen", 7) == 0 ||
                std::strstr(fnm, "/lib/python3.") != nullptr) {
                return out_reason = V16_REJECT_WARMUP_PENDING, false;
            }
        } else {
            PyErr_Clear();
        }
    }
    return scan_py315_eligibility(co, allow_short_leaf, out_reason);
}

void init_runtime_registry() noexcept {
    auto& st = reg();
    if (st.initialized.exchange(true, std::memory_order_acq_rel)) return;
    substrate::warm_sym_arena();
    st.stock_vcall = island::stock_vectorcall_ptr();
    if (const char* max_c = std::getenv("V16_MAX_COMPILES"); max_c != nullptr && max_c[0] != '\0') {
        char* endp = nullptr;
        const long long v = std::strtoll(max_c, &endp, 10);
        if (endp != max_c && v >= 0) st.compile_fuel.store(v, std::memory_order_relaxed);
    }
    st.fn_watcher_id   = PyFunction_AddWatcher(&function_watcher_cb);
    st.dict_watcher_id = PyDict_AddWatcher(&dict_watcher_cb);
    st.type_watcher_id = PyType_AddWatcher(&type_watcher_cb);
    PyErr_Clear();
}

void reinit_registry_after_fork() noexcept {
    auto& st = reg();
    (void)st.metrics_lock.reinit_after_fork();
    (void)st.watch_lock.reinit_after_fork();
    for (auto& sh : st.shards) (void)sh.mutex_lock.reinit_after_fork();
}

vectorcallfunc stock_function_vectorcall() noexcept { return reg().stock_vcall; }

void enable_runtime(uint64_t warmup, bool type_hints, bool parallel_loops) noexcept {
    init_runtime_registry();
    auto& st = reg();
    st.warmup_threshold.store(warmup > 0 ? warmup : 1u, std::memory_order_relaxed);
    st.type_hints.store(type_hints, std::memory_order_relaxed);
    st.parallel_loops.store(parallel_loops, std::memory_order_relaxed);
    st.user_enabled.store(true, std::memory_order_release);
    std::vector<PyFunctionObject*> candidates;
    candidates.reserve(512);
    PyUnstable_GC_VisitObjects(&gc_collect_fns_cb, &candidates);
    for (PyFunctionObject* fn : candidates) {
        maybe_hook_function(fn);
        Py_DECREF(fn);
    }
}

void disable_runtime() noexcept { reg().user_enabled.store(false, std::memory_order_release); }

bool is_runtime_enabled() noexcept {
    auto& st = reg();
    return st.user_enabled.load(std::memory_order_acquire) &&
           st.disable_depth.load(std::memory_order_acquire) == 0u;
}

uint32_t runtime_disable_depth() noexcept {
    return reg().disable_depth.load(std::memory_order_acquire);
}

void enter_runtime_disabled() noexcept {
    reg().disable_depth.fetch_add(1u, std::memory_order_acq_rel);
}

void exit_runtime_disabled() noexcept {
    auto& st = reg();
    uint32_t cur = st.disable_depth.load(std::memory_order_relaxed);
    while (cur > 0u && !st.disable_depth.compare_exchange_weak(
               cur, cur - 1u, std::memory_order_acq_rel)) {}
}

uint64_t global_warmup_threshold() noexcept {
    return reg().warmup_threshold.load(std::memory_order_relaxed);
}
bool global_type_hints_enabled() noexcept {
    return reg().type_hints.load(std::memory_order_relaxed);
}
bool global_parallel_enabled() noexcept {
    return reg().parallel_loops.load(std::memory_order_relaxed);
}

FnMeta* find_fn_meta(PyFunctionObject* fn) noexcept {
    if (fn == nullptr) return nullptr;
    const uintptr_t key = reinterpret_cast<uintptr_t>(fn);
    auto& sh = reg().shards[shard_index(key)];
    LockGuard g(sh.mutex_lock);
    auto it = sh.table.find(key);
    return (it != sh.table.end()) ? it->second : nullptr;
}

FnMeta* get_or_create_fn_meta(PyFunctionObject* fn) noexcept {
    if (fn == nullptr || !PyFunction_Check(fn)) return nullptr;
    init_runtime_registry();
    auto& st = reg();
    const uintptr_t key = reinterpret_cast<uintptr_t>(fn);
    auto& sh = st.shards[shard_index(key)];
    LockGuard g(sh.mutex_lock);
    if (auto it = sh.table.find(key); it != sh.table.end()) return it->second;
    sh.pool.emplace_back();
    st.fn_meta_allocs.fetch_add(1u, std::memory_order_relaxed);
    FnMeta* m = &sh.pool.back();
    m->fn = fn;
    m->watched_code = reinterpret_cast<PyCodeObject*>(fn->func_code);
    if (fn->vectorcall != &warmup_vectorcall && fn->vectorcall != &jit_vectorcall &&
        fn->vectorcall != nullptr) {
        m->interp_vectorcall = fn->vectorcall;
        if (st.stock_vcall == nullptr) st.stock_vcall = fn->vectorcall;
    } else {
        m->interp_vectorcall = st.stock_vcall;
    }
    sh.table[key] = m;
    return m;
}

void instrument_py_function(PyFunctionObject* fn, int64_t warmup, int8_t type_hints) noexcept {
    auto* co = fn ? reinterpret_cast<PyCodeObject*>(fn->func_code) : nullptr;
    prim::reject_reason reason = V16_REJECT_NONE;
    if (!check_code_eligible(co, true, reason)) {
        record_cold_reject(reason, co);
        return;
    }
    FnMeta* m = get_or_create_fn_meta(fn);
    if (m == nullptr) return;
    m->fn_warmup.store(warmup, std::memory_order_relaxed);
    m->fn_type_hints.store(type_hints, std::memory_order_relaxed);
    m->explicit_jit.store(true, std::memory_order_release);
    m->demoted.store(false, std::memory_order_release);
    fn->vectorcall = &jit_vectorcall;
}

VerifyRestoreToken begin_verify_py_function(PyFunctionObject* fn) noexcept {
    VerifyRestoreToken tok{};
    if (fn == nullptr || !PyFunction_Check(fn)) return tok;
    init_runtime_registry();
    tok.prev_vcall = fn->vectorcall;
    if (FnMeta* m = find_fn_meta(fn)) {
        tok.existed       = true;
        tok.prev_explicit = m->explicit_jit.load(std::memory_order_relaxed);
        tok.prev_warmup   = m->fn_warmup.load(std::memory_order_relaxed);
        tok.prev_hints    = m->fn_type_hints.load(std::memory_order_relaxed);
    }
    instrument_py_function(fn, 1, -1);
    return tok;
}

void end_verify_py_function(PyFunctionObject* fn, const VerifyRestoreToken& tok) noexcept {
    if (fn == nullptr || !PyFunction_Check(fn)) return;
    if (FnMeta* m = find_fn_meta(fn)) {
        detach_all_meta_units(m);
        if (!tok.existed) {
            const uintptr_t key = reinterpret_cast<uintptr_t>(fn);
            auto& sh = reg().shards[shard_index(key)];
            LockGuard g(sh.mutex_lock);
            sh.table.erase(key);
        } else {
            m->explicit_jit.store(tok.prev_explicit, std::memory_order_relaxed);
            m->fn_warmup.store(tok.prev_warmup, std::memory_order_relaxed);
            m->fn_type_hints.store(tok.prev_hints, std::memory_order_relaxed);
        }
    }
    if (tok.prev_vcall != nullptr) fn->vectorcall = tok.prev_vcall;
}

void detach_all_meta_units(FnMeta* meta) noexcept {
    if (meta == nullptr) return;
    meta->dep_epoch.fetch_add(1u, std::memory_order_acq_rel);
    for (auto& sl : meta->slots) {
        sl.occupied.store(false, std::memory_order_release);
        retire_unit_slot(sl.unit);
    }
}

bool publish_compiled_unit(FnMeta* meta, const prim::sig_key& key, bool is_generic_slot,
                           substrate::compiled_unit* unit, UnitRuntimeData* ud,
                           uint32_t expected_dep_epoch) noexcept {
    if (meta == nullptr || unit == nullptr || ud == nullptr ||
        meta->destroyed.load(std::memory_order_acquire) ||
        (expected_dep_epoch != 0u &&
         meta->dep_epoch.load(std::memory_order_acquire) != expected_dep_epoch) ||
        !check_code_bytes_budget(unit->code_bytes)) {
        return false;
    }
    auto& st = reg();
    size_t target_idx = 3u;
    if (!is_generic_slot) {
        target_idx = 4u;
        for (size_t i = 0; i < 3u; ++i) {
            if (!meta->slots[i].occupied.load(std::memory_order_acquire) ||
                std::memcmp(&meta->slots[i].key, &key, sizeof(prim::sig_key)) == 0) {
                target_idx = i;
                break;
            }
        }
        if (target_idx >= 3u) return false;
    }

    ud->self_unit     = unit;
    ud->owner_meta    = meta;
    ud->owner_fn      = meta->fn;
    ud->compile_seq   = st.compile_seq.fetch_add(1u, std::memory_order_relaxed) + 1u;
    unit->on_reclaim  = &on_compiled_unit_reclaim;
    unit->reclaim_ctx = ud;

    {
        LockGuard wg(st.watch_lock);
        for (substrate::compiled_unit* cu : ud->pinned_callees) {
            if (cu == nullptr || cu->detached.load(std::memory_order_acquire) != 0u) return false;
        }
        for (const auto& dep : ud->dict_deps) {
            if (dep.dict == nullptr || !PyDict_CheckExact(dep.dict)) return false;
            if (st.dict_watcher_id >= 0) (void)PyDict_Watch(st.dict_watcher_id, dep.dict);
            PyObject* cur = nullptr;
            if (dict_get_item_ref(dep.dict, dep.key, &cur) < 0) { PyErr_Clear(); return false; }
            const bool same = (cur == dep.expected);
            Py_XDECREF(cur);
            if (!same) return false;
        }
        for (const auto& td : ud->type_deps) {
            if (td.tp == nullptr || td.tp->tp_version_tag == 0u ||
                td.tp->tp_version_tag != td.expected_version) {
                return false;
            }
            if (st.type_watcher_id >= 0)
                (void)PyType_Watch(st.type_watcher_id, reinterpret_cast<PyObject*>(td.tp));
        }
        for (const auto& dep : ud->dict_deps)
            st.dict_subs[reinterpret_cast<uintptr_t>(dep.dict)].push_back(unit);
        for (const auto& td : ud->type_deps)
            st.type_subs[reinterpret_cast<uintptr_t>(td.tp)].push_back(unit);
        for (const auto& cs : ud->callee_slots)
            if (cs.callee_fn != nullptr && cs.callee_fn != meta->fn)
                st.fn_subs[reinterpret_cast<uintptr_t>(cs.callee_fn)].push_back(unit);
        for (PyFunctionObject* efn : ud->extra_fn_deps)
            if (efn != nullptr && efn != meta->fn)
                st.fn_subs[reinterpret_cast<uintptr_t>(efn)].push_back(unit);
        for (substrate::compiled_unit* cu : ud->pinned_callees)
            if (cu != nullptr) st.unit_subs[reinterpret_cast<uintptr_t>(cu)].push_back(unit);
        st.live_units.push_back(unit);
    }

    auto& sl = meta->slots[target_idx];
    sl.occupied.store(false, std::memory_order_release);
    retire_unit_slot(sl.unit);
    sl.key = key;
    sl.unit.store(unit, std::memory_order_release);
    sl.occupied.store(true, std::memory_order_release);

    record_active_unit_metrics(ud->metrics, meta->recompile_epoch.load(std::memory_order_relaxed));
    if (const char* tr = std::getenv("V16_TRACE_COMPILES"); tr != nullptr && tr[0] != '\0') {
        if (std::FILE* fp = std::fopen(tr, "a")) {
            std::fprintf(fp,
                         "{\"seq\":%u,\"qualname\":\"%s\",\"filename\":\"%s\","
                         "\"firstlineno\":%d}\n",
                         ud->compile_seq, ud->qualname.c_str(), ud->filename.c_str(),
                         ud->firstlineno);
            std::fclose(fp);
        }
    }
    return true;
}

void record_cold_reject(prim::reject_reason reason, PyCodeObject* co) noexcept {
    const auto idx = static_cast<size_t>(reason);
    auto& st = reg();
    if (idx < 16u) st.cold_rejects[idx].fetch_add(1u, std::memory_order_relaxed);
    if (co != nullptr && reason != V16_REJECT_NONE && reason != V16_REJECT_WARMUP_PENDING &&
        co->co_qualname != nullptr && PyUnicode_Check(co->co_qualname)) {
        if (const char* qn = PyUnicode_AsUTF8(co->co_qualname)) {
            LockGuard g(st.metrics_lock);
            for (auto& b : st.bailouts) {
                if (b.reason == reason && b.qualname == qn) { b.count += 1u; return; }
            }
            if (st.bailouts.size() < 64u) st.bailouts.push_back({qn, reason, 1u});
        } else {
            PyErr_Clear();
        }
    }
}

void record_native_call(FnMeta* meta) noexcept {
    reg().native_calls.fetch_add(1u, std::memory_order_relaxed);
    if (meta != nullptr) meta->fn_native_calls.fetch_add(1u, std::memory_order_relaxed);
}

void record_bailout_call(FnMeta* meta) noexcept {
    reg().bailout_calls.fetch_add(1u, std::memory_order_relaxed);
    if (meta != nullptr) meta->fn_bailout_calls.fetch_add(1u, std::memory_order_relaxed);
}

void record_deopt_event(uint64_t steps, FnMeta* meta) noexcept {
    auto& st = reg();
    st.cutpoint_hits.fetch_add(1u, std::memory_order_relaxed);
    st.resume_steps.fetch_add(steps, std::memory_order_relaxed);
    record_bailout_call(meta);
}

void record_active_unit_metrics(const prim::compile_metrics& m, uint32_t recomp_epoch) noexcept {
    auto& st = reg();
    LockGuard g(st.metrics_lock);
    st.window_metrics = m;
    st.window_recomp  = recomp_epoch;
    if (m.strip_mode != V16_STRIP_MODE_NONE)
        st.last_strip = static_cast<prim::strip_mode>(m.strip_mode);
}

void record_strip_exec_mode(prim::strip_mode mode) noexcept {
    auto& st = reg();
    LockGuard g(st.metrics_lock);
    st.last_strip                = mode;
    st.window_metrics.strip_mode = static_cast<uint8_t>(mode);
}

void set_runtime_compile_fuel(int64_t fuel) noexcept {
    reg().compile_fuel.store(fuel, std::memory_order_release);
}

bool consume_compile_fuel() noexcept {
    auto& st = reg();
    int64_t cur = st.compile_fuel.load(std::memory_order_acquire);
    while (cur >= 0) {
        if (cur == 0) return false;
        if (st.compile_fuel.compare_exchange_weak(cur, cur - 1, std::memory_order_acq_rel))
            return true;
    }
    return true;
}

void set_runtime_max_code_bytes(int64_t max_bytes) noexcept {
    reg().max_code_bytes.store(max_bytes, std::memory_order_release);
}

bool check_code_bytes_budget(size_t add_bytes) noexcept {
    const int64_t cap = reg().max_code_bytes.load(std::memory_order_acquire);
    if (cap < 0) return true;
    const auto pool = substrate::get_code_pool_stats();
    return pool.live_units * pool.subpage_bytes + add_bytes <= static_cast<size_t>(cap);
}

bool set_runtime_allocator_mode(const char* mode_str) noexcept {
    if (mode_str == nullptr) return false;
    auto& st = reg();
    if (std::strcmp(mode_str, "auto") == 0) {
        st.alloc_mode.store(0);
        substrate::set_alloc_mode(substrate::alloc_mode::normal);
        return true;
    }
    if (std::strcmp(mode_str, "stock") == 0) return st.alloc_mode.store(1), true;
    if (std::strcmp(mode_str, "manual") == 0) return st.alloc_mode.store(2), true;
    if (std::strcmp(mode_str, "quarantine_poison") == 0)
        return substrate::set_alloc_mode(substrate::alloc_mode::quarantine_poison), true;
    return false;
}

PyObject* build_stats_dict(bool reset) {
    init_runtime_registry();
    auto& st = reg();
    const auto pool = substrate::get_code_pool_stats();
    prim::compile_metrics wm{};
    uint32_t wrecomp = 0u;
    prim::strip_mode sm = V16_STRIP_MODE_NONE;
    {
        LockGuard g(st.metrics_lock);
        wm      = st.window_metrics;
        wrecomp = st.window_recomp;
        sm      = st.last_strip;
        if (reset) {
            st.window_metrics = prim::compile_metrics{};
            st.window_recomp  = 0u;
            st.last_strip     = V16_STRIP_MODE_NONE;
            st.bailouts.clear();
        }
    }
    size_t live_compiled_fns = 0, tracked_fns = 0;
    for (auto& sh : st.shards) {
        LockGuard g(sh.mutex_lock);
        tracked_fns += sh.table.size();
        for (const auto& kv : sh.table) {
            for (const auto& sl : kv.second->slots) {
                if (sl.occupied.load(std::memory_order_relaxed)) { ++live_compiled_fns; break; }
            }
        }
    }
    const auto rd = [&](std::atomic<uint64_t>& a) noexcept -> uint64_t {
        return reset ? a.exchange(0u, std::memory_order_acq_rel)
                     : a.load(std::memory_order_relaxed);
    };
    PyObject* d = metrics_to_pydict(wm, sm);
    if (d == nullptr) return nullptr;
    const bool isl = island::is_active();
    const bool ft  = host_rc_contract().is_free_threaded != 0u;
    const uint64_t b_cnt   = rd(st.bailout_calls);
    const uint64_t inv_cnt = rd(st.invalidations);
    size_t watched_dicts_cnt = 0, watched_types_cnt = 0;
    {
        LockGuard wg(st.watch_lock);
        watched_dicts_cnt = st.dict_subs.size();
        watched_types_cnt = st.type_subs.size();
    }
    const int am = st.alloc_mode.load(std::memory_order_relaxed);
    const char* am_s = substrate::get_alloc_mode() == substrate::alloc_mode::quarantine_poison
        ? "quarantine_poison" : (am == 1 ? "stock" : (am == 2 ? "manual" : "auto"));
    dict_set_steal(d, "enabled", PyBool_FromLong(is_runtime_enabled() ? 1 : 0));
    dict_set_steal(d, "core_island", PyBool_FromLong(isl ? 1 : 0));
    dict_set_steal(d, "ic_contract_verified", PyBool_FromLong(isl ? 1 : 0));
    dict_set_steal(d, "ic_contract_detail",
                   PyUnicode_FromString(isl ? "verified_py315_pep659" : "public_fallback"));
    dict_set_steal(d, "type_hints", PyBool_FromLong(global_type_hints_enabled() ? 1 : 0));
    dict_set_steal(d, "parallel_loops", PyBool_FromLong(global_parallel_enabled() ? 1 : 0));
    dict_set_steal(d, "free_threaded", PyBool_FromLong(ft ? 1 : 0));
    dict_set_steal(d, "gil_enabled", PyBool_FromLong(ft ? 0 : 1));
    dict_set_steal(d, "allocator_mode", PyUnicode_FromString(am_s));
    dict_set_steal(d, "parallel_backend",
                   PyUnicode_FromString(global_parallel_enabled() ? "unipar::pool"
                                                                  : "inline::serial"));
    dict_set_u64_rows(d, {
        {"warmup_threshold", global_warmup_threshold()},
        {"disable_depth", runtime_disable_depth()},
        {"tracked_functions", tracked_fns},
        {"fn_meta_allocs", st.fn_meta_allocs.load(std::memory_order_relaxed)},
        {"compiled_functions", live_compiled_fns},
        {"compiled_fns", st.compile_seq.load(std::memory_order_relaxed)},
        {"compiled_units", pool.live_units},
        {"retired_units_pending", pool.quarantined_subpages},
        {"unit_allocs", pool.unit_allocs},
        {"unit_reclaims", pool.unit_reclaims},
        {"live_code_bytes", pool.live_units * pool.subpage_bytes},
        {"native_calls", rd(st.native_calls)},
        {"bailout_calls", b_cnt},
        {"bailouts", b_cnt},
        {"cutpoint_hits", rd(st.cutpoint_hits)},
        {"resume_steps", rd(st.resume_steps)},
        {"invalidations", inv_cnt},
        {"watcher_invalidations", inv_cnt},
        {"watched_dicts", watched_dicts_cnt},
        {"watched_types", watched_types_cnt},
        {"recompile_epoch", wrecomp},
    });
    if (PyObject* rej = PyList_New(16)) {
        for (int i = 0; i < 16; ++i)
            PyList_SET_ITEM(rej, i, PyLong_FromUnsignedLongLong(rd(st.cold_rejects[i])));
        dict_set_steal(d, "cold_reject_buckets", rej);
    }
    dict_set_steal(d, "compile_fuel", PyLong_FromLongLong(st.compile_fuel.load()));
    return d;
}

PyObject* build_unit_dict(const UnitRuntimeData& ud) {
    PyObject* d = PyDict_New();
    if (d == nullptr) return nullptr;
    const uint32_t cb = uint32_t{ud.metrics.hot_code_bytes} + uint32_t{ud.metrics.cold_code_bytes};
    const std::string arch_s(substrate::arch_name(ud.target_arch));
    dict_set_steal(d, "ok", Py_NewRef(Py_True));
    dict_set_steal(d, "error", PyUnicode_FromString(""));
    dict_set_steal(d, "qualname", PyUnicode_FromString(ud.qualname.c_str()));
    dict_set_steal(d, "filename", PyUnicode_FromString(ud.filename.c_str()));
    dict_set_steal(d, "firstlineno", PyLong_FromLong(ud.firstlineno));
    dict_set_steal(d, "target", PyUnicode_FromString(arch_s.c_str()));
    dict_set_steal(d, "used_type_hints", PyBool_FromLong(ud.used_type_hints ? 1 : 0));
    dict_set_steal(d, "code_bytes", PyLong_FromUnsignedLong(cb));
    if (PyObject* ir_list = PyList_New(static_cast<Py_ssize_t>(ud.ir_rows.size()))) {
        for (size_t i = 0; i < ud.ir_rows.size(); ++i) {
            const auto& r = ud.ir_rows[i];
            PyObject* rd = PyDict_New();
            if (rd != nullptr) {
                dict_set_u64_rows(rd, {{"id", r.id}, {"bb", r.bb}});
                dict_set_steal(rd, "op", PyUnicode_FromString(r.op));
                dict_set_steal(rd, "rep", PyUnicode_FromString(r.rep));
                dict_set_steal(rd, "line", PyLong_FromLong(r.py_line));
            }
            PyList_SET_ITEM(ir_list, static_cast<Py_ssize_t>(i), rd ? rd : PyDict_New());
        }
        dict_set_steal(d, "flat_ssa", ir_list);
    }
    if (PyObject* ra_list = PyList_New(0)) {
        for (const auto& v : ud.inspect_art.reg_alloc) {
            if (v.live_start > v.live_end) continue;
            PyObject* vd = PyDict_New();
            if (vd == nullptr) continue;
            const std::string loc = v.spilled
                ? ("spill[" + std::to_string(v.spill_offset) + "]")
                : std::string(v.is_float ? substrate::fpr_name(ud.target_arch, v.phys_reg)
                                         : substrate::gpr_name(ud.target_arch, v.phys_reg));
            dict_set_steal(vd, "vreg", PyLong_FromUnsignedLong(v.vreg));
            dict_set_steal(vd, "spilled", PyBool_FromLong(v.spilled ? 1 : 0));
            dict_set_steal(vd, "location", PyUnicode_FromString(loc.c_str()));
            dict_set_steal(vd, "live_range", Py_BuildValue("(II)", v.live_start, v.live_end));
            (void)PyList_Append(ra_list, vd);
            Py_DECREF(vd);
        }
        dict_set_steal(d, "reg_alloc", ra_list);
    }
    if (PyObject* asm_list = PyList_New(static_cast<Py_ssize_t>(ud.inspect_art.disasm.size()))) {
        for (size_t i = 0; i < ud.inspect_art.disasm.size(); ++i) {
            const auto& ins = ud.inspect_art.disasm[i];
            PyObject* ad = PyDict_New();
            if (ad != nullptr) {
                dict_set_u64_rows(ad, {{"offset", ins.code_offset},
                                       {"ssa_id", ins.ssa_id},
                                       {"py_line", ins.py_line}});
                dict_set_steal(ad, "bytes", PyUnicode_FromString(ins.hex_bytes.c_str()));
                dict_set_steal(ad, "asm", PyUnicode_FromString(ins.mnemonic.c_str()));
            }
            PyList_SET_ITEM(asm_list, static_cast<Py_ssize_t>(i), ad ? ad : PyDict_New());
        }
        dict_set_steal(d, "ir_asm_map", asm_list);
    }
    dict_set_steal(d, "lowered_intrinsics", PyList_New(0));
    dict_set_steal(d, "missed_optimizations", PyList_New(0));
    dict_set_steal(d, "compile_metrics",
                   metrics_to_pydict(ud.metrics, static_cast<prim::strip_mode>(ud.metrics.strip_mode)));
    return d;
}

PyObject* build_rejected_dry_run_dict(const char* arch_s, const char* err_msg) {
    PyObject* d = PyDict_New();
    if (d == nullptr) return nullptr;
    dict_set_steal(d, "ok", Py_NewRef(Py_False));
    dict_set_steal(d, "target", PyUnicode_FromString(arch_s));
    dict_set_steal(d, "error", PyUnicode_FromString(err_msg));
    dict_set_steal(d, "code_bytes", PyLong_FromLong(0));
    for (const char* k : {"flat_ssa", "reg_alloc", "ir_asm_map",
                          "lowered_intrinsics", "missed_optimizations"}) {
        dict_set_steal(d, k, PyList_New(0));
    }
    return d;
}

PyObject* build_inspect_dict(PyFunctionObject* fn) {
    FnMeta* m = find_fn_meta(fn);
    substrate::compiled_unit* pinned = nullptr;
    size_t live_entries = 0u;
    if (m != nullptr) {
        for (auto& sl : m->slots) {
            if (!sl.occupied.load(std::memory_order_acquire)) continue;
            ++live_entries;
            if (pinned == nullptr) pinned = substrate::try_pin_unit(sl.unit);
        }
    }
    size_t w_dicts = 0, w_types = 0, code_b = 0;
    PyObject* d = nullptr;
    if (pinned != nullptr && pinned->reclaim_ctx != nullptr) {
        const auto* ud = static_cast<const UnitRuntimeData*>(pinned->reclaim_ctx);
        w_dicts = ud->dict_deps.size();
        w_types = ud->type_deps.size();
        code_b  = uint32_t{ud->metrics.hot_code_bytes} + uint32_t{ud->metrics.cold_code_bytes};
        d = build_unit_dict(*ud);
        substrate::release_unit_pin(pinned);
        if (d == nullptr) return nullptr;
        dict_set_steal(d, "compiled", Py_NewRef(Py_True));
    } else {
        d = PyDict_New();
        if (d == nullptr) return nullptr;
        dict_set_steal(d, "compiled", Py_NewRef(Py_False));
        for (const char* k : {"flat_ssa", "reg_alloc", "ir_asm_map", "lowered_intrinsics"})
            dict_set_steal(d, k, PyList_New(0));
        dict_set_steal(d, "compile_metrics",
                       metrics_to_pydict(prim::compile_metrics{}, V16_STRIP_MODE_NONE));
    }
    const bool bound   = fn != nullptr && (fn->vectorcall == &warmup_vectorcall ||
                                           fn->vectorcall == &jit_vectorcall);
    const bool exp_jit = m != nullptr && m->explicit_jit.load();
    const bool dem     = m != nullptr && m->demoted.load();
    const bool act     = bound && !dem && runtime_disable_depth() == 0u &&
                         (exp_jit || is_runtime_enabled()) &&
                         (live_entries > 0u || !(m && m->ever_invalidated.load()));
    dict_set_steal(d, "schema", PyUnicode_FromString("v16.inspect.v2"));
    dict_set_steal(d, "active", PyBool_FromLong(act ? 1 : 0));
    dict_set_steal(d, "explicit_jit", PyBool_FromLong(exp_jit ? 1 : 0));
    dict_set_steal(d, "vectorcall_bound", PyBool_FromLong(bound ? 1 : 0));
    dict_set_steal(d, "demoted", PyBool_FromLong(dem ? 1 : 0));
    dict_set_steal(d, "invalidated", PyBool_FromLong((m && m->ever_invalidated.load()) ? 1 : 0));
    dict_set_u64_rows(d, {
        {"calls", m ? m->call_count.load() : 0ULL},
        {"call_count", m ? m->call_count.load() : 0ULL},
        {"native_calls", m ? m->fn_native_calls.load() : 0ULL},
        {"bailout_calls", m ? m->fn_bailout_calls.load() : 0ULL},
        {"entries", live_entries},
        {"dep_epoch", m ? m->dep_epoch.load() : 1ULL},
        {"recompile_epoch", m ? m->recompile_epoch.load() : 0ULL},
        {"watched_dicts", w_dicts},
        {"watched_types", w_types},
        {"code_bytes", code_b},
    });
    if (PyObject* deps = PyDict_New()) {
        dict_set_u64_rows(deps, {{"watched_dicts", w_dicts}, {"watched_types", w_types}});
        dict_set_steal(d, "deps", deps);
    }
    return d;
}

PyObject* build_compiled_units_list() {
    auto& st = reg();
    std::vector<substrate::compiled_unit*> snap;
    {
        LockGuard wg(st.watch_lock);
        for (substrate::compiled_unit* u : st.live_units) {
            std::atomic<substrate::compiled_unit*> ref{u};
            if (auto* p = substrate::try_pin_unit(ref)) snap.push_back(p);
        }
    }
    PyObject* lst = PyList_New(0);
    for (substrate::compiled_unit* u : snap) {
        if (lst != nullptr && u->reclaim_ctx != nullptr) {
            const auto* ud = static_cast<const UnitRuntimeData*>(u->reclaim_ctx);
            if (PyObject* row = PyDict_New()) {
                dict_set_u64_rows(row, {
                    {"seq", ud->compile_seq},
                    {"code_bytes", uint32_t{ud->metrics.hot_code_bytes} +
                                       uint32_t{ud->metrics.cold_code_bytes}},
                    {"firstlineno", static_cast<uint64_t>(ud->firstlineno)},
                });
                dict_set_steal(row, "qualname", PyUnicode_FromString(ud->qualname.c_str()));
                dict_set_steal(row, "filename", PyUnicode_FromString(ud->filename.c_str()));
                (void)PyList_Append(lst, row);
                Py_DECREF(row);
            }
        }
        substrate::release_unit_pin(u);
    }
    return lst;
}

PyObject* build_top_bailouts_list() {
    auto& st = reg();
    std::vector<BailoutEntry> copy;
    {
        LockGuard g(st.metrics_lock);
        copy = st.bailouts;
    }
    std::sort(copy.begin(), copy.end(),
              [](const auto& a, const auto& b) { return a.count > b.count; });
    PyObject* lst = PyList_New(static_cast<Py_ssize_t>(copy.size()));
    if (lst == nullptr) return nullptr;
    for (size_t i = 0; i < copy.size(); ++i) {
        PyObject* row = PyDict_New();
        if (row != nullptr) {
            dict_set_steal(row, "qualname", PyUnicode_FromString(copy[i].qualname.c_str()));
            dict_set_steal(row, "reason",
                           PyUnicode_FromString(reject_reason_label(copy[i].reason)));
            dict_set_steal(row, "count", PyLong_FromUnsignedLongLong(copy[i].count));
        }
        PyList_SET_ITEM(lst, static_cast<Py_ssize_t>(i), row ? row : PyDict_New());
    }
    return lst;
}

PyObject* build_memory_report_dict() {
    const auto p = substrate::get_code_pool_stats();
    PyObject* d = PyDict_New();
    if (d == nullptr) return nullptr;
    const int am = reg().alloc_mode.load(std::memory_order_relaxed);
    const char* am_s = substrate::get_alloc_mode() == substrate::alloc_mode::quarantine_poison
        ? "quarantine_poison" : (am == 1 ? "stock" : (am == 2 ? "manual" : "auto"));
    dict_set_steal(d, "allocator_mode", PyUnicode_FromString(am_s));
    dict_set_u64_rows(d, {
        {"slab_bytes", substrate::CODE_SLAB_BYTES},
        {"subpage_bytes", p.subpage_bytes},
        {"active_slabs", p.active_slabs},
        {"recycled_subpages", p.recycled_subpages},
        {"quarantined_subpages", p.quarantined_subpages},
        {"live_units", p.live_units},
        {"unit_allocs", p.unit_allocs},
        {"unit_reclaims", p.unit_reclaims},
    });
    return d;
}

} // namespace v16::py
