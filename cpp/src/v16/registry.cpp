// SPDX-License-Identifier: MIT
#include "registry.hpp"

#include "runtime_bridge.hpp"
#include "vectorcall_dispatch.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <mutex>
#include <new>
#include <thread>

#if defined(__linux__)
#include <linux/membarrier.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace v16::py {
namespace {

constexpr auto acq = std::memory_order_acquire, rel = std::memory_order_release;
constexpr auto rlx = std::memory_order_relaxed, ar = std::memory_order_acq_rel;
struct Lock {
    PyMutex& mu;
    explicit Lock(PyMutex& m) : mu(m) { PyMutex_Lock(&mu); }
    ~Lock() { PyMutex_Unlock(&mu); }
};

struct alignas(64) Shard {
    PyMutex                                     mu{};
    stria::flat_map<PyFunctionObject*, FnMeta*> entries;
};

struct WatchSubNode {
    PyObject*     dict_obj{};
    PyObject*     key_obj{};
    FnMeta*       meta{};
    WatchSubNode* next{};
};

Shard                    shards[16];
PyMutex                  watch_mu{};
WatchSubNode*            dict_subs[256]{};
std::mutex               stub_mu, call_slots_mu;
FnMeta*                  retired_meta_head = nullptr;
ThreadCallSlot*          call_slots        = nullptr;
std::atomic<uint32_t>    next_stripe{0};
__thread ThreadCallSlot* g_tls_slot __attribute__((tls_model("initial-exec"))) = nullptr;
bool                     membarrier_ok                                         = false;
int                      dict_watcher = -1, func_watcher = -1;
std::atomic<bool>        process_enabled{false}, verify_allowed{true};
std::atomic<int32_t>     process_warmup{-1};

Shard& shard_of(PyFunctionObject* fn) noexcept {
    return shards[(reinterpret_cast<uintptr_t>(fn) >> 4) & 15u];
}
size_t watch_bucket(void* k) noexcept { return (reinterpret_cast<uintptr_t>(k) >> 4) & 255u; }

void free_watch_list(WatchSubNode* n) noexcept {
    while (n) {
        auto* next = n->next;
        Py_XDECREF(n->key_obj);
        delete n;
        n = next;
    }
}

void reset_compile_state(FnMeta* m) noexcept {
    for (auto& k : m->rejected_param_keys) k.store(0, rel);
    for (auto* c : {&m->warmup_calls, &m->deopt_count}) c->store(0, rlx);
    m->demoted.store(false, rel);
}

void reset_meta_counters(FnMeta* m) noexcept {
    reset_compile_state(m);
    m->warmup_override.store(-1, rlx);
    for (auto& s : m->native_stripes) s.count.store(0, rlx);
    for (auto* c : {&m->native_calls, &m->bailout_calls}) c->store(0, rlx);
    for (auto* c : {&m->compiling, &m->verifying}) c->store(false, rel);
}

void recycle_fn_meta(FnMeta* m) noexcept {
    if (!m) return;
    std::lock_guard lk(stub_mu);
    m->fn             = nullptr;
    m->next_retired   = retired_meta_head;
    retired_meta_head = m;
}

/// Acquire a recycled FnMeta or batch-allocate 128 FnMetas sharing one immutable 4 KiB RX page.
FnMeta* acquire_fn_meta(MetaVectorcallFn target) noexcept {
    std::lock_guard lk(stub_mu);
    if (!retired_meta_head) {
        constexpr size_t kBatch = 128u, kSlot = 32u, kPage = kBatch * kSlot;
        auto*            metas = new (std::nothrow) FnMeta[kBatch]{};
        if (!metas) return nullptr;
#if defined(__x86_64__) && defined(__linux__)
        void* p = mmap(nullptr, kPage, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p != MAP_FAILED) {
            auto*          base = static_cast<uint8_t*>(p);
            const uint64_t t    = reinterpret_cast<uint64_t>(target);
            for (size_t i = 0; i < kBatch; ++i) {
                uint8_t*          c           = base + i * kSlot;
                const uint64_t    m           = reinterpret_cast<uint64_t>(&metas[i]);
                constexpr uint8_t stub[kSlot] = {0x49, 0xB8, 0, 0, 0, 0, 0, 0, 0, 0,    0x48,
                                                 0xB8, 0,    0, 0, 0, 0, 0, 0, 0, 0xFF, 0xE0};
                std::memcpy(c, stub, kSlot);
                std::memcpy(c + 2, &m, 8);
                std::memcpy(c + 12, &t, 8);
                metas[i].stub_vectorcall = reinterpret_cast<vectorcallfunc>(c);
            }
            if (mprotect(p, kPage, PROT_READ | PROT_EXEC) == 0) {
                __builtin___clear_cache(static_cast<char*>(p), static_cast<char*>(p) + kPage);
            } else {
                munmap(p, kPage);
                for (size_t i = 0; i < kBatch; ++i) metas[i].stub_vectorcall = nullptr;
            }
        }
#else
        (void)target;
#endif
        for (size_t i = kBatch; i-- > 0;) {
            metas[i].next_retired = retired_meta_head;
            retired_meta_head     = &metas[i];
        }
    }
    FnMeta* m         = retired_meta_head;
    retired_meta_head = m->next_retired;
    m->next_retired   = nullptr;
    reset_meta_counters(m);
    m->dep_epoch.fetch_add(1, ar);
    return m;
}

/// Detach compiled units from meta into batch; returns false when batch is full.
bool detach_into_batch(FnMeta* meta, DeferredReleaseBatch& batch) noexcept {
    if (!meta) return true;
    meta->dep_epoch.fetch_add(1, ar);
    for (auto& s : meta->sig_table) {
        if (s.unit.load(acq) && batch.unit_count == std::size(batch.units)) return false;
        s.entry_pc.store(0, rel);
        s.key_bits.store(0, rel);
        if (auto* u = s.unit.exchange(nullptr, ar)) {
            u->detached.store(1, rel);
            batch.units[batch.unit_count++] = u;
        }
    }
    return true;
}

/// Unlink all dict watcher subscriptions pointing to meta.
void scrub_dict_subs(FnMeta* meta) noexcept {
    WatchSubNode* dead = nullptr;
    PyMutex_Lock(&watch_mu);
    for (auto*& bucket : dict_subs) {
        for (auto** link = &bucket; *link;) {
            if ((*link)->meta == meta) {
                auto* n = *link;
                *link   = n->next;
                n->next = dead;
                dead    = n;
            } else {
                link = &(*link)->next;
            }
        }
    }
    PyMutex_Unlock(&watch_mu);
    free_watch_list(dead);
}

/// Invalidate matching dependencies, consuming subscriptions so each batch advances.
int dict_changed(PyDict_WatchEvent ev, PyObject* dict, PyObject* key, PyObject*) {
    const bool all = !key || ev == PyDict_EVENT_DEALLOCATED || ev == PyDict_EVENT_CLEARED;
    bool       more;
    do {
        DeferredReleaseBatch batch{};
        WatchSubNode*        dead = nullptr;
        more                      = false;
        PyMutex_Lock(&watch_mu);
        for (auto** link = &dict_subs[watch_bucket(dict)]; *link;) {
            auto* n = *link;
            // Unicode comparison never invokes Python while holding the subscription lock.
            const bool match = all || !n->key_obj || n->key_obj == key || !PyUnicode_CheckExact(key)
                               || !PyUnicode_CheckExact(n->key_obj)
                               || PyUnicode_Compare(n->key_obj, key) == 0;
            if (n->dict_obj != dict || !match) {
                link = &n->next;
                continue;
            }
            if (!detach_into_batch(n->meta, batch)) {
                more = true;
                break;
            }
            *link   = n->next;
            n->next = dead;
            dead    = n;
        }
        PyMutex_Unlock(&watch_mu);
        drain_deferred_releases(batch);
        free_watch_list(dead);
    } while (more);
    return 0;
}

/// Handle function creation, code/default mutation, and destruction callbacks.
int function_changed(PyFunction_WatchEvent ev, PyFunctionObject* fn, PyObject*) {
    if (ev == PyFunction_EVENT_DESTROY) {
        FnMeta* meta = nullptr;
        auto&   sh   = shard_of(fn);
        {
            Lock lock(sh.mu);
            if (auto it = sh.entries.find(fn); it != sh.entries.end()) {
                meta     = it->second;
                meta->fn = nullptr;
                sh.entries.erase(it);
            }
        }
        if (meta) {
            scrub_dict_subs(meta);
            DeferredReleaseBatch batch{};
            detach_into_batch(meta, batch);
            drain_deferred_releases(batch);
            recycle_fn_meta(meta);
        }
    } else if (ev == PyFunction_EVENT_CREATE && process_jit_enabled()) {
        (void)register_process_function(fn);
    } else if (
        ev == PyFunction_EVENT_MODIFY_CODE || ev == PyFunction_EVENT_MODIFY_DEFAULTS
        || ev == PyFunction_EVENT_MODIFY_KWDEFAULTS
    ) {
        if (auto* m = lookup_fn_meta(fn)) {
            invalidate_fn_meta(m, false);
            scrub_dict_subs(m);
            reset_compile_state(m);
            const vectorcallfunc cur = fn->vectorcall;
            if (cur && cur != m->stub_vectorcall && cur != &py_vectorcall_trampoline)
                m->stock_vectorcall = cur;
            publish_vectorcall(
                fn, m->stub_vectorcall ? m->stub_vectorcall : &py_vectorcall_trampoline
            );
        }
    }
    return 0;
}

struct ThreadSlotReg {
    ThreadCallSlot slot{};
    ThreadSlotReg() noexcept {
        const uint32_t tid    = next_stripe.fetch_add(1, rlx);
        slot.exclusive_stripe = tid < 64u;
        slot.stripe_idx       = tid & 63u;
        std::lock_guard lk(call_slots_mu);
        slot.next  = call_slots;
        call_slots = &slot;
    }
    ~ThreadSlotReg() {
        std::lock_guard lk(call_slots_mu);
        auto**          p = &call_slots;
        while (*p && *p != &slot) p = &(*p)->next;
        if (*p == &slot) *p = slot.next;
    }
};

}   // namespace

bool process_jit_enabled() noexcept { return process_enabled.load(acq); }
bool process_verification_allowed() noexcept { return verify_allowed.load(acq); }

void set_process_jit_enabled(bool on, int32_t warmup, bool allow_verify) noexcept {
    if (warmup >= 0) process_warmup.store(warmup, rlx);
    verify_allowed.store(allow_verify, rel);
    process_enabled.store(on, rel);
}

FnMeta* register_process_function(PyFunctionObject* fn) noexcept {
    auto*         meta = ensure_fn_meta_fast(fn, &jit_vectorcall_meta, &py_vectorcall_trampoline);
    const int32_t w    = process_warmup.load(rlx);
    if (meta && w >= 0) meta->warmup_override.store(w, rlx);
    return meta;
}

uint64_t FnMeta::total_native_calls() const noexcept {
    uint64_t sum = native_calls.load(rlx);
    for (const auto& s : native_stripes) sum += s.count.load(rlx);
    return sum;
}

ThreadCallSlot& current_thread_call_slot() noexcept {
    if (g_tls_slot) return *g_tls_slot;
    thread_local ThreadSlotReg reg;
    return *(g_tls_slot = &reg.slot);
}

bool membarrier_fast_path_enabled() noexcept { return membarrier_ok; }

void publish_vectorcall(PyFunctionObject* fn, vectorcallfunc dst) noexcept {
    if (!fn) return;
#ifdef Py_GIL_DISABLED
    std::atomic_ref<vectorcallfunc>(fn->vectorcall).store(dst, rel);
#else
    PyFunction_SetVectorcall(fn, dst);
#endif
}

void drain_deferred_releases(DeferredReleaseBatch& batch) noexcept {
    if (batch.unit_count == 0) return;
#if defined(__linux__) && defined(SYS_membarrier)
    if (membarrier_ok)
        (void)syscall(SYS_membarrier, MEMBARRIER_CMD_PRIVATE_EXPEDITED, 0, 0);
    else
        std::atomic_thread_fence(std::memory_order_seq_cst);
#else
    std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
    for (size_t i = 0; i < batch.unit_count; ++i) {
        for (bool busy = true; busy;) {
            busy = false;
            {
                std::lock_guard lk(call_slots_mu);
                for (auto* s = call_slots; s && !busy; s = s->next)
                    busy = s->active_unit.load(acq) == batch.units[i];
            }
            if (busy) std::this_thread::yield();
        }
        substrate::release_unit_pin(batch.units[i]);
    }
    batch.unit_count = 0;
}

void init_registry_watchers() {
    init_small_int_cache();
#if defined(__linux__) && defined(SYS_membarrier)
    membarrier_ok = syscall(SYS_membarrier, MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED, 0, 0) == 0;
#endif
    for (auto& sh : shards)
        if (sh.entries.bucket_count() == 0) sh.entries.reserve(4096);
    if (dict_watcher < 0) dict_watcher = PyDict_AddWatcher(dict_changed);
    if (func_watcher < 0) func_watcher = PyFunction_AddWatcher(function_changed);
}

FnMeta* lookup_fn_meta(PyFunctionObject* fn) noexcept {
    if (!fn) return nullptr;
    auto&      sh = shard_of(fn);
    Lock       lock(sh.mu);
    const auto it = sh.entries.find(fn);
    return it == sh.entries.end() ? nullptr : it->second;
}

FnMeta* ensure_fn_meta_fast(
    PyFunctionObject* fn, MetaVectorcallFn meta_target, vectorcallfunc fallback
) noexcept {
    if (!fn || !meta_target) return nullptr;
    if (auto* found = lookup_fn_meta(fn)) return found;
    FnMeta* cand = acquire_fn_meta(meta_target);
    if (!cand) return nullptr;
    if (!cand->stub_vectorcall && !fallback) {
        recycle_fn_meta(cand);
        return nullptr;
    }
    cand->fn               = fn;
    cand->stock_vectorcall = fn->vectorcall;
    auto& sh               = shard_of(fn);
    Lock  lock(sh.mu);
    auto [it, ok] = sh.entries.try_emplace(fn, cand);
    FnMeta* res   = it->second;
    if (!ok) {
        recycle_fn_meta(cand);
        return res;
    }
    publish_vectorcall(fn, cand->stub_vectorcall ? cand->stub_vectorcall : fallback);
    return cand;
}

bool install_sig_slot(
    FnMeta*                   meta,
    uint64_t                  key,
    substrate::compiled_unit* u,
    uint64_t                  expected_epoch,
    DictBinding               builtin
) noexcept {
    if (!meta || !u || key == 0) return false;
    bool installed = false;
    auto install   = [&] {
        Lock lock(watch_mu);
        if (meta->dep_epoch.load(acq) == expected_epoch) {
            for (auto& s : meta->sig_table) {
                uint64_t zero = 0;
                if (s.key_bits.compare_exchange_strong(zero, key, ar)) {
                    s.unit.store(u, rel);
                    const auto pc = reinterpret_cast<uint64_t>(u->entry_ptrs[0]);
                    s.entry_pc.store(pc, rel);
                    installed = true;
                    break;
                }
            }
        }
    };
    if (builtin.key) {
        auto* fn = meta->fn;
        Py_BEGIN_CRITICAL_SECTION2(fn->func_globals, fn->func_builtins);
        const bool valid
            = !PyDict_GetItemWithError(fn->func_globals, builtin.key)
              && PyDict_GetItemWithError(fn->func_builtins, builtin.key) == builtin.value;
        if (valid) install();
        Py_END_CRITICAL_SECTION2();
    } else {
        install();
    }
    return installed;
}

void invalidate_fn_meta(FnMeta* meta, bool demote) noexcept {
    if (!meta) return;
    DeferredReleaseBatch batch{};
    PyMutex_Lock(&watch_mu);
    (void)detach_into_batch(meta, batch);
    PyMutex_Unlock(&watch_mu);
    drain_deferred_releases(batch);
    if (demote) {
        meta->demoted.store(true, rel);
        publish_vectorcall(meta->fn, meta->stock_vectorcall);
    }
}

bool subscribe_dict_watch(PyObject* dict_obj, FnMeta* meta, PyObject* key) noexcept {
    if (!dict_obj || dict_watcher < 0 || PyDict_Watch(dict_watcher, dict_obj) < 0) return false;
    auto* cand = new (std::nothrow) WatchSubNode{dict_obj, Py_XNewRef(key), meta, nullptr};
    if (!cand) return false;
    auto& head = dict_subs[watch_bucket(dict_obj)];
    PyMutex_Lock(&watch_mu);
    bool found = false;
    for (auto* n = head; n && !found; n = n->next)
        found = n->dict_obj == dict_obj && n->meta == meta && n->key_obj == key;
    if (!found) {
        cand->next = head;
        head       = cand;
    }
    PyMutex_Unlock(&watch_mu);
    if (found) free_watch_list(cand);
    return true;
}

RegistryStats registry_collect_stats(bool reset) noexcept {
    RegistryStats out{};
    for (auto& sh : shards) {
        Lock lock(sh.mu);
        sh.entries.for_each([&](const auto&, FnMeta* m) {
            out.compiled_fns
                += std::any_of(std::begin(m->sig_table), std::end(m->sig_table), [](const auto& s) {
                       return s.unit.load(acq) != nullptr;
                   });
            out.native_calls += m->total_native_calls();
            out.bailout_calls += m->bailout_calls.load(rlx);
            if (reset) {
                m->native_calls.store(0, rlx);
                m->bailout_calls.store(0, rlx);
                for (auto& st : m->native_stripes) st.count.store(0, rlx);
            }
        });
    }
    return out;
}

}   // namespace v16::py
