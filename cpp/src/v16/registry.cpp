// SPDX-License-Identifier: MIT
#include "registry.hpp"

#include "runtime_bridge.hpp"
#include "vectorcall_dispatch.hpp"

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

struct alignas(64) Shard {
    PyMutex                                     mu{};
    stria::flat_map<PyFunctionObject*, FnMeta*> entries;
};

struct WatchSubNode {
    void*         key{};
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
    for (WatchSubNode* nxt = nullptr; n; n = nxt) nxt = n->next, delete n;
}

void reset_meta_counters(FnMeta* m, bool clear_override) noexcept {
    if (clear_override) m->warmup_override.store(-1, std::memory_order_relaxed);
    for (auto& k : m->rejected_param_keys) k.store(0, std::memory_order_release);
    for (auto& s : m->native_stripes) s.count.store(0, std::memory_order_relaxed);
    m->warmup_calls.store(0, std::memory_order_relaxed);
    m->native_calls.store(0, std::memory_order_relaxed);
    m->bailout_calls.store(0, std::memory_order_relaxed);
    m->deopt_count.store(0, std::memory_order_relaxed);
    m->compiling.store(false, std::memory_order_release);
    m->demoted.store(false, std::memory_order_release);
    m->verifying.store(false, std::memory_order_release);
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
                uint8_t*       c = base + i * kSlot;
                const uint64_t m = reinterpret_cast<uint64_t>(&metas[i]);
                c[0] = 0x49, c[1] = 0xB8, std::memcpy(c + 2, &m, 8);
                c[10] = 0x48, c[11] = 0xB8, std::memcpy(c + 12, &t, 8);
                c[20] = 0xFF, c[21] = 0xE0;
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
    reset_meta_counters(m, true);
    m->dep_epoch.fetch_add(1, std::memory_order_acq_rel);
    return m;
}

/// Detach compiled units from meta into batch; returns false when batch is full.
bool detach_into_batch(FnMeta* meta, DeferredReleaseBatch& batch) noexcept {
    if (!meta) return true;
    meta->dep_epoch.fetch_add(1, std::memory_order_acq_rel);
    for (auto& s : meta->sig_table) {
        if (s.unit.load(std::memory_order_acquire) && batch.unit_count == std::size(batch.units))
            return false;
        s.entry_pc.store(0, std::memory_order_release);
        s.key_bits.store(0, std::memory_order_release);
        if (auto* u = s.unit.exchange(nullptr, std::memory_order_acq_rel)) {
            u->detached.store(1, std::memory_order_release);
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
                *link = n->next, n->next = dead, dead = n;
            } else {
                link = &(*link)->next;
            }
        }
    }
    PyMutex_Unlock(&watch_mu);
    free_watch_list(dead);
}

/// Invalidate functions subscribed to a mutated or deallocated dictionary.
int dict_changed(PyDict_WatchEvent ev, PyObject* dict, PyObject*, PyObject*) {
    const bool drop = ev == PyDict_EVENT_DEALLOCATED;
    for (bool more = true; more;) {
        DeferredReleaseBatch batch{};
        WatchSubNode*        dead = nullptr;
        more                      = false;
        PyMutex_Lock(&watch_mu);
        for (auto** link = &dict_subs[watch_bucket(dict)]; *link;) {
            auto* n = *link;
            if (n->key != dict) {
                link = &n->next;
                continue;
            }
            if (!detach_into_batch(n->meta, batch)) {
                more = true;
                break;
            }
            if (drop)
                *link = n->next, n->next = dead, dead = n;
            else
                link = &n->next;
            if (batch.unit_count == std::size(batch.units)) {
                for (auto* r = *link; r && !more; r = r->next) more = (r->key == dict);
                if (more) break;
            }
        }
        PyMutex_Unlock(&watch_mu);
        drain_deferred_releases(batch);
        free_watch_list(dead);
    }
    return 0;
}

/// Handle function creation, code/default mutation, and destruction callbacks.
int function_changed(PyFunction_WatchEvent ev, PyFunctionObject* fn, PyObject*) {
    if (ev == PyFunction_EVENT_DESTROY) {
        FnMeta* meta = nullptr;
        auto&   sh   = shard_of(fn);
        PyMutex_Lock(&sh.mu);
        if (auto it = sh.entries.find(fn); it != sh.entries.end()) {
            meta     = it->second;
            meta->fn = nullptr;
            sh.entries.erase(it);
        }
        PyMutex_Unlock(&sh.mu);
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
            for (auto& k : m->rejected_param_keys) k.store(0, std::memory_order_release);
            m->warmup_calls.store(0, std::memory_order_relaxed);
            m->deopt_count.store(0, std::memory_order_relaxed);
            m->demoted.store(false, std::memory_order_release);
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
        const uint32_t tid    = next_stripe.fetch_add(1, std::memory_order_relaxed);
        slot.exclusive_stripe = tid < 64u;
        slot.stripe_idx       = tid & 63u;
        std::lock_guard lk(call_slots_mu);
        slot.next = call_slots, call_slots = &slot;
    }
    ~ThreadSlotReg() {
        std::lock_guard lk(call_slots_mu);
        auto**          p = &call_slots;
        while (*p && *p != &slot) p = &(*p)->next;
        if (*p == &slot) *p = slot.next;
    }
};

}   // namespace

bool process_jit_enabled() noexcept { return process_enabled.load(std::memory_order_acquire); }
bool process_verification_allowed() noexcept {
    return verify_allowed.load(std::memory_order_acquire);
}

void set_process_jit_enabled(bool on, int32_t warmup, bool allow_verify) noexcept {
    if (warmup >= 0) process_warmup.store(warmup, std::memory_order_relaxed);
    verify_allowed.store(allow_verify, std::memory_order_release);
    process_enabled.store(on, std::memory_order_release);
}

FnMeta* register_process_function(PyFunctionObject* fn) noexcept {
    auto*         meta = ensure_fn_meta_fast(fn, &jit_vectorcall_meta, &py_vectorcall_trampoline);
    const int32_t w    = process_warmup.load(std::memory_order_relaxed);
    if (meta && w >= 0) meta->warmup_override.store(w, std::memory_order_relaxed);
    return meta;
}

uint64_t FnMeta::total_native_calls() const noexcept {
    uint64_t sum = native_calls.load(std::memory_order_relaxed);
    for (const auto& s : native_stripes) sum += s.count.load(std::memory_order_relaxed);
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
    std::atomic_ref<vectorcallfunc>(fn->vectorcall).store(dst, std::memory_order_release);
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
                    busy = s->active_unit.load(std::memory_order_acquire) == batch.units[i];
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
    auto& sh = shard_of(fn);
    PyMutex_Lock(&sh.mu);
    auto    it  = sh.entries.find(fn);
    FnMeta* res = it == sh.entries.end() ? nullptr : it->second;
    PyMutex_Unlock(&sh.mu);
    return res;
}

FnMeta* ensure_fn_meta_fast(
    PyFunctionObject* fn, MetaVectorcallFn meta_target, vectorcallfunc fallback
) noexcept {
    if (!fn || !meta_target) return nullptr;
    if (auto* found = lookup_fn_meta(fn)) return found;
    FnMeta* cand = acquire_fn_meta(meta_target);
    if (!cand) return nullptr;
    if (!cand->stub_vectorcall && !fallback) return recycle_fn_meta(cand), nullptr;
    cand->fn               = fn;
    cand->stock_vectorcall = fn->vectorcall;
    auto& sh               = shard_of(fn);
    PyMutex_Lock(&sh.mu);
    auto [it, ok] = sh.entries.try_emplace(fn, cand);
    FnMeta* res   = it->second;
    PyMutex_Unlock(&sh.mu);
    if (!ok) return recycle_fn_meta(cand), res;
    publish_vectorcall(fn, cand->stub_vectorcall ? cand->stub_vectorcall : fallback);
    return cand;
}

bool install_sig_slot(
    FnMeta*                   meta,
    uint64_t                  key,
    substrate::compiled_unit* u,
    uint8_t                   arity,
    uint8_t                   rets,
    uint64_t                  expected_epoch
) noexcept {
    if (!meta || !u || key == 0) return false;
    PyMutex_Lock(&watch_mu);
    bool installed = false;
    if (meta->dep_epoch.load(std::memory_order_acquire) == expected_epoch) {
        for (auto& s : meta->sig_table) {
            uint64_t zero = 0;
            if (s.key_bits.compare_exchange_strong(zero, key, std::memory_order_acq_rel)) {
                s.arity = arity, s.ret_count = rets;
                s.unit.store(u, std::memory_order_release);
                const auto pc = reinterpret_cast<uint64_t>(u->entry_ptrs[0]);
                s.entry_pc.store(pc, std::memory_order_release);
                installed = true;
                break;
            }
        }
    }
    PyMutex_Unlock(&watch_mu);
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
        meta->demoted.store(true, std::memory_order_release);
        publish_vectorcall(meta->fn, meta->stock_vectorcall);
    }
}

bool subscribe_dict_watch(PyObject* dict_obj, FnMeta* meta) noexcept {
    if (!dict_obj || dict_watcher < 0 || PyDict_Watch(dict_watcher, dict_obj) < 0) return false;
    auto* cand = new (std::nothrow) WatchSubNode{dict_obj, meta, nullptr};
    if (!cand) return false;
    auto& head = dict_subs[watch_bucket(dict_obj)];
    PyMutex_Lock(&watch_mu);
    for (auto* n = head; n; n = n->next) {
        if (n->key == dict_obj && n->meta == meta) {
            PyMutex_Unlock(&watch_mu);
            return delete cand, true;
        }
    }
    cand->next = head, head = cand;
    PyMutex_Unlock(&watch_mu);
    return true;
}

RegistryStats registry_collect_stats(bool reset) noexcept {
    RegistryStats out{};
    for (auto& sh : shards) {
        PyMutex_Lock(&sh.mu);
        sh.entries.for_each([&](const auto&, FnMeta* m) {
            for (const auto& s : m->sig_table) {
                if (s.unit.load(std::memory_order_acquire)) {
                    ++out.compiled_fns;
                    break;
                }
            }
            out.native_calls += m->total_native_calls();
            out.bailout_calls += m->bailout_calls.load(std::memory_order_relaxed);
            if (reset) {
                m->native_calls.store(0, std::memory_order_relaxed);
                m->bailout_calls.store(0, std::memory_order_relaxed);
                for (auto& st : m->native_stripes) st.count.store(0, std::memory_order_relaxed);
            }
        });
        PyMutex_Unlock(&sh.mu);
    }
    return out;
}

}   // namespace v16::py
