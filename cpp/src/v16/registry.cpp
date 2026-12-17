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
    FnMeta*                                     retired_head{};
};

struct WatchSubNode {
    void*         key{};
    FnMeta*       meta{};
    WatchSubNode* next{};
};

Shard                    shards[16];
PyMutex                  watch_mu{};
WatchSubNode*            dict_subs[256]{};
std::mutex               stub_mu;
std::mutex               call_slots_mu;
ThreadCallSlot*          call_slots = nullptr;
std::atomic<uint32_t>    next_stripe{0};
__thread ThreadCallSlot* g_tls_slot __attribute__((tls_model("initial-exec"))) = nullptr;
bool                     membarrier_ok                                         = false;
int                      dict_watcher                                          = -1;
int                      func_watcher                                          = -1;
std::atomic<bool>        process_enabled{false};
std::atomic<int32_t>     process_warmup{-1};
std::atomic<bool>        verify_allowed{true};

Shard& shard_of(PyFunctionObject* fn) noexcept {
    return shards[(reinterpret_cast<uintptr_t>(fn) >> 4) & 15u];
}
size_t watch_bucket(void* k) noexcept { return (reinterpret_cast<uintptr_t>(k) >> 4) & 255u; }

void free_watch_list(WatchSubNode* n) noexcept {
    while (n) {
        auto* next = n->next;
        delete n;
        n = next;
    }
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
            if (!detach_into_batch(n->meta, batch)
                || (batch.unit_count == std::size(batch.units) && n->next
                    && n->next->key == dict)) {
                more = true;
                break;
            }
            if (drop) {
                *link   = n->next;
                n->next = dead;
                dead    = n;
            } else {
                link = &n->next;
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
            meta               = it->second;
            meta->fn           = nullptr;
            meta->next_retired = sh.retired_head;
            sh.retired_head    = meta;
            sh.entries.erase(it);
        }
        PyMutex_Unlock(&sh.mu);
        if (meta) {
            scrub_dict_subs(meta);
            DeferredReleaseBatch batch{};
            detach_into_batch(meta, batch);
            drain_deferred_releases(batch);
        }
    } else if (ev == PyFunction_EVENT_CREATE && process_jit_enabled()) {
        (void)register_process_function(fn);
    } else if (
        ev == PyFunction_EVENT_MODIFY_CODE || ev == PyFunction_EVENT_MODIFY_DEFAULTS
        || ev == PyFunction_EVENT_MODIFY_KWDEFAULTS
    ) {
        if (auto* meta = lookup_fn_meta(fn)) invalidate_fn_meta(meta, false);
    }
    return 0;
}

#if defined(__x86_64__) && defined(__linux__)
/// Emit a 22-byte x86-64 tail-jump trampoline binding r8 = meta.
vectorcallfunc make_meta_stub(FnMeta* meta, MetaVectorcallFn target) noexcept {
    constexpr size_t kPage = 64u * 1024u;
    std::lock_guard  lk(stub_mu);
    void* p = mmap(nullptr, kPage, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return nullptr;
    auto*          c = static_cast<uint8_t*>(p);
    const uint64_t m = reinterpret_cast<uint64_t>(meta), t = reinterpret_cast<uint64_t>(target);
    c[0] = 0x49;
    c[1] = 0xB8;
    std::memcpy(c + 2, &m, 8);
    c[10] = 0x48;
    c[11] = 0xB8;
    std::memcpy(c + 12, &t, 8);
    c[20] = 0xFF;
    c[21] = 0xE0;
    if (mprotect(p, kPage, PROT_READ | PROT_EXEC) != 0) return munmap(p, kPage), nullptr;
    __builtin___clear_cache(reinterpret_cast<char*>(p), reinterpret_cast<char*>(p) + 22);
    return reinterpret_cast<vectorcallfunc>(p);
}
#else
vectorcallfunc make_meta_stub(FnMeta*, MetaVectorcallFn) noexcept { return nullptr; }
#endif

struct ThreadSlotReg {
    ThreadCallSlot slot{};
    ThreadSlotReg() noexcept {
        const uint32_t tid    = next_stripe.fetch_add(1, std::memory_order_relaxed);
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

/// Query whether process-wide JIT dispatch is active.
bool process_jit_enabled() noexcept { return process_enabled.load(std::memory_order_acquire); }

/// Query whether audit verification may compile while process JIT is paused.
bool process_verification_allowed() noexcept {
    return verify_allowed.load(std::memory_order_acquire);
}

/// Update global JIT enablement, warmup threshold, and verification permission.
void set_process_jit_enabled(bool on, int32_t warmup, bool allow_verify) noexcept {
    if (warmup >= 0) process_warmup.store(warmup, std::memory_order_relaxed);
    verify_allowed.store(allow_verify, std::memory_order_release);
    process_enabled.store(on, std::memory_order_release);
}

/// Attach a Python function to the process-wide JIT vectorcall registry.
FnMeta* register_process_function(PyFunctionObject* fn) noexcept {
    auto*         meta = ensure_fn_meta_fast(fn, &jit_vectorcall_meta, &py_vectorcall_trampoline);
    const int32_t w    = process_warmup.load(std::memory_order_relaxed);
    if (meta && w >= 0) meta->warmup_override.store(w, std::memory_order_relaxed);
    return meta;
}

/// Sum shared and per-thread striped native execution counters.
uint64_t FnMeta::total_native_calls() const noexcept {
    uint64_t sum = native_calls.load(std::memory_order_relaxed);
    for (const auto& s : native_stripes) sum += s.count.load(std::memory_order_relaxed);
    return sum;
}

/// Return the calling thread's hazard-pointer and counter-stripe slot.
ThreadCallSlot& current_thread_call_slot() noexcept {
    if (g_tls_slot) return *g_tls_slot;
    thread_local ThreadSlotReg reg;
    return *(g_tls_slot = &reg.slot);
}

/// Return true if SYS_membarrier expedited synchronization is active.
bool membarrier_fast_path_enabled() noexcept { return membarrier_ok; }

/// Atomically publish a vectorcall function pointer onto fn.
void publish_vectorcall(PyFunctionObject* fn, vectorcallfunc dst) noexcept {
#ifdef Py_GIL_DISABLED
    std::atomic_ref<vectorcallfunc>(fn->vectorcall).store(dst, std::memory_order_release);
#else
    PyFunction_SetVectorcall(fn, dst);
#endif
}

/// Quiesce in-flight threads and release detached compiled units outside locks.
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
                for (auto* s = call_slots; s; s = s->next)
                    if (s->active_unit.load(std::memory_order_acquire) == batch.units[i])
                        busy = true;
            }
            if (busy) std::this_thread::yield();
        }
        substrate::release_unit_pin(batch.units[i]);
    }
    batch.unit_count = 0;
}

/// Initialize small-int cache, expedited membarrier, and CPython watchers.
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

/// Look up registered FnMeta for fn in its hash shard.
FnMeta* lookup_fn_meta(PyFunctionObject* fn) noexcept {
    if (!fn) return nullptr;
    auto& sh = shard_of(fn);
    PyMutex_Lock(&sh.mu);
    auto    it  = sh.entries.find(fn);
    FnMeta* res = it == sh.entries.end() ? nullptr : it->second;
    PyMutex_Unlock(&sh.mu);
    return res;
}

/// Register FnMeta for fn and publish an RX metadata stub or fallback trampoline.
FnMeta* ensure_fn_meta_fast(
    PyFunctionObject* fn, MetaVectorcallFn meta_target, vectorcallfunc fallback
) noexcept {
    if (!fn || !meta_target) return nullptr;
    if (auto* found = lookup_fn_meta(fn)) return found;
    auto* cand = new (std::nothrow) FnMeta{};
    if (!cand) return nullptr;
    cand->fn               = fn;
    cand->stock_vectorcall = fn->vectorcall;
    cand->stub_vectorcall  = make_meta_stub(cand, meta_target);
    if (!cand->stub_vectorcall && !fallback) return delete cand, nullptr;
    auto& sh = shard_of(fn);
    PyMutex_Lock(&sh.mu);
    auto [it, ok] = sh.entries.try_emplace(fn, cand);
    FnMeta* res   = it->second;
    PyMutex_Unlock(&sh.mu);
    if (!ok) return delete cand, res;
    publish_vectorcall(fn, cand->stub_vectorcall ? cand->stub_vectorcall : fallback);
    return cand;
}

/// Publish a newly compiled unit into the first empty SigSlot on meta.
bool install_sig_slot(
    FnMeta* meta, uint64_t key, substrate::compiled_unit* u, uint8_t arity, uint8_t rets
) noexcept {
    if (!meta || !u || key == 0) return false;
    for (auto& s : meta->sig_table) {
        uint64_t zero = 0;
        if (s.key_bits.compare_exchange_strong(zero, key, std::memory_order_acq_rel)) {
            s.arity     = arity;
            s.ret_count = rets;
            s.unit.store(u, std::memory_order_release);
            s.entry_pc.store(
                reinterpret_cast<uint64_t>(u->entry_ptrs[0]), std::memory_order_release
            );
            return true;
        }
    }
    return false;
}

/// Invalidate all compiled slots on meta and optionally restore stock vectorcall.
void invalidate_fn_meta(FnMeta* meta, bool demote) noexcept {
    if (!meta) return;
    DeferredReleaseBatch batch{};
    detach_into_batch(meta, batch);
    drain_deferred_releases(batch);
    if (demote) {
        meta->demoted.store(true, std::memory_order_release);
        publish_vectorcall(meta->fn, meta->stock_vectorcall);
    }
}

/// Subscribe meta to invalidation when dict_obj mutates.
bool subscribe_dict_watch(PyObject* dict_obj, FnMeta* meta) noexcept {
    if (dict_watcher < 0 || PyDict_Watch(dict_watcher, dict_obj) < 0) return false;
    auto* cand = new (std::nothrow) WatchSubNode{dict_obj, meta, nullptr};
    if (!cand) return false;
    auto& head = dict_subs[watch_bucket(dict_obj)];
    PyMutex_Lock(&watch_mu);
    for (auto* n = head; n; n = n->next) {
        if (n->key == dict_obj && n->meta == meta) {
            PyMutex_Unlock(&watch_mu);
            delete cand;
            return true;
        }
    }
    cand->next = head;
    head       = cand;
    PyMutex_Unlock(&watch_mu);
    return true;
}

/// Count registered functions currently holding at least one compiled SigSlot.
size_t registry_compiled_fn_count() noexcept {
    size_t n = 0;
    for (auto& sh : shards) {
        PyMutex_Lock(&sh.mu);
        sh.entries.for_each([&](const auto&, FnMeta* m) {
            for (auto& s : m->sig_table) {
                if (s.unit.load(std::memory_order_acquire)) {
                    ++n;
                    break;
                }
            }
        });
        PyMutex_Unlock(&sh.mu);
    }
    return n;
}

}   // namespace v16::py
