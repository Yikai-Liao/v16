// SPDX-License-Identifier: MIT
#include "registry.hpp"

#include "runtime_bridge.hpp"
#include "vectorcall_dispatch.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <new>
#include <mutex>
#include <thread>

#if defined(__linux__)
#include <linux/membarrier.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace v16::py {
namespace {

/// Owns one independently locked shard of function metadata.
struct alignas(64) Shard {
    PyMutex                                     mu{};
    stria::flat_map<PyFunctionObject*, FnMeta*> entries;
    FnMeta*                                     retired_head{};
};

/// Intrusive subscription nodes are allocated before acquiring watch_mu.
struct WatchSubNode {
    void*         key{};
    FnMeta*       meta{};
    WatchSubNode* next{};
};
PyMutex       watch_mu{};
WatchSubNode* dict_sub_buckets[256]{};
WatchSubNode* type_sub_buckets[256]{};

size_t watch_bucket(void* key) noexcept { return (reinterpret_cast<uintptr_t>(key) >> 4) & 255; }

void delete_watch_nodes(WatchSubNode* nodes) noexcept {
    while (nodes) {
        auto* next = nodes->next;
        delete nodes;
        nodes = next;
    }
}
Shard                    shards[16];
std::mutex               stub_mu;
std::mutex               call_slots_mu;
ThreadCallSlot*          call_slots = nullptr;
std::atomic<uint32_t>    next_stripe{0};
__thread ThreadCallSlot* g_fast_tls_slot __attribute__((tls_model("initial-exec"))) = nullptr;
bool                     membarrier_enabled                                         = false;
int                      dict_watcher                                               = -1;
int                      type_watcher                                               = -1;
int                      function_watcher                                           = -1;
bool                     shards_reserved                                            = false;
std::atomic<bool>        process_enabled{false};
std::atomic<int32_t>     process_warmup{-1};
std::atomic<bool>        verification_allowed{true};

/// Publishes a vectorcall target using the appropriate CPython ABI path.
void publish_vectorcall_impl(PyFunctionObject* fn, vectorcallfunc target) noexcept {
#ifdef Py_GIL_DISABLED
    std::atomic_ref<vectorcallfunc>(fn->vectorcall).store(target, std::memory_order_release);
#else
    PyFunction_SetVectorcall(fn, target);
#endif
}

/// Detaches slots into a bounded batch, leaving remaining slots attached when full.
bool detach_meta_into_batch(FnMeta* meta, DeferredReleaseBatch& batch) noexcept {
    if (!meta) return true;
    meta->dep_epoch.fetch_add(1, std::memory_order_acq_rel);
    for (auto& slot : meta->sig_table) {
        if (slot.unit.load(std::memory_order_acquire) != nullptr
            && batch.unit_count == std::size(batch.units)) {
            return false;
        }
        slot.entry_pc.store(0, std::memory_order_release);
        slot.key_bits.store(0, std::memory_order_release);
        auto* unit = slot.unit.exchange(nullptr, std::memory_order_acq_rel);
        if (unit) {
            unit->detached.store(1, std::memory_order_release);
            batch.units[batch.unit_count++] = unit;
        }
    }
    return true;
}

/// Unlinks every subscription for metadata without allocating under watch_mu.
void scrub_subscriptions(FnMeta* meta) noexcept {
    WatchSubNode* free_head = nullptr;
    PyMutex_Lock(&watch_mu);
    for (auto* buckets : {dict_sub_buckets, type_sub_buckets}) {
        for (size_t i = 0; i < 256; ++i) {
            auto** link = &buckets[i];
            while (*link) {
                auto* node = *link;
                if (node->meta == meta) {
                    *link      = node->next;
                    node->next = free_head;
                    free_head  = node;
                } else {
                    link = &node->next;
                }
            }
        }
    }
    PyMutex_Unlock(&watch_mu);
    delete_watch_nodes(free_head);
}

/// Invalidates functions subscribed to a changed dictionary.
int dict_changed(PyDict_WatchEvent event, PyObject* dict, PyObject*, PyObject*) {
    if (event != PyDict_EVENT_ADDED && event != PyDict_EVENT_MODIFIED
        && event != PyDict_EVENT_DELETED && event != PyDict_EVENT_CLONED
        && event != PyDict_EVENT_CLEARED && event != PyDict_EVENT_DEALLOCATED)
        return 0;
    bool more;
    do {
        DeferredReleaseBatch batch{};
        more                    = false;
        WatchSubNode* free_head = nullptr;
        PyMutex_Lock(&watch_mu);
        auto** link = &dict_sub_buckets[watch_bucket(dict)];
        while (*link) {
            auto* node = *link;
            if (node->key != dict) {
                link = &node->next;
                continue;
            }
            detach_meta_into_batch(node->meta, batch);
            if (batch.unit_count == 64 && node->next && node->next->key == dict) {
                more = true;
                break;
            }
            if (event == PyDict_EVENT_DEALLOCATED && !more) {
                *link      = node->next;
                node->next = free_head;
                free_head  = node;
            } else
                link = &node->next;
        }
        PyMutex_Unlock(&watch_mu);
        drain_deferred_releases(batch);
        delete_watch_nodes(free_head);
    } while (more);
    return 0;
}

int type_changed(PyTypeObject* tp) {
    bool more;
    do {
        DeferredReleaseBatch batch{};
        more = false;
        PyMutex_Lock(&watch_mu);
        for (auto* node = type_sub_buckets[watch_bucket(tp)]; node; node = node->next) {
            if (node->key != tp) continue;
            if (!detach_meta_into_batch(node->meta, batch)) {
                more = true;
                break;
            }
        }
        PyMutex_Unlock(&watch_mu);
        drain_deferred_releases(batch);
    } while (more);
    return 0;
}

/// Handles CPython function watcher events.
int function_changed(PyFunction_WatchEvent event, PyFunctionObject* fn, PyObject*) {
    FnMeta* meta = nullptr;
    if (event == PyFunction_EVENT_DESTROY) {
        auto& shard = shards[(reinterpret_cast<uintptr_t>(fn) >> 4) & 15];
        PyMutex_Lock(&shard.mu);
        auto it = shard.entries.find(fn);
        if (it != shard.entries.end()) {
            meta = it->second;
            shard.entries.erase(it);
            meta->destroyed.store(true, std::memory_order_release);
            meta->fn           = nullptr;
            meta->watched_code = nullptr;
            meta->next_retired = shard.retired_head;
            shard.retired_head = meta;
        }
        PyMutex_Unlock(&shard.mu);
        if (!meta) return 0;
        scrub_subscriptions(meta);
        DeferredReleaseBatch batch;
        detach_meta_into_batch(meta, batch);
        drain_deferred_releases(batch);
    } else if (event == PyFunction_EVENT_CREATE && process_jit_enabled()) {
        (void)register_process_function(fn);
    } else if (
        event == PyFunction_EVENT_MODIFY_CODE || event == PyFunction_EVENT_MODIFY_DEFAULTS
        || event == PyFunction_EVENT_MODIFY_KWDEFAULTS
    ) {
        meta = lookup_fn_meta(fn);
        if (meta) invalidate_fn_meta(meta, false);
    }
    return 0;
}

#if defined(__x86_64__) && defined(__linux__)
vectorcallfunc make_meta_stub(FnMeta* meta, MetaVectorcallFn target) noexcept {
    constexpr size_t page_size = 64u * 1024u;
    std::lock_guard  lock(stub_mu);
    void*            page
        = mmap(nullptr, page_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (page == MAP_FAILED) return nullptr;
    auto* code               = static_cast<uint8_t*>(page);
    code[0]                  = 0x49;
    code[1]                  = 0xB8;
    const uint64_t meta_bits = reinterpret_cast<uint64_t>(meta);
    std::memcpy(code + 2, &meta_bits, sizeof(meta_bits));
    code[10]                   = 0x48;
    code[11]                   = 0xB8;
    const uint64_t target_bits = reinterpret_cast<uint64_t>(target);
    std::memcpy(code + 12, &target_bits, sizeof(target_bits));
    code[20] = 0xFF;
    code[21] = 0xE0;
    if (mprotect(page, page_size, PROT_READ | PROT_EXEC) != 0) {
        munmap(page, page_size);
        return nullptr;
    }
    __builtin___clear_cache(reinterpret_cast<char*>(page), reinterpret_cast<char*>(page) + 22);
    return reinterpret_cast<vectorcallfunc>(page);
}
#else
vectorcallfunc make_meta_stub(FnMeta*, MetaVectorcallFn) noexcept { return nullptr; }
#endif

struct ThreadSlotRegistration {
    ThreadCallSlot slot;
    ThreadSlotRegistration() noexcept {
        const uint32_t thread_id = next_stripe.fetch_add(1, std::memory_order_relaxed);
        slot.exclusive_stripe    = thread_id < 64;
        slot.stripe_idx          = thread_id % 64u;
        std::lock_guard lock(call_slots_mu);
        slot.next  = call_slots;
        call_slots = &slot;
    }
    ~ThreadSlotRegistration() {
        std::lock_guard lock(call_slots_mu);
        auto**          link = &call_slots;
        while (*link != nullptr && *link != &slot) link = &(*link)->next;
        if (*link == &slot) *link = slot.next;
    }
};

}   // namespace

bool process_jit_enabled() noexcept { return process_enabled.load(std::memory_order_acquire); }

bool process_verification_allowed() noexcept {
    return verification_allowed.load(std::memory_order_acquire);
}

void set_process_jit_enabled(bool enabled, int32_t warmup, bool allow_verification) noexcept {
    if (warmup >= 0) process_warmup.store(warmup, std::memory_order_relaxed);
    verification_allowed.store(allow_verification, std::memory_order_release);
    process_enabled.store(enabled, std::memory_order_release);
}

FnMeta* register_process_function(PyFunctionObject* fn) noexcept {
    auto* meta = ensure_fn_meta_fast(fn, &jit_vectorcall_meta, &py_vectorcall_trampoline);
    if (meta != nullptr) {
        const int32_t warmup = process_warmup.load(std::memory_order_relaxed);
        if (warmup >= 0) meta->warmup_override.store(warmup, std::memory_order_relaxed);
    }
    return meta;
}

/// Sum legacy and striped native-call counters.
uint64_t FnMeta::total_native_calls() const noexcept {
    uint64_t total = native_calls.load(std::memory_order_relaxed);
    for (const auto& stripe : native_stripes) total += stripe.count.load(std::memory_order_relaxed);
    return total;
}

/// Return the current thread's registered native-call slot.
ThreadCallSlot& current_thread_call_slot() noexcept {
    if (g_fast_tls_slot != nullptr) return *g_fast_tls_slot;
    thread_local ThreadSlotRegistration registration;
    g_fast_tls_slot = &registration.slot;
    return registration.slot;
}

/// Return whether expedited membarrier registration succeeded.
bool membarrier_fast_path_enabled() noexcept { return membarrier_enabled; }

/// Publishes a vectorcall target using the appropriate CPython ABI path.
void publish_vectorcall(PyFunctionObject* fn, vectorcallfunc target) noexcept {
    publish_vectorcall_impl(fn, target);
}

/// Releases deferred units and object references outside registry locks.
void drain_deferred_releases(DeferredReleaseBatch& batch) noexcept {
    if (batch.unit_count != 0) {
        if (membarrier_enabled) {
#if defined(__linux__) && defined(SYS_membarrier)
            (void)syscall(SYS_membarrier, MEMBARRIER_CMD_PRIVATE_EXPEDITED, 0, 0);
#endif
        } else {
            std::atomic_thread_fence(std::memory_order_seq_cst);
        }
        for (size_t i = 0; i < batch.unit_count; ++i) {
            for (;;) {
                bool active = false;
                {
                    std::lock_guard lock(call_slots_mu);
                    for (auto* slot = call_slots; slot != nullptr; slot = slot->next) {
                        if (slot->active_unit.load(std::memory_order_acquire) == batch.units[i]) {
                            active = true;
                            break;
                        }
                    }
                }
                if (!active) break;
                std::this_thread::yield();
            }
            substrate::release_unit_pin(batch.units[i]);
        }
    }
    for (size_t i = 0; i < batch.object_count; ++i) Py_DECREF(batch.objects[i]);
    batch.unit_count   = 0;
    batch.object_count = 0;
}

/// Registers the CPython watcher callbacks.
void init_registry_watchers() {
    init_small_int_cache();
#if defined(__linux__) && defined(SYS_membarrier)
    membarrier_enabled
        = syscall(SYS_membarrier, MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED, 0, 0) == 0;
#endif
    if (!shards_reserved) {
        for (auto& shard : shards) shard.entries.reserve(4096);
        shards_reserved = true;
    }
    if (dict_watcher < 0) dict_watcher = PyDict_AddWatcher(dict_changed);
    if (type_watcher < 0) type_watcher = PyType_AddWatcher(type_changed);
    if (function_watcher < 0) function_watcher = PyFunction_AddWatcher(function_changed);
}

/// Clears watchers and detaches all registered compiled units.
void shutdown_registry_watchers() {
    for (auto& shard : shards) {
        bool more;
        do {
            DeferredReleaseBatch batch{};
            more = false;
            PyMutex_Lock(&shard.mu);
            shard.entries.for_each([&](const auto&, FnMeta* meta) {
                if (!more && !detach_meta_into_batch(meta, batch)) more = true;
            });
            PyMutex_Unlock(&shard.mu);
            drain_deferred_releases(batch);
        } while (more);
    }
    for (auto& shard : shards) {
        PyMutex_Lock(&shard.mu);
        auto* retired      = shard.retired_head;
        shard.retired_head = nullptr;
        PyMutex_Unlock(&shard.mu);
        while (retired) {
            auto* next = retired->next_retired;
            delete retired;
            retired = next;
        }
    }
    if (dict_watcher >= 0) PyDict_ClearWatcher(dict_watcher);
    if (type_watcher >= 0) PyType_ClearWatcher(type_watcher);
    if (function_watcher >= 0) PyFunction_ClearWatcher(function_watcher);
    dict_watcher = type_watcher = function_watcher = -1;
}

/// Resets child mutexes and re-registers CPython watchers after fork.
void reinit_registry_after_fork_child() {
    for (auto& shard : shards) {
        shard.mu = PyMutex{0};
        shard.entries.for_each([](const auto&, FnMeta* meta) { meta->compiling.store(false); });
    }
    watch_mu = PyMutex{0};
    init_registry_watchers();
}

/// Looks up metadata for a function.
FnMeta* lookup_fn_meta(PyFunctionObject* fn) noexcept {
    auto& shard = shards[(reinterpret_cast<uintptr_t>(fn) >> 4) & 15];
    PyMutex_Lock(&shard.mu);
    auto    it     = shard.entries.find(fn);
    FnMeta* result = it == shard.entries.end() ? nullptr : it->second;
    PyMutex_Unlock(&shard.mu);
    return result;
}

/// Register metadata and publish a metadata-specialized RX vectorcall stub.
FnMeta* ensure_fn_meta_fast(
    PyFunctionObject* fn, MetaVectorcallFn meta_target, vectorcallfunc fallback_trampoline
) noexcept {
    if (fn == nullptr || meta_target == nullptr) return nullptr;
    if (auto* found = lookup_fn_meta(fn)) {
        if (found->stub_vectorcall == nullptr) {
            found->stub_vectorcall = make_meta_stub(found, meta_target);
            if (found->stub_vectorcall != nullptr) publish_vectorcall(fn, found->stub_vectorcall);
        }
        return found;
    }
    auto* candidate = new (std::nothrow) FnMeta;
    if (candidate == nullptr) return nullptr;
    candidate->fn               = fn;
    candidate->watched_code     = reinterpret_cast<PyCodeObject*>(fn->func_code);
    candidate->stock_vectorcall = fn->vectorcall;
    candidate->stub_vectorcall  = make_meta_stub(candidate, meta_target);
    if (candidate->stub_vectorcall == nullptr) {
        delete candidate;
        return ensure_fn_meta(fn, fallback_trampoline);
    }
    auto& shard = shards[(reinterpret_cast<uintptr_t>(fn) >> 4) & 15];
    PyMutex_Lock(&shard.mu);
    auto [it, inserted] = shard.entries.try_emplace(fn, candidate);
    FnMeta* result      = it->second;
    PyMutex_Unlock(&shard.mu);
    if (!inserted) {
        delete candidate;
        return result;
    }
    publish_vectorcall(fn, candidate->stub_vectorcall);
    return candidate;
}

/// Looks up or inserts function metadata and publishes its trampoline.
FnMeta* ensure_fn_meta(PyFunctionObject* fn, vectorcallfunc trampoline_fn) noexcept {
    if (auto* found = lookup_fn_meta(fn)) return found;
    auto* candidate = new (std::nothrow) FnMeta;
    if (!candidate) return nullptr;
    candidate->fn               = fn;
    candidate->watched_code     = reinterpret_cast<PyCodeObject*>(fn->func_code);
    candidate->stock_vectorcall = fn->vectorcall;
    auto& shard                 = shards[(reinterpret_cast<uintptr_t>(fn) >> 4) & 15];
    PyMutex_Lock(&shard.mu);
    if (shard.entries.size() + 1 >= shard.entries.bucket_count() / 2) {
        PyMutex_Unlock(&shard.mu);
        delete candidate;
        return nullptr;
    }
    auto [it, inserted] = shard.entries.try_emplace(fn, candidate);
    auto* result        = it->second;
    PyMutex_Unlock(&shard.mu);
    if (!inserted)
        delete candidate;
    else
        publish_vectorcall(fn, trampoline_fn);
    return result;
}

/// Installs a compiled unit into an available signature slot.
bool install_sig_slot(
    FnMeta*                   meta,
    uint64_t                  key_bits,
    substrate::compiled_unit* unit,
    uint8_t                   arity,
    uint8_t                   ret_count
) noexcept {
    if (!meta || !unit || key_bits == 0) return false;
    for (auto& slot : meta->sig_table) {
        uint64_t empty = 0;
        if (slot.key_bits.compare_exchange_strong(empty, key_bits, std::memory_order_acq_rel)) {
            slot.arity     = arity;
            slot.ret_count = ret_count;
            slot.unit.store(unit, std::memory_order_release);
            slot.entry_pc.store(
                reinterpret_cast<uint64_t>(unit->entry_ptrs[0]), std::memory_order_release
            );
            return true;
        }
    }
    return false;
}

/// Detaches slots and optionally restores the stock vectorcall implementation.
void invalidate_fn_meta(FnMeta* meta, bool demote) noexcept {
    if (!meta) return;
    DeferredReleaseBatch batch;
    detach_meta_into_batch(meta, batch);
    drain_deferred_releases(batch);
    if (demote) {
        meta->demoted.store(true, std::memory_order_release);
        publish_vectorcall(meta->fn, meta->stock_vectorcall);
    }
}

/// Subscribes metadata to dictionary mutation notifications.
bool subscribe_dict_watch(PyObject* dict_obj, FnMeta* meta) noexcept {
    auto* candidate = new (std::nothrow) WatchSubNode{dict_obj, meta, nullptr};
    if (!candidate) return false;
    if (dict_watcher < 0 || PyDict_Watch(dict_watcher, dict_obj) < 0) {
        delete candidate;
        return false;
    }
    auto& head = dict_sub_buckets[watch_bucket(dict_obj)];
    PyMutex_Lock(&watch_mu);
    for (auto* node = head; node; node = node->next) {
        if (node->key == dict_obj && node->meta == meta) {
            PyMutex_Unlock(&watch_mu);
            delete candidate;
            return true;
        }
    }
    candidate->next = head;
    head            = candidate;
    PyMutex_Unlock(&watch_mu);
    return true;
}

/// Subscribes metadata to type mutation notifications.
bool subscribe_type_watch(PyTypeObject* tp, FnMeta* meta) noexcept {
    auto* candidate = new (std::nothrow) WatchSubNode{tp, meta, nullptr};
    if (!candidate) return false;
    if (type_watcher < 0 || PyType_Watch(type_watcher, reinterpret_cast<PyObject*>(tp)) < 0) {
        delete candidate;
        return false;
    }
    auto& head = type_sub_buckets[watch_bucket(tp)];
    PyMutex_Lock(&watch_mu);
    for (auto* node = head; node; node = node->next) {
        if (node->key == tp && node->meta == meta) {
            PyMutex_Unlock(&watch_mu);
            delete candidate;
            return true;
        }
    }
    candidate->next = head;
    head            = candidate;
    PyMutex_Unlock(&watch_mu);
    return true;
}

/// Counts functions with at least one compiled signature slot.
size_t registry_compiled_fn_count() noexcept {
    size_t count = 0;
    for (auto& shard : shards) {
        PyMutex_Lock(&shard.mu);
        shard.entries.for_each([&](const auto&, FnMeta* meta) {
            for (auto& slot : meta->sig_table) {
                if (slot.unit.load(std::memory_order_acquire)) {
                    ++count;
                    break;
                }
            }
        });
        PyMutex_Unlock(&shard.mu);
    }
    return count;
}

}   // namespace v16::py
