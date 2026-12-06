// SPDX-License-Identifier: MIT
#pragma once

/**
 * Wait-free chunked-immortal thread-local stats shards, zero-UAF 16-slot unit call cache,
 * and zero-STW batch EBR (`membarrier` + `seq_cst` fallback) epoch tracking.
 *
 * Hides:
 *   - Lock-free prepend-only chunks of 64 cache-line-aligned `ThreadStatsShard` slots with
 *     atomic `in_use` recycling on thread exit (zero mutexes on EBR epoch scan);
 *   - Per-thread 16-slot `uintptr_t` `call_cache` flushing ONLY to currently pinned `cur_u`
 *     before clearing `active_epoch` (evicting stale slots after 8 misses without dereference);
 *   - Linux `MEMBARRIER_CMD_PRIVATE_EXPEDITED` probe with automatic `ENOSYS`/`EPERM` fallback
 *     to `std::atomic_thread_fence(std::memory_order_seq_cst)`.
 *
 * Caller contract:
 *   Call `ebr_reader_enter()` before loading `EntrySlotData::active_unit`, call
 *   `record_unit_call_pinned(cur_u)` BEFORE `ebr_reader_leave()`, and call
 *   `take_pre_barrier_epoch()` + `ebr_global_barrier()` + `min_active_qsbr_epoch()` during
 *   batch reclamation outside `WatcherGraph::mu_`.
 *
 * Failure semantics:
 *   All operations are `noexcept`. If `membarrier` is unavailable or denied by seccomp,
 *   synchronization seamlessly falls back to `seq_cst` atomics/fences.
 */

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace v16 {

struct CompiledPyUnit;

inline constexpr size_t CALL_CACHE_SLOTS = 16u;
inline constexpr uint32_t CALL_CACHE_FLUSH_THRESHOLD = 64u;
inline constexpr uint32_t CALL_CACHE_EVICT_MISSES = 8u;
inline constexpr int32_t DEFAULT_EVAL_FUEL = 16384;
inline constexpr size_t FAST_TLS_SLOTS = 128u;
inline constexpr uint8_t FAST_TID_MODE_NONE = 0u;
inline constexpr uint8_t FAST_TID_MODE_ARM64_TPIDRRO = 1u;
inline constexpr uint8_t FAST_TID_MODE_ARM64_TPIDR = 2u;
inline constexpr uint8_t FAST_TID_MODE_X64_FS0 = 3u;

struct ThreadStatsTotals {
    uint64_t native_calls = 0;
    uint64_t bailouts = 0;
    uint64_t watcher_invalidations = 0;
};

struct UnitCallSlot {
    std::atomic<uint64_t> unit_uid{0};
    std::atomic<uint32_t> pending{0};
    uint32_t misses = 0;
};

struct alignas(64) ThreadStatsShard {
    std::atomic<uint64_t> native_calls{0};
    std::atomic<uint64_t> bailouts{0};
    std::atomic<uint64_t> watcher_invalidations{0};
    std::atomic<uint64_t> active_epoch{0}; // 0 => idle outside JIT; >0 => pinned at EBR epoch
    std::atomic<uint8_t> in_use{0};        // 1 => owned by a live thread; 0 => available for reuse
    uint32_t ft_jit_depth = 0;
    int32_t eval_fuel = DEFAULT_EVAL_FUEL;
    int32_t fast_tls_idx = -1;
    UnitCallSlot call_cache[CALL_CACHE_SLOTS]{};
};

struct alignas(16) FastTlsSlot {
    std::atomic<uintptr_t> owner_tid{0};
    std::atomic<ThreadStatsShard*> shard{nullptr};
};
static_assert(sizeof(FastTlsSlot) == 16u, "FastTlsSlot must be 16 bytes");

struct alignas(64) EbrGlobalState {
    std::atomic<uint64_t> epoch{1};
    std::atomic<uint8_t> membarrier{0};
    uint8_t free_threaded = 0;
};
static_assert(offsetof(EbrGlobalState, epoch) == 0u, "EbrGlobalState::epoch at +0");
static_assert(offsetof(EbrGlobalState, membarrier) == 8u, "EbrGlobalState::membarrier at +8");
static_assert(offsetof(EbrGlobalState, free_threaded) == 9u, "EbrGlobalState::free_threaded at +9");

[[nodiscard]] const FastTlsSlot* fast_tls_table() noexcept;
[[nodiscard]] const EbrGlobalState* ebr_global_state() noexcept;
[[nodiscard]] uint8_t host_fast_tid_mode() noexcept;

[[nodiscard]] ThreadStatsShard& tls_stats_shard() noexcept;
[[nodiscard]] ThreadStatsTotals read_sharded_stats_totals() noexcept;
[[nodiscard]] uint64_t min_active_qsbr_epoch() noexcept;
[[nodiscard]] uint64_t stamp_retire_epoch() noexcept;
[[nodiscard]] uint64_t take_pre_barrier_epoch() noexcept;
void ebr_global_barrier() noexcept;
[[nodiscard]] bool ebr_uses_membarrier() noexcept;

void ebr_reader_enter() noexcept;
void ebr_reader_leave() noexcept;
void record_unit_call_pinned(CompiledPyUnit* cur_u) noexcept;
[[nodiscard]] uint64_t read_unit_pending_calls(uint64_t unit_uid) noexcept;
void register_unit_pending_calls(uint64_t unit_uid) noexcept;
void erase_unit_pending_calls(uint64_t unit_uid) noexcept;

inline void record_tls_bailout() noexcept {
    auto& c = tls_stats_shard().bailouts;
    c.store(c.load(std::memory_order_relaxed) + 1u, std::memory_order_relaxed);
}

inline void record_tls_watcher_invalidation() noexcept {
    auto& c = tls_stats_shard().watcher_invalidations;
    c.store(c.load(std::memory_order_relaxed) + 1u, std::memory_order_relaxed);
}

inline void record_tls_native_call() noexcept {
    auto& c = tls_stats_shard().native_calls;
    c.store(c.load(std::memory_order_relaxed) + 1u, std::memory_order_relaxed);
}

struct ActiveJitCallGuard {
    ActiveJitCallGuard() noexcept { ebr_reader_enter(); }
    ~ActiveJitCallGuard() noexcept { ebr_reader_leave(); }
    ActiveJitCallGuard(const ActiveJitCallGuard&) = delete;
    ActiveJitCallGuard& operator=(const ActiveJitCallGuard&) = delete;
};

} // namespace v16
