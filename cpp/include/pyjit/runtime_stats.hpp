#pragma once

/**
 * Thread-local sharded runtime statistics, active-JIT depth / QSBR epoch tracking,
 * and shared per-thread `eval_fuel` counter for CPython 3.15 and 3.15t (`Py_GIL_DISABLED`).
 *
 * Hides:
 *   - Cache-line-aligned `thread_local` counter shards eliminating cross-core atomic contention;
 *   - Automatic thread-exit flushing into an immortal `StatsRegistry` (safe across teardown);
 *   - Active-JIT call guards (`g_gil_jit_depth` on GIL; QSBR `active_epoch` on 3.15t) protecting
 *     retired `CompiledPyUnit` slabs across re-entrant invalidation and concurrent threads.
 *
 * Caller contract:
 *   Call `record_*()` on hot/cold runtime paths and `read_totals()` / `min_active_epoch()`
 *   from `WatcherGraph`. Safe from any thread; zero exceptions.
 *
 * Failure semantics:
 *   All operations are `noexcept` and never allocate on hot execution paths after first touch.
 */

#include <atomic>
#include <cstdint>

namespace v16::pyjit {

struct ThreadStatsTotals {
    uint64_t native_calls = 0;
    uint64_t bailouts = 0;
    uint64_t watcher_invalidations = 0;
};

struct alignas(64) ThreadStatsShard {
    std::atomic<uint64_t> native_calls{0};
    std::atomic<uint64_t> bailouts{0};
    std::atomic<uint64_t> watcher_invalidations{0};
    std::atomic<uint64_t> active_epoch{0}; // 0 => idle outside JIT; >0 => entered at QSBR epoch
    uint32_t ft_jit_depth = 0;
    int32_t eval_fuel = 16384; // Shared thread-local backedge fuel aligned with Wave-2 FastJit

    ThreadStatsShard() noexcept;
    ~ThreadStatsShard() noexcept;
};

[[nodiscard]] ThreadStatsShard& tls_stats_shard() noexcept;
[[nodiscard]] ThreadStatsTotals read_sharded_stats_totals() noexcept;
[[nodiscard]] uint64_t min_active_qsbr_epoch() noexcept;
[[nodiscard]] uint64_t advance_qsbr_epoch() noexcept;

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

#if !defined(Py_GIL_DISABLED)
[[nodiscard]] uint64_t* gil_jit_depth_ptr() noexcept;
[[nodiscard]] uint64_t current_gil_jit_depth() noexcept;
#endif

struct ActiveJitCallGuard {
    ActiveJitCallGuard() noexcept;
    ~ActiveJitCallGuard() noexcept;
    ActiveJitCallGuard(const ActiveJitCallGuard&) = delete;
    ActiveJitCallGuard& operator=(const ActiveJitCallGuard&) = delete;
};

} // namespace v16::pyjit

extern "C" {
#if defined(Py_GIL_DISABLED)
int64_t v16_rt_ft_enter() noexcept;
int64_t v16_rt_ft_leave_ok(void* unit_raw) noexcept;
int64_t v16_rt_ft_leave_only() noexcept;
#endif
} // extern "C"
