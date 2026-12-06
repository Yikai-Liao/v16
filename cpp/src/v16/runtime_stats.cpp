#define PY_SSIZE_T_CLEAN

#include "v16/runtime_stats.hpp"

#include <atomic>
#include <cstdint>
#include <mutex>

#include <ankerl/unordered_dense.h>

#if defined(Py_GIL_DISABLED)
#include "substrate/parallel_exec.hpp"
#endif
#include "v16/flat_ssa.hpp"

namespace v16 {

namespace {

class StatsRegistry {
public:
    static StatsRegistry& instance() noexcept {
        static auto* reg = new StatsRegistry();
        return *reg;
    }

    void register_shard(ThreadStatsShard* s) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        shards_.insert(s);
    }

    void unregister_shard(ThreadStatsShard* s) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        exited_native_calls_ += s->native_calls.load(std::memory_order_relaxed);
        exited_bailouts_ += s->bailouts.load(std::memory_order_relaxed);
        exited_watcher_invalidations_ += s->watcher_invalidations.load(std::memory_order_relaxed);
        shards_.erase(s);
    }

    [[nodiscard]] ThreadStatsTotals read_totals() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        ThreadStatsTotals out{
            exited_native_calls_,
            exited_bailouts_,
            exited_watcher_invalidations_,
        };
        for (const ThreadStatsShard* s : shards_) {
            out.native_calls += s->native_calls.load(std::memory_order_relaxed);
            out.bailouts += s->bailouts.load(std::memory_order_relaxed);
            out.watcher_invalidations += s->watcher_invalidations.load(std::memory_order_relaxed);
        }
        return out;
    }

    [[nodiscard]] uint64_t min_active_epoch() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        uint64_t min_ep = UINT64_MAX;
        for (const ThreadStatsShard* s : shards_) {
            const uint64_t ep = s->active_epoch.load(std::memory_order_seq_cst);
            if (ep != 0 && ep < min_ep) {
                min_ep = ep;
            }
        }
        return min_ep;
    }

private:
    mutable std::mutex mu_;
    ankerl::unordered_dense::set<ThreadStatsShard*> shards_;
    uint64_t exited_native_calls_ = 0;
    uint64_t exited_bailouts_ = 0;
    uint64_t exited_watcher_invalidations_ = 0;
};

#if !defined(Py_GIL_DISABLED)
alignas(64) uint64_t g_gil_jit_depth = 0;
#endif
alignas(64) std::atomic<uint64_t> g_qsbr_epoch{1};

} // namespace

ThreadStatsShard::ThreadStatsShard() noexcept {
    StatsRegistry::instance().register_shard(this);
}

ThreadStatsShard::~ThreadStatsShard() noexcept {
    active_epoch.store(0, std::memory_order_release);
#if defined(Py_GIL_DISABLED)
    if (ft_jit_depth > 0) {
        ft_jit_depth = 0;
        v16::substrate::parallel_host_thread_leave();
    }
#endif
    StatsRegistry::instance().unregister_shard(this);
}

ThreadStatsShard& tls_stats_shard() noexcept {
    thread_local ThreadStatsShard shard;
    return shard;
}

ThreadStatsTotals read_sharded_stats_totals() noexcept {
    return StatsRegistry::instance().read_totals();
}

uint64_t min_active_qsbr_epoch() noexcept {
    return StatsRegistry::instance().min_active_epoch();
}

uint64_t advance_qsbr_epoch() noexcept {
    return g_qsbr_epoch.fetch_add(1, std::memory_order_seq_cst) + 1u;
}

#if !defined(Py_GIL_DISABLED)
uint64_t* gil_jit_depth_ptr() noexcept {
    return &g_gil_jit_depth;
}

uint64_t current_gil_jit_depth() noexcept {
    return g_gil_jit_depth;
}
#endif

ActiveJitCallGuard::ActiveJitCallGuard() noexcept {
#if !defined(Py_GIL_DISABLED)
    ++g_gil_jit_depth;
#else
    (void)v16_rt_ft_enter();
#endif
}

ActiveJitCallGuard::~ActiveJitCallGuard() noexcept {
#if !defined(Py_GIL_DISABLED)
    --g_gil_jit_depth;
#else
    (void)v16_rt_ft_leave_only();
#endif
}

} // namespace v16

extern "C" {
#if defined(Py_GIL_DISABLED)
int64_t v16_rt_ft_enter() noexcept {
    auto& s = v16::tls_stats_shard();
    if (s.ft_jit_depth++ == 0) {
        v16::substrate::parallel_host_thread_enter();
        s.active_epoch.store(
            v16::g_qsbr_epoch.load(std::memory_order_seq_cst),
            std::memory_order_seq_cst);
    }
    return 0;
}

int64_t v16_rt_ft_leave_ok(void* unit_raw) noexcept {
    auto& s = v16::tls_stats_shard();
    v16::record_tls_native_call();
    if (auto* u = static_cast<v16::CompiledPyUnit*>(unit_raw)) {
        u->hot.fast_calls_ft.fetch_add(1, std::memory_order_relaxed);
    }
    if (s.ft_jit_depth > 0 && --s.ft_jit_depth == 0) {
        s.active_epoch.store(0, std::memory_order_release);
        v16::substrate::parallel_host_thread_leave();
    }
    return 0;
}

int64_t v16_rt_ft_leave_only() noexcept {
    auto& s = v16::tls_stats_shard();
    if (s.ft_jit_depth > 0 && --s.ft_jit_depth == 0) {
        s.active_epoch.store(0, std::memory_order_release);
        v16::substrate::parallel_host_thread_leave();
    }
    return 0;
}
#endif
} // extern "C"
