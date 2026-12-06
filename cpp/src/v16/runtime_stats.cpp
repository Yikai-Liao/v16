// SPDX-License-Identifier: MIT
#define PY_SSIZE_T_CLEAN

#include "v16/runtime_stats.hpp"

#include <atomic>
#include <cstdint>
#include <mutex>

#if defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>
#if __has_include(<linux/membarrier.h>)
#include <linux/membarrier.h>
#endif
#ifndef MEMBARRIER_CMD_PRIVATE_EXPEDITED
#define MEMBARRIER_CMD_PRIVATE_EXPEDITED (1 << 3)
#endif
#ifndef MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED
#define MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED (1 << 4)
#endif
#endif

#include <stria/flat_map.hpp>

#if defined(Py_GIL_DISABLED)
#include "substrate/parallel_exec.hpp"
#endif
#include "entry_stub_table.hpp"
#include "v16/direct_dispatch.hpp"
#include "v16/flat_ssa.hpp"

namespace v16 {

namespace {

inline constexpr size_t SHARD_CHUNK_SIZE = 64u;

struct alignas(64) ShardChunk {
    ThreadStatsShard shards[SHARD_CHUNK_SIZE]{};
    std::atomic<ShardChunk*> next{nullptr};
};

#if defined(__linux__) && defined(SYS_membarrier)
bool init_membarrier_support() noexcept {
    return ::syscall(SYS_membarrier, MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED, 0) == 0 &&
           ::syscall(SYS_membarrier, MEMBARRIER_CMD_PRIVATE_EXPEDITED, 0) == 0;
}
#endif

EbrGlobalState& mutable_ebr_state() noexcept {
    static auto* st = []() noexcept {
        auto* p = new EbrGlobalState();
        p->epoch.store(1u, std::memory_order_relaxed);
#if defined(__linux__) && defined(SYS_membarrier)
        p->membarrier.store(init_membarrier_support() ? 1u : 0u, std::memory_order_relaxed);
#else
        p->membarrier.store(0u, std::memory_order_relaxed);
#endif
#if defined(Py_GIL_DISABLED)
        p->free_threaded = 1u;
#else
        p->free_threaded = 0u;
#endif
        return p;
    }();
    return *st;
}

alignas(64) FastTlsSlot g_fast_tls_table[FAST_TLS_SLOTS]{};
std::mutex g_fast_tls_mu;

inline uintptr_t host_fast_tid() noexcept {
#if defined(__APPLE__) && defined(__aarch64__)
    uintptr_t tid = 0;
    asm volatile("mrs %0, tpidrro_el0" : "=r"(tid));
    return tid;
#elif defined(__linux__) && defined(__aarch64__)
    uintptr_t tid = 0;
    asm volatile("mrs %0, tpidr_el0" : "=r"(tid));
    return tid;
#elif defined(__linux__) && defined(__x86_64__)
    uintptr_t tid = 0;
    asm volatile("movq %%fs:0, %0" : "=r"(tid));
    return tid;
#else
    return 0;
#endif
}

inline size_t fast_tls_index(uintptr_t tid) noexcept {
    return static_cast<size_t>(((tid ^ (tid >> 7u)) >> 8u) & (FAST_TLS_SLOTS - 1u));
}

void register_fast_tls_slot(ThreadStatsShard* s) noexcept {
    if (!s) return;
    const uintptr_t tid = host_fast_tid();
    if (tid == 0u) return;
    const size_t idx = fast_tls_index(tid);
    std::lock_guard<std::mutex> lk(g_fast_tls_mu);
    if (g_fast_tls_table[idx].owner_tid.load(std::memory_order_relaxed) == 0u) {
        g_fast_tls_table[idx].shard.store(s, std::memory_order_relaxed);
        g_fast_tls_table[idx].owner_tid.store(tid, std::memory_order_release);
        s->fast_tls_idx = static_cast<int32_t>(idx);
    }
}

void unregister_fast_tls_slot(ThreadStatsShard* s) noexcept {
    if (!s || s->fast_tls_idx < 0) return;
    const size_t idx = static_cast<size_t>(s->fast_tls_idx);
    std::lock_guard<std::mutex> lk(g_fast_tls_mu);
    if (idx < FAST_TLS_SLOTS &&
        g_fast_tls_table[idx].shard.load(std::memory_order_relaxed) == s) {
        g_fast_tls_table[idx].owner_tid.store(0u, std::memory_order_release);
    }
    s->fast_tls_idx = -1;
}

class StatsPool {
public:
    static StatsPool& instance() noexcept {
        static auto* pool = new StatsPool();
        return *pool;
    }

    [[nodiscard]] ThreadStatsShard* acquire_shard() noexcept {
        for (ShardChunk* chunk = head_.load(std::memory_order_acquire); chunk != nullptr;
             chunk = chunk->next.load(std::memory_order_acquire)) {
            for (size_t i = 0; i < SHARD_CHUNK_SIZE; ++i) {
                auto& s = chunk->shards[i];
                if (s.in_use.load(std::memory_order_relaxed) == 0u &&
                    s.in_use.exchange(1u, std::memory_order_acq_rel) == 0u) {
                    reset_shard_for_owner(s);
                    return &s;
                }
            }
        }
        auto* fresh = new ShardChunk();
        auto& first = fresh->shards[0];
        first.in_use.store(1u, std::memory_order_relaxed);
        reset_shard_for_owner(first);
        ShardChunk* cur = head_.load(std::memory_order_relaxed);
        do {
            fresh->next.store(cur, std::memory_order_relaxed);
        } while (!head_.compare_exchange_weak(
            cur, fresh, std::memory_order_release, std::memory_order_relaxed));
        return &first;
    }

    void release_shard(ThreadStatsShard* s) noexcept {
        if (!s) return;
#if defined(Py_GIL_DISABLED)
        if (s->ft_jit_depth > 0u) {
            s->ft_jit_depth = 0u;
            v16::substrate::parallel_host_thread_leave();
        }
#else
        s->ft_jit_depth = 0u;
#endif
        s->active_epoch.store(0, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(totals_mu_);
            for (auto& slot : s->call_cache) {
                // Never dereference cached units on thread teardown (zero-UAF / zero-ABA):
                // spill any unflushed per-unit pending count by integer `unit_uid`.
                const uint64_t uid = slot.unit_uid.exchange(0u, std::memory_order_relaxed);
                const uint32_t pend = slot.pending.exchange(0u, std::memory_order_relaxed);
                slot.misses = 0u;
                if (uid != 0u && pend > 0u) {
                    if (auto it = spilled_unit_calls_.find(uid); it != spilled_unit_calls_.end()) {
                        it->second += pend;
                    }
                }
            }
            exited_native_calls_ += s->native_calls.exchange(0, std::memory_order_relaxed);
            exited_bailouts_ += s->bailouts.exchange(0, std::memory_order_relaxed);
            exited_watcher_invalidations_ +=
                s->watcher_invalidations.exchange(0, std::memory_order_relaxed);
        }
        s->in_use.store(0u, std::memory_order_release);
    }

    [[nodiscard]] ThreadStatsTotals read_totals() const noexcept {
        std::lock_guard<std::mutex> lk(totals_mu_);
        ThreadStatsTotals out{
            exited_native_calls_,
            exited_bailouts_,
            exited_watcher_invalidations_,
        };
        for (const ShardChunk* chunk = head_.load(std::memory_order_acquire); chunk != nullptr;
             chunk = chunk->next.load(std::memory_order_acquire)) {
            for (size_t i = 0; i < SHARD_CHUNK_SIZE; ++i) {
                const auto& s = chunk->shards[i];
                out.native_calls += s.native_calls.load(std::memory_order_relaxed);
                out.bailouts += s.bailouts.load(std::memory_order_relaxed);
                out.watcher_invalidations +=
                    s.watcher_invalidations.load(std::memory_order_relaxed);
            }
        }
        return out;
    }

    [[nodiscard]] uint64_t min_active_epoch_waitfree() const noexcept {
        uint64_t min_ep = UINT64_MAX;
        for (const ShardChunk* chunk = head_.load(std::memory_order_acquire); chunk != nullptr;
             chunk = chunk->next.load(std::memory_order_acquire)) {
            for (size_t i = 0; i < SHARD_CHUNK_SIZE; ++i) {
                const uint64_t ep =
                    chunk->shards[i].active_epoch.load(std::memory_order_seq_cst);
                if (ep != 0 && ep < min_ep) {
                    min_ep = ep;
                }
            }
        }
        return min_ep;
    }

    void register_spilled_unit(uint64_t target_uid) noexcept {
        if (target_uid == 0u) return;
        std::lock_guard<std::mutex> lk(totals_mu_);
        try {
            spilled_unit_calls_.emplace(target_uid, 0u);
        } catch (...) {
        }
    }

    void evict_slot_and_replace(UnitCallSlot& slot, uint64_t cur_uid) noexcept {
        std::lock_guard<std::mutex> lk(totals_mu_);
        const uint64_t old_uid = slot.unit_uid.exchange(0u, std::memory_order_relaxed);
        const uint32_t old_pend = slot.pending.exchange(0u, std::memory_order_relaxed);
        if (old_uid != 0u && old_pend > 0u) {
            if (auto it = spilled_unit_calls_.find(old_uid); it != spilled_unit_calls_.end()) {
                it->second += old_pend;
            }
        }
        slot.pending.store(1u, std::memory_order_relaxed);
        slot.unit_uid.store(cur_uid, std::memory_order_release);
        slot.misses = 0u;
    }

    void erase_spilled_unit(uint64_t target_uid) noexcept {
        if (target_uid == 0u) return;
        std::lock_guard<std::mutex> lk(totals_mu_);
        spilled_unit_calls_.erase(target_uid);
    }

    [[nodiscard]] uint64_t read_unit_pending_calls(uint64_t target_uid) const noexcept {
        if (target_uid == 0u) return 0u;
        std::lock_guard<std::mutex> lk(totals_mu_);
        uint64_t sum = 0u;
        if (auto it = spilled_unit_calls_.find(target_uid); it != spilled_unit_calls_.end()) {
            sum += it->second;
        }
        const size_t idx = (target_uid ^ (target_uid >> 4u)) & (CALL_CACHE_SLOTS - 1u);
        for (const ShardChunk* chunk = head_.load(std::memory_order_acquire); chunk != nullptr;
             chunk = chunk->next.load(std::memory_order_acquire)) {
            for (size_t i = 0; i < SHARD_CHUNK_SIZE; ++i) {
                const auto& slot = chunk->shards[i].call_cache[idx];
                if (slot.unit_uid.load(std::memory_order_acquire) == target_uid) {
                    sum += slot.pending.load(std::memory_order_relaxed);
                }
            }
        }
        return sum;
    }

private:
    static void reset_shard_for_owner(ThreadStatsShard& s) noexcept {
        s.active_epoch.store(0, std::memory_order_relaxed);
        s.ft_jit_depth = 0;
        s.eval_fuel = DEFAULT_EVAL_FUEL;
        s.fast_tls_idx = -1;
        for (auto& slot : s.call_cache) {
            slot.unit_uid.store(0u, std::memory_order_relaxed);
            slot.pending.store(0u, std::memory_order_relaxed);
            slot.misses = 0u;
        }
    }

    std::atomic<ShardChunk*> head_{nullptr};
    mutable std::mutex totals_mu_;
    stria::flat_map<uint64_t, uint64_t> spilled_unit_calls_;
    uint64_t exited_native_calls_ = 0;
    uint64_t exited_bailouts_ = 0;
    uint64_t exited_watcher_invalidations_ = 0;
};

thread_local ThreadStatsShard* g_tls_shard = nullptr;

struct ThreadShardLease {
    ThreadStatsShard* shard = nullptr;

    ThreadShardLease() noexcept : shard(StatsPool::instance().acquire_shard()) {
        g_tls_shard = shard;
        register_fast_tls_slot(shard);
    }
    ~ThreadShardLease() noexcept {
        unregister_fast_tls_slot(shard);
        g_tls_shard = nullptr;
        StatsPool::instance().release_shard(shard);
        shard = nullptr;
    }
    ThreadShardLease(const ThreadShardLease&) = delete;
    ThreadShardLease& operator=(const ThreadShardLease&) = delete;
};

#if defined(__GNUC__) || defined(__clang__)
[[gnu::noinline, gnu::cold]]
#endif
ThreadStatsShard* init_tls_shard_slow() noexcept {
    thread_local ThreadShardLease lease;
    g_tls_shard = lease.shard;
    return lease.shard;
}

inline ThreadStatsShard* fast_tls_shard() noexcept {
    ThreadStatsShard* s = g_tls_shard;
    if (__builtin_expect(s == nullptr, 0)) {
        return init_tls_shard_slow();
    }
    return s;
}

inline void ebr_reader_leave_shard(ThreadStatsShard* shard) noexcept {
    if (shard->ft_jit_depth > 0u && --shard->ft_jit_depth == 0u) {
        shard->active_epoch.store(0u, std::memory_order_release);
#if defined(Py_GIL_DISABLED)
        v16::substrate::parallel_host_thread_leave();
#endif
    }
}

#if defined(__GNUC__) || defined(__clang__)
[[gnu::noinline, gnu::cold]]
#endif
void record_unit_call_slow(ThreadStatsShard* shard, CompiledPyUnit* cur_u, size_t idx) noexcept {
    auto& slot = shard->call_cache[idx];
    const uint64_t cur_uid = cur_u->unit_uid;
    const uint64_t old_uid = slot.unit_uid.load(std::memory_order_relaxed);
    if (old_uid == cur_uid) {
        const uint32_t next_pending = slot.pending.load(std::memory_order_relaxed) + 1u;
        cur_u->hot.fast_calls_ft.fetch_add(next_pending, std::memory_order_relaxed);
        slot.pending.store(0u, std::memory_order_relaxed);
        slot.misses = 0u;
        return;
    }
    // Mismatched slot: integer UID is never dereferenced (zero-UAF, zero-ABA),
    // and any evicted pending calls are spilled atomically to `spilled_unit_calls_`.
    if (old_uid == 0u || slot.pending.load(std::memory_order_relaxed) == 0u ||
        ++slot.misses >= CALL_CACHE_EVICT_MISSES) {
        StatsPool::instance().evict_slot_and_replace(slot, cur_uid);
    } else {
        cur_u->hot.fast_calls_ft.fetch_add(1u, std::memory_order_relaxed);
    }
}

#if defined(__GNUC__) || defined(__clang__)
[[gnu::noinline, gnu::cold]]
#endif
void stub_leave_ok_slow(ThreadStatsShard* shard, CompiledPyUnit* cur_u, size_t idx) noexcept {
    if (cur_u) {
        record_unit_call_slow(shard, cur_u, idx);
    }
    ebr_reader_leave_shard(shard);
}

inline void record_unit_call_shard(ThreadStatsShard* shard, CompiledPyUnit* cur_u) noexcept {
    shard->native_calls.store(
        shard->native_calls.load(std::memory_order_relaxed) + 1u, std::memory_order_relaxed);
    if (__builtin_expect(!cur_u, 0)) return;

    const uint64_t cur_uid = cur_u->unit_uid;
    const size_t idx = (cur_uid ^ (cur_uid >> 4u)) & (CALL_CACHE_SLOTS - 1u);
    auto& slot = shard->call_cache[idx];
    const uint64_t old_uid = slot.unit_uid.load(std::memory_order_relaxed);
    const uint32_t next_pending = slot.pending.load(std::memory_order_relaxed) + 1u;
    if (__builtin_expect(old_uid == cur_uid && next_pending < CALL_CACHE_FLUSH_THRESHOLD, 1)) {
        slot.misses = 0u;
        slot.pending.store(next_pending, std::memory_order_relaxed);
        return;
    }
    record_unit_call_slow(shard, cur_u, idx);
}

#if defined(__GNUC__) || defined(__clang__)
[[gnu::noinline, gnu::cold]]
#endif
V16StubEnterResult stub_enter_slow(
    PyObject* callable, PyObject* const* args, size_t nargsf, PyObject* kwnames,
    CompiledPyUnit* unit, ThreadStatsShard* shard) noexcept {
    PyObject* res = v16_vc_slow_dispatch(callable, args, nargsf, kwnames, unit);
    ebr_reader_leave_shard(shard);
    return V16StubEnterResult{res, nullptr};
}

#if defined(__GNUC__) || defined(__clang__)
[[gnu::noinline, gnu::cold]]
#endif
V16StubEnterResult stub_enter_init_tls(
    PyObject* callable, PyObject* const* args, size_t nargsf, PyObject* kwnames,
    EntrySlotData* slot_ptr, ThreadStatsShard** out_shard) noexcept {
    (void)init_tls_shard_slow();
    return v16_stub_enter(callable, args, nargsf, kwnames, slot_ptr, out_shard);
}

} // namespace

const FastTlsSlot* fast_tls_table() noexcept { return g_fast_tls_table; }

const EbrGlobalState* ebr_global_state() noexcept { return &mutable_ebr_state(); }

uint8_t host_fast_tid_mode() noexcept {
#if defined(__APPLE__) && defined(__aarch64__)
    return FAST_TID_MODE_ARM64_TPIDRRO;
#elif defined(__linux__) && defined(__aarch64__)
    return FAST_TID_MODE_ARM64_TPIDR;
#elif defined(__linux__) && defined(__x86_64__)
    return FAST_TID_MODE_X64_FS0;
#else
    return FAST_TID_MODE_NONE;
#endif
}

ThreadStatsShard& tls_stats_shard() noexcept {
    return *fast_tls_shard();
}

ThreadStatsTotals read_sharded_stats_totals() noexcept {
    return StatsPool::instance().read_totals();
}

uint64_t min_active_qsbr_epoch() noexcept {
    return StatsPool::instance().min_active_epoch_waitfree();
}

uint64_t stamp_retire_epoch() noexcept {
    return mutable_ebr_state().epoch.fetch_add(1u, std::memory_order_seq_cst);
}

uint64_t take_pre_barrier_epoch() noexcept {
    return mutable_ebr_state().epoch.fetch_add(1u, std::memory_order_seq_cst);
}

bool ebr_uses_membarrier() noexcept {
    return mutable_ebr_state().membarrier.load(std::memory_order_acquire) != 0u;
}

void ebr_global_barrier() noexcept {
#if defined(__linux__) && defined(SYS_membarrier)
    auto& st = mutable_ebr_state();
    if (st.membarrier.load(std::memory_order_acquire) != 0u) {
        if (::syscall(SYS_membarrier, MEMBARRIER_CMD_PRIVATE_EXPEDITED, 0) == 0) {
            return;
        }
        st.membarrier.store(0u, std::memory_order_release);
    }
#endif
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

void ebr_reader_enter() noexcept {
    auto* shard = fast_tls_shard();
    if (shard->ft_jit_depth++ == 0u) {
#if defined(Py_GIL_DISABLED)
        v16::substrate::parallel_host_thread_enter();
#endif
        auto& st = mutable_ebr_state();
        const uint64_t ep = st.epoch.load(std::memory_order_acquire);
#if defined(__linux__) && defined(SYS_membarrier)
        if (__builtin_expect(st.membarrier.load(std::memory_order_relaxed) != 0u, 1)) {
            shard->active_epoch.store(ep, std::memory_order_relaxed);
            std::atomic_signal_fence(std::memory_order_seq_cst);
            return;
        }
#endif
        shard->active_epoch.store(ep, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }
}

void ebr_reader_leave() noexcept {
    ebr_reader_leave_shard(fast_tls_shard());
}

void record_unit_call_pinned(CompiledPyUnit* cur_u) noexcept {
    record_unit_call_shard(fast_tls_shard(), cur_u);
}

uint64_t read_unit_pending_calls(uint64_t unit_uid) noexcept {
    return StatsPool::instance().read_unit_pending_calls(unit_uid);
}

void register_unit_pending_calls(uint64_t unit_uid) noexcept {
    StatsPool::instance().register_spilled_unit(unit_uid);
}

void erase_unit_pending_calls(uint64_t unit_uid) noexcept {
    StatsPool::instance().erase_spilled_unit(unit_uid);
}

} // namespace v16

extern "C" {

#if defined(__GNUC__) || defined(__clang__)
[[gnu::hot]]
#endif
V16StubEnterResult v16_stub_enter(
    PyObject* callable, PyObject* const* args, size_t nargsf, PyObject* kwnames,
    v16::EntrySlotData* slot_ptr, v16::ThreadStatsShard** out_shard) noexcept {
    v16::ThreadStatsShard* shard = v16::g_tls_shard;
    if (__builtin_expect(shard == nullptr, 0)) {
        return v16::stub_enter_init_tls(callable, args, nargsf, kwnames, slot_ptr, out_shard);
    }
    v16::CompiledPyUnit* unit = nullptr;
    if (shard->ft_jit_depth++ == 0u) {
#if defined(Py_GIL_DISABLED)
        v16::substrate::parallel_host_thread_enter();
#endif
        auto& st = v16::mutable_ebr_state();
        const uint64_t ep = st.epoch.load(std::memory_order_acquire);
#if defined(__linux__) && defined(SYS_membarrier)
        if (__builtin_expect(st.membarrier.load(std::memory_order_relaxed) != 0u, 1)) {
            shard->active_epoch.store(ep, std::memory_order_relaxed);
            std::atomic_signal_fence(std::memory_order_seq_cst);
            unit = slot_ptr->active_unit.load(std::memory_order_acquire);
        } else {
            shard->active_epoch.store(ep, std::memory_order_seq_cst);
            unit = slot_ptr->active_unit.load(std::memory_order_seq_cst);
        }
#else
        shard->active_epoch.store(ep, std::memory_order_seq_cst);
        unit = slot_ptr->active_unit.load(std::memory_order_seq_cst);
#endif
    } else {
        unit = slot_ptr->active_unit.load(std::memory_order_acquire);
    }

    if (__builtin_expect(unit != nullptr && kwnames == nullptr, 1)) {
        const size_t nargs = nargsf & ~static_cast<size_t>(PY_VECTORCALL_ARGUMENTS_OFFSET);
        auto* fn = reinterpret_cast<PyFunctionObject*>(callable);
        if (__builtin_expect(
                unit->hot.valid_flag.load(std::memory_order_relaxed) != 0u &&
                    static_cast<int64_t>(nargs) == static_cast<int64_t>(unit->hot.expected_nargs) &&
                    fn->func_code == unit->code_obj &&
                    fn->func_globals == unit->compiled_globals &&
                    fn->func_builtins == unit->compiled_builtins &&
                    unit->self_native_fn != nullptr,
                1)) {
            *out_shard = shard;
            return V16StubEnterResult{unit, unit->self_native_fn};
        }
    }
    return v16::stub_enter_slow(callable, args, nargsf, kwnames, unit, shard);
}

#if defined(__GNUC__) || defined(__clang__)
[[gnu::hot]]
#endif
void v16_stub_leave_ok(void* unit_raw, v16::ThreadStatsShard* shard) noexcept {
    if (__builtin_expect(shard == nullptr, 0)) return;
    shard->native_calls.store(
        shard->native_calls.load(std::memory_order_relaxed) + 1u, std::memory_order_relaxed);
    auto* cur_u = static_cast<v16::CompiledPyUnit*>(unit_raw);
    if (__builtin_expect(cur_u != nullptr, 1)) {
        const uint64_t cur_uid = cur_u->unit_uid;
        const size_t idx = (cur_uid ^ (cur_uid >> 4u)) & (v16::CALL_CACHE_SLOTS - 1u);
        auto& slot = shard->call_cache[idx];
        const uint64_t old_uid = slot.unit_uid.load(std::memory_order_relaxed);
        const uint32_t next_pending = slot.pending.load(std::memory_order_relaxed) + 1u;
        if (__builtin_expect(
                old_uid != cur_uid || next_pending >= v16::CALL_CACHE_FLUSH_THRESHOLD, 0)) {
            v16::stub_leave_ok_slow(shard, cur_u, idx);
            return;
        }
        slot.misses = 0u;
        slot.pending.store(next_pending, std::memory_order_relaxed);
    }
    v16::ebr_reader_leave_shard(shard);
}

PyObject* v16_stub_slow_return(
    PyObject* callable, PyObject* const* args, void* unit_raw, int64_t bcode,
    v16::ThreadStatsShard* shard) noexcept {
    PyObject* res = v16_vc_slow_return(callable, args, unit_raw, bcode);
    if (shard) {
        v16::ebr_reader_leave_shard(shard);
    } else {
        v16::ebr_reader_leave();
    }
    return res;
}

} // extern "C"
