// SPDX-License-Identifier: MIT
#include "substrate/parallel_exec.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <new>

#if defined(V16_HAS_UNIPAR)
#include <unipar/detail/core.hpp>
#endif

namespace v16::substrate {

namespace {

std::atomic<uint32_t> g_active_host_threads{0u};
thread_local uint32_t g_tls_host_depth = 0u;
thread_local uint32_t g_tls_parallel_range_depth = 0u;

struct ParallelRangeDepthGuard {
    ParallelRangeDepthGuard() noexcept { ++g_tls_parallel_range_depth; }
    ~ParallelRangeDepthGuard() noexcept { --g_tls_parallel_range_depth; }
    ParallelRangeDepthGuard(const ParallelRangeDepthGuard&) = delete;
    ParallelRangeDepthGuard& operator=(const ParallelRangeDepthGuard&) = delete;
};

} // namespace

const char* active_parallel_name() noexcept {
#if defined(V16_HAS_UNIPAR)
    return "unipar::executor[v4.0]";
#else
    return "inline::serial";
#endif
}

unsigned parallel_worker_count() noexcept {
#if defined(V16_HAS_UNIPAR)
    return unipar::detail::executor::worker_count();
#else
    return 1u;
#endif
}

unsigned parallel_max_chunks() noexcept {
    const unsigned workers = parallel_worker_count();
    return (workers > 1u) ? (PARALLEL_CHUNKS_PER_WORKER * workers) : 1u;
}

uint32_t active_parallel_host_threads() noexcept {
    return g_active_host_threads.load(std::memory_order_relaxed);
}

void parallel_host_thread_enter() noexcept {
    if (g_tls_host_depth++ == 0u) {
        g_active_host_threads.fetch_add(1u, std::memory_order_relaxed);
    }
}

void parallel_host_thread_leave() noexcept {
    if (g_tls_host_depth > 0u && --g_tls_host_depth == 0u) {
        g_active_host_threads.fetch_sub(1u, std::memory_order_relaxed);
    }
}

ParallelActiveThreadGuard::ParallelActiveThreadGuard() noexcept {
    parallel_host_thread_enter();
}

ParallelActiveThreadGuard::~ParallelActiveThreadGuard() noexcept {
    parallel_host_thread_leave();
}

void submit_background_task(void (*fn)(void*) noexcept, void* ctx) noexcept {
    if (!fn) return;
#if defined(V16_HAS_UNIPAR)
    struct HeapTask {
        unipar::detail::task_node node;
        void (*fn)(void*) noexcept;
        void* ctx;
    };
    try {
        if (void* raw = unipar::detail::slab_allocate(sizeof(HeapTask))) {
            auto* ht = ::new (raw) HeapTask{};
            ht->fn = fn;
            ht->ctx = ctx;
            ht->node.invoke = +[](unipar::detail::task_node* n) noexcept {
                auto* self = reinterpret_cast<HeapTask*>(n);
                auto f = self->fn;
                void* c = self->ctx;
                unipar::detail::slab_release(self, sizeof(HeapTask));
                f(c);
            };
            unipar::detail::executor::post_task(ht->node, true);
            return;
        }
    } catch (...) {
    }
#endif
    fn(ctx);
}

void parallel_for_range(
    size_t count, size_t grain, ParallelRangeFn fn, void* ctx, size_t estimated_work) noexcept {
    if (count == 0u || !fn) return;
#if defined(V16_HAS_UNIPAR)
    const size_t work = (estimated_work > 0u) ? estimated_work : count;
    const size_t eff_grain = (grain > 0u) ? grain : unipar::detail::default_grain_size();
    const unsigned workers = unipar::detail::executor::worker_count();
    // Note: `unipar::detail::executor::current_worker_has_backlog()` returns `true` on
    // non-worker host threads (`!tls_`), so `on_worker()` already subsumes worker backlog
    // while `g_tls_parallel_range_depth` guards nested host-thread calls.
    const bool local_serial =
        g_tls_parallel_range_depth > 0u ||
        work < MIN_PARALLEL_WORK ||
        count <= eff_grain ||
        workers <= 1u ||
        unipar::detail::executor::on_worker();
    if (!local_serial) {
        ParallelActiveThreadGuard host_guard;
        if (active_parallel_host_threads() <= 1u) {
            const size_t max_chunks = count / eff_grain;
            const size_t num_chunks = std::min<size_t>(
                static_cast<size_t>(PARALLEL_CHUNKS_PER_WORKER) * workers, max_chunks);
            if (num_chunks > 1u) {
                struct ChunkDispatchCtx {
                    ParallelRangeFn fn;
                    void* ctx;
                    size_t base;
                    size_t rem;
                };
                ChunkDispatchCtx rc{fn, ctx, count / num_chunks, count % num_chunks};
                ParallelRangeDepthGuard range_guard;
                try {
                    unipar::detail::parallel_Execute_ranges(
                        num_chunks, 1u, false, &rc,
                        +[](void* raw, unsigned, size_t chunk_first, size_t chunk_last) {
                            auto* p = static_cast<ChunkDispatchCtx*>(raw);
                            for (size_t cid = chunk_first; cid < chunk_last; ++cid) {
                                const size_t first = cid * p->base + std::min(cid, p->rem);
                                const size_t last = first + p->base + (cid < p->rem ? 1u : 0u);
                                p->fn(p->ctx, static_cast<unsigned>(cid), first, last);
                            }
                        });
                    return;
                } catch (...) {
                }
            }
        }
    }
#else
    (void)grain;
    (void)estimated_work;
#endif
    fn(ctx, 0u, 0u, count);
}

} // namespace v16::substrate
