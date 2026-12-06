// SPDX-License-Identifier: MIT
#include "substrate/parallel_exec.hpp"

#include <new>

#if defined(V16_HAS_UNIPAR)
#include <unipar/detail/core.hpp>
#endif

namespace v16::substrate {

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

void parallel_for_range(size_t count, size_t grain, ParallelRangeFn fn, void* ctx) noexcept {
    if (count == 0 || !fn) return;
#if defined(V16_HAS_UNIPAR)
    const size_t eff_grain = (grain > 0) ? grain : unipar::detail::default_grain_size();
    if (count > eff_grain && unipar::detail::executor::worker_count() > 1u) {
        struct RangeCtx {
            ParallelRangeFn fn;
            void* ctx;
        };
        RangeCtx rc{fn, ctx};
        try {
            unipar::detail::parallel_Execute_ranges(
                count, eff_grain, false, &rc,
                +[](void* raw, unsigned slot, size_t first, size_t last) {
                    auto* p = static_cast<RangeCtx*>(raw);
                    p->fn(p->ctx, slot, first, last);
                });
            return;
        } catch (...) {
        }
    }
#else
    (void)grain;
#endif
    fn(ctx, 0u, 0u, count);
}

} // namespace v16::substrate
