#include "substrate/arch_traits.hpp"
#include "substrate/bedrock_hooks.hpp"

#include <cstdlib>
#include <new>
#include <vector>

#if defined(FULMEN_HAS_PULSEGC)
#include <pulse/lexical_arena.hpp>
#endif

#if defined(FULMEN_HAS_UNIPAR)
#include <unipar/detail/core.hpp>
#endif

namespace fulmen::substrate {

const char* active_local_gc_name() noexcept {
#if defined(FULMEN_HAS_PULSEGC)
    return "pulse::lexical_arena[4GiB-cage,zero-scan]";
#else
    return "fallback::malloc";
#endif
}

const char* active_parallel_name() noexcept {
#if defined(FULMEN_HAS_UNIPAR)
    return "unipar::executor[v4.0]";
#else
    return "inline::serial";
#endif
}

unsigned parallel_worker_count() noexcept {
#if defined(FULMEN_HAS_UNIPAR)
    return unipar::detail::executor::worker_count();
#else
    return 1u;
#endif
}

void submit_background_task(void (*fn)(void*) noexcept, void* ctx) noexcept {
    if (!fn) return;
#if defined(FULMEN_HAS_UNIPAR)
    struct HeapTask {
        unipar::detail::task_node node;
        void (*fn)(void*) noexcept;
        void* ctx;
    };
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
#endif
    fn(ctx);
}

#if !defined(FULMEN_HAS_PULSEGC)
namespace {
inline std::vector<void*>& tls_fallback_arena() noexcept {
    thread_local std::vector<void*> vec;
    return vec;
}
} // namespace
#endif

extern "C" uint64_t fulmen_local_enter() noexcept {
#if defined(FULMEN_HAS_PULSEGC)
    return pulse::lexical_region::enter();
#else
    return uint64_t(tls_fallback_arena().size());
#endif
}

extern "C" void* fulmen_local_alloc(size_t bytes) noexcept {
#if defined(FULMEN_HAS_PULSEGC)
    return pulse::lexical_region::alloc(bytes);
#else
    void* p = std::malloc(bytes ? bytes : 16u);
    if (p) tls_fallback_arena().push_back(p);
    return p;
#endif
}

extern "C" void fulmen_local_leave(uint64_t mark) noexcept {
#if defined(FULMEN_HAS_PULSEGC)
    pulse::lexical_arena::leave(mark);
#else
    auto& vec = tls_fallback_arena();
    while (vec.size() > size_t(mark)) {
        std::free(vec.back());
        vec.pop_back();
    }
#endif
}

extern "C" bool fulmen_in_local_arena(const void* ptr) noexcept {
#if defined(FULMEN_HAS_PULSEGC)
    return pulse::lexical_arena::in_cage(ptr);
#else
    (void)ptr;
    return false;
#endif
}

std::string_view gpr_name(TargetArch arch, uint8_t r) noexcept {
    static constexpr std::string_view kArm[32] = {
        "x0","x1","x2","x3","x4","x5","x6","x7","x8","x9","x10","x11","x12","x13","x14","x15",
        "x16","x17","x18","x19","x20","x21","x22","x23","x24","x25","x26","x27","x28","x29","x30","sp"};
    static constexpr std::string_view kX64[16] = {
        "rax","rcx","rdx","rbx","rsp","rbp","rsi","rdi","r8","r9","r10","r11","r12","r13","r14","r15"};
    return (arch == TargetArch::X86_64) ? (r < 16 ? kX64[r] : "r?") : (r < 32 ? kArm[r] : "x?");
}

std::string_view fpr_name(TargetArch arch, uint8_t r) noexcept {
    static constexpr std::string_view kArm[32] = {
        "d0","d1","d2","d3","d4","d5","d6","d7","d8","d9","d10","d11","d12","d13","d14","d15",
        "d16","d17","d18","d19","d20","d21","d22","d23","d24","d25","d26","d27","d28","d29","d30","d31"};
    static constexpr std::string_view kX64[16] = {
        "xmm0","xmm1","xmm2","xmm3","xmm4","xmm5","xmm6","xmm7","xmm8","xmm9","xmm10","xmm11","xmm12","xmm13","xmm14","xmm15"};
    return (arch == TargetArch::X86_64) ? (r < 16 ? kX64[r] : "xmm?") : (r < 32 ? kArm[r] : "d?");
}

} // namespace fulmen::substrate
