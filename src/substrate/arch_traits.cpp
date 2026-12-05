#include "substrate/arch_traits.hpp"
#include "substrate/bedrock_hooks.hpp"

#include <cstdlib>
#include <sys/mman.h>
#include <vector>

#if defined(FULMEN_HAS_PULSEGC)
#include <pulse/pulse_gc.hpp>
#endif

namespace fulmen::substrate {

namespace {

#if defined(FULMEN_HAS_PULSEGC)
pulse::space& global_pulse_space() noexcept {
    static pulse::space sp(pulse::config{.arena_bytes = 256ULL << 20, .collect_bytes = 16ULL << 20});
    return sp;
}
#endif

struct TlsPulseSlab {
    static constexpr size_t kSlabBytes = 16ULL << 20;
    uint8_t* base = nullptr;
    size_t offset = 0;
    std::vector<void*> overflow;

    TlsPulseSlab() noexcept {
        void* p = ::mmap(nullptr, kSlabBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (p != MAP_FAILED) base = static_cast<uint8_t*>(p);
    }
    ~TlsPulseSlab() {
        for (void* p : overflow) std::free(p);
        if (base) ::munmap(base, kSlabBytes);
    }
};

thread_local TlsPulseSlab g_slab;

void* pulse_enter(size_t) noexcept { return reinterpret_cast<void*>((g_slab.offset << 1) | 1u); }

void* pulse_alloc(void*, size_t bytes, uint32_t) noexcept {
    const size_t aligned = ((bytes ? bytes : 16u) + 15u) & ~size_t(15u);
    if (__builtin_expect(g_slab.base && g_slab.offset + aligned <= TlsPulseSlab::kSlabBytes, 1)) {
        void* p = g_slab.base + g_slab.offset;
        g_slab.offset += aligned;
        return p;
    }
#if defined(FULMEN_HAS_PULSEGC)
    pulse::guard g(global_pulse_space());
    return pulse::allocator<uint64_t>{}.allocate(aligned / sizeof(uint64_t));
#else
    void* p = std::aligned_alloc(16, aligned);
    if (p) g_slab.overflow.push_back(p);
    return p;
#endif
}

void pulse_collect(void*, const ExactStackMapEntry*, void*) noexcept {
#if defined(FULMEN_HAS_PULSEGC)
    pulse::poll();
#endif
}

void pulse_leave(void* region) noexcept {
    const auto tok = reinterpret_cast<uintptr_t>(region);
    if ((tok & 1u) && (tok >> 1) <= g_slab.offset) g_slab.offset = (tok >> 1);
    if (__builtin_expect(!g_slab.overflow.empty(), 0)) {
        for (void* p : g_slab.overflow) std::free(p);
        g_slab.overflow.clear();
    }
}

} // namespace

BedrockRegistry& bedrock_registry() noexcept {
    static BedrockRegistry inst = []() noexcept {
        BedrockRegistry r{};
        r.local_gc = {&pulse_enter, &pulse_alloc, &pulse_collect, &pulse_leave};
        return r;
    }();
    return inst;
}

const char* active_local_gc_name() noexcept {
#if defined(FULMEN_HAS_PULSEGC)
    return "pulsegc::space[Gen-Stride-Immix+NOSCAN]";
#else
    return "pulsegc::noscan_stride_eden";
#endif
}

extern "C" void* fulmen_local_enter(size_t b) noexcept { auto f = bedrock_registry().local_gc.enter_region; return f ? f(b) : nullptr; }
extern "C" void* fulmen_local_alloc(void* r, size_t b, uint32_t id) noexcept { auto f = bedrock_registry().local_gc.bump_alloc; return f ? f(r, b, id) : std::malloc(b); }
extern "C" void  fulmen_local_leave(void* r) noexcept { if (auto f = bedrock_registry().local_gc.leave_region) f(r); }

std::string_view gpr_name(TargetArch arch, uint8_t r) noexcept {
    static constexpr std::string_view kArm[32] = {"x0","x1","x2","x3","x4","x5","x6","x7","x8","x9","x10","x11","x12","x13","x14","x15","x16","x17","x18","x19","x20","x21","x22","x23","x24","x25","x26","x27","x28","x29","x30","sp"};
    static constexpr std::string_view kX64[16] = {"rax","rcx","rdx","rbx","rsp","rbp","rsi","rdi","r8","r9","r10","r11","r12","r13","r14","r15"};
    static constexpr std::string_view kRv[32]  = {"zero","ra","sp","gp","tp","t0","t1","t2","s0","s1","a0","a1","a2","a3","a4","a5","a6","a7","s2","s3","s4","s5","s6","s7","s8","s9","s10","s11","t3","t4","t5","t6"};
    static constexpr std::string_view kLa[32]  = {"$zero","$ra","$tp","$sp","$a0","$a1","$a2","$a3","$a4","$a5","$a6","$a7","$t0","$t1","$t2","$t3","$t4","$t5","$t6","$t7","$t8","$u0","$fp","$s0","$s1","$s2","$s3","$s4","$s5","$s6","$s7","$s8"};
    switch (arch) {
        case TargetArch::ARM64:       return r < 32 ? kArm[r] : "x?";
        case TargetArch::X86_64:      return r < 16 ? kX64[r] : "r?";
        case TargetArch::RISCV64:     return r < 32 ? kRv[r]  : "x?";
        case TargetArch::LoongArch64: return r < 32 ? kLa[r]  : "$r?";
    }
    return "?";
}

std::string_view fpr_name(TargetArch arch, uint8_t r) noexcept {
    static constexpr std::string_view kArm[32] = {"d0","d1","d2","d3","d4","d5","d6","d7","d8","d9","d10","d11","d12","d13","d14","d15","d16","d17","d18","d19","d20","d21","d22","d23","d24","d25","d26","d27","d28","d29","d30","d31"};
    static constexpr std::string_view kX64[16] = {"xmm0","xmm1","xmm2","xmm3","xmm4","xmm5","xmm6","xmm7","xmm8","xmm9","xmm10","xmm11","xmm12","xmm13","xmm14","xmm15"};
    static constexpr std::string_view kRv[32]  = {"ft0","ft1","ft2","ft3","ft4","ft5","ft6","ft7","fs0","fs1","fa0","fa1","fa2","fa3","fa4","fa5","fa6","fa7","fs2","fs3","fs4","fs5","fs6","fs7","fs8","fs9","fs10","fs11","ft8","ft9","ft10","ft11"};
    static constexpr std::string_view kLa[32]  = {"$fa0","$fa1","$fa2","$fa3","$fa4","$fa5","$fa6","$fa7","$ft0","$ft1","$ft2","$ft3","$ft4","$ft5","$ft6","$ft7","$ft8","$ft9","$ft10","$ft11","$ft12","$ft13","$ft14","$ft15","$fs0","$fs1","$fs2","$fs3","$fs4","$fs5","$fs6","$fs7"};
    switch (arch) {
        case TargetArch::ARM64:       return r < 32 ? kArm[r] : "d?";
        case TargetArch::X86_64:      return r < 16 ? kX64[r] : "xmm?";
        case TargetArch::RISCV64:     return r < 32 ? kRv[r]  : "f?";
        case TargetArch::LoongArch64: return r < 32 ? kLa[r]  : "$f?";
    }
    return "?";
}

} // namespace fulmen::substrate
