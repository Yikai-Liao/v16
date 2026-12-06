#pragma once

// ============================================================================
// Symmetric 64-Bit Architecture Descriptors (`ARM64` & `X86_64`)
// ----------------------------------------------------------------------------
// Hides physical register numbering, ABI argument/return registers, pinned
// `R_TLS` (`x19` on ARM64, `rbx` on x86_64 — never `r12`), and callee-saved
// masks behind one `RuntimeArchSpec` table consumed by Unified64.
// ============================================================================

#include <array>
#include <cstdint>
#include <string_view>

namespace v16::substrate {

enum class TargetArch : uint8_t { ARM64 = 0, X86_64 = 1 };

constexpr TargetArch host_arch() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    return TargetArch::X86_64;
#else
    return TargetArch::ARM64;
#endif
}

constexpr std::string_view arch_name(TargetArch a) noexcept {
    return (a == TargetArch::X86_64) ? "x86_64" : "arm64";
}

struct RuntimeArchSpec {
    TargetArch arch;
    bool uses_pinned_const_reg;
    uint8_t frame_ptr_gpr, const_pool_gpr, tls_gpr, scratch0_gpr, scratch1_gpr, scratch0_fpr, scratch1_fpr;
    uint8_t ret0_gpr, ret1_gpr, ret0_fpr;
    uint8_t num_alloc_gprs; std::array<uint8_t, 16> alloc_gprs;
    uint8_t num_alloc_fprs; std::array<uint8_t, 24> alloc_fprs;
    uint8_t num_arg_gprs;   std::array<uint8_t, 8> arg_gprs;
    uint8_t num_arg_fprs;   std::array<uint8_t, 8> arg_fprs;
    uint32_t callee_saved_gpr_mask, callee_saved_fpr_mask;
};

constexpr RuntimeArchSpec get_arch_spec(TargetArch arch) noexcept {
    if (arch == TargetArch::X86_64) {
        // System V AMD64: rbp(5)=FP, rbx(3)=R_TLS (zero SIB+REX.B overhead; released when !needs_tls);
        // r10,r11=scratch; xmm14,xmm15=scratch. RetPair: (rax=0, rdx=2) / (xmm0=0, rdx=2).
        // Callee-saved GPRs: rbx(3), r12..r15. rcx(1) is shift-aware allocatable.
        return {TargetArch::X86_64, false, 5, 0xFF, 3, 10, 11, 14, 15,
                0, 2, 0,
                12, {0, 8, 9, 6, 7, 2, 1, 3, 12, 13, 14, 15, 0, 0, 0, 0},
                14, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
                6,  {7, 6, 2, 1, 8, 9, 0, 0},
                8,  {0, 1, 2, 3, 4, 5, 6, 7},
                (1u << 3) | (1u << 12) | (1u << 13) | (1u << 14) | (1u << 15), 0u};
    }
    // AAPCS64: x29=FP, x30=LR, x20=R_CONST, x19=R_TLS (released when !needs_tls);
    // x16,x17,x8=scratch; d16,d17=scratch. RetPair: (x0=0, x1=1) / (d0=0, x1=1).
    // Callee-saved: x19, x21..x28 and d8..d15. Caller-saved: x9..x15 and d0..d7, d18..d25.
    return {TargetArch::ARM64, true, 29, 20, 19, 16, 17, 16, 17,
            0, 1, 0,
            16, {9, 10, 11, 12, 13, 14, 15, 19, 21, 22, 23, 24, 25, 26, 27, 28},
            24, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 18, 19, 20, 21, 22, 23, 24, 25},
            8,  {0, 1, 2, 3, 4, 5, 6, 7},
            8,  {0, 1, 2, 3, 4, 5, 6, 7},
            0x1FF80000u, 0x0000FF00u};
}

std::string_view gpr_name(TargetArch arch, uint8_t reg) noexcept;
std::string_view fpr_name(TargetArch arch, uint8_t reg) noexcept;

} // namespace v16::substrate
