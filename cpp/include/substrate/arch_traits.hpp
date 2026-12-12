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

constexpr bool host_supports_pmost() noexcept {
#if defined(__clang__) && (defined(__aarch64__) || defined(__x86_64__))
    return true;
#else
    return false;
#endif
}

constexpr std::string_view arch_name(TargetArch a) noexcept {
    return (a == TargetArch::X86_64) ? "x86_64" : "arm64";
}

struct RuntimeArchSpec {
    TargetArch arch;
    bool uses_pinned_const_reg;
    uint8_t frame_ptr_gpr, const_pool_gpr, tls_gpr;
    uint8_t scratch0_gpr, scratch1_gpr, scratch0_fpr, scratch1_fpr;
    uint8_t ret0_gpr, ret0_fpr;
    uint8_t num_alloc_gprs; std::array<uint8_t, 16> alloc_gprs;
    uint8_t num_alloc_fprs; std::array<uint8_t, 24> alloc_fprs;
    uint8_t num_arg_gprs;   std::array<uint8_t, 8> arg_gprs;
    uint8_t num_arg_fprs;   std::array<uint8_t, 8> arg_fprs;
    uint32_t callee_saved_gpr_mask, callee_saved_fpr_mask;
    uint32_t pmost_saved_gpr_mask;
};

constexpr RuntimeArchSpec get_arch_spec(TargetArch arch) noexcept {
    if (arch == TargetArch::X86_64) {
        // System V AMD64: rbp(5)=FP, rbx(3)=R_TLS (released when !needs_tls);
        // r10,r11=scratch; xmm14,xmm15=scratch. Callee-saved GPRs: rbx(3), r12..r15.
        // Clang preserve_most preserves rcx,rdx,rbx,rsi,rdi,r8,r9,r12..r15 (clobbers rax,r11,
        // outgoing arg GPRs overwritten before call, and all xmm0..xmm15).
        constexpr uint32_t X64_CALLEE_GPR =
            (1u << 3) | (1u << 12) | (1u << 13) | (1u << 14) | (1u << 15);
        constexpr uint32_t X64_PMOST_GPR =
            X64_CALLEE_GPR | (1u << 1) | (1u << 2) | (1u << 6) | (1u << 7) | (1u << 8) | (1u << 9);
        return {TargetArch::X86_64, false, 5, 0xFF, 3, 10, 11, 14, 15,
                0, 0,
                12, {0, 8, 9, 6, 7, 2, 1, 3, 12, 13, 14, 15, 0, 0, 0, 0},
                14, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
                6,  {7, 6, 2, 1, 8, 9, 0, 0},
                8,  {0, 1, 2, 3, 4, 5, 6, 7},
                X64_CALLEE_GPR, 0u,
                X64_PMOST_GPR};
    }
    // AAPCS64: x29=FP, x30=LR, x20=R_CONST, x19=R_TLS (released when !needs_tls);
    // x16,x17,x8=scratch; d16,d17=scratch. Callee-saved: x19, x21..x28 and d8..d15.
    // Clang preserve_most preserves x9..x15 and x19..x28, and clobbers all d0..d31 (incl. d8..d15).
    return {TargetArch::ARM64, true, 29, 20, 19, 16, 17, 16, 17,
            0, 0,
            16, {9, 10, 11, 12, 13, 14, 15, 19, 21, 22, 23, 24, 25, 26, 27, 28},
            24, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
                 18, 19, 20, 21, 22, 23, 24, 25},
            8,  {0, 1, 2, 3, 4, 5, 6, 7},
            8,  {0, 1, 2, 3, 4, 5, 6, 7},
            0x1FF80000u, 0x0000FF00u,
            0x1FF8FE00u};
}

std::string_view gpr_name(TargetArch arch, uint8_t reg) noexcept;
std::string_view fpr_name(TargetArch arch, uint8_t reg) noexcept;

} // namespace v16::substrate
