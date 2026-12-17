// SPDX-License-Identifier: MIT
#pragma once

// Symmetric 64-bit architecture descriptors for ARM64 and X86_64.

#include <array>
#include <cstdint>
#include <string_view>

namespace v16::substrate {

enum class TargetArch : uint8_t { ARM64 = 0, X86_64 = 1 };

/// Return the compile-time host target architecture.
constexpr TargetArch host_arch() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    return TargetArch::X86_64;
#else
    return TargetArch::ARM64;
#endif
}

/// Return true when the host compiler supports Clang preserve_most C leaf calls.
constexpr bool host_supports_pmost() noexcept {
#if defined(__clang__) && (defined(__aarch64__) || defined(__x86_64__))
    return true;
#else
    return false;
#endif
}

/// Return the canonical lowercase architecture identifier.
constexpr std::string_view arch_name(TargetArch a) noexcept {
    return (a == TargetArch::X86_64) ? "x86_64" : "arm64";
}

struct RuntimeArchSpec {
    TargetArch              arch;
    bool                    uses_pinned_const_reg;
    uint8_t                 frame_ptr_gpr;
    uint8_t                 const_pool_gpr;
    uint8_t                 scratch0_gpr;
    uint8_t                 scratch1_gpr;
    uint8_t                 scratch0_fpr;
    uint8_t                 scratch1_fpr;
    uint8_t                 ret0_gpr;
    uint8_t                 ret0_fpr;
    uint8_t                 num_alloc_gprs;
    std::array<uint8_t, 16> alloc_gprs;
    uint8_t                 num_alloc_fprs;
    std::array<uint8_t, 24> alloc_fprs;
    uint8_t                 num_arg_gprs;
    std::array<uint8_t, 8>  arg_gprs;
    uint8_t                 num_arg_fprs;
    std::array<uint8_t, 8>  arg_fprs;
    uint32_t                callee_saved_gpr_mask;
    uint32_t                callee_saved_fpr_mask;
    uint32_t                pmost_saved_gpr_mask;
};

/// Return the physical register banking and calling-convention specification for arch.
constexpr RuntimeArchSpec get_arch_spec(TargetArch arch) noexcept {
    if (arch == TargetArch::X86_64) {
        constexpr uint32_t CALLEE = (1u << 3) | (1u << 12) | (1u << 13) | (1u << 14) | (1u << 15);
        constexpr uint32_t PMOST
            = CALLEE | (1u << 1) | (1u << 2) | (1u << 6) | (1u << 7) | (1u << 8) | (1u << 9);
        RuntimeArchSpec s{};
        s.arch                  = TargetArch::X86_64;
        s.frame_ptr_gpr         = 5;
        s.const_pool_gpr        = 0xFF;
        s.scratch0_gpr          = 10;
        s.scratch1_gpr          = 11;
        s.scratch0_fpr          = 14;
        s.scratch1_fpr          = 15;
        s.num_alloc_gprs        = 12;
        s.alloc_gprs            = {0, 8, 9, 6, 7, 2, 1, 3, 12, 13, 14, 15};
        s.num_alloc_fprs        = 14;
        s.alloc_fprs            = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13};
        s.num_arg_gprs          = 6;
        s.arg_gprs              = {7, 6, 2, 1, 8, 9};
        s.num_arg_fprs          = 8;
        s.arg_fprs              = {0, 1, 2, 3, 4, 5, 6, 7};
        s.callee_saved_gpr_mask = CALLEE;
        s.pmost_saved_gpr_mask  = PMOST;
        return s;
    }
    RuntimeArchSpec s{};
    s.arch                  = TargetArch::ARM64;
    s.uses_pinned_const_reg = true;
    s.frame_ptr_gpr         = 29;
    s.const_pool_gpr        = 20;
    s.scratch0_gpr          = 16;
    s.scratch1_gpr          = 17;
    s.scratch0_fpr          = 16;
    s.scratch1_fpr          = 17;
    s.num_alloc_gprs        = 16;
    s.alloc_gprs            = {9, 10, 11, 12, 13, 14, 15, 19, 21, 22, 23, 24, 25, 26, 27, 28};
    s.num_alloc_fprs        = 24;
    s.alloc_fprs
        = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 18, 19, 20, 21, 22, 23, 24, 25};
    s.num_arg_gprs          = 8;
    s.arg_gprs              = {0, 1, 2, 3, 4, 5, 6, 7};
    s.num_arg_fprs          = 8;
    s.arg_fprs              = {0, 1, 2, 3, 4, 5, 6, 7};
    s.callee_saved_gpr_mask = 0x1FF80000u;
    s.callee_saved_fpr_mask = 0x0000FF00u;
    s.pmost_saved_gpr_mask  = 0x1FF8FE00u;
    return s;
}

std::string_view gpr_name(TargetArch arch, uint8_t reg) noexcept;
std::string_view fpr_name(TargetArch arch, uint8_t reg) noexcept;

}   // namespace v16::substrate
