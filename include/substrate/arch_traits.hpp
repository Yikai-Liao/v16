#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace fulmen::substrate {

enum class TargetArch : uint8_t { ARM64 = 0, X86_64 = 1, RISCV64 = 2, LoongArch64 = 3 };

constexpr TargetArch host_arch() noexcept {
#if defined(__aarch64__) || defined(_M_ARM64)
    return TargetArch::ARM64;
#elif defined(__x86_64__) || defined(_M_X64)
    return TargetArch::X86_64;
#elif defined(__riscv) && (__riscv_xlen == 64)
    return TargetArch::RISCV64;
#elif defined(__loongarch64)
    return TargetArch::LoongArch64;
#else
    return TargetArch::ARM64;
#endif
}

constexpr std::string_view arch_name(TargetArch a) noexcept {
    constexpr std::string_view kNames[4] = {"arm64", "x86_64", "riscv64", "loongarch64"};
    return uint8_t(a) < 4 ? kNames[uint8_t(a)] : "unknown";
}

struct RuntimeArchSpec {
    TargetArch arch;
    bool has_condition_flags, uses_pinned_const_reg;
    uint8_t frame_ptr_gpr, link_gpr, const_pool_gpr, scratch0_gpr, scratch1_gpr, scratch0_fpr, scratch1_fpr;
    uint8_t num_alloc_gprs; std::array<uint8_t, 16> alloc_gprs;
    uint8_t num_alloc_fprs; std::array<uint8_t, 16> alloc_fprs;
    uint8_t num_arg_gprs;   std::array<uint8_t, 8> arg_gprs;
    uint8_t num_arg_fprs;   std::array<uint8_t, 8> arg_fprs;
    uint32_t callee_saved_gpr_mask, callee_saved_fpr_mask;
};

constexpr RuntimeArchSpec get_arch_spec(TargetArch arch) noexcept {
    switch (arch) {
        case TargetArch::ARM64:
            return {TargetArch::ARM64, true, true, 29, 30, 20, 16, 17, 16, 17,
                    15, {9,10,11,12,13,14,15,19,21,22,23,24,25,26,27,0}, 16, {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15},
                    8, {0,1,2,3,4,5,6,7}, 8, {0,1,2,3,4,5,6,7}, 0x1FF80000u, 0x0000FF00u};
        case TargetArch::X86_64:
            return {TargetArch::X86_64, true, false, 5, 0xFF, 0xFF, 10, 11, 14, 15,
                    10, {0,8,9,6,2,3,12,13,14,15,0,0,0,0,0,0}, 14, {0,1,2,3,4,5,6,7,8,9,10,11,12,13,0,0},
                    6, {7,6,2,1,8,9,0,0}, 8, {0,1,2,3,4,5,6,7}, (1u<<3)|(1u<<12)|(1u<<13)|(1u<<14)|(1u<<15), 0u};
        case TargetArch::RISCV64:
            return {TargetArch::RISCV64, false, true, 8, 1, 9, 5, 6, 0, 1,
                    14, {7,28,29,30,31,18,19,20,21,22,23,24,25,26,0,0}, 12, {10,11,12,13,14,15,16,17,2,3,4,5,0,0,0,0},
                    8, {10,11,12,13,14,15,16,17}, 8, {10,11,12,13,14,15,16,17}, 0x0FFC0200u, 0u};
        case TargetArch::LoongArch64:
            return {TargetArch::LoongArch64, false, true, 22, 1, 24, 12, 13, 8, 9,
                    14, {14,15,16,17,18,19,20,23,25,26,27,28,29,30,0,0}, 12, {0,1,2,3,4,5,6,7,10,11,12,13,0,0,0,0},
                    8, {4,5,6,7,8,9,10,11}, 8, {0,1,2,3,4,5,6,7}, 0xFF800000u, 0u};
    }
    return {};
}

std::string_view gpr_name(TargetArch arch, uint8_t reg) noexcept;
std::string_view fpr_name(TargetArch arch, uint8_t reg) noexcept;

} // namespace fulmen::substrate
