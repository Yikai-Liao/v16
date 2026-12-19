// SPDX-License-Identifier: MIT
#include "substrate/arch_traits.hpp"

namespace v16::substrate {

/// Return the disassembly mnemonic name of a physical GPR on arch.
std::string_view gpr_name(TargetArch arch, uint8_t r) noexcept {
    static constexpr std::string_view kX64
        = "rax\0rcx\0rdx\0rbx\0rsp\0rbp\0rsi\0rdi\0r8\0\0r9\0\0r10\0r11\0r12\0r13\0r14\0r15\0";
    static constexpr std::string_view kArm
        = "x0\0\0x1\0\0x2\0\0x3\0\0x4\0\0x5\0\0x6\0\0x7\0\0x8\0\0x9\0\0x10\0x11\0x12\0x13\0x14\0x15"
          "\0"
          "x16\0x17\0x18\0x19\0x20\0x21\0x22\0x23\0x24\0x25\0x26\0x27\0x28\0x29\0x30\0sp\0\0";
    if (arch == TargetArch::X86_64) return r < 16u ? std::string_view(&kX64[r * 4u]) : "r?";
    return r < 32u ? std::string_view(&kArm[r * 4u]) : "x?";
}

/// Return the disassembly mnemonic name of a physical FPR on arch.
std::string_view fpr_name(TargetArch arch, uint8_t r) noexcept {
    static constexpr std::string_view kX64
        = "xmm0\0\0xmm1\0\0xmm2\0\0xmm3\0\0xmm4\0\0xmm5\0\0xmm6\0\0xmm7\0\0"
          "xmm8\0\0xmm9\0\0xmm10\0xmm11\0xmm12\0xmm13\0xmm14\0xmm15\0";
    static constexpr std::string_view kArm
        = "d0\0\0d1\0\0d2\0\0d3\0\0d4\0\0d5\0\0d6\0\0d7\0\0d8\0\0d9\0\0d10\0d11\0d12\0d13\0d14\0d15"
          "\0"
          "d16\0d17\0d18\0d19\0d20\0d21\0d22\0d23\0d24\0d25\0d26\0d27\0d28\0d29\0d30\0d31\0";
    if (arch == TargetArch::X86_64) return r < 16u ? std::string_view(&kX64[r * 6u]) : "xmm?";
    return r < 32u ? std::string_view(&kArm[r * 4u]) : "d?";
}

}   // namespace v16::substrate
