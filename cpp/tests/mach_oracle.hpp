// SPDX-License-Identifier: MIT
#pragma once

// ============================================================================
// Test-Only Reference Interpreter / Differential Oracle for `MachProgram`
// ----------------------------------------------------------------------------
// Consumes `substrate/mach_ops.def` directly so every `MachOp` has an
// obviously-correct, UB-free C++20 reference implementation with exact
// IEEE-754 f64 non-contracted semantics, signed overflow traps, bit-exact
// NegF64/AbsF64/SelectF64, stack-slot frames, intra-bundle calls, and 64-bit
// Dual-ISA SIMD (`VecElem::{I64, F64}`).
// ============================================================================

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <vector>

#include "substrate/mach_ir.hpp"

namespace v16::substrate::test_oracle {

using OracleExtCallFn = bool (*)(void* ctx,
                                 uint64_t fn_addr,
                                 std::span<const uint64_t> arg_vals,
                                 std::span<const VRegBank> arg_banks,
                                 bool returns_f64,
                                 uint64_t& out_bits) noexcept;

struct OracleOptions {
    OracleExtCallFn ext_call = nullptr;
    void* ext_ctx = nullptr;
    uint64_t max_steps = 2'000'000u;
    uint32_t max_call_depth = 256u;
    std::array<uint64_t, K_MACH_OP_COUNT>* op_counts = nullptr;
    SimdMode simd_mode = SimdMode::None; // None => default_simd_mode(host_arch())
    bool allow_fma = false;
    bool allow_fp_reassoc = false;
};

struct OracleResult {
    bool ok = false;
    RetKind ret_kind = RetKind::Void;
    uint64_t val0 = 0;
    uint64_t steps = 0;
    const char* error = nullptr;
};

namespace detail {

#if defined(__clang__) || defined(__GNUC__)
#define V16_ORACLE_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#define V16_ORACLE_NOINLINE __declspec(noinline)
#else
#define V16_ORACLE_NOINLINE
#endif

V16_ORACLE_NOINLINE inline double oracle_f64_add(double a, double b) noexcept { return a + b; }
V16_ORACLE_NOINLINE inline double oracle_f64_sub(double a, double b) noexcept { return a - b; }
V16_ORACLE_NOINLINE inline double oracle_f64_mul(double a, double b) noexcept { return a * b; }
V16_ORACLE_NOINLINE inline double oracle_f64_div(double a, double b) noexcept { return a / b; }
V16_ORACLE_NOINLINE inline double oracle_f64_sqrt(double a) noexcept { return std::sqrt(a); }
V16_ORACLE_NOINLINE inline double oracle_f64_fma(double a, double b, double c) noexcept {
    return std::fma(a, b, c);
}

[[nodiscard]] inline uint64_t oracle_fminnm_bits(uint64_t ba, uint64_t bb) noexcept {
    const double a = std::bit_cast<double>(ba);
    const double b = std::bit_cast<double>(bb);
    if (std::isnan(a) && std::isnan(b)) return ba;
    if (std::isnan(a)) return bb;
    if (std::isnan(b)) return ba;
    if (a == 0.0 && b == 0.0) return ((ba | bb) & (1ULL << 63u)) ? (1ULL << 63u) : 0ULL;
    return (a < b) ? ba : bb;
}

[[nodiscard]] inline uint64_t oracle_fmaxnm_bits(uint64_t ba, uint64_t bb) noexcept {
    const double a = std::bit_cast<double>(ba);
    const double b = std::bit_cast<double>(bb);
    if (std::isnan(a) && std::isnan(b)) return ba;
    if (std::isnan(a)) return bb;
    if (std::isnan(b)) return ba;
    if (a == 0.0 && b == 0.0) return ((ba & bb) & (1ULL << 63u)) ? (1ULL << 63u) : 0ULL;
    return (a > b) ? ba : bb;
}

struct alignas(32) VecReg {
    std::array<uint8_t, 32> bytes{};
};

[[nodiscard]] inline uint64_t oracle_sar_u64(uint64_t val, unsigned shift) noexcept {
    const unsigned sh = shift & 63u;
    if (sh == 0u) return val;
    const uint64_t sign_fill = (val & (1ULL << 63u)) ? (~0ULL << (64u - sh)) : 0ULL;
    return (val >> sh) | sign_fill;
}

[[nodiscard]] inline bool oracle_cmp_i64(CondCode cc, uint64_t ua, uint64_t ub) noexcept {
    const auto sa = static_cast<int64_t>(ua);
    const auto sb = static_cast<int64_t>(ub);
    switch (cc) {
        case CondCode::Eq:  return ua == ub;
        case CondCode::Ne:  return ua != ub;
        case CondCode::Lt:  return sa < sb;
        case CondCode::Le:  return sa <= sb;
        case CondCode::Gt:  return sa > sb;
        case CondCode::Ge:  return sa >= sb;
        case CondCode::Ult: return ua < ub;
        case CondCode::Ule: return ua <= ub;
        case CondCode::Ugt: return ua > ub;
        case CondCode::Uge: return ua >= ub;
    }
    return false;
}

[[nodiscard]] inline bool oracle_cmp_f64(CondCode cc, uint64_t ba, uint64_t bb) noexcept {
    const double a = std::bit_cast<double>(ba);
    const double b = std::bit_cast<double>(bb);
    switch (cc) {
        case CondCode::Eq: return a == b;
        case CondCode::Ne: return a != b;
        case CondCode::Lt: return a < b;
        case CondCode::Le: return a <= b;
        case CondCode::Gt: return a > b;
        case CondCode::Ge: return a >= b;
        case CondCode::Ult:
        case CondCode::Ule:
        case CondCode::Ugt:
        case CondCode::Uge: return false;
    }
    return false;
}

struct OracleFrame;

[[nodiscard]] inline OracleResult eval_entry_impl(std::span<const MachProgram* const> bundle,
                                                  uint16_t entry_idx,
                                                  std::span<const uint64_t> args,
                                                  const OracleOptions& opts,
                                                  uint32_t depth,
                                                  uint64_t& total_steps) noexcept;

struct OracleFrame {
    std::span<const MachProgram* const> bundle;
    const MachProgram* prog = nullptr;
    const OracleOptions* opts = nullptr;
    uint16_t entry_idx = 0;
    uint32_t depth = 0;
    uint64_t* total_steps = nullptr;
    size_t pc = 0;
    std::vector<uint64_t> regs;
    std::vector<VecReg> vregs;
    std::vector<uint64_t> stack_words;
    std::vector<VecReg> vec_stack;
    std::vector<size_t> label_pos;
    SimdMode eff_simd_mode = SimdMode::Neon128;
    uint32_t vec_bytes = 16u;
    bool returned = false;
    OracleResult ret{};
    const char* err = nullptr;

    [[nodiscard]] bool fail(const char* msg) noexcept {
        err = msg;
        return false;
    }

    [[nodiscard]] uint64_t rd(uint16_t v) const noexcept {
        return (v < regs.size()) ? regs[v] : 0ULL;
    }

    void wr(uint16_t v, uint64_t val) noexcept {
        if (v < regs.size()) regs[v] = val;
    }

    [[nodiscard]] VecReg rdv(uint16_t v) const noexcept {
        return (v < vregs.size()) ? vregs[v] : VecReg{};
    }

    void wrv(uint16_t v, const VecReg& val) noexcept {
        if (v < vregs.size()) {
            vregs[v] = val;
            for (uint32_t i = vec_bytes; i < 32u; ++i) vregs[v].bytes[i] = 0u;
        }
    }

    [[nodiscard]] bool jump_label(uint16_t lbl) noexcept {
        if (lbl >= label_pos.size() || label_pos[lbl] == std::numeric_limits<size_t>::max()) {
            return fail("ORACLE_UNBOUND_LABEL");
        }
        pc = label_pos[lbl];
        return true;
    }

    [[nodiscard]] bool invoke_ext_call(const MachInst& ins, uint64_t fn_addr,
                                       bool returns_f64) noexcept {
        if (!opts->ext_call) return fail("ORACLE_MISSING_EXT_CALL_HANDLER");
        const auto raw_args = prog->call_args_of(ins);
        std::array<uint64_t, kMaxCallArgs> arg_vals{};
        std::array<VRegBank, kMaxCallArgs> arg_banks{};
        for (size_t k = 0; k < raw_args.size(); ++k) {
            arg_vals[k] = rd(raw_args[k]);
            arg_banks[k] = prog->vreg_bank(raw_args[k]);
        }
        uint64_t out_bits = 0;
        if (!opts->ext_call(opts->ext_ctx, fn_addr,
                            std::span<const uint64_t>{arg_vals.data(), raw_args.size()},
                            std::span<const VRegBank>{arg_banks.data(), raw_args.size()},
                            returns_f64, out_bits)) {
            return fail("ORACLE_EXT_CALL_FAILED");
        }
        if (ins.dst != kInvalidVReg) wr(ins.dst, out_bits);
        return true;
    }
};

[[nodiscard]] inline uintptr_t eff_addr(const OracleFrame& f, const MachInst& ins) noexcept {
    const auto disp = static_cast<uint64_t>(static_cast<int64_t>(ins.imm32));
    return static_cast<uintptr_t>(f.rd(ins.lhs) + disp);
}

template <MachOp Op>
[[nodiscard]] inline bool exec_mach_op(OracleFrame& f, const MachInst& ins) noexcept;

template <>
inline bool exec_mach_op<MachOp::MovImm64>(OracleFrame& f, const MachInst& ins) noexcept {
    f.wr(ins.dst, static_cast<uint64_t>(static_cast<int64_t>(ins.imm64)));
    return true;
}

template <>
inline bool exec_mach_op<MachOp::LoadConstPool>(OracleFrame& f, const MachInst& ins) noexcept {
    if (ins.const_idx >= f.prog->const_pool.size()) return f.fail("ORACLE_CONST_IDX_OOB");
    f.wr(ins.dst, f.prog->const_pool[ins.const_idx].raw_bits);
    return true;
}

template <>
inline bool exec_mach_op<MachOp::LoadConstF64>(OracleFrame& f, const MachInst& ins) noexcept {
    if (ins.const_idx >= f.prog->const_pool.size()) return f.fail("ORACLE_CONST_IDX_OOB");
    f.wr(ins.dst, f.prog->const_pool[ins.const_idx].raw_bits);
    return true;
}

template <>
inline bool exec_mach_op<MachOp::MovReg>(OracleFrame& f, const MachInst& ins) noexcept {
    f.wr(ins.dst, f.rd(ins.lhs));
    return true;
}

template <>
inline bool exec_mach_op<MachOp::MovF64>(OracleFrame& f, const MachInst& ins) noexcept {
    f.wr(ins.dst, f.rd(ins.lhs));
    return true;
}

template <>
inline bool exec_mach_op<MachOp::StackSlotAddr>(OracleFrame& f, const MachInst& ins) noexcept {
    if (MachProgram::is_aligned32_slot_off(ins.imm32)) {
        const int32_t off = f.prog->resolve_aligned32_slot_offset(ins.imm32);
        if (off < 0 || static_cast<size_t>(off) + 8u > f.vec_stack.size() * sizeof(VecReg)) {
            return f.fail("ORACLE_STACK_SLOT_OOB");
        }
        const auto base = reinterpret_cast<uintptr_t>(f.vec_stack.data());
        f.wr(ins.dst, static_cast<uint64_t>(base + static_cast<uintptr_t>(off)));
        return true;
    }
    const int32_t off = f.prog->resolve_slot_offset(ins.imm32);
    if (off < 0 || static_cast<size_t>(off) + 8u > f.stack_words.size() * sizeof(uint64_t)) {
        return f.fail("ORACLE_STACK_SLOT_OOB");
    }
    const auto base = reinterpret_cast<uintptr_t>(f.stack_words.data());
    f.wr(ins.dst, static_cast<uint64_t>(base + static_cast<uintptr_t>(off)));
    return true;
}

template <>
inline bool exec_mach_op<MachOp::LoadI64>(OracleFrame& f, const MachInst& ins) noexcept {
    uint64_t v = 0;
    std::memcpy(&v, reinterpret_cast<const void*>(eff_addr(f, ins)), sizeof(v));
    f.wr(ins.dst, v);
    return true;
}

template <>
inline bool exec_mach_op<MachOp::LoadU32>(OracleFrame& f, const MachInst& ins) noexcept {
    uint32_t v = 0;
    std::memcpy(&v, reinterpret_cast<const void*>(eff_addr(f, ins)), sizeof(v));
    f.wr(ins.dst, static_cast<uint64_t>(v));
    return true;
}

template <>
inline bool exec_mach_op<MachOp::LoadS32>(OracleFrame& f, const MachInst& ins) noexcept {
    int32_t v = 0;
    std::memcpy(&v, reinterpret_cast<const void*>(eff_addr(f, ins)), sizeof(v));
    f.wr(ins.dst, static_cast<uint64_t>(static_cast<int64_t>(v)));
    return true;
}

template <>
inline bool exec_mach_op<MachOp::LoadU16>(OracleFrame& f, const MachInst& ins) noexcept {
    uint16_t v = 0;
    std::memcpy(&v, reinterpret_cast<const void*>(eff_addr(f, ins)), sizeof(v));
    f.wr(ins.dst, static_cast<uint64_t>(v));
    return true;
}

template <>
inline bool exec_mach_op<MachOp::LoadU8>(OracleFrame& f, const MachInst& ins) noexcept {
    uint8_t v = 0;
    std::memcpy(&v, reinterpret_cast<const void*>(eff_addr(f, ins)), sizeof(v));
    f.wr(ins.dst, static_cast<uint64_t>(v));
    return true;
}

template <>
inline bool exec_mach_op<MachOp::StoreI64>(OracleFrame& f, const MachInst& ins) noexcept {
    const uint64_t v = f.rd(ins.rhs);
    std::memcpy(reinterpret_cast<void*>(eff_addr(f, ins)), &v, sizeof(v));
    return true;
}

template <>
inline bool exec_mach_op<MachOp::StoreI32>(OracleFrame& f, const MachInst& ins) noexcept {
    const auto v = static_cast<uint32_t>(f.rd(ins.rhs));
    std::memcpy(reinterpret_cast<void*>(eff_addr(f, ins)), &v, sizeof(v));
    return true;
}

template <>
inline bool exec_mach_op<MachOp::StoreU8>(OracleFrame& f, const MachInst& ins) noexcept {
    const auto v = static_cast<uint8_t>(f.rd(ins.rhs));
    std::memcpy(reinterpret_cast<void*>(eff_addr(f, ins)), &v, sizeof(v));
    return true;
}

template <>
inline bool exec_mach_op<MachOp::LoadF64>(OracleFrame& f, const MachInst& ins) noexcept {
    uint64_t v = 0;
    std::memcpy(&v, reinterpret_cast<const void*>(eff_addr(f, ins)), sizeof(v));
    f.wr(ins.dst, v);
    return true;
}

template <>
inline bool exec_mach_op<MachOp::StoreF64>(OracleFrame& f, const MachInst& ins) noexcept {
    const uint64_t v = f.rd(ins.rhs);
    std::memcpy(reinterpret_cast<void*>(eff_addr(f, ins)), &v, sizeof(v));
    return true;
}

template <>
inline bool exec_mach_op<MachOp::AddI64>(OracleFrame& f, const MachInst& ins) noexcept {
    f.wr(ins.dst, f.rd(ins.lhs) + f.rd(ins.rhs));
    return true;
}

template <>
inline bool exec_mach_op<MachOp::SubI64>(OracleFrame& f, const MachInst& ins) noexcept {
    f.wr(ins.dst, f.rd(ins.lhs) - f.rd(ins.rhs));
    return true;
}

template <>
inline bool exec_mach_op<MachOp::MulI64>(OracleFrame& f, const MachInst& ins) noexcept {
    f.wr(ins.dst, f.rd(ins.lhs) * f.rd(ins.rhs));
    return true;
}

template <>
inline bool exec_mach_op<MachOp::AndI64>(OracleFrame& f, const MachInst& ins) noexcept {
    f.wr(ins.dst, f.rd(ins.lhs) & f.rd(ins.rhs));
    return true;
}

template <>
inline bool exec_mach_op<MachOp::OrI64>(OracleFrame& f, const MachInst& ins) noexcept {
    f.wr(ins.dst, f.rd(ins.lhs) | f.rd(ins.rhs));
    return true;
}

template <>
inline bool exec_mach_op<MachOp::XorI64>(OracleFrame& f, const MachInst& ins) noexcept {
    f.wr(ins.dst, f.rd(ins.lhs) ^ f.rd(ins.rhs));
    return true;
}

template <>
inline bool exec_mach_op<MachOp::ShlI64>(OracleFrame& f, const MachInst& ins) noexcept {
    f.wr(ins.dst, f.rd(ins.lhs) << static_cast<unsigned>(f.rd(ins.rhs) & 63ULL));
    return true;
}

template <>
inline bool exec_mach_op<MachOp::SarI64>(OracleFrame& f, const MachInst& ins) noexcept {
    f.wr(ins.dst, oracle_sar_u64(f.rd(ins.lhs), static_cast<unsigned>(f.rd(ins.rhs) & 63ULL)));
    return true;
}

template <>
inline bool exec_mach_op<MachOp::NegI64>(OracleFrame& f, const MachInst& ins) noexcept {
    f.wr(ins.dst, 0ULL - f.rd(ins.lhs));
    return true;
}

template <>
inline bool exec_mach_op<MachOp::SelectI64>(OracleFrame& f, const MachInst& ins) noexcept {
    f.wr(ins.dst, (f.rd(ins.fn_vreg) != 0ULL) ? f.rd(ins.lhs) : f.rd(ins.rhs));
    return true;
}

template <>
inline bool exec_mach_op<MachOp::AddImmI64>(OracleFrame& f, const MachInst& ins) noexcept {
    f.wr(ins.dst, f.rd(ins.lhs) + static_cast<uint64_t>(static_cast<int64_t>(ins.imm32)));
    return true;
}

template <>
inline bool exec_mach_op<MachOp::AndImmI64>(OracleFrame& f, const MachInst& ins) noexcept {
    f.wr(ins.dst, f.rd(ins.lhs) & static_cast<uint64_t>(static_cast<int64_t>(ins.imm32)));
    return true;
}

template <>
inline bool exec_mach_op<MachOp::ShiftImmI64>(OracleFrame& f, const MachInst& ins) noexcept {
    const unsigned sh = static_cast<unsigned>(ins.imm32) & 63u;
    const auto sk = static_cast<ShiftKind>(ins.aux);
    if (sk == ShiftKind::Shl)       f.wr(ins.dst, f.rd(ins.lhs) << sh);
    else if (sk == ShiftKind::ShrU) f.wr(ins.dst, f.rd(ins.lhs) >> sh);
    else                            f.wr(ins.dst, oracle_sar_u64(f.rd(ins.lhs), sh));
    return true;
}

template <>
inline bool exec_mach_op<MachOp::AddI64Ovf>(OracleFrame& f, const MachInst& ins) noexcept {
    int64_t out = 0;
    const bool ovf = __builtin_add_overflow(static_cast<int64_t>(f.rd(ins.lhs)),
                                            static_cast<int64_t>(f.rd(ins.rhs)), &out);
    f.wr(ins.dst, static_cast<uint64_t>(out));
    return ovf ? f.jump_label(ins.target_label) : true;
}

template <>
inline bool exec_mach_op<MachOp::SubI64Ovf>(OracleFrame& f, const MachInst& ins) noexcept {
    int64_t out = 0;
    const bool ovf = __builtin_sub_overflow(static_cast<int64_t>(f.rd(ins.lhs)),
                                            static_cast<int64_t>(f.rd(ins.rhs)), &out);
    f.wr(ins.dst, static_cast<uint64_t>(out));
    return ovf ? f.jump_label(ins.target_label) : true;
}

template <>
inline bool exec_mach_op<MachOp::MulI64Ovf>(OracleFrame& f, const MachInst& ins) noexcept {
    int64_t out = 0;
    const bool ovf = __builtin_mul_overflow(static_cast<int64_t>(f.rd(ins.lhs)),
                                            static_cast<int64_t>(f.rd(ins.rhs)), &out);
    f.wr(ins.dst, static_cast<uint64_t>(out));
    return ovf ? f.jump_label(ins.target_label) : true;
}

template <>
inline bool exec_mach_op<MachOp::CvtI64ToF64>(OracleFrame& f, const MachInst& ins) noexcept {
    const auto d = static_cast<double>(static_cast<int64_t>(f.rd(ins.lhs)));
    f.wr(ins.dst, std::bit_cast<uint64_t>(d));
    return true;
}

template <>
inline bool exec_mach_op<MachOp::BitcastF64ToI64>(OracleFrame& f, const MachInst& ins) noexcept {
    f.wr(ins.dst, f.rd(ins.lhs));
    return true;
}

template <>
inline bool exec_mach_op<MachOp::AddF64>(OracleFrame& f, const MachInst& ins) noexcept {
    const double r = oracle_f64_add(std::bit_cast<double>(f.rd(ins.lhs)),
                                    std::bit_cast<double>(f.rd(ins.rhs)));
    f.wr(ins.dst, std::bit_cast<uint64_t>(r));
    return true;
}

template <>
inline bool exec_mach_op<MachOp::SubF64>(OracleFrame& f, const MachInst& ins) noexcept {
    const double r = oracle_f64_sub(std::bit_cast<double>(f.rd(ins.lhs)),
                                    std::bit_cast<double>(f.rd(ins.rhs)));
    f.wr(ins.dst, std::bit_cast<uint64_t>(r));
    return true;
}

template <>
inline bool exec_mach_op<MachOp::MulF64>(OracleFrame& f, const MachInst& ins) noexcept {
    const double r = oracle_f64_mul(std::bit_cast<double>(f.rd(ins.lhs)),
                                    std::bit_cast<double>(f.rd(ins.rhs)));
    f.wr(ins.dst, std::bit_cast<uint64_t>(r));
    return true;
}

template <>
inline bool exec_mach_op<MachOp::DivF64>(OracleFrame& f, const MachInst& ins) noexcept {
    const double r = oracle_f64_div(std::bit_cast<double>(f.rd(ins.lhs)),
                                    std::bit_cast<double>(f.rd(ins.rhs)));
    f.wr(ins.dst, std::bit_cast<uint64_t>(r));
    return true;
}

template <>
inline bool exec_mach_op<MachOp::NegF64>(OracleFrame& f, const MachInst& ins) noexcept {
    f.wr(ins.dst, f.rd(ins.lhs) ^ (1ULL << 63u));
    return true;
}

template <>
inline bool exec_mach_op<MachOp::SqrtF64>(OracleFrame& f, const MachInst& ins) noexcept {
    const double r = oracle_f64_sqrt(std::bit_cast<double>(f.rd(ins.lhs)));
    f.wr(ins.dst, std::bit_cast<uint64_t>(r));
    return true;
}

template <>
inline bool exec_mach_op<MachOp::AbsF64>(OracleFrame& f, const MachInst& ins) noexcept {
    f.wr(ins.dst, f.rd(ins.lhs) & ~(1ULL << 63u));
    return true;
}

template <>
inline bool exec_mach_op<MachOp::SelectF64>(OracleFrame& f, const MachInst& ins) noexcept {
    f.wr(ins.dst, (f.rd(ins.fn_vreg) != 0ULL) ? f.rd(ins.lhs) : f.rd(ins.rhs));
    return true;
}

template <>
inline bool exec_mach_op<MachOp::CmpI64>(OracleFrame& f, const MachInst& ins) noexcept {
    f.wr(ins.dst, oracle_cmp_i64(ins.cond, f.rd(ins.lhs), f.rd(ins.rhs)) ? 1ULL : 0ULL);
    return true;
}

template <>
inline bool exec_mach_op<MachOp::CmpF64>(OracleFrame& f, const MachInst& ins) noexcept {
    f.wr(ins.dst, oracle_cmp_f64(ins.cond, f.rd(ins.lhs), f.rd(ins.rhs)) ? 1ULL : 0ULL);
    return true;
}

template <>
inline bool exec_mach_op<MachOp::Label>(OracleFrame&, const MachInst&) noexcept {
    return true;
}

template <>
inline bool exec_mach_op<MachOp::Jump>(OracleFrame& f, const MachInst& ins) noexcept {
    return f.jump_label(ins.target_label);
}

template <>
inline bool exec_mach_op<MachOp::BranchZero>(OracleFrame& f, const MachInst& ins) noexcept {
    return (f.rd(ins.lhs) == 0ULL) ? f.jump_label(ins.target_label) : true;
}

template <>
inline bool exec_mach_op<MachOp::BranchNonZero>(OracleFrame& f, const MachInst& ins) noexcept {
    return (f.rd(ins.lhs) != 0ULL) ? f.jump_label(ins.target_label) : true;
}

template <>
inline bool exec_mach_op<MachOp::BranchCmpI64>(OracleFrame& f, const MachInst& ins) noexcept {
    return oracle_cmp_i64(ins.cond, f.rd(ins.lhs), f.rd(ins.rhs))
               ? f.jump_label(ins.target_label)
               : true;
}

template <>
inline bool exec_mach_op<MachOp::BranchCmpImmI64>(OracleFrame& f, const MachInst& ins) noexcept {
    const auto imm = static_cast<uint64_t>(static_cast<int64_t>(ins.imm32));
    return oracle_cmp_i64(ins.cond, f.rd(ins.lhs), imm) ? f.jump_label(ins.target_label) : true;
}

template <>
inline bool exec_mach_op<MachOp::BranchCmpF64>(OracleFrame& f, const MachInst& ins) noexcept {
    return oracle_cmp_f64(ins.cond, f.rd(ins.lhs), f.rd(ins.rhs))
               ? f.jump_label(ins.target_label)
               : true;
}

template <>
inline bool exec_mach_op<MachOp::CallConstPtrI64>(OracleFrame& f, const MachInst& ins) noexcept {
    if (ins.const_idx >= f.prog->const_pool.size()) return f.fail("ORACLE_CONST_IDX_OOB");
    return f.invoke_ext_call(ins, f.prog->const_pool[ins.const_idx].raw_bits, false);
}

template <>
inline bool exec_mach_op<MachOp::CallConstPtrF64>(OracleFrame& f, const MachInst& ins) noexcept {
    if (ins.const_idx >= f.prog->const_pool.size()) return f.fail("ORACLE_CONST_IDX_OOB");
    return f.invoke_ext_call(ins, f.prog->const_pool[ins.const_idx].raw_bits, true);
}

template <>
inline bool exec_mach_op<MachOp::CallConstPtrBoxF64>(OracleFrame& f, const MachInst& ins) noexcept {
    if (ins.const_idx >= f.prog->const_pool.size()) return f.fail("ORACLE_CONST_IDX_OOB");
    return f.invoke_ext_call(ins, f.prog->const_pool[ins.const_idx].raw_bits, false);
}

template <>
inline bool exec_mach_op<MachOp::CallSelfI64>(OracleFrame& f, const MachInst& ins) noexcept {
    const auto raw_args = f.prog->call_args_of(ins);
    std::array<uint64_t, kMaxCallArgs> arg_vals{};
    for (size_t k = 0; k < raw_args.size(); ++k) arg_vals[k] = f.rd(raw_args[k]);
    const OracleResult sub = eval_entry_impl(
        f.bundle, f.entry_idx, std::span<const uint64_t>{arg_vals.data(), raw_args.size()},
        *f.opts, f.depth + 1u, *f.total_steps);
    if (!sub.ok) return f.fail(sub.error ? sub.error : "ORACLE_SELF_CALL_FAILED");
    if (ins.dst != kInvalidVReg) f.wr(ins.dst, sub.val0);
    return true;
}

template <>
inline bool exec_mach_op<MachOp::CallSelfF64>(OracleFrame& f, const MachInst& ins) noexcept {
    const auto raw_args = f.prog->call_args_of(ins);
    std::array<uint64_t, kMaxCallArgs> arg_vals{};
    for (size_t k = 0; k < raw_args.size(); ++k) arg_vals[k] = f.rd(raw_args[k]);
    const OracleResult sub = eval_entry_impl(
        f.bundle, f.entry_idx, std::span<const uint64_t>{arg_vals.data(), raw_args.size()},
        *f.opts, f.depth + 1u, *f.total_steps);
    if (!sub.ok) return f.fail(sub.error ? sub.error : "ORACLE_SELF_CALL_FAILED");
    if (ins.dst != kInvalidVReg) f.wr(ins.dst, sub.val0);
    return true;
}

template <>
inline bool exec_mach_op<MachOp::CallBundleEntry>(OracleFrame& f, const MachInst& ins) noexcept {
    const auto raw_args = f.prog->call_args_of(ins);
    std::array<uint64_t, kMaxCallArgs> arg_vals{};
    for (size_t k = 0; k < raw_args.size(); ++k) arg_vals[k] = f.rd(raw_args[k]);
    const OracleResult sub = eval_entry_impl(
        f.bundle, ins.target_label, std::span<const uint64_t>{arg_vals.data(), raw_args.size()},
        *f.opts, f.depth + 1u, *f.total_steps);
    if (!sub.ok) return f.fail(sub.error ? sub.error : "ORACLE_BUNDLE_CALL_FAILED");
    if (ins.dst != kInvalidVReg) f.wr(ins.dst, sub.val0);
    return true;
}

template <>
inline bool exec_mach_op<MachOp::RetI64>(OracleFrame& f, const MachInst& ins) noexcept {
    f.returned = true;
    const uint64_t v = (ins.lhs != kInvalidVReg) ? f.rd(ins.lhs) : 0ULL;
    f.ret = OracleResult{true, RetKind::I64, v, *f.total_steps, nullptr};
    return true;
}

template <>
inline bool exec_mach_op<MachOp::RetF64>(OracleFrame& f, const MachInst& ins) noexcept {
    f.returned = true;
    const uint64_t v = (ins.lhs != kInvalidVReg) ? f.rd(ins.lhs) : 0ULL;
    f.ret = OracleResult{true, RetKind::F64, v, *f.total_steps, nullptr};
    return true;
}

template <typename T>
[[nodiscard]] inline T vec_get(const VecReg& r, uint32_t lane) noexcept {
    T val{};
    std::memcpy(&val, r.bytes.data() + lane * sizeof(T), sizeof(T));
    return val;
}

template <typename T>
inline void vec_set(VecReg& r, uint32_t lane, T val) noexcept {
    std::memcpy(r.bytes.data() + lane * sizeof(T), &val, sizeof(T));
}

template <>
inline bool exec_mach_op<MachOp::VecMov>(OracleFrame& f, const MachInst& ins) noexcept {
    f.wrv(ins.dst, f.rdv(ins.lhs));
    return true;
}

template <>
inline bool exec_mach_op<MachOp::VecLoad>(OracleFrame& f, const MachInst& ins) noexcept {
    VecReg r{};
    std::memcpy(r.bytes.data(), reinterpret_cast<const void*>(eff_addr(f, ins)), f.vec_bytes);
    f.wrv(ins.dst, r);
    return true;
}

template <>
inline bool exec_mach_op<MachOp::VecStore>(OracleFrame& f, const MachInst& ins) noexcept {
    const VecReg r = f.rdv(ins.rhs);
    std::memcpy(reinterpret_cast<void*>(eff_addr(f, ins)), r.bytes.data(), f.vec_bytes);
    return true;
}

template <>
inline bool exec_mach_op<MachOp::VecSplat>(OracleFrame& f, const MachInst& ins) noexcept {
    VecReg out{};
    if (ins.lhs != kInvalidVReg) {
        const uint64_t raw = f.rd(ins.lhs);
        for (uint32_t i = 0; i < f.vec_bytes / 8u; ++i) vec_set<uint64_t>(out, i, raw);
    }
    f.wrv(ins.dst, out);
    return true;
}

template <>
inline bool exec_mach_op<MachOp::VecAdd>(OracleFrame& f, const MachInst& ins) noexcept {
    const VecReg a = f.rdv(ins.lhs), b = f.rdv(ins.rhs);
    VecReg out{};
    if (static_cast<VecElem>(ins.aux) == VecElem::F64) {
        for (uint32_t i = 0; i < f.vec_bytes / 8u; ++i) {
            const double r = oracle_f64_add(std::bit_cast<double>(vec_get<uint64_t>(a, i)),
                                            std::bit_cast<double>(vec_get<uint64_t>(b, i)));
            vec_set<uint64_t>(out, i, std::bit_cast<uint64_t>(r));
        }
    } else {
        for (uint32_t i = 0; i < f.vec_bytes / 8u; ++i) {
            vec_set<uint64_t>(out, i, vec_get<uint64_t>(a, i) + vec_get<uint64_t>(b, i));
        }
    }
    f.wrv(ins.dst, out);
    return true;
}

template <>
inline bool exec_mach_op<MachOp::VecSub>(OracleFrame& f, const MachInst& ins) noexcept {
    const VecReg a = f.rdv(ins.lhs), b = f.rdv(ins.rhs);
    VecReg out{};
    if (static_cast<VecElem>(ins.aux) == VecElem::F64) {
        for (uint32_t i = 0; i < f.vec_bytes / 8u; ++i) {
            const double r = oracle_f64_sub(std::bit_cast<double>(vec_get<uint64_t>(a, i)),
                                            std::bit_cast<double>(vec_get<uint64_t>(b, i)));
            vec_set<uint64_t>(out, i, std::bit_cast<uint64_t>(r));
        }
    } else {
        for (uint32_t i = 0; i < f.vec_bytes / 8u; ++i) {
            vec_set<uint64_t>(out, i, vec_get<uint64_t>(a, i) - vec_get<uint64_t>(b, i));
        }
    }
    f.wrv(ins.dst, out);
    return true;
}

template <>
inline bool exec_mach_op<MachOp::VecMul>(OracleFrame& f, const MachInst& ins) noexcept {
    if (static_cast<VecElem>(ins.aux) != VecElem::F64) return f.fail("ORACLE_VEC_MUL_ELEM_INVALID");
    const VecReg a = f.rdv(ins.lhs), b = f.rdv(ins.rhs);
    VecReg out{};
    for (uint32_t i = 0; i < f.vec_bytes / 8u; ++i) {
        const double r = oracle_f64_mul(std::bit_cast<double>(vec_get<uint64_t>(a, i)),
                                        std::bit_cast<double>(vec_get<uint64_t>(b, i)));
        vec_set<uint64_t>(out, i, std::bit_cast<uint64_t>(r));
    }
    f.wrv(ins.dst, out);
    return true;
}

template <>
inline bool exec_mach_op<MachOp::VecDiv>(OracleFrame& f, const MachInst& ins) noexcept {
    if (static_cast<VecElem>(ins.aux) != VecElem::F64) return f.fail("ORACLE_VEC_DIV_ELEM_INVALID");
    const VecReg a = f.rdv(ins.lhs), b = f.rdv(ins.rhs);
    VecReg out{};
    for (uint32_t i = 0; i < f.vec_bytes / 8u; ++i) {
        const double r = oracle_f64_div(std::bit_cast<double>(vec_get<uint64_t>(a, i)),
                                        std::bit_cast<double>(vec_get<uint64_t>(b, i)));
        vec_set<uint64_t>(out, i, std::bit_cast<uint64_t>(r));
    }
    f.wrv(ins.dst, out);
    return true;
}

template <>
inline bool exec_mach_op<MachOp::VecMin>(OracleFrame& f, const MachInst& ins) noexcept {
    if (static_cast<VecElem>(ins.aux) != VecElem::F64) return f.fail("ORACLE_VEC_MIN_ELEM_INVALID");
    const VecReg a = f.rdv(ins.lhs), b = f.rdv(ins.rhs);
    VecReg out{};
    for (uint32_t i = 0; i < f.vec_bytes / 8u; ++i) {
        const uint64_t ba = vec_get<uint64_t>(a, i), bb = vec_get<uint64_t>(b, i);
        if (f.eff_simd_mode == SimdMode::Neon128 && f.opts->allow_fp_reassoc) {
            vec_set<uint64_t>(out, i, oracle_fminnm_bits(ba, bb));
        } else {
            const double da = std::bit_cast<double>(ba), db = std::bit_cast<double>(bb);
            vec_set<uint64_t>(out, i, (da < db) ? ba : bb);
        }
    }
    f.wrv(ins.dst, out);
    return true;
}

template <>
inline bool exec_mach_op<MachOp::VecMax>(OracleFrame& f, const MachInst& ins) noexcept {
    if (static_cast<VecElem>(ins.aux) != VecElem::F64) return f.fail("ORACLE_VEC_MAX_ELEM_INVALID");
    const VecReg a = f.rdv(ins.lhs), b = f.rdv(ins.rhs);
    VecReg out{};
    for (uint32_t i = 0; i < f.vec_bytes / 8u; ++i) {
        const uint64_t ba = vec_get<uint64_t>(a, i), bb = vec_get<uint64_t>(b, i);
        if (f.eff_simd_mode == SimdMode::Neon128 && f.opts->allow_fp_reassoc) {
            vec_set<uint64_t>(out, i, oracle_fmaxnm_bits(ba, bb));
        } else {
            const double da = std::bit_cast<double>(ba), db = std::bit_cast<double>(bb);
            vec_set<uint64_t>(out, i, (da > db) ? ba : bb);
        }
    }
    f.wrv(ins.dst, out);
    return true;
}

template <>
inline bool exec_mach_op<MachOp::VecFma>(OracleFrame& f, const MachInst& ins) noexcept {
    const VecReg a = f.rdv(ins.lhs), b = f.rdv(ins.rhs), acc = f.rdv(ins.fn_vreg);
    VecReg out{};
    const bool neg = (ins.pad_ == 1u);
    for (uint32_t i = 0; i < f.vec_bytes / 8u; ++i) {
        const double da = std::bit_cast<double>(vec_get<uint64_t>(a, i));
        const double db = std::bit_cast<double>(vec_get<uint64_t>(b, i));
        const double dc = std::bit_cast<double>(vec_get<uint64_t>(acc, i));
        const double r = oracle_f64_fma(neg ? -da : da, db, dc);
        vec_set<uint64_t>(out, i, std::bit_cast<uint64_t>(r));
    }
    f.wrv(ins.dst, out);
    return true;
}

template <>
inline bool exec_mach_op<MachOp::VecReduceAdd>(OracleFrame& f, const MachInst& ins) noexcept {
    const VecReg a = f.rdv(ins.lhs);
    const auto elem = static_cast<VecElem>(ins.aux);
    if (elem == VecElem::I64) {
        uint64_t sum = 0ULL;
        for (uint32_t i = 0; i < f.vec_bytes / 8u; ++i) sum += vec_get<uint64_t>(a, i);
        f.wr(ins.dst, sum);
        return true;
    }
    if (f.vec_bytes == 16u) {
        const double e0 = std::bit_cast<double>(vec_get<uint64_t>(a, 0));
        const double e1 = std::bit_cast<double>(vec_get<uint64_t>(a, 1));
        f.wr(ins.dst, std::bit_cast<uint64_t>(oracle_f64_add(e0, e1)));
    } else {
        const double e0 = std::bit_cast<double>(vec_get<uint64_t>(a, 0));
        const double e1 = std::bit_cast<double>(vec_get<uint64_t>(a, 1));
        const double e2 = std::bit_cast<double>(vec_get<uint64_t>(a, 2));
        const double e3 = std::bit_cast<double>(vec_get<uint64_t>(a, 3));
        const double lo = oracle_f64_add(e0, e2);
        const double hi = oracle_f64_add(e1, e3);
        f.wr(ins.dst, std::bit_cast<uint64_t>(oracle_f64_add(lo, hi)));
    }
    return true;
}

[[nodiscard]] inline OracleResult eval_entry_impl(std::span<const MachProgram* const> bundle,
                                                  uint16_t entry_idx,
                                                  std::span<const uint64_t> args,
                                                  const OracleOptions& opts,
                                                  uint32_t depth,
                                                  uint64_t& total_steps) noexcept {
    if (depth > opts.max_call_depth) {
        return OracleResult{false, RetKind::Void, 0, total_steps, "ORACLE_MAX_CALL_DEPTH"};
    }
    if (args.size() > kMaxCallArgs) {
        return OracleResult{false, RetKind::Void, 0, total_steps, "ORACLE_ARG_COUNT_OOB"};
    }
    if (entry_idx >= bundle.size() || bundle[entry_idx] == nullptr) {
        return OracleResult{false, RetKind::Void, 0, total_steps, "ORACLE_ENTRY_OOB"};
    }
    const MachProgram& prog = *bundle[entry_idx];
    if (args.size() < prog.num_params) {
        return OracleResult{false, RetKind::Void, 0, total_steps, "ORACLE_TOO_FEW_ARGS"};
    }

    OracleFrame frame;
    frame.bundle = bundle;
    frame.prog = &prog;
    frame.opts = &opts;
    frame.entry_idx = entry_idx;
    frame.depth = depth;
    frame.total_steps = &total_steps;
    frame.regs.assign(prog.num_vregs, 0ULL);
    frame.vregs.assign(prog.num_vregs, VecReg{});
    frame.stack_words.assign((prog.scratch_bytes() + 7u) / 8u, 0ULL);
    frame.vec_stack.assign((prog.vec_scratch_bytes() + 31u) / 32u, VecReg{});
    frame.label_pos.assign(prog.num_labels, std::numeric_limits<size_t>::max());
    frame.eff_simd_mode = (opts.simd_mode == SimdMode::None) ? default_simd_mode(host_arch())
                                                             : opts.simd_mode;
    frame.vec_bytes = simd_vec_bytes(frame.eff_simd_mode);
    if (frame.vec_bytes == 0u) frame.vec_bytes = 16u;

    for (uint8_t p = 0; p < prog.num_params; ++p) frame.regs[p] = args[p];
    for (size_t i = 0; i < prog.insts.size(); ++i) {
        if (prog.insts[i].op == MachOp::Label && prog.insts[i].target_label < prog.num_labels) {
            frame.label_pos[prog.insts[i].target_label] = i;
        }
    }

    while (frame.pc < prog.insts.size()) {
        if (total_steps >= opts.max_steps) {
            return OracleResult{false, RetKind::Void, 0, total_steps, "ORACLE_STEP_LIMIT"};
        }
        const MachInst& ins = prog.insts[frame.pc];
        ++frame.pc;
        ++total_steps;
        if (opts.op_counts != nullptr && static_cast<size_t>(ins.op) < K_MACH_OP_COUNT) {
            ++(*opts.op_counts)[static_cast<size_t>(ins.op)];
        }

        bool ok = false;
        switch (ins.op) {
#define MACH_OP(Name, DstBank, LhsBank, RhsBank, AuxBank, Flags) \
    case MachOp::Name:                                           \
        ok = exec_mach_op<MachOp::Name>(frame, ins);             \
        break;
#include "substrate/mach_ops.def"
#undef MACH_OP
        }
        if (!ok) {
            return OracleResult{false, RetKind::Void, 0, total_steps,
                                frame.err ? frame.err : "ORACLE_OP_FAILED"};
        }
        if (frame.returned) return frame.ret;
    }
    return OracleResult{false, RetKind::Void, 0, total_steps, "ORACLE_FELL_OFF_END"};
}

#undef V16_ORACLE_NOINLINE

} // namespace detail

[[nodiscard]] inline OracleResult eval_mach_bundle_oracle(
    std::span<const MachProgram* const> bundle,
    uint16_t entry_idx,
    std::span<const uint64_t> args,
    const OracleOptions& opts = {}) noexcept {
    uint64_t total_steps = 0;
    return detail::eval_entry_impl(bundle, entry_idx, args, opts, 0u, total_steps);
}

[[nodiscard]] inline OracleResult eval_mach_program_oracle(
    const MachProgram& prog,
    std::span<const uint64_t> args,
    const OracleOptions& opts = {}) noexcept {
    const MachProgram* single[1] = {&prog};
    return eval_mach_bundle_oracle(single, 0u, args, opts);
}

} // namespace v16::substrate::test_oracle
