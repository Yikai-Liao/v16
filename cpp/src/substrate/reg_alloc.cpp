// SPDX-License-Identifier: MIT
#include "reg_alloc.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>

#include "substrate/simd_witness.hpp"

namespace v16::substrate {

SimdMode default_simd_mode(TargetArch arch) noexcept {
    if (arch == TargetArch::ARM64) return SimdMode::Neon128;
    if (host_arch() == TargetArch::X86_64) {
        const SimdTier tier = host_simd_witness().tier;
        if (tier == SimdTier::Avx2 || tier == SimdTier::Avx512) return SimdMode::Avx2_256;
        return SimdMode::Sse2_128;
    }
    return SimdMode::Avx2_256;
}

namespace detail {

std::string hex_enc(const uint8_t* p, size_t n) {
    static constexpr char HEX_DIGITS[] = "0123456789abcdef";
    std::string s;
    s.reserve(n * 2);
    for (size_t i = 0; i < n; ++i) {
        s.push_back(HEX_DIGITS[p[i] >> 4]);
        s.push_back(HEX_DIGITS[p[i] & 0xF]);
    }
    return s;
}

namespace {

inline constexpr uint32_t INVALID_BB = 0xFFFFFFFFu;
inline constexpr uint32_t LOOP_WEIGHT_TABLE[5] = {1u, 10u, 100u, 1000u, 10000u};

constexpr bool has_op_flag(MachOp op, uint32_t flag) noexcept {
    return (K_MACH_OP_TABLE[static_cast<uint8_t>(op)].flags & flag) != 0u;
}
constexpr bool is_returning_call(MachOp op) noexcept { return has_op_flag(op, mach_op_flags::CALL); }
constexpr bool is_call_with_args(MachOp op) noexcept { return has_op_flag(op, mach_op_flags::CALL_WITH_ARGS); }
constexpr bool is_branch_op(MachOp op) noexcept { return has_op_flag(op, mach_op_flags::BRANCH); }
constexpr bool is_uncond_term(MachOp op) noexcept { return has_op_flag(op, mach_op_flags::UNCOND_TERM); }
constexpr bool is_two_addr_op(MachOp op) noexcept { return has_op_flag(op, mach_op_flags::TWO_ADDR_X64); }
constexpr bool is_simd_op(MachOp op) noexcept { return has_op_flag(op, mach_op_flags::SIMD_OP); }

constexpr uint16_t read_aux_vreg(const MachInst& ins) noexcept {
    return (K_MACH_OP_TABLE[static_cast<uint8_t>(ins.op)].aux_bank != OpBank::None) ? ins.fn_vreg : kInvalidVReg;
}

constexpr bool bank_matches(VRegBank actual, OpBank want) noexcept {
    return (want == OpBank::Gpr64 && actual == VRegBank::Gpr64) ||
           (want == OpBank::Fpr64 && actual == VRegBank::Fpr64) ||
           (want == OpBank::Vec && actual == VRegBank::Vec);
}

constexpr bool is_remat_op(const MachInst& ins) noexcept {
    switch (ins.op) {
        case MachOp::MovImm64:
        case MachOp::LoadConstPool:
        case MachOp::LoadConstF64:
        case MachOp::StackSlotAddr:
            return true;
        case MachOp::VecSplat:
            return ins.lhs == kInvalidVReg;
        default:
            return false;
    }
}

constexpr bool is_commutative_op(MachOp op) noexcept {
    switch (op) {
        case MachOp::AddI64:
        case MachOp::MulI64:
        case MachOp::AndI64:
        case MachOp::OrI64:
        case MachOp::XorI64:
        case MachOp::AddI64Ovf:
        case MachOp::MulI64Ovf:
        case MachOp::AddF64:
        case MachOp::MulF64:
        case MachOp::VecAdd:
        case MachOp::VecMul:
        case MachOp::VecBitAnd:
        case MachOp::VecBitOr:
        case MachOp::VecBitXor:
        case MachOp::VecCmpEq:
        case MachOp::VecAvgU8:
        case MachOp::VecAddSatI16:
            return true;
        default:
            return false;
    }
}

const char* fmt_verify_err(CompileArena& arena, const char* fallback, const char* fmt, uint32_t a, uint32_t b = 0) noexcept {
    char buf[96];
    const int n = std::snprintf(buf, sizeof(buf), fmt, a, b);
    if (n <= 0) return fallback;
    const char* s = arena.dup_cstr(std::string_view(buf, static_cast<size_t>(std::min<int>(n, int(sizeof(buf) - 1)))));
    return s ? s : fallback;
}

const char* fmt_verify_err_signed(CompileArena& arena, const char* fallback, const char* fmt, int32_t a, uint32_t b) noexcept {
    char buf[96];
    const int n = std::snprintf(buf, sizeof(buf), fmt, a, b);
    if (n <= 0) return fallback;
    const char* s = arena.dup_cstr(std::string_view(buf, static_cast<size_t>(std::min<int>(n, int(sizeof(buf) - 1)))));
    return s ? s : fallback;
}

bool verify_vec_inst(CompileArena& arena, const MachInst& ins, uint32_t idx, CompileOptions opts,
                     const char*& err) noexcept {
    if (opts.simd_mode == SimdMode::None) {
        err = fmt_verify_err(arena, "VERIFY_SIMD_MODE_NONE", "VERIFY_SIMD_MODE_NONE_AT_%u", idx);
        return false;
    }
    if (ins.aux > uint8_t(VecElem::F64)) {
        err = fmt_verify_err(arena, "VERIFY_VEC_ELEM_OOB", "VERIFY_VEC_ELEM_OOB_AT_%u", idx);
        return false;
    }
    const auto elem = static_cast<VecElem>(ins.aux);
    const bool is_sse2 = (opts.simd_mode == SimdMode::Sse2_128);

    auto req = [&](bool cond, const char* tag) noexcept -> bool {
        if (cond) return true;
        char buf[96];
        const int n = std::snprintf(buf, sizeof(buf), "%s_AT_%u", tag, idx);
        if (n > 0) {
            const char* s = arena.dup_cstr(
                std::string_view(buf, static_cast<size_t>(std::min<int>(n, int(sizeof(buf) - 1)))));
            err = s ? s : tag;
        } else {
            err = tag;
        }
        return false;
    };

    switch (ins.op) {
        case MachOp::VecMov:
        case MachOp::VecLoad:
            return req(ins.dst != kInvalidVReg && ins.lhs != kInvalidVReg, "VERIFY_VEC_OPERAND_MISSING");
        case MachOp::VecStore:
            return req(ins.lhs != kInvalidVReg && ins.rhs != kInvalidVReg, "VERIFY_VEC_OPERAND_MISSING");
        case MachOp::VecSplat:
            return req(ins.dst != kInvalidVReg, "VERIFY_VEC_OPERAND_MISSING");
        case MachOp::VecAdd:
        case MachOp::VecSub:
        case MachOp::VecBitAnd:
        case MachOp::VecBitOr:
        case MachOp::VecBitXor:
            return req(ins.dst != kInvalidVReg && ins.lhs != kInvalidVReg && ins.rhs != kInvalidVReg,
                       "VERIFY_VEC_OPERAND_MISSING");
        case MachOp::VecMul:
            if (!req(ins.dst != kInvalidVReg && ins.lhs != kInvalidVReg && ins.rhs != kInvalidVReg,
                     "VERIFY_VEC_OPERAND_MISSING")) {
                return false;
            }
            if (elem == VecElem::U8 || elem == VecElem::I64) {
                return req(false, "VERIFY_VEC_MUL_ELEM_INVALID");
            }
            if (is_sse2 && elem == VecElem::I32) {
                return req(false, "VERIFY_VEC_SSE2_UNSUPPORTED");
            }
            return true;
        case MachOp::VecDiv:
            if (!req(ins.dst != kInvalidVReg && ins.lhs != kInvalidVReg && ins.rhs != kInvalidVReg,
                     "VERIFY_VEC_OPERAND_MISSING")) {
                return false;
            }
            return req(elem == VecElem::F64, "VERIFY_VEC_DIV_ELEM_INVALID");
        case MachOp::VecMin:
        case MachOp::VecMax:
            if (!req(ins.dst != kInvalidVReg && ins.lhs != kInvalidVReg && ins.rhs != kInvalidVReg,
                     "VERIFY_VEC_OPERAND_MISSING")) {
                return false;
            }
            return req(elem == VecElem::U8 || elem == VecElem::I16 || elem == VecElem::F64,
                       "VERIFY_VEC_MINMAX_ELEM_INVALID");
        case MachOp::VecFma:
            if (!req(ins.dst != kInvalidVReg && ins.lhs != kInvalidVReg && ins.rhs != kInvalidVReg &&
                         ins.fn_vreg != kInvalidVReg,
                     "VERIFY_VEC_OPERAND_MISSING")) {
                return false;
            }
            if (!req(elem == VecElem::F64 && ins.pad_ <= 1u, "VERIFY_VEC_FMA_ELEM_INVALID")) return false;
            if (!req(opts.allow_fma, "VERIFY_VEC_FMA_DISABLED")) return false;
            if (!req(!is_sse2, "VERIFY_VEC_SSE2_UNSUPPORTED")) return false;
            return true;
        case MachOp::VecShlImm:
        case MachOp::VecShrImm:
            if (!req(ins.dst != kInvalidVReg && ins.lhs != kInvalidVReg, "VERIFY_VEC_OPERAND_MISSING")) return false;
            if (elem == VecElem::I16) return req(ins.imm32 >= 0 && ins.imm32 <= 15, "VERIFY_VEC_SHIFT_IMM_OOB");
            if (elem == VecElem::I32) return req(ins.imm32 >= 0 && ins.imm32 <= 31, "VERIFY_VEC_SHIFT_IMM_OOB");
            if (elem == VecElem::I64) return req(ins.imm32 >= 0 && ins.imm32 <= 63, "VERIFY_VEC_SHIFT_IMM_OOB");
            return req(false, "VERIFY_VEC_SHIFT_ELEM_INVALID");
        case MachOp::VecSarImm:
            if (!req(ins.dst != kInvalidVReg && ins.lhs != kInvalidVReg, "VERIFY_VEC_OPERAND_MISSING")) return false;
            if (elem == VecElem::I16) return req(ins.imm32 >= 0 && ins.imm32 <= 15, "VERIFY_VEC_SHIFT_IMM_OOB");
            if (elem == VecElem::I32) return req(ins.imm32 >= 0 && ins.imm32 <= 31, "VERIFY_VEC_SHIFT_IMM_OOB");
            if (elem == VecElem::I64) return req(ins.imm32 == 63, "VERIFY_VEC_SAR_I64_IMM_INVALID");
            return req(false, "VERIFY_VEC_SHIFT_ELEM_INVALID");
        case MachOp::VecCmpEq:
        case MachOp::VecCmpLt:
        case MachOp::VecCmpGt:
            if (!req(ins.dst != kInvalidVReg && ins.lhs != kInvalidVReg && ins.rhs != kInvalidVReg,
                     "VERIFY_VEC_OPERAND_MISSING")) {
                return false;
            }
            if (is_sse2 && elem == VecElem::I64) return req(false, "VERIFY_VEC_SSE2_UNSUPPORTED");
            return true;
        case MachOp::VecSelect:
            return req(ins.dst != kInvalidVReg && ins.lhs != kInvalidVReg && ins.rhs != kInvalidVReg &&
                           ins.fn_vreg != kInvalidVReg,
                       "VERIFY_VEC_OPERAND_MISSING");
        case MachOp::VecAvgU8:
            if (!req(ins.dst != kInvalidVReg && ins.lhs != kInvalidVReg && ins.rhs != kInvalidVReg,
                     "VERIFY_VEC_OPERAND_MISSING")) {
                return false;
            }
            return req(elem == VecElem::U8, "VERIFY_VEC_AVG_ELEM_INVALID");
        case MachOp::VecAddSatI16:
            if (!req(ins.dst != kInvalidVReg && ins.lhs != kInvalidVReg && ins.rhs != kInvalidVReg,
                     "VERIFY_VEC_OPERAND_MISSING")) {
                return false;
            }
            return req(elem == VecElem::I16, "VERIFY_VEC_ADDSAT_ELEM_INVALID");
        case MachOp::VecWidenSumI64:
            if (!req(ins.dst != kInvalidVReg && ins.lhs != kInvalidVReg, "VERIFY_VEC_OPERAND_MISSING")) return false;
            return req(elem == VecElem::U8 || elem == VecElem::I16 || elem == VecElem::I32,
                       "VERIFY_VEC_WIDEN_ELEM_INVALID");
        case MachOp::VecBranchAnyMsb:
            if (!req(ins.lhs != kInvalidVReg, "VERIFY_VEC_OPERAND_MISSING")) return false;
            return req(elem != VecElem::F64, "VERIFY_VEC_MSB_ELEM_INVALID");
        case MachOp::VecMaskToBits:
            if (!req(ins.dst != kInvalidVReg && ins.lhs != kInvalidVReg, "VERIFY_VEC_OPERAND_MISSING")) return false;
            return req(elem != VecElem::F64, "VERIFY_VEC_MASK_ELEM_INVALID");
        case MachOp::VecReduceAdd:
            if (!req(ins.dst != kInvalidVReg && ins.lhs != kInvalidVReg, "VERIFY_VEC_OPERAND_MISSING")) return false;
            if (elem == VecElem::I64) return true;
            if (elem == VecElem::F64) return req(opts.allow_fp_reassoc, "VERIFY_VEC_REDUCE_F64_DISABLED");
            return req(false, "VERIFY_VEC_REDUCE_ELEM_INVALID");
        default:
            return true;
    }
}

void build_hot_cold_layout(const MachProgram& prog, ArenaVec<LayoutBlock>& out) noexcept {
    const uint32_t ninst = uint32_t(prog.insts.size());
    if (ninst == 0) return;

    CompileArena& arena = prog.arena();
    struct RawBlock {
        uint32_t start = 0, end = 0;
        uint16_t entry_lbl = 0xFFFF;
        bool is_cold = false;
        bool ends_uncond = false;
    };
    ArenaVec<RawBlock> raw(arena);
    uint32_t cur_start = 0;
    for (uint32_t i = 1; i < ninst; ++i) {
        if (prog.insts[i].op == MachOp::Label && prog.insts[i - 1].op != MachOp::Label) {
            if (!raw.push_back({cur_start, i, 0xFFFF, false, false})) return;
            cur_start = i;
        }
    }
    if (!raw.push_back({cur_start, ninst, 0xFFFF, false, false})) return;

    for (size_t b = 0; b < raw.size(); ++b) {
        auto& rb = raw[b];
        if (prog.insts[rb.start].op == MachOp::Label) rb.entry_lbl = prog.insts[rb.start].target_label;
        rb.ends_uncond = is_uncond_term(prog.insts[rb.end - 1].op);
        if (b == 0) continue; // Entry block is always Hot.
        for (uint32_t k = rb.start; k < rb.end; ++k) {
            if (prog.insts[k].op == MachOp::Label && prog.insts[k].is_cold_label) { rb.is_cold = true; break; }
            if (prog.insts[k].is_cold_call) { rb.is_cold = true; break; }
        }
    }

    ArenaVec<uint32_t> order(arena);
    if (!order.reserve(raw.size())) return;
    for (uint32_t b = 0; b < raw.size(); ++b) if (!raw[b].is_cold && !order.push_back(b)) return;
    for (uint32_t b = 0; b < raw.size(); ++b) if (raw[b].is_cold && !order.push_back(b)) return;

    if (!out.reserve(order.size())) return;
    for (size_t p = 0; p < order.size(); ++p) {
        const size_t b = order[p];
        uint32_t eff_end = raw[b].end;
        uint16_t ft = 0xFFFF;
        if (raw[b].ends_uncond && eff_end > raw[b].start &&
            prog.insts[eff_end - 1].op == MachOp::Jump && p + 1 < order.size()) {
            const uint16_t jlbl = prog.insts[eff_end - 1].target_label;
            const auto& next_blk = raw[order[p + 1]];
            for (uint32_t k = next_blk.start; k < next_blk.end && prog.insts[k].op == MachOp::Label; ++k) {
                if (prog.insts[k].target_label == jlbl) {
                    --eff_end;
                    break;
                }
            }
        } else if (!raw[b].ends_uncond && b + 1 < raw.size()) {
            const bool next_is_adjacent = (p + 1 < order.size() && order[p + 1] == b + 1);
            if (!next_is_adjacent) ft = raw[b + 1].entry_lbl;
        }
        if (!out.push_back({raw[b].start, eff_end, ft, raw[b].is_cold})) return;
    }
}

struct CfgBlock {
    uint32_t start = 0;
    uint32_t end = 0;
    uint32_t succ0 = INVALID_BB;
    uint32_t succ1 = INVALID_BB;
    uint8_t loop_depth = 0;
    bool is_cold = false;
};
static_assert(std::is_trivially_copyable_v<CfgBlock> && std::is_trivially_destructible_v<CfgBlock>);

struct OccNode {
    uint32_t start;
    uint32_t end;
    int32_t next;
};
static_assert(std::is_trivially_copyable_v<OccNode> && std::is_trivially_destructible_v<OccNode>);

} // namespace

bool verify_mach_program(const MachProgram& prog, TargetArch arch, CompileOptions opts,
                         const char*& err) noexcept {
    CompileArena& arena = prog.arena();
    if (prog.oom()) { err = "COMPILE_ARENA_OOM"; return false; }
    if (opts.simd_mode == SimdMode::Neon128 && arch != TargetArch::ARM64) {
        err = "VERIFY_SIMD_MODE_ARCH_MISMATCH";
        return false;
    }
    if ((opts.simd_mode == SimdMode::Sse2_128 || opts.simd_mode == SimdMode::Avx2_256) &&
        arch != TargetArch::X86_64) {
        err = "VERIFY_SIMD_MODE_ARCH_MISMATCH";
        return false;
    }
    if (prog.vreg_banks.size() != prog.num_vregs) { err = "VERIFY_VREG_TABLE_MISMATCH"; return false; }
    if (prog.insts.empty()) { err = "VERIFY_EMPTY_PROGRAM"; return false; }
    if (prog.num_params > prog.num_vregs || prog.num_params > kMaxCallArgs) { err = "VERIFY_PARAMS_OOB"; return false; }
    for (uint8_t p = 0; p < prog.num_params; ++p) {
        if (prog.vreg_bank(p) == VRegBank::Vec) {
            err = fmt_verify_err(arena, "VERIFY_PARAM_BANK_INVALID", "VERIFY_PARAM_BANK_INVALID_V%u", p);
            return false;
        }
    }
    if (opts.simd_mode == SimdMode::None) {
        for (uint16_t v = 0; v < prog.num_vregs; ++v) {
            if (prog.vreg_bank(v) == VRegBank::Vec) {
                err = "VERIFY_SIMD_MODE_NONE";
                return false;
            }
        }
    }
    if (prog.tls_vreg != kInvalidVReg) {
        if (!prog.needs_tls || prog.tls_vreg >= prog.num_vregs || prog.vreg_bank(prog.tls_vreg) != VRegBank::Gpr64) {
            err = "VERIFY_TLS_VREG_INVALID";
            return false;
        }
    }
    ArenaVec<uint8_t> label_defined(arena);
    if (!label_defined.resize_zeroed(prog.num_labels)) { err = "COMPILE_ARENA_OOM"; return false; }

    auto chk_v = [&](uint16_t v, OpBank want, uint32_t idx) noexcept -> bool {
        if (v == kInvalidVReg) return true;
        if (v >= prog.num_vregs) {
            err = fmt_verify_err(arena, "VERIFY_VREG_OOB", "VERIFY_VREG_OOB_AT_%u", idx);
            return false;
        }
        if (!bank_matches(prog.vreg_bank(v), want)) {
            err = fmt_verify_err(arena, "VERIFY_BANK_MISMATCH", "VERIFY_BANK_MISMATCH_V%u_AT_%u", v, idx);
            return false;
        }
        return true;
    };

    for (uint32_t i = 0; i < prog.insts.size(); ++i) {
        const auto& ins = prog.insts[i];
        if (static_cast<size_t>(ins.op) >= K_MACH_OP_COUNT) {
            err = fmt_verify_err(arena, "VERIFY_OP_OOB", "VERIFY_OP_OOB_AT_%u", i);
            return false;
        }
        const auto& desc = K_MACH_OP_TABLE[static_cast<uint8_t>(ins.op)];
        if (ins.op == MachOp::Label) {
            if (ins.target_label >= prog.num_labels) { err = "VERIFY_LABEL_DEF_OOB"; return false; }
            label_defined[ins.target_label] = 1u;
            continue;
        }
        if (is_branch_op(ins.op) && ins.target_label >= prog.num_labels) {
            err = fmt_verify_err(arena, "VERIFY_BRANCH_TARGET_OOB", "VERIFY_BRANCH_TARGET_OOB_AT_%u", i);
            return false;
        }
        if ((desc.flags & mach_op_flags::CONST_POOL) != 0u &&
            ins.const_idx >= prog.const_pool.size()) {
            err = fmt_verify_err(arena, "VERIFY_CONST_IDX_OOB", "VERIFY_CONST_IDX_OOB_AT_%u", i);
            return false;
        }
        if (ins.op == MachOp::StackSlotAddr) {
            if (MachProgram::is_aligned32_slot_off(ins.imm32)) {
                const int32_t r_off = prog.resolve_aligned32_slot_offset(ins.imm32);
                if (r_off < 0 || uint32_t(r_off) + 8u > prog.vec_scratch_bytes()) {
                    err = fmt_verify_err_signed(arena, "VERIFY_STACK_SLOT_OOB", "VERIFY_STACK_SLOT_OOB_%d_CAP_%u",
                                                ins.imm32, prog.vec_scratch_bytes());
                    return false;
                }
            } else {
                const int32_t r_off = prog.resolve_slot_offset(ins.imm32);
                if (r_off < 0 || uint32_t(r_off) + 8u > prog.scratch_bytes()) {
                    err = fmt_verify_err_signed(arena, "VERIFY_STACK_SLOT_OOB", "VERIFY_STACK_SLOT_OOB_%d_CAP_%u",
                                                ins.imm32, prog.scratch_bytes());
                    return false;
                }
            }
        }
        if (ins.op == MachOp::ShiftImmI64 && (ins.aux > uint8_t(ShiftKind::Sar) || ins.imm32 < 0 || ins.imm32 > 63)) {
            err = fmt_verify_err(arena, "VERIFY_SHIFT_IMM_OOB", "VERIFY_SHIFT_IMM_OOB_AT_%u", i);
            return false;
        }
        if ((ins.op == MachOp::CmpF64 || ins.op == MachOp::BranchCmpF64) && uint8_t(ins.cond) > uint8_t(CondCode::Ge)) {
            err = fmt_verify_err(arena, "VERIFY_F64_UNSIGNED_COND", "VERIFY_F64_UNSIGNED_COND_AT_%u", i);
            return false;
        }
        if ((ins.op == MachOp::CmpI64 || ins.op == MachOp::BranchCmpI64 || ins.op == MachOp::BranchCmpImmI64) &&
            uint8_t(ins.cond) > uint8_t(CondCode::Uge)) {
            err = fmt_verify_err(arena, "VERIFY_I64_COND_OOB", "VERIFY_I64_COND_OOB_AT_%u", i);
            return false;
        }
        if (ins.op == MachOp::RetPair) {
            const auto rk = static_cast<RetKind>(ins.aux);
            if ((rk != RetKind::PairI64 && rk != RetKind::F64Status && rk != RetKind::PairF64) ||
                ins.lhs == kInvalidVReg || ins.rhs == kInvalidVReg) {
                err = fmt_verify_err(arena, "VERIFY_RET_PAIR_INVALID", "VERIFY_RET_PAIR_INVALID_AT_%u", i);
                return false;
            }
        }
        if (ins.op == MachOp::CallBundleEntry) {
            if (ins.aux > uint8_t(RetKind::PairF64) || ins.target_label >= 255u) {
                err = fmt_verify_err(arena, "VERIFY_BUNDLE_CALL_INVALID", "VERIFY_BUNDLE_CALL_INVALID_AT_%u", i);
                return false;
            }
            if (static_cast<RetKind>(ins.aux) == RetKind::Void && ins.dst != kInvalidVReg) {
                err = fmt_verify_err(arena, "VERIFY_VOID_CALL_DST", "VERIFY_VOID_CALL_DST_AT_%u", i);
                return false;
            }
        }
        if (ins.op == MachOp::TailJumpBundleEntry && (ins.target_label >= 255u || ins.dst != kInvalidVReg)) {
            err = fmt_verify_err(arena, "VERIFY_TAIL_JUMP_INVALID", "VERIFY_TAIL_JUMP_INVALID_AT_%u", i);
            return false;
        }
        if (is_simd_op(ins.op) && !verify_vec_inst(arena, ins, i, opts, err)) {
            return false;
        }
        if (!chk_v(ins.dst, mach_op_dst_bank(ins), i) ||
            !chk_v(ins.lhs, mach_op_lhs_bank(ins), i) ||
            !chk_v(ins.rhs, mach_op_rhs_bank(ins), i) ||
            !chk_v(read_aux_vreg(ins), desc.aux_bank, i) ||
            !chk_v(call_dst2(ins), mach_op_dst2_bank(ins), i)) {
            return false;
        }
        if (is_call_with_args(ins.op)) {
            if (ins.num_call_args > kMaxCallArgs ||
                size_t(ins.call_arg_off) + size_t(ins.num_call_args) > prog.call_arg_pool.size()) {
                err = "VERIFY_CALL_ARITY_OOB";
                return false;
            }
            uint8_t cg = 0, cf = 0;
            for (uint16_t av : prog.call_args_of(ins)) {
                if (av == kInvalidVReg || av >= prog.num_vregs) {
                    err = fmt_verify_err(arena, "VERIFY_CALL_ARG_OOB", "VERIFY_CALL_ARG_OOB_AT_%u", i);
                    return false;
                }
                const VRegBank ab = prog.vreg_bank(av);
                if (ab == VRegBank::Vec) {
                    err = fmt_verify_err(arena, "VERIFY_CALL_ARG_BANK", "VERIFY_CALL_ARG_BANK_AT_%u", i);
                    return false;
                }
                if (ab == VRegBank::Fpr64) ++cf; else ++cg;
            }
            if (ins.op == MachOp::TailJumpBundleEntry && (cg > 6u || cf > 8u)) {
                err = "VERIFY_TAIL_JUMP_REG_ARITY_OOB";
                return false;
            }
        }
    }

    for (uint32_t i = 0; i < prog.insts.size(); ++i) {
        if (is_branch_op(prog.insts[i].op) && !label_defined[prog.insts[i].target_label]) {
            err = fmt_verify_err(arena, "VERIFY_UNBOUND_LABEL", "VERIFY_UNBOUND_LABEL_L%u", prog.insts[i].target_label);
            return false;
        }
    }
    if (!is_uncond_term(prog.insts[prog.insts.size() - 1u].op)) {
        err = "VERIFY_MISSING_FINAL_TERM";
        return false;
    }
    return true;
}

void allocate_registers(const MachProgram& prog, const RuntimeArchSpec& spec, CompileOptions opts,
                        AllocPlan& plan) noexcept {
    CompileArena& arena = prog.arena();
    const uint16_t nv = prog.num_vregs;
    const uint32_t ninst = uint32_t(prog.insts.size());
    if (!plan.vregs.resize_uninit(nv) || !plan.remat_def.resize(nv, K_NO_REMAT) ||
        !plan.call_saves.resize_zeroed(ninst)) {
        return;
    }
    build_hot_cold_layout(prog, plan.layout);
    if (arena.oom()) return;

    bool has_vec = false;
    for (uint16_t v = 0; v < nv; ++v) {
        const VRegBank bank = prog.vreg_bank(v);
        if (bank == VRegBank::Vec) has_vec = true;
        plan.vregs[v] = {v, bank, bank == VRegBank::Fpr64, false, 0xFF, 0, ninst, 0};
    }
    for (uint32_t i = 0; i < ninst && !has_vec; ++i) {
        if (is_simd_op(prog.insts[i].op)) has_vec = true;
    }
    plan.uses_ymm256 = (opts.simd_mode == SimdMode::Avx2_256) && has_vec;

    if (ninst == 0 || nv == 0) return;

    const size_t words = (size_t(nv) + 63u) / 64u;

    // 1. Build Basic Blocks (Maglev BB-granularity CFG) and collect returning calls.
    ArenaVec<CfgBlock> bbs(arena);
    ArenaVec<uint32_t> label_to_bb(arena);
    ArenaVec<uint32_t> all_calls(arena);
    if (!label_to_bb.resize(prog.num_labels, INVALID_BB)) return;

    {
        uint32_t bb_start = 0;
        for (uint32_t i = 0; i < ninst; ++i) {
            const auto& ins = prog.insts[i];
            if (i > bb_start && ins.op == MachOp::Label && prog.insts[i - 1].op != MachOp::Label) {
                if (!bbs.push_back(CfgBlock{bb_start, i, INVALID_BB, INVALID_BB, 0, false})) return;
                bb_start = i;
            }
            if (is_returning_call(ins.op) && !all_calls.push_back(i)) return;
            if (is_call_with_args(ins.op)) {
                uint32_t cg = 0, cf = 0;
                for (uint16_t av : prog.call_args_of(ins)) {
                    if (prog.vreg_bank(av) == VRegBank::Fpr64) ++cf; else ++cg;
                }
                const uint32_t st_args = (cg > spec.num_arg_gprs ? cg - spec.num_arg_gprs : 0u) +
                                         (cf > spec.num_arg_fprs ? cf - spec.num_arg_fprs : 0u);
                if (is_returning_call(ins.op) && st_args > plan.max_out_stack_args) {
                    plan.max_out_stack_args = st_args;
                }
            }
            if (is_branch_op(ins.op) || is_uncond_term(ins.op)) {
                if (!bbs.push_back(CfgBlock{bb_start, i + 1u, INVALID_BB, INVALID_BB, 0, false})) return;
                bb_start = i + 1u;
            }
        }
        if (bb_start < ninst) {
            if (!bbs.push_back(CfgBlock{bb_start, ninst, INVALID_BB, INVALID_BB, 0, false})) return;
        }
    }

    const uint32_t nb = uint32_t(bbs.size());
    for (uint32_t b = 0; b < nb; ++b) {
        auto& bb = bbs[b];
        for (uint32_t k = bb.start; k < bb.end; ++k) {
            const auto& ins = prog.insts[k];
            if (ins.op == MachOp::Label && ins.target_label < prog.num_labels) {
                label_to_bb[ins.target_label] = b;
                if (b > 0 && ins.is_cold_label) bb.is_cold = true;
            }
            if (b > 0 && ins.is_cold_call) bb.is_cold = true;
        }
    }
    for (uint32_t b = 0; b < nb; ++b) {
        auto& bb = bbs[b];
        const auto& last = prog.insts[bb.end - 1u];
        if (!is_uncond_term(last.op) && b + 1u < nb) bb.succ0 = b + 1u;
        if (is_branch_op(last.op) && last.target_label < prog.num_labels) {
            const uint32_t tb = label_to_bb[last.target_label];
            if (tb != INVALID_BB) {
                if (bb.succ0 == INVALID_BB) bb.succ0 = tb;
                else if (bb.succ0 != tb) bb.succ1 = tb;
            }
        }
    }

    // 2. MIR natural loop-depth detection via predecessor CSR + back-edge reverse walk.
    bool has_backedge = false;
    for (uint32_t b = 0; b < nb; ++b) {
        if ((bbs[b].succ0 != INVALID_BB && bbs[b].succ0 <= b) ||
            (bbs[b].succ1 != INVALID_BB && bbs[b].succ1 <= b)) {
            has_backedge = true;
            break;
        }
    }
    if (has_backedge) {
        ArenaVec<uint32_t> pred_deg(arena), pred_off(arena), pred_edges(arena), work(arena);
        ArenaVec<uint8_t> in_loop(arena);
        if (!pred_deg.resize_zeroed(nb) || !pred_off.resize_zeroed(nb + 1u) ||
            !in_loop.resize_zeroed(nb) || !work.reserve(nb)) {
            return;
        }
        uint32_t total_edges = 0;
        for (uint32_t b = 0; b < nb; ++b) {
            if (bbs[b].succ0 != INVALID_BB) { ++pred_deg[bbs[b].succ0]; ++total_edges; }
            if (bbs[b].succ1 != INVALID_BB) { ++pred_deg[bbs[b].succ1]; ++total_edges; }
        }
        for (uint32_t b = 0; b < nb; ++b) pred_off[b + 1u] = pred_off[b] + pred_deg[b];
        if (!pred_edges.resize_uninit(total_edges)) return;
        ArenaVec<uint32_t> pred_cur(arena);
        if (!pred_cur.resize_uninit(nb)) return;
        for (uint32_t b = 0; b < nb; ++b) pred_cur[b] = pred_off[b];
        for (uint32_t b = 0; b < nb; ++b) {
            if (bbs[b].succ0 != INVALID_BB) pred_edges[pred_cur[bbs[b].succ0]++] = b;
            if (bbs[b].succ1 != INVALID_BB) pred_edges[pred_cur[bbs[b].succ1]++] = b;
        }
        auto mark_backedge_loop = [&](uint32_t latch, uint32_t header) noexcept {
            if (header > latch) return;
            std::memset(in_loop.data(), 0, nb);
            work.clear();
            in_loop[header] = 1u;
            if (!in_loop[latch]) {
                in_loop[latch] = 1u;
                (void)work.push_back(latch);
            }
            while (!work.empty()) {
                const uint32_t u = work[work.size() - 1u];
                work.pop_back();
                for (uint32_t e = pred_off[u]; e < pred_off[u + 1u]; ++e) {
                    const uint32_t p = pred_edges[e];
                    if (p >= header && p <= latch && !in_loop[p]) {
                        in_loop[p] = 1u;
                        (void)work.push_back(p);
                    }
                }
            }
            for (uint32_t k = header; k <= latch; ++k) {
                if (in_loop[k] && bbs[k].loop_depth < 4u) ++bbs[k].loop_depth;
            }
        };
        for (uint32_t b = 0; b < nb; ++b) {
            if (bbs[b].succ0 != INVALID_BB && bbs[b].succ0 <= b) mark_backedge_loop(b, bbs[b].succ0);
            if (bbs[b].succ1 != INVALID_BB && bbs[b].succ1 <= b) mark_backedge_loop(b, bbs[b].succ1);
        }
    }

    // 3. Maglev BB-granularity backward CFG dataflow liveness (`nb * words` instead of `ninst * words`).
    if (size_t(nb) > std::numeric_limits<size_t>::max() / words) {
        arena.mark_oom();
        return;
    }
    const size_t bb_grid = size_t(nb) * words;
    ArenaVec<uint64_t> bb_use(arena), bb_kill(arena), bb_in(arena), bb_out(arena), cur_live(arena);
    if (!bb_use.resize_zeroed(bb_grid) || !bb_kill.resize_zeroed(bb_grid) ||
        !bb_in.resize_zeroed(bb_grid) || !bb_out.resize_zeroed(bb_grid) ||
        !cur_live.resize_zeroed(words)) {
        return;
    }

    auto set_bit = [&](uint64_t* row, uint16_t v) noexcept {
        if (v != kInvalidVReg && v < nv) row[v >> 6] |= (1ULL << (v & 63));
    };
    auto clr_bit = [&](uint64_t* row, uint16_t v) noexcept {
        if (v != kInvalidVReg && v < nv) row[v >> 6] &= ~(1ULL << (v & 63));
    };
    auto test_bit = [&](const uint64_t* row, uint16_t v) noexcept -> bool {
        return (v != kInvalidVReg && v < nv) && (((row[v >> 6] >> (v & 63)) & 1ULL) != 0ULL);
    };

    for (uint32_t b = 0; b < nb; ++b) {
        uint64_t* use_r = &bb_use[size_t(b) * words];
        uint64_t* kill_r = &bb_kill[size_t(b) * words];
        for (uint32_t i = bbs[b].end; i-- > bbs[b].start;) {
            const auto& ins = prog.insts[i];
            if (ins.dst != kInvalidVReg) { clr_bit(use_r, ins.dst); set_bit(kill_r, ins.dst); }
            const uint16_t d2 = call_dst2(ins);
            if (d2 != kInvalidVReg) { clr_bit(use_r, d2); set_bit(kill_r, d2); }
            set_bit(use_r, ins.lhs);
            set_bit(use_r, ins.rhs);
            set_bit(use_r, read_aux_vreg(ins));
            for (uint16_t av : prog.call_args_of(ins)) set_bit(use_r, av);
        }
        std::memcpy(&bb_in[size_t(b) * words], use_r, words * sizeof(uint64_t));
    }

    if (nb > 1u) {
        for (bool chg = true; chg;) {
            chg = false;
            for (uint32_t b = nb; b-- > 0;) {
                uint64_t* out_r = &bb_out[size_t(b) * words];
                uint64_t* in_r = &bb_in[size_t(b) * words];
                const uint64_t* use_r = &bb_use[size_t(b) * words];
                const uint64_t* kill_r = &bb_kill[size_t(b) * words];

                for (size_t w = 0; w < words; ++w) out_r[w] = 0ULL;
                if (bbs[b].succ0 != INVALID_BB) {
                    const uint64_t* s0 = &bb_in[size_t(bbs[b].succ0) * words];
                    for (size_t w = 0; w < words; ++w) out_r[w] |= s0[w];
                }
                if (bbs[b].succ1 != INVALID_BB) {
                    const uint64_t* s1 = &bb_in[size_t(bbs[b].succ1) * words];
                    for (size_t w = 0; w < words; ++w) out_r[w] |= s1[w];
                }
                for (size_t w = 0; w < words; ++w) {
                    const uint64_t ni = use_r[w] | (out_r[w] & ~kill_r[w]);
                    if (ni != in_r[w]) {
                        in_r[w] = ni;
                        chg = true;
                    }
                }
            }
        }
    }

    // 4. Single backward pass per BB: exact intervals (EarlyUse=2*i, LateDef=2*i+1),
    //    MIR spill weights, TPDE remat candidates, call-live bitsets, and coalesce hints.
    ArenaVec<uint32_t> ev_start(arena), ev_end(arena), spill_weight(arena);
    ArenaVec<uint32_t> hot_xcalls(arena), any_xcalls(arena), forbidden_gpr(arena);
    ArenaVec<uint32_t> def_count(arena), single_def_idx(arena);
    ArenaVec<int8_t> pref_reg(arena);
    ArenaVec<uint16_t> coalesce_src(arena), coalesce_peer(arena), order(arena);
    ArenaVec<uint64_t> call_live(arena);
    ArenaVec<uint32_t> inst_to_call_slot(arena);

    const uint32_t max_ev = ninst * 2u + 2u;
    if (all_calls.size() > std::numeric_limits<size_t>::max() / words) {
        arena.mark_oom();
        return;
    }
    if (!ev_start.resize(nv, max_ev) || !ev_end.resize_zeroed(nv) ||
        !spill_weight.resize_zeroed(nv) || !hot_xcalls.resize_zeroed(nv) ||
        !any_xcalls.resize_zeroed(nv) ||
        !forbidden_gpr.resize(nv, prog.needs_tls ? (1u << spec.tls_gpr) : 0u) ||
        !def_count.resize_zeroed(nv) || !single_def_idx.resize(nv, K_NO_REMAT) ||
        !pref_reg.resize(nv, int8_t(-1)) || !coalesce_src.resize(nv, kInvalidVReg) ||
        !coalesce_peer.resize(nv, kInvalidVReg) || !order.reserve(nv) ||
        !call_live.resize_zeroed(all_calls.size() * words) ||
        !inst_to_call_slot.resize(ninst, INVALID_BB)) {
        return;
    }
    for (uint32_t ci = 0; ci < all_calls.size(); ++ci) inst_to_call_slot[all_calls[ci]] = ci;

    auto touch_ev = [&](uint16_t v, uint32_t idx, uint32_t ev) noexcept {
        if (v != kInvalidVReg && v < nv) {
            if (idx < plan.vregs[v].live_start) plan.vregs[v].live_start = idx;
            if (idx > plan.vregs[v].live_end) plan.vregs[v].live_end = idx;
            if (ev < ev_start[v]) ev_start[v] = ev;
            if (ev > ev_end[v]) ev_end[v] = ev;
        }
    };
    auto add_weight = [&](uint16_t v, uint32_t w) noexcept {
        if (v != kInvalidVReg && v < nv && w > 0u) {
            constexpr uint32_t MAX_W = std::numeric_limits<uint32_t>::max() / 2u;
            spill_weight[v] = (spill_weight[v] > MAX_W - w) ? MAX_W : (spill_weight[v] + w);
        }
    };

    // Parameters are defined at entry (ev = 0) if live into entry BB.
    for (uint8_t p = 0; p < prog.num_params && p < nv; ++p) {
        ++def_count[p];
        add_weight(p, 1u);
        if (test_bit(&bb_in[0], p)) touch_ev(p, 0u, 0u);
    }

    for (uint32_t b = 0; b < nb; ++b) {
        const auto& bb = bbs[b];
        const uint32_t w_bb = bb.is_cold ? 0u : LOOP_WEIGHT_TABLE[bb.loop_depth];
        const uint64_t* in_r = &bb_in[size_t(b) * words];
        const uint64_t* out_r = &bb_out[size_t(b) * words];

        // Extend intervals for values live across BB boundaries (including loop back-edges!).
        for (size_t w = 0; w < words; ++w) {
            uint64_t mi = in_r[w];
            while (mi) {
                const uint16_t v = uint16_t(w * 64u + unsigned(__builtin_ctzll(mi)));
                touch_ev(v, bb.start, bb.start * 2u);
                mi &= (mi - 1ULL);
            }
            uint64_t mo = out_r[w];
            while (mo) {
                const uint16_t v = uint16_t(w * 64u + unsigned(__builtin_ctzll(mo)));
                touch_ev(v, bb.end - 1u, (bb.end - 1u) * 2u + 1u);
                mo &= (mo - 1ULL);
            }
        }

        std::memcpy(cur_live.data(), out_r, words * sizeof(uint64_t));
        for (uint32_t i = bb.end; i-- > bb.start;) {
            const auto& ins = prog.insts[i];
            const uint32_t ev_use = i * 2u;
            const uint32_t ev_def = i * 2u + 1u;
            const uint16_t d2 = call_dst2(ins);
            const uint16_t aux_v = read_aux_vreg(ins);

            // Live across returning call site = cur_live \ {dst, dst2}.
            if (is_returning_call(ins.op)) {
                const uint32_t ci = inst_to_call_slot[i];
                const bool is_cold = (ins.is_cold_call != 0) || bb.is_cold;
                uint64_t* cl_row = &call_live[size_t(ci) * words];
                for (size_t w = 0; w < words; ++w) {
                    uint64_t m = cur_live[w];
                    if (ins.dst < nv && (ins.dst >> 6) == w) m &= ~(1ULL << (ins.dst & 63));
                    if (d2 < nv && (d2 >> 6) == w) m &= ~(1ULL << (d2 & 63));
                    cl_row[w] = m;
                    while (m) {
                        const uint16_t v = uint16_t(w * 64u + unsigned(__builtin_ctzll(m)));
                        ++any_xcalls[v];
                        if (!is_cold) ++hot_xcalls[v];
                        m &= (m - 1ULL);
                    }
                }
            }

            // x86-64 variable shifts clobber rcx (reg 1).
            if (spec.arch == TargetArch::X86_64 &&
                (ins.op == MachOp::ShlI64 || ins.op == MachOp::SarI64 || ins.op == MachOp::ShrU64)) {
                if (ins.rhs < nv && pref_reg[ins.rhs] < 0) pref_reg[ins.rhs] = 1;
                if (ins.dst < nv) forbidden_gpr[ins.dst] |= (1u << 1);
                if (ins.lhs < nv && ins.lhs != ins.rhs) forbidden_gpr[ins.lhs] |= (1u << 1);
                for (size_t w = 0; w < words; ++w) {
                    uint64_t m = cur_live[w];
                    if (ins.dst < nv && (ins.dst >> 6) == w) m &= ~(1ULL << (ins.dst & 63));
                    while (m) {
                        const uint16_t v = uint16_t(w * 64u + unsigned(__builtin_ctzll(m)));
                        forbidden_gpr[v] |= (1u << 1);
                        m &= (m - 1ULL);
                    }
                }
            }

            // Record coalesce hints when the preferred source operand is dead after `i` (remaining_uses == 0).
            if (ins.dst < nv && coalesce_src[ins.dst] == kInvalidVReg) {
                const uint32_t op_flags = K_MACH_OP_TABLE[static_cast<uint8_t>(ins.op)].flags;
                const bool want_aux = (op_flags & mach_op_flags::COALESCE_AUX) != 0u;
                const bool x64_two_addr = (spec.arch == TargetArch::X86_64) && is_two_addr_op(ins.op) &&
                                          (!is_simd_op(ins.op) || opts.simd_mode == SimdMode::Sse2_128);
                const bool copy_like = (ins.op == MachOp::MovReg || ins.op == MachOp::MovF64 ||
                                        ins.op == MachOp::VecMov);
                auto dead_same_bank = [&](uint16_t cand) noexcept -> bool {
                    return cand < nv && cand != ins.dst && cand != prog.tls_vreg &&
                           prog.vreg_bank(cand) == prog.vreg_bank(ins.dst) &&
                           !test_bit(cur_live.data(), cand);
                };
                uint16_t csrc = kInvalidVReg;
                if (want_aux && dead_same_bank(aux_v)) {
                    csrc = aux_v;
                } else if ((x64_two_addr || copy_like) && dead_same_bank(ins.lhs)) {
                    csrc = ins.lhs;
                } else if ((spec.arch == TargetArch::ARM64 || opts.simd_mode == SimdMode::Avx2_256 ||
                            is_commutative_op(ins.op)) &&
                           dead_same_bank(ins.lhs)) {
                    csrc = ins.lhs;
                } else if ((spec.arch == TargetArch::ARM64 || opts.simd_mode == SimdMode::Avx2_256 ||
                            is_commutative_op(ins.op)) &&
                           dead_same_bank(ins.rhs)) {
                    csrc = ins.rhs;
                }
                if (csrc != kInvalidVReg) {
                    coalesce_src[ins.dst] = csrc;
                    if (coalesce_peer[csrc] == kInvalidVReg) coalesce_peer[csrc] = ins.dst;
                }
            }

            // Defs at LateDef = 2*i + 1.
            if (ins.dst < nv) {
                touch_ev(ins.dst, i, ev_def);
                add_weight(ins.dst, w_bb);
                ++def_count[ins.dst];
                single_def_idx[ins.dst] = i;
                clr_bit(cur_live.data(), ins.dst);
            }
            if (d2 < nv) {
                touch_ev(d2, i, ev_def);
                add_weight(d2, w_bb);
                ++def_count[d2];
                single_def_idx[d2] = i;
                clr_bit(cur_live.data(), d2);
            }

            // Uses at EarlyUse = 2*i.
            auto mark_use = [&](uint16_t u) noexcept {
                if (u < nv) {
                    touch_ev(u, i, ev_use);
                    add_weight(u, w_bb);
                    set_bit(cur_live.data(), u);
                }
            };
            mark_use(ins.lhs);
            mark_use(ins.rhs);
            mark_use(aux_v);
            for (uint16_t av : prog.call_args_of(ins)) mark_use(av);

            // Preferred return register hints.
            if (ins.op == MachOp::RetI64 && ins.lhs < nv && pref_reg[ins.lhs] < 0) pref_reg[ins.lhs] = int8_t(spec.ret0_gpr);
            if (ins.op == MachOp::RetF64 && ins.lhs < nv && pref_reg[ins.lhs] < 0) pref_reg[ins.lhs] = int8_t(spec.ret0_fpr);
            if (ins.op == MachOp::RetPair) {
                const auto rk = static_cast<RetKind>(ins.aux);
                const bool f0 = (rk == RetKind::F64Status || rk == RetKind::PairF64);
                const bool f1 = (rk == RetKind::PairF64);
                if (ins.lhs < nv && pref_reg[ins.lhs] < 0) pref_reg[ins.lhs] = int8_t(f0 ? spec.ret0_fpr : spec.ret0_gpr);
                if (ins.rhs < nv && pref_reg[ins.rhs] < 0) pref_reg[ins.rhs] = int8_t(f1 ? 1 : spec.ret1_gpr);
            }
        }
    }

    // Any parameter used anywhere in the program is written by the prologue at entry (ev = 0),
    // even if its only uses are in cold/unreachable blocks not propagating into bb_in[0].
    for (uint8_t p = 0; p < prog.num_params && p < nv; ++p) {
        if (plan.vregs[p].live_start <= plan.vregs[p].live_end) touch_ev(p, 0u, 0u);
    }

    // Validate coalesce hints (ensure peer truly ends <= dst start to allow zero-move sharing).
    for (uint16_t v = 0; v < nv; ++v) {
        const uint16_t src = coalesce_src[v];
        if (src != kInvalidVReg && ev_end[src] >= ev_start[v]) {
            if (coalesce_peer[src] == v) coalesce_peer[src] = kInvalidVReg;
            coalesce_src[v] = kInvalidVReg;
        }
    }

    // Parameter ABI register preferences.
    {
        uint8_t gi = 0, fi = 0;
        for (uint8_t p = 0; p < prog.num_params && p < nv; ++p) {
            if (prog.vreg_bank(p) == VRegBank::Fpr64) {
                if (fi < spec.num_arg_fprs) pref_reg[p] = int8_t(spec.arg_fprs[fi]);
                ++fi;
            } else {
                if (gi < spec.num_arg_gprs) pref_reg[p] = int8_t(spec.arg_gprs[gi]);
                ++gi;
            }
        }
    }

    // Identify TPDE trivially recomputable vregs (`def_count == 1` & pure constant/slot-addr).
    ArenaVec<uint32_t> remat_cand(arena);
    if (!remat_cand.resize(nv, K_NO_REMAT)) return;
    for (uint16_t v = prog.num_params; v < nv; ++v) {
        if (v == prog.tls_vreg) continue;
        if (def_count[v] == 1u && single_def_idx[v] < ninst && is_remat_op(prog.insts[single_def_idx[v]])) {
            remat_cand[v] = single_def_idx[v];
        }
    }

    if (spec.uses_pinned_const_reg && !prog.const_pool.empty()) {
        plan.used_callee_gpr |= (1u << spec.const_pool_gpr);
    }
    if (prog.needs_tls) {
        plan.used_callee_gpr |= (1u << spec.tls_gpr);
    }
    if (prog.needs_tls && prog.tls_vreg != kInvalidVReg) {
        plan.vregs[prog.tls_vreg].phys_reg = spec.tls_gpr;
        plan.vregs[prog.tls_vreg].spilled = false;
    }

    for (uint16_t v = 0; v < nv; ++v) {
        if (v == prog.tls_vreg) continue;
        if (plan.vregs[v].live_start <= plan.vregs[v].live_end && !order.push_back(v)) return;
    }

    // MIR priority sort: hot loop values first, rematerializable constants discounted so
    // loop accumulators never get spilled to keep a cheap constant in a register.
    auto eff_prio = [&](uint16_t v) noexcept -> uint32_t {
        const uint32_t w = spill_weight[v];
        return (remat_cand[v] != K_NO_REMAT) ? (w / 4u) : w;
    };
    std::sort(order.begin(), order.end(), [&](uint16_t a, uint16_t b) {
        const uint32_t pa = eff_prio(a), pb = eff_prio(b);
        if (pa != pb) return pa > pb;
        const bool xa = hot_xcalls[a] > 0, xb = hot_xcalls[b] > 0;
        if (xa != xb) return xa > xb;
        if (ev_start[a] != ev_start[b]) return ev_start[a] < ev_start[b];
        return a < b;
    });

    ArenaVec<OccNode> occ_nodes(arena);
    if (!occ_nodes.reserve(nv)) return;

    auto allocate_pool = [&](bool fp_vec_pool, const uint8_t* regs, uint8_t nregs, uint32_t cmask,
                             uint32_t& used_c) noexcept {
        uint32_t pool_mask = 0;
        for (uint8_t k = 0; k < nregs; ++k) pool_mask |= (1u << regs[k]);
        int32_t occ_head[32];
        for (int32_t& h : occ_head) h = -1;
        occ_nodes.clear();

        auto can_use = [&](uint8_t r, uint32_t s, uint32_t e, uint32_t forb) noexcept -> bool {
            if (!((pool_mask >> r) & 1u) || ((forb >> r) & 1u)) return false;
            for (int32_t cur = occ_head[r]; cur >= 0; cur = occ_nodes[static_cast<size_t>(cur)].next) {
                const auto& iv = occ_nodes[static_cast<size_t>(cur)];
                if (!(iv.end < s || e < iv.start)) return false;
            }
            return true;
        };

        auto commit_reg = [&](uint16_t v, uint8_t ch) noexcept -> bool {
            auto& vi = plan.vregs[v];
            vi.phys_reg = ch;
            vi.spilled = false;
            const int32_t nid = static_cast<int32_t>(occ_nodes.size());
            if (!occ_nodes.push_back(OccNode{ev_start[v], ev_end[v], occ_head[ch]})) return false;
            occ_head[ch] = nid;
            if ((cmask >> ch) & 1u) {
                used_c |= (1u << ch);
                if (vi.bank == VRegBank::Vec) plan.used_callee_vec |= (1u << ch);
            }
            return true;
        };

        bool any_non_remat_spilled = false;
        for (uint16_t v : order) {
            auto& vi = plan.vregs[v];
            const bool in_pool = fp_vec_pool ? (vi.bank == VRegBank::Fpr64 || vi.bank == VRegBank::Vec)
                                             : (vi.bank == VRegBank::Gpr64);
            if (!in_pool) continue;

            const bool is_vec = (vi.bank == VRegBank::Vec);
            const uint32_t hc = is_vec ? any_xcalls[v] : hot_xcalls[v];
            const uint32_t forb = (vi.bank == VRegBank::Gpr64) ? forbidden_gpr[v] : 0u;
            const uint32_t s = ev_start[v];
            const uint32_t e = ev_end[v];
            int ch = -1;

            // 1. Bidirectional coalesce hint or ABI preference.
            int hint = -1;
            auto try_peer_hint = [&](uint16_t peer) noexcept {
                if (hint < 0 && peer != kInvalidVReg && !plan.vregs[peer].spilled &&
                    plan.vregs[peer].phys_reg != 0xFF) {
                    hint = plan.vregs[peer].phys_reg;
                }
            };
            try_peer_hint(coalesce_src[v]);
            try_peer_hint(coalesce_peer[v]);
            if (hint < 0 && pref_reg[v] >= 0) hint = pref_reg[v];

            if (hint >= 0) {
                const bool hint_callee = ((cmask >> hint) & 1u) != 0u;
                // Vec on ARM64 always saves full q via `sv.vec` across calls, so caller-saved is preferred.
                const bool ok_for_calls = is_vec
                    ? (!hint_callee || hc == 0u)
                    : ((hc == 0u) ? !hint_callee : (hint_callee || cmask == 0u));
                if (ok_for_calls && can_use(uint8_t(hint), s, e, forb)) ch = hint;
            }

            // 2. For scalar Fpr64/Gpr64 crossing hot calls, prefer callee-saved regs first.
            if (ch < 0 && !is_vec && hc > 0u && cmask != 0u) {
                for (uint8_t k = 0; k < nregs; ++k) {
                    const uint8_t r = regs[k];
                    if (((cmask >> r) & 1u) && can_use(r, s, e, forb)) { ch = r; break; }
                }
            }

            // 3. Prefer caller-saved regs (for leaf scalars, Vec regs, or high-use values).
            if (ch < 0 && (is_vec || hc == 0u || spill_weight[v] > hc * 2u)) {
                for (uint8_t k = 0; k < nregs; ++k) {
                    const uint8_t r = regs[k];
                    if (((cmask >> r) & 1u) != 0u) continue;
                    if (can_use(r, s, e, forb)) { ch = r; break; }
                }
            }

            // 4. Fallback to callee-saved regs (on ARM64, unlocks v8..v15 for leaf & high-pressure Vec!).
            if (ch < 0 && cmask != 0u) {
                for (uint8_t k = 0; k < nregs; ++k) {
                    const uint8_t r = regs[k];
                    if (((cmask >> r) & 1u) && can_use(r, s, e, forb)) { ch = r; break; }
                }
            }

            if (ch >= 0) {
                if (!commit_reg(v, uint8_t(ch))) return;
            } else {
                vi.spilled = true;
                if (remat_cand[v] != K_NO_REMAT) {
                    plan.remat_def[v] = remat_cand[v];
                    vi.spill_offset = -1;
                } else {
                    any_non_remat_spilled = true;
                }
            }
        }

        if (!any_non_remat_spilled) return;

        // JSC `FixObviousSpills`: rescue spilled non-remat vregs into already-used callee-saved
        // regs or free caller-saved regs when beneficial before finalizing spill slots.
        for (uint16_t v : order) {
            auto& vi = plan.vregs[v];
            const bool in_pool = fp_vec_pool ? (vi.bank == VRegBank::Fpr64 || vi.bank == VRegBank::Vec)
                                             : (vi.bank == VRegBank::Gpr64);
            if (!in_pool || !vi.spilled || plan.is_remat(v)) continue;
            const uint32_t forb = (vi.bank == VRegBank::Gpr64) ? forbidden_gpr[v] : 0u;
            const uint32_t s = ev_start[v];
            const uint32_t e = ev_end[v];
            int ch = -1;
            // Free already-saved callee-saved reg (0 extra prologue/epilogue cost!).
            if (used_c != 0u) {
                for (uint8_t k = 0; k < nregs; ++k) {
                    const uint8_t r = regs[k];
                    if (((used_c >> r) & 1u) && can_use(r, s, e, forb)) { ch = r; break; }
                }
            }
            // Free caller-saved reg if not dominated by hot calls (or inside loop).
            if (ch < 0 && (hot_xcalls[v] == 0u || spill_weight[v] > hot_xcalls[v] * 2u)) {
                for (uint8_t k = 0; k < nregs; ++k) {
                    const uint8_t r = regs[k];
                    if (((cmask >> r) & 1u) == 0u && can_use(r, s, e, forb)) { ch = r; break; }
                }
            }
            if (ch >= 0) {
                if (!commit_reg(v, uint8_t(ch))) return;
            }
        }
    };

    allocate_pool(false, spec.alloc_gprs.data(), spec.num_alloc_gprs, spec.callee_saved_gpr_mask, plan.used_callee_gpr);
    if (arena.oom()) return;
    allocate_pool(true, spec.alloc_fprs.data(), spec.num_alloc_fprs, spec.callee_saved_fpr_mask, plan.used_callee_fpr);
    if (arena.oom()) return;

    // Assign compact spill offsets (8B scalar slots vs vb-byte aligned vector slots).
    const uint32_t vb = simd_vec_bytes(opts.simd_mode);
    for (uint16_t v = 0; v < nv; ++v) {
        auto& vi = plan.vregs[v];
        if (!vi.spilled || plan.is_remat(v)) continue;
        if (vi.bank == VRegBank::Vec) {
            vi.spill_offset = int32_t((plan.num_vec_spill_slots++) * (vb > 0u ? vb : 16u));
        } else {
            vi.spill_offset = int32_t((plan.num_spill_slots++) * 8u);
        }
    }

    // Compute exact per-call `CallSaveMasks{gpr, fpr64, vec}`.
    for (uint32_t ci = 0; ci < all_calls.size(); ++ci) {
        const uint32_t cp = all_calls[ci];
        const uint64_t* cl_row = &call_live[size_t(ci) * words];
        uint32_t gm = 0, fm = 0, vm = 0;
        for (const auto& vi : plan.vregs) {
            if (vi.spilled || vi.phys_reg == 0xFF) continue;
            if (((cl_row[vi.vreg >> 6] >> (vi.vreg & 63)) & 1ULL) == 0ULL) continue;
            if (vi.bank == VRegBank::Gpr64 && !((spec.callee_saved_gpr_mask >> vi.phys_reg) & 1u)) {
                gm |= (1u << vi.phys_reg);
            } else if (vi.bank == VRegBank::Fpr64 && !((spec.callee_saved_fpr_mask >> vi.phys_reg) & 1u)) {
                fm |= (1u << vi.phys_reg);
            } else if (vi.bank == VRegBank::Vec) {
                // Always save full 128b/256b Vec register across calls (including ARM64 q8..q15!).
                vm |= (1u << vi.phys_reg);
            }
        }
        plan.call_saves[cp] = {gm, fm, vm};
        const uint32_t cnt = uint32_t(__builtin_popcount(gm) + __builtin_popcount(fm));
        const uint32_t vcnt = uint32_t(__builtin_popcount(vm));
        if (cnt > plan.max_call_save_slots) plan.max_call_save_slots = cnt;
        if (vcnt > plan.max_vec_call_save_slots) plan.max_vec_call_save_slots = vcnt;
    }
}

} // namespace detail

CompiledArtifact compile_mach_program(
    const MachProgram& prog, TargetArch arch, CompileOptions opts,
    InspectArtifact* inspect_out) noexcept {
    CompiledArtifact out;
    out.arch = arch;
    CompileArena& arena = prog.arena();
    if (prog.oom()) {
        out.error = "COMPILE_ARENA_OOM";
        return out;
    }
    if (!detail::verify_mach_program(prog, arch, opts, out.error)) return out;

    const RuntimeArchSpec spec = get_arch_spec(arch);
    detail::AllocPlan plan(arena);
    detail::allocate_registers(prog, spec, opts, plan);
    if (arena.oom()) {
        out.error = "COMPILE_ARENA_OOM";
        return out;
    }

    if (inspect_out) [[unlikely]] {
        try {
            inspect_out->reg_alloc.assign(plan.vregs.begin(), plan.vregs.end());
            inspect_out->disasm.clear();
        } catch (...) {
            out.error = "INSPECT_ALLOC_FAILED";
            return out;
        }
    }

    if (arch == TargetArch::X86_64) detail::compile_x86_64(prog, spec, plan, opts, out, inspect_out);
    else                            detail::compile_arm64(prog, spec, plan, opts, out, inspect_out);

    if (arena.oom() && out.ok()) {
        out.error = "COMPILE_ARENA_OOM";
    }
    if (!out.ok()) {
        out.raw_buffer = {};
        out.bundle_relocs = {};
        out.const_pool_bytes = 0;
        out.entry_offset = 0;
        out.hot_code_bytes = 0;
    }
    return out;
}

CompiledArtifact compile_mach_program(
    const MachProgram& prog, TargetArch arch, InspectArtifact* inspect_out) noexcept {
    return compile_mach_program(prog, arch, CompileOptions{.simd_mode = default_simd_mode(arch)}, inspect_out);
}

} // namespace v16::substrate
