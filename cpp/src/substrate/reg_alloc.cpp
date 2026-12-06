// SPDX-License-Identifier: MIT
#include "reg_alloc.hpp"

#include <algorithm>
#include <array>
#include <cstring>

namespace v16::substrate {

namespace detail {

std::string hex_enc(const uint8_t* p, size_t n) {
    static constexpr char kH[] = "0123456789abcdef";
    std::string s;
    s.reserve(n * 2);
    for (size_t i = 0; i < n; ++i) {
        s.push_back(kH[p[i] >> 4]);
        s.push_back(kH[p[i] & 0xF]);
    }
    return s;
}

bool is_returning_call(MachOp op) noexcept {
    return op == MachOp::CallConstPtrI64 || op == MachOp::CallRegI64 ||
           op == MachOp::CallConstPtrF64 || op == MachOp::CallConstPtrBoxF64 ||
           op == MachOp::CallSelfI64 || op == MachOp::CallSelfF64 ||
           op == MachOp::CallBundleEntry;
}

bool is_call_with_args(MachOp op) noexcept {
    return is_returning_call(op) || op == MachOp::TailJumpBundleEntry;
}

bool is_branch_op(MachOp op) noexcept {
    return op == MachOp::Jump || op == MachOp::BranchZero || op == MachOp::BranchNonZero ||
           op == MachOp::BranchCmpI64 || op == MachOp::BranchCmpImmI64 || op == MachOp::BranchCmpF64 ||
           op == MachOp::AddI64Ovf || op == MachOp::SubI64Ovf || op == MachOp::MulI64Ovf;
}

bool is_uncond_term(MachOp op) noexcept {
    return op == MachOp::Jump || op == MachOp::RetI64 || op == MachOp::RetF64 ||
           op == MachOp::RetPair || op == MachOp::TailJumpBundleEntry;
}

uint16_t call_dst2(const MachInst& ins) noexcept {
    if (ins.op == MachOp::CallBundleEntry) {
        const auto rk = static_cast<RetKind>(ins.aux);
        if (rk == RetKind::PairI64 || rk == RetKind::F64Status || rk == RetKind::PairF64) return ins.fn_vreg;
    }
    return kInvalidVReg;
}

uint16_t read_aux_vreg(const MachInst& ins) noexcept {
    if (ins.op == MachOp::CallRegI64 || ins.op == MachOp::SelectI64 ||
        ins.op == MachOp::SelectF64 || ins.op == MachOp::StoreU8Idx) {
        return ins.fn_vreg;
    }
    return kInvalidVReg;
}

namespace {

bool dst_is_float(const MachInst& ins) noexcept {
    switch (ins.op) {
        case MachOp::LoadConstF64: case MachOp::MovF64: case MachOp::LoadF64:
        case MachOp::CvtI64ToF64: case MachOp::BitcastI64ToF64:
        case MachOp::AddF64: case MachOp::SubF64: case MachOp::MulF64: case MachOp::DivF64:
        case MachOp::NegF64: case MachOp::SqrtF64: case MachOp::AbsF64: case MachOp::SelectF64:
        case MachOp::CallConstPtrF64: case MachOp::CallSelfF64:
            return true;
        case MachOp::CallBundleEntry: {
            const auto rk = static_cast<RetKind>(ins.aux);
            return rk == RetKind::F64 || rk == RetKind::F64Status || rk == RetKind::PairF64;
        }
        default: return false;
    }
}

bool dst2_is_float(const MachInst& ins) noexcept {
    return ins.op == MachOp::CallBundleEntry && static_cast<RetKind>(ins.aux) == RetKind::PairF64;
}

bool lhs_is_float(const MachInst& ins) noexcept {
    switch (ins.op) {
        case MachOp::MovF64: case MachOp::CvtF64ToI64: case MachOp::BitcastF64ToI64:
        case MachOp::AddF64: case MachOp::SubF64: case MachOp::MulF64: case MachOp::DivF64:
        case MachOp::NegF64: case MachOp::SqrtF64: case MachOp::AbsF64: case MachOp::SelectF64:
        case MachOp::CmpF64: case MachOp::BranchCmpF64: case MachOp::RetF64:
            return true;
        case MachOp::RetPair: {
            const auto rk = static_cast<RetKind>(ins.aux);
            return rk == RetKind::F64Status || rk == RetKind::PairF64;
        }
        default: return false;
    }
}

bool rhs_is_float(const MachInst& ins) noexcept {
    switch (ins.op) {
        case MachOp::StoreF64: case MachOp::AddF64: case MachOp::SubF64:
        case MachOp::MulF64: case MachOp::DivF64: case MachOp::SelectF64:
        case MachOp::CmpF64: case MachOp::BranchCmpF64:
            return true;
        case MachOp::RetPair:
            return static_cast<RetKind>(ins.aux) == RetKind::PairF64;
        default: return false;
    }
}

bool is_two_addr_op(MachOp op) noexcept {
    switch (op) {
        case MachOp::MovReg: case MachOp::MovF64:
        case MachOp::AddI64: case MachOp::SubI64: case MachOp::MulI64:
        case MachOp::AndI64: case MachOp::OrI64: case MachOp::XorI64:
        case MachOp::AddImmI64: case MachOp::SubImmI64: case MachOp::AndImmI64:
        case MachOp::ShiftImmI64: case MachOp::NegI64:
        case MachOp::AddI64Ovf: case MachOp::SubI64Ovf: case MachOp::MulI64Ovf:
        case MachOp::AddF64: case MachOp::SubF64: case MachOp::MulF64: case MachOp::DivF64:
            return true;
        default: return false;
    }
}

std::vector<LayoutBlock> build_hot_cold_layout(const MachProgram& prog) {
    const uint32_t ninst = uint32_t(prog.insts.size());
    if (ninst == 0) return {};

    struct RawBlock {
        uint32_t start = 0, end = 0;
        uint16_t entry_lbl = 0xFFFF;
        bool is_cold = false;
        bool ends_uncond = false;
    };
    std::vector<RawBlock> raw;
    uint32_t cur_start = 0;
    for (uint32_t i = 1; i < ninst; ++i) {
        if (prog.insts[i].op == MachOp::Label && prog.insts[i - 1].op != MachOp::Label) {
            raw.push_back({cur_start, i, 0xFFFF, false, false});
            cur_start = i;
        }
    }
    raw.push_back({cur_start, ninst, 0xFFFF, false, false});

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

    std::vector<size_t> order;
    order.reserve(raw.size());
    for (size_t b = 0; b < raw.size(); ++b) if (!raw[b].is_cold) order.push_back(b);
    for (size_t b = 0; b < raw.size(); ++b) if (raw[b].is_cold)  order.push_back(b);

    std::vector<LayoutBlock> out;
    out.reserve(order.size());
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
        out.push_back({raw[b].start, eff_end, ft, raw[b].is_cold});
    }
    return out;
}

} // namespace

bool verify_mach_program(const MachProgram& prog, std::string& err) {
    if (prog.vreg_is_float.size() != prog.num_vregs) { err = "VERIFY_VREG_TABLE_MISMATCH"; return false; }
    if (prog.num_params > prog.num_vregs || prog.num_params > kMaxCallArgs) { err = "VERIFY_PARAMS_OOB"; return false; }
    if (prog.tls_vreg != kInvalidVReg) {
        if (!prog.needs_tls || prog.tls_vreg >= prog.num_vregs || prog.vreg_is_float[prog.tls_vreg]) {
            err = "VERIFY_TLS_VREG_INVALID";
            return false;
        }
    }
    std::vector<bool> label_defined(prog.num_labels, false);

    auto chk_v = [&](uint16_t v, bool want_flt, uint32_t idx) -> bool {
        if (v == kInvalidVReg) return true;
        if (v >= prog.num_vregs) { err = "VERIFY_VREG_OOB_AT_" + std::to_string(idx); return false; }
        if (prog.vreg_is_float[v] != want_flt) {
            err = "VERIFY_BANK_MISMATCH_V" + std::to_string(v) + "_AT_" + std::to_string(idx);
            return false;
        }
        return true;
    };

    for (uint32_t i = 0; i < prog.insts.size(); ++i) {
        const auto& ins = prog.insts[i];
        if (ins.op == MachOp::Label) {
            if (ins.target_label >= prog.num_labels) { err = "VERIFY_LABEL_DEF_OOB"; return false; }
            label_defined[ins.target_label] = true;
            continue;
        }
        if (is_branch_op(ins.op) && ins.target_label >= prog.num_labels) {
            err = "VERIFY_BRANCH_TARGET_OOB_AT_" + std::to_string(i);
            return false;
        }
        if ((ins.op == MachOp::LoadConstPool || ins.op == MachOp::LoadConstF64 ||
             ins.op == MachOp::CallConstPtrI64 || ins.op == MachOp::CallConstPtrF64 ||
             ins.op == MachOp::CallConstPtrBoxF64) &&
            ins.const_idx >= prog.const_pool.size()) {
            err = "VERIFY_CONST_IDX_OOB_AT_" + std::to_string(i);
            return false;
        }
        if (ins.op == MachOp::StackSlotAddr) {
            const int32_t r_off = prog.resolve_slot_offset(ins.imm32);
            if (r_off < 0 || uint32_t(r_off) + 8u > prog.scratch_bytes()) {
                err = "VERIFY_STACK_SLOT_OOB_" + std::to_string(ins.imm32) + "_CAP_" + std::to_string(prog.scratch_bytes());
                return false;
            }
        }
        if (ins.op == MachOp::ShiftImmI64 && (ins.aux > uint8_t(ShiftKind::Sar) || ins.imm32 < 0 || ins.imm32 > 63)) {
            err = "VERIFY_SHIFT_IMM_OOB_AT_" + std::to_string(i);
            return false;
        }
        if ((ins.op == MachOp::CmpF64 || ins.op == MachOp::BranchCmpF64) && uint8_t(ins.cond) > uint8_t(CondCode::Ge)) {
            err = "VERIFY_F64_UNSIGNED_COND_AT_" + std::to_string(i);
            return false;
        }
        if ((ins.op == MachOp::CmpI64 || ins.op == MachOp::BranchCmpI64 || ins.op == MachOp::BranchCmpImmI64) &&
            uint8_t(ins.cond) > uint8_t(CondCode::Uge)) {
            err = "VERIFY_I64_COND_OOB_AT_" + std::to_string(i);
            return false;
        }
        if (ins.op == MachOp::RetPair) {
            const auto rk = static_cast<RetKind>(ins.aux);
            if ((rk != RetKind::PairI64 && rk != RetKind::F64Status && rk != RetKind::PairF64) ||
                ins.lhs == kInvalidVReg || ins.rhs == kInvalidVReg) {
                err = "VERIFY_RET_PAIR_INVALID_AT_" + std::to_string(i);
                return false;
            }
        }
        if (ins.op == MachOp::CallBundleEntry) {
            if (ins.aux > uint8_t(RetKind::PairF64) || ins.target_label >= 255u) {
                err = "VERIFY_BUNDLE_CALL_INVALID_AT_" + std::to_string(i);
                return false;
            }
            if (static_cast<RetKind>(ins.aux) == RetKind::Void && ins.dst != kInvalidVReg) {
                err = "VERIFY_VOID_CALL_DST_AT_" + std::to_string(i);
                return false;
            }
        }
        if (ins.op == MachOp::TailJumpBundleEntry && (ins.target_label >= 255u || ins.dst != kInvalidVReg)) {
            err = "VERIFY_TAIL_JUMP_INVALID_AT_" + std::to_string(i);
            return false;
        }
        if (!chk_v(ins.dst, dst_is_float(ins), i) ||
            !chk_v(ins.lhs, lhs_is_float(ins), i) ||
            !chk_v(ins.rhs, rhs_is_float(ins), i) ||
            !chk_v(read_aux_vreg(ins), false, i) ||
            !chk_v(call_dst2(ins), dst2_is_float(ins), i)) {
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
                    err = "VERIFY_CALL_ARG_OOB_AT_" + std::to_string(i);
                    return false;
                }
                if (prog.vreg_is_float[av]) ++cf; else ++cg;
            }
            if (ins.op == MachOp::TailJumpBundleEntry && (cg > 6u || cf > 8u)) {
                err = "VERIFY_TAIL_JUMP_REG_ARITY_OOB";
                return false;
            }
        }
    }

    for (uint32_t i = 0; i < prog.insts.size(); ++i) {
        if (is_branch_op(prog.insts[i].op) && !label_defined[prog.insts[i].target_label]) {
            err = "VERIFY_UNBOUND_LABEL_L" + std::to_string(prog.insts[i].target_label);
            return false;
        }
    }
    return true;
}

AllocPlan allocate_registers(const MachProgram& prog, const RuntimeArchSpec& spec) {
    AllocPlan plan;
    const uint16_t nv = prog.num_vregs;
    const uint32_t ninst = uint32_t(prog.insts.size());
    plan.vregs.resize(nv);
    plan.call_saves.resize(ninst);
    plan.layout = build_hot_cold_layout(prog);
    plan.max_stage_slots = std::max<uint32_t>(8u, uint32_t(prog.num_params) + 1u);
    for (uint16_t v = 0; v < nv; ++v)
        plan.vregs[v] = {v, prog.vreg_is_float[v], false, 0xFF, 0, ninst, 0};

    if (ninst == 0 || nv == 0) return plan;

    const size_t words = (size_t(nv) + 63u) / 64u;
    std::vector<uint32_t> label_pos(prog.num_labels, ninst), all_calls;
    for (uint32_t i = 0; i < ninst; ++i) {
        const auto& ins = prog.insts[i];
        if (ins.op == MachOp::Label && ins.target_label < prog.num_labels) label_pos[ins.target_label] = i;
        if (is_returning_call(ins.op)) all_calls.push_back(i);
        if (is_call_with_args(ins.op)) {
            plan.max_stage_slots = std::max<uint32_t>(plan.max_stage_slots, uint32_t(ins.num_call_args) + 1u);
            uint32_t cg = 0, cf = 0;
            for (uint16_t av : prog.call_args_of(ins)) {
                if (prog.vreg_is_float[av]) ++cf; else ++cg;
            }
            const uint32_t st_args = (cg > spec.num_arg_gprs ? cg - spec.num_arg_gprs : 0u) +
                                     (cf > spec.num_arg_fprs ? cf - spec.num_arg_fprs : 0u);
            if (is_returning_call(ins.op) && st_args > plan.max_out_stack_args) plan.max_out_stack_args = st_args;
        }
    }

    // Per-instruction exact backward CFG dataflow liveness.
    std::vector<uint64_t> live_in(size_t(ninst) * words, 0ULL);
    std::vector<uint64_t> live_out(size_t(ninst) * words, 0ULL);
    std::vector<uint64_t> new_in(words, 0ULL);

    auto set_bit = [&](uint64_t* row, uint16_t v) {
        if (v != kInvalidVReg && v < nv) row[v >> 6] |= (1ULL << (v & 63));
    };
    auto clr_bit = [&](uint64_t* row, uint16_t v) {
        if (v != kInvalidVReg && v < nv) row[v >> 6] &= ~(1ULL << (v & 63));
    };

    for (bool chg = true; chg;) {
        chg = false;
        for (uint32_t i = ninst; i-- > 0;) {
            const auto& ins = prog.insts[i];
            uint64_t* out_r = &live_out[size_t(i) * words];
            uint64_t* in_r  = &live_in[size_t(i) * words];

            for (size_t w = 0; w < words; ++w) out_r[w] = 0ULL;
            if (!is_uncond_term(ins.op) && i + 1 < ninst) {
                const uint64_t* succ0 = &live_in[size_t(i + 1) * words];
                for (size_t w = 0; w < words; ++w) out_r[w] |= succ0[w];
            }
            if (is_branch_op(ins.op) && ins.target_label < prog.num_labels && label_pos[ins.target_label] < ninst) {
                const uint64_t* succ1 = &live_in[size_t(label_pos[ins.target_label]) * words];
                for (size_t w = 0; w < words; ++w) out_r[w] |= succ1[w];
            }

            std::memcpy(new_in.data(), out_r, words * sizeof(uint64_t));
            clr_bit(new_in.data(), ins.dst);
            clr_bit(new_in.data(), call_dst2(ins));
            set_bit(new_in.data(), ins.lhs);
            set_bit(new_in.data(), ins.rhs);
            set_bit(new_in.data(), read_aux_vreg(ins));
            for (uint16_t av : prog.call_args_of(ins)) set_bit(new_in.data(), av);

            for (size_t w = 0; w < words; ++w) {
                if (in_r[w] != new_in[w]) { in_r[w] = new_in[w]; chg = true; }
            }
        }
    }

    auto touch = [&](uint16_t v, uint32_t idx) {
        if (v != kInvalidVReg && v < nv) {
            if (idx < plan.vregs[v].live_start) plan.vregs[v].live_start = idx;
            if (idx > plan.vregs[v].live_end)   plan.vregs[v].live_end   = idx;
        }
    };
    for (uint8_t p = 0; p < prog.num_params && p < nv; ++p)
        if ((live_in[p >> 6] >> (p & 63)) & 1ULL) touch(p, 0);

    std::vector<uint32_t> touch_cnt(nv, 0u);
    auto bump_touch = [&](uint16_t v) { if (v != kInvalidVReg && v < nv) ++touch_cnt[v]; };
    for (uint8_t p = 0; p < prog.num_params && p < nv; ++p) bump_touch(p);

    for (uint32_t i = 0; i < ninst; ++i) {
        const auto& ins = prog.insts[i];
        touch(ins.dst, i); bump_touch(ins.dst);
        touch(call_dst2(ins), i); bump_touch(call_dst2(ins));
        touch(ins.lhs, i); bump_touch(ins.lhs);
        touch(ins.rhs, i); bump_touch(ins.rhs);
        touch(read_aux_vreg(ins), i); bump_touch(read_aux_vreg(ins));
        for (uint16_t av : prog.call_args_of(ins)) { touch(av, i); bump_touch(av); }
        const uint64_t* in_r  = &live_in[size_t(i) * words];
        const uint64_t* out_r = &live_out[size_t(i) * words];
        for (size_t w = 0; w < words; ++w) {
            uint64_t m = in_r[w] | out_r[w];
            while (m) {
                unsigned b = unsigned(__builtin_ctzll(m));
                touch(uint16_t(w * 64 + b), i);
                m &= (m - 1ULL);
            }
        }
    }

    if (spec.uses_pinned_const_reg && !prog.const_pool.empty())
        plan.used_callee_gpr |= (1u << spec.const_pool_gpr);
    if (prog.needs_tls && prog.call_conv == CallConv::NativeC)
        plan.used_callee_gpr |= (1u << spec.tls_gpr);
    if (prog.needs_tls && prog.tls_vreg != kInvalidVReg) {
        plan.vregs[prog.tls_vreg].phys_reg = spec.tls_gpr;
        plan.vregs[prog.tls_vreg].spilled = false;
    }

    std::vector<uint32_t> hot_xcalls(nv, 0u);
    for (uint32_t cp : all_calls) {
        if (prog.insts[cp].is_cold_call) continue;
        const uint64_t* in_r  = &live_in[size_t(cp) * words];
        const uint64_t* out_r = &live_out[size_t(cp) * words];
        const uint16_t cdst = prog.insts[cp].dst, cdst2 = call_dst2(prog.insts[cp]);
        for (size_t w = 0; w < words; ++w) {
            uint64_t m = in_r[w] & out_r[w];
            while (m) {
                uint16_t v = uint16_t(w * 64 + unsigned(__builtin_ctzll(m)));
                if (v < nv && v != cdst && v != cdst2) ++hot_xcalls[v];
                m &= (m - 1ULL);
            }
        }
    }

    // x86_64 rcx-shift clobber constraints + 2-address / ABI register hints.
    std::vector<uint32_t> forbidden_gpr(nv, prog.needs_tls ? (1u << spec.tls_gpr) : 0u);
    std::vector<int8_t> pref_reg(nv, -1);
    std::vector<uint16_t> coalesce_src(nv, kInvalidVReg);

    {
        uint8_t gi = 0, fi = 0;
        for (uint8_t p = 0; p < prog.num_params && p < nv; ++p) {
            if (prog.vreg_is_float[p]) {
                if (fi < spec.num_arg_fprs) pref_reg[p] = int8_t(spec.arg_fprs[fi]);
                ++fi;
            } else {
                if (gi < spec.num_arg_gprs) pref_reg[p] = int8_t(spec.arg_gprs[gi]);
                ++gi;
            }
        }
    }
    for (uint32_t i = 0; i < ninst; ++i) {
        const auto& ins = prog.insts[i];
        if (spec.arch == TargetArch::X86_64 &&
            (ins.op == MachOp::ShlI64 || ins.op == MachOp::SarI64 || ins.op == MachOp::ShrU64)) {
            if (ins.rhs < nv && pref_reg[ins.rhs] < 0) pref_reg[ins.rhs] = 1; // rcx
            if (ins.dst < nv) forbidden_gpr[ins.dst] |= (1u << 1);
            if (ins.lhs < nv && ins.lhs != ins.rhs) forbidden_gpr[ins.lhs] |= (1u << 1);
            const uint64_t* in_r  = &live_in[size_t(i) * words];
            const uint64_t* out_r = &live_out[size_t(i) * words];
            for (size_t w = 0; w < words; ++w) {
                uint64_t m = in_r[w] & out_r[w];
                while (m) {
                    uint16_t v = uint16_t(w * 64 + unsigned(__builtin_ctzll(m)));
                    if (v < nv && v != ins.dst) forbidden_gpr[v] |= (1u << 1);
                    m &= (m - 1ULL);
                }
            }
        }
        const bool want_coalesce = (spec.arch == TargetArch::X86_64)
            ? is_two_addr_op(ins.op)
            : (ins.op == MachOp::MovReg || ins.op == MachOp::MovF64);
        if (want_coalesce && ins.dst < nv && ins.lhs < nv &&
            plan.vregs[ins.lhs].live_end == i &&
            (((live_out[size_t(i) * words + (ins.lhs >> 6)] >> (ins.lhs & 63)) & 1ULL) == 0) &&
            coalesce_src[ins.dst] == kInvalidVReg) {
            coalesce_src[ins.dst] = ins.lhs;
        }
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

    std::vector<uint16_t> order;
    order.reserve(nv);
    for (uint16_t v = 0; v < nv; ++v) {
        if (v == prog.tls_vreg) continue;
        if (plan.vregs[v].live_start <= plan.vregs[v].live_end) order.push_back(v);
    }
    std::sort(order.begin(), order.end(), [&](uint16_t a, uint16_t b) {
        const bool xa = hot_xcalls[a] > 0, xb = hot_xcalls[b] > 0;
        if (xa != xb) return xa > xb;
        if (xa && touch_cnt[a] != touch_cnt[b]) return touch_cnt[a] > touch_cnt[b];
        return plan.vregs[a].live_start < plan.vregs[b].live_start;
    });

    auto run_bank = [&](bool flt, const uint8_t* regs, uint8_t nregs, uint32_t cmask, uint32_t& used_c) {
        uint32_t pool_mask = 0;
        for (uint8_t k = 0; k < nregs; ++k) pool_mask |= (1u << regs[k]);
        std::array<std::vector<std::pair<uint32_t, uint32_t>>, 32> occ{};
        auto can_use = [&](uint8_t r, uint32_t s, uint32_t e, uint32_t forb) -> bool {
            if (!((pool_mask >> r) & 1u) || ((forb >> r) & 1u)) return false;
            for (const auto& iv : occ[r])
                if (!(iv.second < s || e < iv.first)) return false;
            return true;
        };
        for (uint16_t v : order) {
            auto& vi = plan.vregs[v];
            if (vi.is_float != flt) continue;
            const uint32_t hc = hot_xcalls[v];
            const uint32_t forb = flt ? 0u : forbidden_gpr[v];
            int ch = -1;

            // Try 2-address coalescing / ABI preference hint when compatible with call policy.
            int hint = -1;
            bool is_coalesce = false;
            if (coalesce_src[v] != kInvalidVReg && !plan.vregs[coalesce_src[v]].spilled &&
                plan.vregs[coalesce_src[v]].phys_reg != 0xFF) {
                hint = plan.vregs[coalesce_src[v]].phys_reg;
                is_coalesce = true;
            } else if (pref_reg[v] >= 0) {
                hint = pref_reg[v];
            }
            if (hint >= 0) {
                const bool hint_callee = ((cmask >> hint) & 1u) != 0;
                const bool ok_for_calls = (hc == 0) ? !hint_callee : (hint_callee || cmask == 0);
                const uint32_t chk_s = (is_coalesce && vi.live_start < vi.live_end &&
                                        plan.vregs[coalesce_src[v]].live_end == vi.live_start)
                                           ? (vi.live_start + 1u)
                                           : vi.live_start;
                if (ok_for_calls && can_use(uint8_t(hint), chk_s, vi.live_end, forb)) ch = hint;
            }

            if (ch < 0 && hc > 0 && cmask != 0) {
                for (uint8_t k = 0; k < nregs; ++k) {
                    uint8_t r = regs[k];
                    if (((cmask >> r) & 1u) && can_use(r, vi.live_start, vi.live_end, forb)) { ch = r; break; }
                }
            }
            if (ch < 0 && (hc == 0 || hc * 2u < touch_cnt[v])) {
                for (uint8_t k = 0; k < nregs; ++k) {
                    uint8_t r = regs[k];
                    if (((cmask >> r) & 1u) != 0) continue;
                    if (can_use(r, vi.live_start, vi.live_end, forb)) { ch = r; break; }
                }
            }
            if (ch < 0 && cmask != 0) {
                for (uint8_t k = 0; k < nregs; ++k) {
                    uint8_t r = regs[k];
                    if (((cmask >> r) & 1u) && can_use(r, vi.live_start, vi.live_end, forb)) { ch = r; break; }
                }
            }
            if (ch >= 0) {
                vi.phys_reg = uint8_t(ch);
                occ[ch].push_back({vi.live_start, vi.live_end});
                if ((cmask >> ch) & 1u) used_c |= (1u << ch);
            } else {
                vi.spilled = true;
                vi.spill_offset = int32_t(plan.num_spill_slots++) * 8;
            }
        }
    };
    run_bank(false, spec.alloc_gprs.data(), spec.num_alloc_gprs, spec.callee_saved_gpr_mask, plan.used_callee_gpr);
    run_bank(true, spec.alloc_fprs.data(), spec.num_alloc_fprs, spec.callee_saved_fpr_mask, plan.used_callee_fpr);

    for (uint32_t cp : all_calls) {
        const auto& ins = prog.insts[cp];
        const uint64_t* in_r  = &live_in[size_t(cp) * words];
        const uint64_t* out_r = &live_out[size_t(cp) * words];
        const uint16_t cdst2 = call_dst2(ins);
        uint32_t gm = 0, fm = 0;
        for (const auto& vi : plan.vregs) {
            if (vi.spilled || vi.phys_reg == 0xFF || vi.vreg == ins.dst || vi.vreg == cdst2) continue;
            if (((in_r[vi.vreg >> 6] & out_r[vi.vreg >> 6]) >> (vi.vreg & 63)) & 1ULL) {
                if (!vi.is_float && !((spec.callee_saved_gpr_mask >> vi.phys_reg) & 1u))
                    gm |= (1u << vi.phys_reg);
                else if (vi.is_float && !((spec.callee_saved_fpr_mask >> vi.phys_reg) & 1u))
                    fm |= (1u << vi.phys_reg);
            }
        }
        plan.call_saves[cp] = {gm, fm};
        uint32_t cnt = uint32_t(__builtin_popcount(gm) + __builtin_popcount(fm));
        if (cnt > plan.max_call_save_slots) plan.max_call_save_slots = cnt;
    }
    return plan;
}

} // namespace detail

CompiledArtifact compile_mach_program(const MachProgram& prog, TargetArch arch, bool record_disasm) {
    CompiledArtifact out;
    out.arch = arch;
    if (!detail::verify_mach_program(prog, out.error)) return out;
    const RuntimeArchSpec spec = get_arch_spec(arch);
    const detail::AllocPlan plan = detail::allocate_registers(prog, spec);
    out.reg_alloc = plan.vregs;

    const uint32_t cp_bytes = uint32_t(prog.const_pool.size() * sizeof(uint64_t));
    out.const_pool_bytes = cp_bytes;
    out.entry_offset = cp_bytes;
    out.raw_buffer.resize(cp_bytes);
    for (size_t i = 0; i < prog.const_pool.size(); ++i)
        std::memcpy(out.raw_buffer.data() + i * 8, &prog.const_pool[i].raw_bits, 8);

    if (arch == TargetArch::X86_64) detail::compile_x86_64(prog, spec, plan, out, record_disasm);
    else                            detail::compile_arm64(prog, spec, plan, out, record_disasm);
    return out;
}

} // namespace v16::substrate
