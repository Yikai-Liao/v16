// SPDX-License-Identifier: MIT
#include "reg_alloc.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>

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

struct OccNode {
    uint32_t start;
    uint32_t end;
    int32_t next;
};
static_assert(std::is_trivially_copyable_v<OccNode> && std::is_trivially_destructible_v<OccNode>);

} // namespace

bool verify_mach_program(const MachProgram& prog, const char*& err) noexcept {
    CompileArena& arena = prog.arena();
    if (prog.oom()) { err = "COMPILE_ARENA_OOM"; return false; }
    if (prog.vreg_is_float.size() != prog.num_vregs) { err = "VERIFY_VREG_TABLE_MISMATCH"; return false; }
    if (prog.num_params > prog.num_vregs || prog.num_params > kMaxCallArgs) { err = "VERIFY_PARAMS_OOB"; return false; }
    if (prog.tls_vreg != kInvalidVReg) {
        if (!prog.needs_tls || prog.tls_vreg >= prog.num_vregs || prog.vreg_is_float[prog.tls_vreg]) {
            err = "VERIFY_TLS_VREG_INVALID";
            return false;
        }
    }
    ArenaVec<uint8_t> label_defined(arena);
    if (!label_defined.resize_zeroed(prog.num_labels)) { err = "COMPILE_ARENA_OOM"; return false; }

    auto chk_v = [&](uint16_t v, bool want_flt, uint32_t idx) noexcept -> bool {
        if (v == kInvalidVReg) return true;
        if (v >= prog.num_vregs) {
            err = fmt_verify_err(arena, "VERIFY_VREG_OOB", "VERIFY_VREG_OOB_AT_%u", idx);
            return false;
        }
        if ((prog.vreg_is_float[v] != 0) != want_flt) {
            err = fmt_verify_err(arena, "VERIFY_BANK_MISMATCH", "VERIFY_BANK_MISMATCH_V%u_AT_%u", v, idx);
            return false;
        }
        return true;
    };

    for (uint32_t i = 0; i < prog.insts.size(); ++i) {
        const auto& ins = prog.insts[i];
        if (ins.op == MachOp::Label) {
            if (ins.target_label >= prog.num_labels) { err = "VERIFY_LABEL_DEF_OOB"; return false; }
            label_defined[ins.target_label] = 1u;
            continue;
        }
        if (is_branch_op(ins.op) && ins.target_label >= prog.num_labels) {
            err = fmt_verify_err(arena, "VERIFY_BRANCH_TARGET_OOB", "VERIFY_BRANCH_TARGET_OOB_AT_%u", i);
            return false;
        }
        if ((ins.op == MachOp::LoadConstPool || ins.op == MachOp::LoadConstF64 ||
             ins.op == MachOp::CallConstPtrI64 || ins.op == MachOp::CallConstPtrF64 ||
             ins.op == MachOp::CallConstPtrBoxF64) &&
            ins.const_idx >= prog.const_pool.size()) {
            err = fmt_verify_err(arena, "VERIFY_CONST_IDX_OOB", "VERIFY_CONST_IDX_OOB_AT_%u", i);
            return false;
        }
        if (ins.op == MachOp::StackSlotAddr) {
            const int32_t r_off = prog.resolve_slot_offset(ins.imm32);
            if (r_off < 0 || uint32_t(r_off) + 8u > prog.scratch_bytes()) {
                err = fmt_verify_err_signed(arena, "VERIFY_STACK_SLOT_OOB", "VERIFY_STACK_SLOT_OOB_%d_CAP_%u",
                                            ins.imm32, prog.scratch_bytes());
                return false;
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
                    err = fmt_verify_err(arena, "VERIFY_CALL_ARG_OOB", "VERIFY_CALL_ARG_OOB_AT_%u", i);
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
            err = fmt_verify_err(arena, "VERIFY_UNBOUND_LABEL", "VERIFY_UNBOUND_LABEL_L%u", prog.insts[i].target_label);
            return false;
        }
    }
    return true;
}

void allocate_registers(const MachProgram& prog, const RuntimeArchSpec& spec, AllocPlan& plan) noexcept {
    CompileArena& arena = prog.arena();
    const uint16_t nv = prog.num_vregs;
    const uint32_t ninst = uint32_t(prog.insts.size());
    if (!plan.vregs.resize_uninit(nv) || !plan.call_saves.resize_zeroed(ninst)) return;
    build_hot_cold_layout(prog, plan.layout);
    if (arena.oom()) return;

    plan.max_stage_slots = std::max<uint32_t>(8u, uint32_t(prog.num_params) + 1u);
    for (uint16_t v = 0; v < nv; ++v)
        plan.vregs[v] = {v, prog.vreg_is_float[v] != 0, false, 0xFF, 0, ninst, 0};

    if (ninst == 0 || nv == 0) return;

    const size_t words = (size_t(nv) + 63u) / 64u;
    if (size_t(ninst) > std::numeric_limits<size_t>::max() / words) {
        arena.mark_oom();
        return;
    }
    const size_t grid_words = size_t(ninst) * words;

    ArenaVec<uint32_t> label_pos(arena), all_calls(arena);
    if (!label_pos.resize(prog.num_labels, ninst)) return;
    for (uint32_t i = 0; i < ninst; ++i) {
        const auto& ins = prog.insts[i];
        if (ins.op == MachOp::Label && ins.target_label < prog.num_labels) label_pos[ins.target_label] = i;
        if (is_returning_call(ins.op) && !all_calls.push_back(i)) return;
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
    ArenaVec<uint64_t> live_in(arena), live_out(arena), new_in(arena);
    if (!live_in.resize_zeroed(grid_words) || !live_out.resize_zeroed(grid_words) || !new_in.resize_zeroed(words)) {
        return;
    }

    auto set_bit = [&](uint64_t* row, uint16_t v) noexcept {
        if (v != kInvalidVReg && v < nv) row[v >> 6] |= (1ULL << (v & 63));
    };
    auto clr_bit = [&](uint64_t* row, uint16_t v) noexcept {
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

    auto touch = [&](uint16_t v, uint32_t idx) noexcept {
        if (v != kInvalidVReg && v < nv) {
            if (idx < plan.vregs[v].live_start) plan.vregs[v].live_start = idx;
            if (idx > plan.vregs[v].live_end)   plan.vregs[v].live_end   = idx;
        }
    };
    for (uint8_t p = 0; p < prog.num_params && p < nv; ++p)
        if ((live_in[p >> 6] >> (p & 63)) & 1ULL) touch(p, 0);

    ArenaVec<uint32_t> touch_cnt(arena), hot_xcalls(arena), forbidden_gpr(arena);
    ArenaVec<int8_t> pref_reg(arena);
    ArenaVec<uint16_t> coalesce_src(arena), order(arena);
    if (!touch_cnt.resize_zeroed(nv) || !hot_xcalls.resize_zeroed(nv) ||
        !forbidden_gpr.resize(nv, prog.needs_tls ? (1u << spec.tls_gpr) : 0u) ||
        !pref_reg.resize(nv, int8_t(-1)) || !coalesce_src.resize(nv, kInvalidVReg) ||
        !order.reserve(nv)) {
        return;
    }

    auto bump_touch = [&](uint16_t v) noexcept { if (v != kInvalidVReg && v < nv) ++touch_cnt[v]; };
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

    for (uint16_t v = 0; v < nv; ++v) {
        if (v == prog.tls_vreg) continue;
        if (plan.vregs[v].live_start <= plan.vregs[v].live_end && !order.push_back(v)) return;
    }
    std::sort(order.begin(), order.end(), [&](uint16_t a, uint16_t b) {
        const bool xa = hot_xcalls[a] > 0, xb = hot_xcalls[b] > 0;
        if (xa != xb) return xa > xb;
        if (xa && touch_cnt[a] != touch_cnt[b]) return touch_cnt[a] > touch_cnt[b];
        return plan.vregs[a].live_start < plan.vregs[b].live_start;
    });

    // Single arena-backed interval pool + stack head indices replace 64 heap vectors.
    ArenaVec<OccNode> occ_nodes(arena);
    if (!occ_nodes.reserve(nv)) return;

    auto run_bank = [&](bool flt, const uint8_t* regs, uint8_t nregs, uint32_t cmask, uint32_t& used_c) noexcept {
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
        for (uint16_t v : order) {
            auto& vi = plan.vregs[v];
            if (vi.is_float != flt) continue;
            const uint32_t hc = hot_xcalls[v];
            const uint32_t forb = flt ? 0u : forbidden_gpr[v];
            int ch = -1;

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
                const int32_t nid = static_cast<int32_t>(occ_nodes.size());
                if (!occ_nodes.push_back(OccNode{vi.live_start, vi.live_end, occ_head[ch]})) return;
                occ_head[ch] = nid;
                if ((cmask >> ch) & 1u) used_c |= (1u << ch);
            } else {
                vi.spilled = true;
                vi.spill_offset = int32_t(plan.num_spill_slots++) * 8;
            }
        }
    };
    run_bank(false, spec.alloc_gprs.data(), spec.num_alloc_gprs, spec.callee_saved_gpr_mask, plan.used_callee_gpr);
    if (arena.oom()) return;
    run_bank(true, spec.alloc_fprs.data(), spec.num_alloc_fprs, spec.callee_saved_fpr_mask, plan.used_callee_fpr);
    if (arena.oom()) return;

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
}

} // namespace detail

CompiledArtifact compile_mach_program(
    const MachProgram& prog, TargetArch arch, InspectArtifact* inspect_out) noexcept {
    CompiledArtifact out;
    out.arch = arch;
    CompileArena& arena = prog.arena();
    if (prog.oom()) {
        out.error = "COMPILE_ARENA_OOM";
        return out;
    }
    if (!detail::verify_mach_program(prog, out.error)) return out;

    const RuntimeArchSpec spec = get_arch_spec(arch);
    detail::AllocPlan plan(arena);
    detail::allocate_registers(prog, spec, plan);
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

    if (arch == TargetArch::X86_64) detail::compile_x86_64(prog, spec, plan, out, inspect_out);
    else                            detail::compile_arm64(prog, spec, plan, out, inspect_out);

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

} // namespace v16::substrate
