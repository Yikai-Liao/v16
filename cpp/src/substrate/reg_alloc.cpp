// SPDX-License-Identifier: MIT
#include "reg_alloc.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>

namespace v16::substrate {

SimdMode default_simd_mode(TargetArch arch) noexcept {
    return arch == TargetArch::ARM64 ? SimdMode::Neon128 : SimdMode::Sse2_128;
}

namespace detail {

std::string hex_enc(const uint8_t* p, size_t n) {
    static constexpr char HEX_DIGITS[] = "0123456789abcdef";
    std::string           s;
    s.reserve(n * 2);
    for (size_t i = 0; i < n; ++i) {
        s.push_back(HEX_DIGITS[p[i] >> 4]);
        s.push_back(HEX_DIGITS[p[i] & 0xF]);
    }
    return s;
}

namespace {

inline constexpr uint32_t INVALID_BB           = 0xFFFFFFFFu;
inline constexpr uint32_t LOOP_WEIGHT_TABLE[5] = {1u, 10u, 100u, 1000u, 10000u};

constexpr bool has_op_flag(MachOp op, uint32_t flag) noexcept {
    return (K_MACH_OP_TABLE[static_cast<uint8_t>(op)].flags & flag) != 0u;
}
constexpr bool is_returning_call(MachOp op) noexcept {
    return has_op_flag(op, mach_op_flags::CALL);
}
constexpr bool is_call_with_args(MachOp op) noexcept {
    return has_op_flag(op, mach_op_flags::CALL_WITH_ARGS);
}
constexpr bool is_branch_op(MachOp op) noexcept { return has_op_flag(op, mach_op_flags::BRANCH); }
constexpr bool is_uncond_term(MachOp op) noexcept {
    return has_op_flag(op, mach_op_flags::UNCOND_TERM);
}
constexpr bool is_two_addr_op(MachOp op) noexcept {
    return has_op_flag(op, mach_op_flags::TWO_ADDR_X64);
}
constexpr void bit_set(uint64_t* r, uint16_t v, uint16_t nv) noexcept {
    if (v < nv) r[v >> 6] |= (1ULL << (v & 63));
}
constexpr void bit_clr(uint64_t* r, uint16_t v, uint16_t nv) noexcept {
    if (v < nv) r[v >> 6] &= ~(1ULL << (v & 63));
}
[[nodiscard]] constexpr bool bit_test(const uint64_t* r, uint16_t v, uint16_t nv) noexcept {
    return v < nv && (((r[v >> 6] >> (v & 63)) & 1ULL) != 0ULL);
}

constexpr uint16_t read_aux_vreg(const MachInst& ins) noexcept {
    return (K_MACH_OP_TABLE[static_cast<uint8_t>(ins.op)].aux_bank != OpBank::None) ? ins.fn_vreg :
                                                                                      kInvalidVReg;
}

template<typename Fn>
void for_each_use(const MachProgram& prog, const MachInst& ins, Fn&& fn) noexcept {
    if (ins.lhs != kInvalidVReg) fn(ins.lhs);
    if (ins.rhs != kInvalidVReg) fn(ins.rhs);
    if (const uint16_t aux = read_aux_vreg(ins); aux != kInvalidVReg) fn(aux);
    for (uint16_t av : prog.call_args_of(ins)) fn(av);
    if (ins.op == MachOp::DeoptSpill) {
        for (const auto& sp : prog.deopt_specs_of(ins)) fn(sp.vreg);
    }
}

[[nodiscard]] constexpr bool inst_marks_cold(const MachInst& ins) noexcept {
    return ins.is_cold_call || (ins.op == MachOp::Label && ins.is_cold_label);
}

template<typename Fn>
void for_each_live_vreg(
    const uint64_t* row, size_t words, uint16_t nv, uint16_t skip_v, Fn&& fn
) noexcept {
    for (size_t w = 0; w < words; ++w) {
        uint64_t m = row[w];
        if (skip_v < nv && (skip_v >> 6) == w) m &= ~(1ULL << (skip_v & 63));
        for (; m != 0ULL; m &= (m - 1ULL))
            fn(static_cast<uint16_t>(w * 64u + static_cast<unsigned>(std::countr_zero(m))));
    }
}

[[nodiscard]] constexpr uint32_t reg_list_mask(const uint8_t* regs, uint8_t n) noexcept {
    uint32_t m = 0u;
    for (uint8_t k = 0u; k < n; ++k) m |= (1u << regs[k]);
    return m;
}

constexpr bool bank_matches(VRegBank actual, OpBank want) noexcept {
    return (want == OpBank::Gpr64 && actual == VRegBank::Gpr64)
           || (want == OpBank::Fpr64 && actual == VRegBank::Fpr64);
}

constexpr bool is_remat_op(const MachInst& ins) noexcept {
    return ins.op == MachOp::MovImm64 || ins.op == MachOp::LoadConstPool
           || ins.op == MachOp::LoadConstF64 || ins.op == MachOp::StackSlotAddr;
}

constexpr bool is_commutative_op(MachOp op) noexcept {
    return op == MachOp::AddI64 || op == MachOp::MulI64 || op == MachOp::AndI64
           || op == MachOp::OrI64 || op == MachOp::XorI64 || op == MachOp::AddI64Ovf
           || op == MachOp::MulI64Ovf || op == MachOp::AddF64 || op == MachOp::MulF64;
}

template<typename Arg0, typename... Args>
const char* fmt_verify_err(
    compile_arena& arena, const char* fallback, const char* fmt, Arg0 a0, Args... args
) noexcept {
    char      buf[96];
    const int n = std::snprintf(buf, sizeof(buf), fmt, a0, args...);
    if (n <= 0) return fallback;
    const auto  len = static_cast<size_t>(std::min<int>(n, static_cast<int>(sizeof(buf) - 1)));
    const char* s   = arena.dup_cstr({buf, len});
    return s ? s : fallback;
}

[[nodiscard]] bool block_heads_label(
    const MachProgram& prog, uint32_t start, uint32_t end, uint16_t lbl
) noexcept {
    const uint32_t lim = std::min(end, uint32_t(prog.insts.size()));
    for (uint32_t k = start; k < lim && prog.insts[k].op == MachOp::Label; ++k)
        if (prog.insts[k].target_label == lbl) return true;
    return false;
}

void build_hot_cold_layout(const MachProgram& prog, arena_vec<LayoutBlock>& out) noexcept {
    const uint32_t ninst = uint32_t(prog.insts.size());
    if (ninst == 0u) return;
    compile_arena& arena = prog.arena();
    struct RawBlock {
        uint32_t start, end;
        uint16_t entry_lbl;
        bool     is_cold, ends_uncond;
    };
    arena_vec<RawBlock> raw(arena);
    auto                push_raw = [&](uint32_t s, uint32_t e) noexcept -> bool {
        const uint16_t lbl
            = (prog.insts[s].op == MachOp::Label) ? prog.insts[s].target_label : uint16_t{0xFFFFu};
        bool cold = false;
        if (!raw.empty()) {
            for (uint32_t k = s; k < e && !cold; ++k) cold = inst_marks_cold(prog.insts[k]);
        }
        return raw.push_back({s, e, lbl, cold, is_uncond_term(prog.insts[e - 1u].op)});
    };
    uint32_t cur_start = 0u;
    for (uint32_t i = 1u; i < ninst; ++i) {
        if (prog.insts[i].op == MachOp::Label && prog.insts[i - 1u].op != MachOp::Label) {
            if (!push_raw(cur_start, i)) return;
            cur_start = i;
        }
    }
    if (!push_raw(cur_start, ninst)) return;

    arena_vec<uint32_t> order(arena);
    if (!order.reserve(raw.size()) || !out.reserve(raw.size())) return;
    for (uint32_t b = 0; b < raw.size(); ++b)
        if (!raw[b].is_cold && !order.push_back(b)) return;
    for (uint32_t b = 0; b < raw.size(); ++b)
        if (raw[b].is_cold && !order.push_back(b)) return;

    for (size_t p = 0; p < order.size(); ++p) {
        const size_t b       = order[p];
        uint32_t     eff_end = raw[b].end;
        uint16_t     ft      = 0xFFFFu;
        if (raw[b].ends_uncond && eff_end > raw[b].start
            && prog.insts[eff_end - 1u].op == MachOp::Jump && p + 1u < order.size()
            && block_heads_label(
                prog,
                raw[order[p + 1u]].start,
                raw[order[p + 1u]].end,
                prog.insts[eff_end - 1u].target_label
            )) {
            --eff_end;
        } else if (
            !raw[b].ends_uncond && b + 1u < raw.size()
            && !(p + 1u < order.size() && order[p + 1u] == b + 1u)
        ) {
            ft = raw[b + 1u].entry_lbl;
        }
        if (!out.push_back({raw[b].start, eff_end, ft, raw[b].is_cold})) return;
    }
}

struct CfgBlock {
    uint32_t start = 0, end = 0, succ0 = INVALID_BB, succ1 = INVALID_BB;
    uint8_t  loop_depth = 0;
    bool     is_cold    = false;
};
static_assert(std::is_trivially_copyable_v<CfgBlock> && std::is_trivially_destructible_v<CfgBlock>);

struct PrebuiltCfg {
    std::span<const CfgBlock> bbs{};
    std::span<const uint32_t> all_calls{};
    uint32_t                  max_out_stack_args = 0u;
};

struct OccNode {
    uint32_t start, end;
    int32_t  next;
};
static_assert(std::is_trivially_copyable_v<OccNode> && std::is_trivially_destructible_v<OccNode>);

[[nodiscard]] CallSaveMasks compute_abi_saved_masks(
    const MachProgram&     prog,
    const RuntimeArchSpec& spec,
    CompileOptions         opts,
    const MachInst&        call_ins
) noexcept {
    if (!(opts.allow_pmost_abi && call_ins.is_pmost_call != 0u))
        return {spec.callee_saved_gpr_mask, spec.callee_saved_fpr_mask};
    uint32_t arg_mask = 0u;
    uint8_t  gi       = 0u;
    for (uint16_t av : prog.call_args_of(call_ins))
        if (prog.vreg_bank(av) != VRegBank::Fpr64 && gi < spec.num_arg_gprs)
            arg_mask |= (1u << spec.arg_gprs[gi++]);
    return {spec.pmost_saved_gpr_mask & ~arg_mask, 0u};
}

[[nodiscard]] bool build_mach_cfg(
    const MachProgram&     prog,
    const RuntimeArchSpec& spec,
    arena_vec<CfgBlock>&   bbs,
    arena_vec<uint32_t>&   label_to_bb,
    arena_vec<uint32_t>*   all_calls,
    PrebuiltCfg&           out
) noexcept {
    const uint32_t ninst = uint32_t(prog.insts.size());
    out                  = {};
    if (!label_to_bb.resize(prog.num_labels, INVALID_BB)) return false;

    uint32_t bb_start = 0u;
    for (uint32_t i = 0u; i < ninst; ++i) {
        const auto& ins = prog.insts[i];
        if (i > bb_start && ins.op == MachOp::Label && prog.insts[i - 1u].op != MachOp::Label) {
            if (!bbs.push_back(CfgBlock{bb_start, i, INVALID_BB, INVALID_BB, 0, false}))
                return false;
            bb_start = i;
        }
        if (all_calls != nullptr && is_returning_call(ins.op) && !all_calls->push_back(i))
            return false;
        if (is_call_with_args(ins.op) && is_returning_call(ins.op)) {
            uint32_t cg = 0u, cf = 0u;
            for (uint16_t av : prog.call_args_of(ins))
                (prog.vreg_bank(av) == VRegBank::Fpr64) ? ++cf : ++cg;
            const uint32_t st_args = (cg > spec.num_arg_gprs ? cg - spec.num_arg_gprs : 0u)
                                     + (cf > spec.num_arg_fprs ? cf - spec.num_arg_fprs : 0u);
            out.max_out_stack_args = std::max(out.max_out_stack_args, st_args);
        }
        if (is_branch_op(ins.op) || is_uncond_term(ins.op)) {
            if (!bbs.push_back(CfgBlock{bb_start, i + 1u, INVALID_BB, INVALID_BB, 0, false}))
                return false;
            bb_start = i + 1u;
        }
    }
    if (bb_start < ninst
        && !bbs.push_back(CfgBlock{bb_start, ninst, INVALID_BB, INVALID_BB, 0, false}))
        return false;

    const uint32_t nb = uint32_t(bbs.size());
    for (uint32_t b = 0u; b < nb; ++b) {
        for (uint32_t k = bbs[b].start; k < bbs[b].end; ++k) {
            const auto& ins = prog.insts[k];
            if (ins.op == MachOp::Label && ins.target_label < prog.num_labels)
                label_to_bb[ins.target_label] = b;
            if (b > 0u && inst_marks_cold(ins)) bbs[b].is_cold = true;
        }
    }
    bool has_backedge = false;
    for (uint32_t b = 0u; b < nb; ++b) {
        auto&       bb   = bbs[b];
        const auto& last = prog.insts[bb.end - 1u];
        if (!is_uncond_term(last.op) && b + 1u < nb) bb.succ0 = b + 1u;
        if (is_branch_op(last.op) && last.target_label < prog.num_labels) {
            const uint32_t tb = label_to_bb[last.target_label];
            if (tb != INVALID_BB) {
                if (bb.succ0 == INVALID_BB)
                    bb.succ0 = tb;
                else if (bb.succ0 != tb)
                    bb.succ1 = tb;
            }
        }
        has_backedge = has_backedge || bb.succ0 <= b || bb.succ1 <= b;
    }

    if (all_calls != nullptr && has_backedge) {
        compile_arena&      arena = prog.arena();
        arena_vec<uint32_t> pred_off(arena), pred_edges(arena), work(arena);
        arena_vec<uint8_t>  in_loop(arena);
        if (!pred_off.resize_zeroed(nb + 1u) || !in_loop.resize_zeroed(nb) || !work.reserve(nb))
            return false;
        for (uint32_t b = 0u; b < nb; ++b)
            for (uint32_t s : {bbs[b].succ0, bbs[b].succ1})
                if (s != INVALID_BB) ++pred_off[s];
        uint32_t acc = 0u;
        for (uint32_t b = 0u; b <= nb; ++b) {
            const uint32_t deg = pred_off[b];
            pred_off[b]        = acc;
            acc += deg;
        }
        if (!pred_edges.resize_uninit(acc)) return false;
        for (uint32_t b = 0u; b < nb; ++b)
            for (uint32_t s : {bbs[b].succ0, bbs[b].succ1})
                if (s != INVALID_BB) pred_edges[pred_off[s]++] = b;
        for (uint32_t b = nb; b > 0u; --b) pred_off[b] = pred_off[b - 1u];
        pred_off[0] = 0u;

        for (uint32_t b = 0u; b < nb; ++b) {
            for (uint32_t s : {bbs[b].succ0, bbs[b].succ1}) {
                if (s > b) continue;
                std::memset(in_loop.data(), 0, nb);
                work.clear();
                in_loop[s] = 1u;
                if (!in_loop[b]) {
                    in_loop[b] = 1u;
                    (void)work.push_back(b);
                }
                while (!work.empty()) {
                    const uint32_t u = work[work.size() - 1u];
                    work.pop_back();
                    for (uint32_t e = pred_off[u]; e < pred_off[u + 1u]; ++e) {
                        const uint32_t p = pred_edges[e];
                        if (p >= s && p <= b && !in_loop[p]) {
                            in_loop[p] = 1u;
                            (void)work.push_back(p);
                        }
                    }
                }
                for (uint32_t k = s; k <= b; ++k)
                    if (in_loop[k] && bbs[k].loop_depth < 4u) ++bbs[k].loop_depth;
            }
        }
    }
    out.bbs = bbs.span();
    if (all_calls != nullptr) out.all_calls = all_calls->span();
    return true;
}

}   // namespace

bool verify_mach_program(
    const MachProgram& prog, TargetArch arch, CompileOptions opts, const char*& err
) noexcept {
    compile_arena& arena = prog.arena();
    auto           fail  = [&](const char* msg) noexcept {
        err = msg;
        return false;
    };
    auto failf = [&](const char* fb, const char* fmt, auto a0, auto... rest) noexcept {
        err = fmt_verify_err(arena, fb, fmt, a0, rest...);
        return false;
    };
    if (prog.oom()) return fail("COMPILE_ARENA_OOM");
    if ((opts.simd_mode == SimdMode::Neon128 && arch != TargetArch::ARM64)
        || ((opts.simd_mode == SimdMode::Sse2_128 || opts.simd_mode == SimdMode::Avx2_256)
            && arch != TargetArch::X86_64))
        return fail("VERIFY_SIMD_MODE_ARCH_MISMATCH");
    if (prog.vreg_banks.size() != prog.num_vregs) return fail("VERIFY_VREG_TABLE_MISMATCH");
    if (prog.insts.empty()) return fail("VERIFY_EMPTY_PROGRAM");
    if (prog.num_params > prog.num_vregs || prog.num_params > kMaxCallArgs)
        return fail("VERIFY_PARAMS_OOB");
    if (prog.tls_vreg != kInvalidVReg
        && (!prog.needs_tls || prog.tls_vreg >= prog.num_vregs
            || prog.vreg_bank(prog.tls_vreg) != VRegBank::Gpr64))
        return fail("VERIFY_TLS_VREG_INVALID");

    arena_vec<uint8_t> label_defined(arena);
    if (!label_defined.resize_zeroed(prog.num_labels)) return fail("COMPILE_ARENA_OOM");

    auto chk_v = [&](uint16_t v, OpBank want, uint32_t idx) noexcept -> bool {
        if (v == kInvalidVReg) return true;
        if (v >= prog.num_vregs) return failf("VERIFY_VREG_OOB", "VERIFY_VREG_OOB_AT_%u", idx);
        return bank_matches(prog.vreg_bank(v), want)
               || failf("VERIFY_BANK_MISMATCH", "VERIFY_BANK_MISMATCH_V%u_AT_%u", v, idx);
    };

    for (uint32_t i = 0; i < prog.insts.size(); ++i) {
        const auto& ins = prog.insts[i];
        if (static_cast<size_t>(ins.op) >= K_MACH_OP_COUNT)
            return failf("VERIFY_OP_OOB", "VERIFY_OP_OOB_AT_%u", i);
        const auto& desc = K_MACH_OP_TABLE[static_cast<uint8_t>(ins.op)];
        if (ins.op == MachOp::Label) {
            if (ins.target_label >= prog.num_labels) return fail("VERIFY_LABEL_DEF_OOB");
            label_defined[ins.target_label] = 1u;
            continue;
        }
        if (is_branch_op(ins.op) && ins.target_label >= prog.num_labels)
            return failf("VERIFY_BRANCH_TARGET_OOB", "VERIFY_BRANCH_TARGET_OOB_AT_%u", i);
        if ((desc.flags & mach_op_flags::CONST_POOL) != 0u
            && ins.const_idx >= prog.const_pool.size())
            return failf("VERIFY_CONST_IDX_OOB", "VERIFY_CONST_IDX_OOB_AT_%u", i);
        if (ins.op == MachOp::StackSlotAddr) {
            const uint32_t cap   = prog.scratch_bytes();
            const int32_t  r_off = prog.resolve_slot_offset(ins.imm32);
            if (r_off < 0 || static_cast<uint32_t>(r_off) + 8u > cap)
                return failf(
                    "VERIFY_STACK_SLOT_OOB", "VERIFY_STACK_SLOT_OOB_%d_CAP_%u", ins.imm32, cap
                );
        }
        if (ins.op == MachOp::ShiftImmI64
            && (ins.aux > uint8_t(ShiftKind::Sar) || ins.imm32 < 0 || ins.imm32 > 63))
            return failf("VERIFY_SHIFT_IMM_OOB", "VERIFY_SHIFT_IMM_OOB_AT_%u", i);
        if ((ins.op == MachOp::CmpF64 || ins.op == MachOp::BranchCmpF64)
            && uint8_t(ins.cond) > uint8_t(CondCode::Ge))
            return failf("VERIFY_F64_UNSIGNED_COND", "VERIFY_F64_UNSIGNED_COND_AT_%u", i);
        if ((ins.op == MachOp::CmpI64 || ins.op == MachOp::BranchCmpI64
             || ins.op == MachOp::BranchCmpImmI64)
            && uint8_t(ins.cond) > uint8_t(CondCode::Uge))
            return failf("VERIFY_I64_COND_OOB", "VERIFY_I64_COND_OOB_AT_%u", i);
        if (ins.op == MachOp::CallBundleEntry) {
            if (ins.aux > static_cast<uint8_t>(RetKind::F64)
                || ins.target_label >= kMaxBundleEntries)
                return failf("VERIFY_BUNDLE_CALL_INVALID", "VERIFY_BUNDLE_CALL_INVALID_AT_%u", i);
            if (static_cast<RetKind>(ins.aux) == RetKind::Void && ins.dst != kInvalidVReg)
                return failf("VERIFY_VOID_CALL_DST", "VERIFY_VOID_CALL_DST_AT_%u", i);
        }
        if (ins.op == MachOp::DeoptSpill) {
            const size_t req_words
                = (sizeof(deopt_meta_header) + prog.deopt_plans.size() * sizeof(deopt_meta_site)
                   + prog.deopt_bindings.size() * sizeof(deopt_meta_binding))
                  / sizeof(uint64_t);
            if (ins.imm32 < 0 || static_cast<size_t>(ins.imm32) >= prog.deopt_plans.size()
                || prog.deopt_spill_fn_addr == 0ULL || prog.deopt_meta_cp_start == 0xFFFFu
                || prog.deopt_meta_cp_words < req_words
                || static_cast<size_t>(prog.deopt_meta_cp_start) + prog.deopt_meta_cp_words
                       > prog.const_pool.size()) {
                return failf("VERIFY_DEOPT_PLAN_INVALID", "VERIFY_DEOPT_PLAN_INVALID_AT_%u", i);
            }
            for (const auto& sp : prog.deopt_specs_of(ins)) {
                if (sp.vreg >= prog.num_vregs) {
                    return failf("VERIFY_DEOPT_VREG_OOB", "VERIFY_DEOPT_VREG_OOB_AT_%u", i);
                }
            }
        }
        if (!chk_v(ins.dst, mach_op_dst_bank(ins), i) || !chk_v(ins.lhs, desc.lhs_bank, i)
            || !chk_v(ins.rhs, desc.rhs_bank, i) || !chk_v(read_aux_vreg(ins), desc.aux_bank, i))
            return false;
        if (ins.is_pmost_call != 0u && ins.op != MachOp::CallConstPtrI64)
            return failf("VERIFY_PMOST_CALL_OP", "VERIFY_PMOST_CALL_OP_AT_%u", i);
        if (is_call_with_args(ins.op)) {
            const size_t end_off = static_cast<size_t>(ins.call_arg_off) + ins.num_call_args;
            if (ins.num_call_args > kMaxCallArgs || end_off > prog.call_arg_pool.size())
                return fail("VERIFY_CALL_ARITY_OOB");
            if (ins.is_pmost_call != 0u && ins.num_call_args > get_arch_spec(arch).num_arg_gprs)
                return failf("VERIFY_PMOST_ARITY_OOB", "VERIFY_PMOST_ARITY_OOB_AT_%u", i);
            for (uint16_t av : prog.call_args_of(ins)) {
                if (av == kInvalidVReg || av >= prog.num_vregs)
                    return failf("VERIFY_CALL_ARG_OOB", "VERIFY_CALL_ARG_OOB_AT_%u", i);
                if (ins.is_pmost_call != 0u && prog.vreg_bank(av) != VRegBank::Gpr64)
                    return failf("VERIFY_PMOST_FPR_ARG", "VERIFY_PMOST_FPR_ARG_AT_%u", i);
            }
        }
    }

    for (const auto& ins : prog.insts)
        if (is_branch_op(ins.op) && !label_defined[ins.target_label])
            return failf("VERIFY_UNBOUND_LABEL", "VERIFY_UNBOUND_LABEL_L%u", ins.target_label);
    return is_uncond_term(prog.insts[prog.insts.size() - 1u].op)
           || fail("VERIFY_MISSING_FINAL_TERM");
}

void allocate_registers_with_cfg(
    const MachProgram&     prog,
    const RuntimeArchSpec& spec,
    CompileOptions         opts,
    const PrebuiltCfg&     pre,
    AllocPlan&             plan
) noexcept {
    compile_arena& arena = prog.arena();
    const uint16_t nv    = prog.num_vregs;
    const uint32_t ninst = uint32_t(prog.insts.size());
    if (!plan.vregs.resize_uninit(nv) || !plan.remat_def.resize(nv, K_NO_REMAT)
        || !plan.call_saves.resize_zeroed(ninst))
        return;
    build_hot_cold_layout(prog, plan.layout);
    if (arena.oom()) return;

    for (uint16_t v = 0; v < nv; ++v) {
        const VRegBank bank = prog.vreg_bank(v);
        plan.vregs[v]       = {v, bank, bank == VRegBank::Fpr64, false, 0xFF, 0, ninst, 0};
    }
    if (ninst == 0) return;
    plan.max_out_stack_args = pre.max_out_stack_args;
    if (nv == 0) return;

    const size_t   words     = (size_t(nv) + 63u) / 64u;
    const auto     bbs       = pre.bbs;
    const auto     all_calls = pre.all_calls;
    const uint32_t nb        = uint32_t(bbs.size());

    if (size_t(nb) > (std::numeric_limits<size_t>::max() - 1u - all_calls.size()) / 3u
        || (3u * size_t(nb) + 1u + all_calls.size()) > std::numeric_limits<size_t>::max() / words) {
        arena.mark_oom();
        return;
    }
    const size_t total_w = (3u * size_t(nb) + 1u + all_calls.size()) * words;
    uint64_t     live_inline[256]{};
    uint64_t*    slab = live_inline;
    if (total_w > 256u) {
        auto buf = arena.alloc_array<uint64_t>(total_w);
        if (buf.empty()) return;
        std::memset(buf.data(), 0, buf.size_bytes());
        slab = buf.data();
    }
    const size_t    bb_grid   = size_t(nb) * words;
    uint64_t* const bb_use    = slab;
    uint64_t* const bb_kill   = bb_use + bb_grid;
    uint64_t* const bb_in     = bb_kill + bb_grid;
    uint64_t* const cur_live  = bb_in + bb_grid;
    uint64_t* const call_live = cur_live + words;

    for (uint32_t b = 0; b < nb; ++b) {
        uint64_t* use_r  = &bb_use[size_t(b) * words];
        uint64_t* kill_r = &bb_kill[size_t(b) * words];
        for (uint32_t i = bbs[b].end; i-- > bbs[b].start;) {
            const auto& ins = prog.insts[i];
            if (ins.dst != kInvalidVReg) {
                bit_clr(use_r, ins.dst, nv);
                bit_set(kill_r, ins.dst, nv);
            }
            for_each_use(prog, ins, [&](uint16_t u) { bit_set(use_r, u, nv); });
        }
        std::memcpy(&bb_in[size_t(b) * words], use_r, words * sizeof(uint64_t));
    }

    auto fill_bb_out = [&](uint32_t b, uint64_t* dst_r) noexcept {
        std::memset(dst_r, 0, words * sizeof(uint64_t));
        for (uint32_t s : {bbs[b].succ0, bbs[b].succ1}) {
            if (s == INVALID_BB) continue;
            const uint64_t* sr = &bb_in[size_t(s) * words];
            for (size_t w = 0; w < words; ++w) dst_r[w] |= sr[w];
        }
    };

    for (bool chg = (nb > 1u); chg;) {
        chg = false;
        for (uint32_t b = nb; b-- > 0;) {
            uint64_t*       in_r   = &bb_in[size_t(b) * words];
            const uint64_t* use_r  = &bb_use[size_t(b) * words];
            const uint64_t* kill_r = &bb_kill[size_t(b) * words];
            fill_bb_out(b, cur_live);
            for (size_t w = 0; w < words; ++w) {
                const uint64_t ni = use_r[w] | (cur_live[w] & ~kill_r[w]);
                if (ni != in_r[w]) {
                    in_r[w] = ni;
                    chg     = true;
                }
            }
        }
    }

    struct VRegMeta {
        uint32_t ev_start = 0, ev_end = 0, weight = 0;
        uint32_t hot_xcalls = 0, hot_pmost = 0, pmost_clob_gpr = 0, forb_gpr = 0;
        uint32_t def_count = 0, single_def = K_NO_REMAT, remat_cand = K_NO_REMAT;
        uint16_t coal_src = kInvalidVReg, coal_peer = kInvalidVReg;
        int8_t   pref_reg = -1;
    };
    arena_vec<VRegMeta> m(arena);
    arena_vec<uint16_t> order(arena);
    const VRegMeta      init_m{
        .ev_start = ninst * 2u + 2u,
        .forb_gpr = prog.needs_tls ? (1u << spec.tls_gpr) : 0u,
    };
    if (!m.resize(nv, init_m) || !order.reserve(nv)) return;

    auto touch_ev = [&](uint16_t v, uint32_t idx, uint32_t ev) noexcept {
        if (v < nv) {
            plan.vregs[v].live_start = std::min(plan.vregs[v].live_start, idx);
            plan.vregs[v].live_end   = std::max(plan.vregs[v].live_end, idx);
            m[v].ev_start            = std::min(m[v].ev_start, ev);
            m[v].ev_end              = std::max(m[v].ev_end, ev);
        }
    };
    auto add_weight = [&](uint16_t v, uint32_t w) noexcept {
        if (v < nv && w > 0u) {
            constexpr uint32_t MAX_W = std::numeric_limits<uint32_t>::max() / 2u;
            m[v].weight              = (m[v].weight > MAX_W - w) ? MAX_W : (m[v].weight + w);
        }
    };

    for (uint8_t p = 0; p < prog.num_params && p < nv; ++p) {
        ++m[p].def_count;
        add_weight(p, 1u);
        if (bit_test(&bb_in[0], p, nv)) touch_ev(p, 0u, 0u);
    }

    uint32_t call_base = 0u;
    for (uint32_t b = 0; b < nb; ++b) {
        const auto& bb       = bbs[b];
        uint32_t    call_end = call_base;
        while (call_end < all_calls.size() && all_calls[call_end] < bb.end) ++call_end;
        uint32_t call_cur   = call_end;
        call_base           = call_end;
        const uint32_t w_bb = bb.is_cold ? 0u : LOOP_WEIGHT_TABLE[bb.loop_depth];
        fill_bb_out(b, cur_live);

        for_each_live_vreg(&bb_in[size_t(b) * words], words, nv, kInvalidVReg, [&](uint16_t v) {
            touch_ev(v, bb.start, bb.start * 2u);
        });
        for_each_live_vreg(cur_live, words, nv, kInvalidVReg, [&](uint16_t v) {
            touch_ev(v, bb.end - 1u, (bb.end - 1u) * 2u + 1u);
        });
        for (uint32_t i = bb.end; i-- > bb.start;) {
            const auto& ins = prog.insts[i];
            if (is_returning_call(ins.op)) {
                uint64_t* cl_row = &call_live[static_cast<size_t>(--call_cur) * words];
                std::memcpy(cl_row, cur_live, words * sizeof(uint64_t));
                bit_clr(cl_row, ins.dst, nv);
                if (!((ins.is_cold_call != 0) || bb.is_cold)) {
                    if (!(opts.allow_pmost_abi && (ins.is_pmost_call != 0u))) {
                        for_each_live_vreg(cl_row, words, nv, kInvalidVReg, [&](uint16_t v) {
                            ++m[v].hot_xcalls;
                        });
                    } else {
                        const uint32_t clob_gpr
                            = ~compute_abi_saved_masks(prog, spec, opts, ins).gpr;
                        for_each_live_vreg(cl_row, words, nv, kInvalidVReg, [&](uint16_t v) {
                            if (prog.vreg_bank(v) == VRegBank::Gpr64) {
                                ++m[v].hot_pmost;
                                m[v].pmost_clob_gpr |= clob_gpr;
                            }
                        });
                    }
                }
            }

            if (spec.arch == TargetArch::X86_64
                && (ins.op == MachOp::ShlI64 || ins.op == MachOp::SarI64)) {
                if (ins.rhs < nv && m[ins.rhs].pref_reg < 0) m[ins.rhs].pref_reg = 1;
                if (ins.dst < nv) m[ins.dst].forb_gpr |= (1u << 1);
                if (ins.lhs < nv && ins.lhs != ins.rhs) m[ins.lhs].forb_gpr |= (1u << 1);
                for_each_live_vreg(cur_live, words, nv, ins.dst, [&](uint16_t v) {
                    m[v].forb_gpr |= (1u << 1);
                });
            }

            if (ins.dst < nv && m[ins.dst].coal_src == kInvalidVReg) {
                const bool x64_two   = (spec.arch == TargetArch::X86_64) && is_two_addr_op(ins.op);
                const bool copy_like = (ins.op == MachOp::MovReg || ins.op == MachOp::MovF64);
                const bool three_or_comm
                    = (spec.arch == TargetArch::ARM64) || is_commutative_op(ins.op);
                auto dead_same_bank = [&](uint16_t cand) noexcept -> bool {
                    return cand < nv && cand != ins.dst && cand != prog.tls_vreg
                           && prog.vreg_bank(cand) == prog.vreg_bank(ins.dst)
                           && !bit_test(cur_live, cand, nv);
                };
                uint16_t csrc = kInvalidVReg;
                if ((x64_two || copy_like || three_or_comm) && dead_same_bank(ins.lhs))
                    csrc = ins.lhs;
                else if (three_or_comm && dead_same_bank(ins.rhs))
                    csrc = ins.rhs;
                if (csrc != kInvalidVReg) {
                    m[ins.dst].coal_src = csrc;
                    if (m[csrc].coal_peer == kInvalidVReg) m[csrc].coal_peer = ins.dst;
                }
            }

            if (ins.dst < nv) {
                touch_ev(ins.dst, i, i * 2u + 1u);
                add_weight(ins.dst, w_bb);
                ++m[ins.dst].def_count;
                m[ins.dst].single_def = i;
                bit_clr(cur_live, ins.dst, nv);
            }
            for_each_use(prog, ins, [&](uint16_t u) {
                touch_ev(u, i, i * 2u);
                add_weight(u, w_bb);
                bit_set(cur_live, u, nv);
            });

            if (ins.op == MachOp::RetI64 && ins.lhs < nv && m[ins.lhs].pref_reg < 0)
                m[ins.lhs].pref_reg = static_cast<int8_t>(spec.ret0_gpr);
            if (ins.op == MachOp::RetF64 && ins.lhs < nv && m[ins.lhs].pref_reg < 0)
                m[ins.lhs].pref_reg = static_cast<int8_t>(spec.ret0_fpr);
        }
    }

    for (uint8_t p = 0; p < prog.num_params && p < nv; ++p)
        if (plan.vregs[p].live_start <= plan.vregs[p].live_end) touch_ev(p, 0u, 0u);
    for (uint16_t v = 0; v < nv; ++v) {
        const uint16_t src = m[v].coal_src;
        if (src != kInvalidVReg && m[src].ev_end >= m[v].ev_start) {
            if (m[src].coal_peer == v) m[src].coal_peer = kInvalidVReg;
            m[v].coal_src = kInvalidVReg;
        }
    }
    for (uint8_t p = 0, gi = 0, fi = 0; p < prog.num_params && p < nv; ++p) {
        if (prog.vreg_bank(p) == VRegBank::Fpr64) {
            if (fi < spec.num_arg_fprs) m[p].pref_reg = int8_t(spec.arg_fprs[fi]);
            ++fi;
        } else {
            if (gi < spec.num_arg_gprs) m[p].pref_reg = int8_t(spec.arg_gprs[gi]);
            ++gi;
        }
    }
    for (uint16_t v = prog.num_params; v < nv; ++v)
        if (v != prog.tls_vreg && m[v].def_count == 1u && m[v].single_def < ninst
            && is_remat_op(prog.insts[m[v].single_def]))
            m[v].remat_cand = m[v].single_def;

    if (spec.uses_pinned_const_reg && !prog.const_pool.empty())
        plan.used_callee_gpr |= (1u << spec.const_pool_gpr);
    if (prog.needs_tls) {
        plan.used_callee_gpr |= (1u << spec.tls_gpr);
        if (prog.tls_vreg != kInvalidVReg) {
            plan.vregs[prog.tls_vreg].phys_reg = spec.tls_gpr;
            plan.vregs[prog.tls_vreg].spilled  = false;
        }
    }
    for (uint16_t v = 0; v < nv; ++v)
        if (v != prog.tls_vreg && plan.vregs[v].live_start <= plan.vregs[v].live_end
            && !order.push_back(v))
            return;

    auto eff_prio = [&](uint16_t v) noexcept -> uint32_t {
        return (m[v].remat_cand != K_NO_REMAT) ? (m[v].weight / 4u) : m[v].weight;
    };
    std::sort(order.begin(), order.end(), [&](uint16_t a, uint16_t b) {
        const uint32_t pa = eff_prio(a), pb = eff_prio(b);
        if (pa != pb) return pa > pb;
        const bool xa = (m[a].hot_xcalls + m[a].hot_pmost) > 0u;
        const bool xb = (m[b].hot_xcalls + m[b].hot_pmost) > 0u;
        if (xa != xb) return xa > xb;
        return (m[a].ev_start != m[b].ev_start) ? (m[a].ev_start < m[b].ev_start) : (a < b);
    });

    arena_vec<OccNode> occ_nodes(arena);
    if (!occ_nodes.reserve(nv)) return;

    auto allocate_pool = [&](bool           fp_pool,
                             const uint8_t* regs,
                             uint8_t        nregs,
                             uint32_t       cmask,
                             uint32_t&      used_c) noexcept {
        const uint32_t pool_mask = reg_list_mask(regs, nregs);
        const VRegBank want_bank = fp_pool ? VRegBank::Fpr64 : VRegBank::Gpr64;
        int32_t        occ_head[32];
        std::fill_n(occ_head, 32, -1);
        occ_nodes.clear();

        auto can_use = [&](uint8_t r, uint32_t s, uint32_t e, uint32_t forb) noexcept -> bool {
            if (!((pool_mask >> r) & 1u) || ((forb >> r) & 1u)) return false;
            for (int32_t cur = occ_head[r]; cur >= 0;
                 cur         = occ_nodes[static_cast<size_t>(cur)].next) {
                const auto& iv = occ_nodes[static_cast<size_t>(cur)];
                if (!(iv.end < s || e < iv.start)) return false;
            }
            return true;
        };
        auto commit_reg = [&](uint16_t v, uint8_t ch) noexcept -> bool {
            plan.vregs[v].phys_reg = ch;
            plan.vregs[v].spilled  = false;
            const auto nid         = static_cast<int32_t>(occ_nodes.size());
            if (!occ_nodes.push_back(OccNode{m[v].ev_start, m[v].ev_end, occ_head[ch]}))
                return false;
            occ_head[ch] = nid;
            if ((cmask >> ch) & 1u) used_c |= (1u << ch);
            return true;
        };
        auto pick_reg = [&](uint32_t mask, uint32_t s, uint32_t e, uint32_t forb) noexcept -> int {
            if ((mask & pool_mask) == 0u) return -1;
            for (uint8_t k = 0; k < nregs; ++k)
                if (((mask >> regs[k]) & 1u) && can_use(regs[k], s, e, forb)) return regs[k];
            return -1;
        };

        bool any_non_remat_spilled = false;
        for (uint16_t v : order) {
            auto& vi = plan.vregs[v];
            if (vi.bank != want_bank) continue;
            const auto&    mv = m[v];
            const uint32_t hc = mv.hot_xcalls, hp = fp_pool ? 0u : mv.hot_pmost;
            const uint32_t pmost_clob        = fp_pool ? ~0u : mv.pmost_clob_gpr;
            const uint32_t pmost_safe_caller = ~cmask & ~pmost_clob;
            const uint32_t forb              = fp_pool ? 0u : mv.forb_gpr;
            int            ch = -1, hint = -1;
            for (uint16_t peer : {mv.coal_src, mv.coal_peer})
                if (hint < 0 && peer != kInvalidVReg && !plan.vregs[peer].spilled
                    && plan.vregs[peer].phys_reg != 0xFF)
                    hint = plan.vregs[peer].phys_reg;
            if (hint < 0 && mv.pref_reg >= 0) hint = mv.pref_reg;
            if (hint >= 0) {
                const bool hint_callee = ((cmask >> hint) & 1u) != 0u;
                const bool ok_for_calls
                    = (hc > 0u) ? (hint_callee || cmask == 0u) :
                      (hp > 0u) ? (!hint_callee && (((pmost_safe_caller >> hint) & 1u) != 0u)) :
                                  !hint_callee;
                if (ok_for_calls && can_use(uint8_t(hint), mv.ev_start, mv.ev_end, forb)) ch = hint;
            }
            if (ch < 0 && hc > 0u) ch = pick_reg(cmask, mv.ev_start, mv.ev_end, forb);
            if (ch < 0 && hc == 0u && hp > 0u) {
                ch = pick_reg(pmost_safe_caller, mv.ev_start, mv.ev_end, forb);
                if (ch < 0) ch = pick_reg(cmask & ~pmost_clob, mv.ev_start, mv.ev_end, forb);
            }
            if (ch < 0 && (hc == 0u || mv.weight > hc * 2u))
                ch = pick_reg(~cmask, mv.ev_start, mv.ev_end, forb);
            if (ch < 0) ch = pick_reg(cmask, mv.ev_start, mv.ev_end, forb);

            if (ch >= 0) {
                if (!commit_reg(v, uint8_t(ch))) return;
            } else {
                vi.spilled = true;
                if (mv.remat_cand != K_NO_REMAT) {
                    plan.remat_def[v] = mv.remat_cand;
                    vi.spill_offset   = -1;
                } else {
                    any_non_remat_spilled = true;
                }
            }
        }
        if (!any_non_remat_spilled) return;
        for (uint16_t v : order) {
            auto& vi = plan.vregs[v];
            if (vi.bank != want_bank || !vi.spilled || plan.is_remat(v)) continue;
            const auto&    mv   = m[v];
            const uint32_t forb = fp_pool ? 0u : mv.forb_gpr;
            int            ch   = pick_reg(used_c, mv.ev_start, mv.ev_end, forb);
            if (ch < 0 && (mv.hot_xcalls == 0u || mv.weight > mv.hot_xcalls * 2u))
                ch = pick_reg(~cmask, mv.ev_start, mv.ev_end, forb);
            if (ch >= 0 && !commit_reg(v, uint8_t(ch))) return;
        }
    };

    allocate_pool(
        false,
        spec.alloc_gprs.data(),
        spec.num_alloc_gprs,
        spec.callee_saved_gpr_mask,
        plan.used_callee_gpr
    );
    if (arena.oom()) return;
    allocate_pool(
        true,
        spec.alloc_fprs.data(),
        spec.num_alloc_fprs,
        spec.callee_saved_fpr_mask,
        plan.used_callee_fpr
    );
    if (arena.oom()) return;

    for (uint16_t v = 0; v < nv; ++v)
        if (plan.vregs[v].spilled && !plan.is_remat(v))
            plan.vregs[v].spill_offset = static_cast<int32_t>((plan.num_spill_slots++) * 8u);

    for (uint32_t ci = 0; ci < all_calls.size(); ++ci) {
        const uint32_t      cp     = all_calls[ci];
        const CallSaveMasks abi_sv = compute_abi_saved_masks(prog, spec, opts, prog.insts[cp]);
        const uint64_t*     cl_row = &call_live[size_t(ci) * words];
        uint32_t            gm = 0, fm = 0;
        for (const auto& vi : plan.vregs) {
            if (vi.spilled || vi.phys_reg == 0xFF || !bit_test(cl_row, vi.vreg, nv)) continue;
            if (vi.bank == VRegBank::Gpr64 && !((abi_sv.gpr >> vi.phys_reg) & 1u))
                gm |= (1u << vi.phys_reg);
            else if (vi.bank == VRegBank::Fpr64 && !((abi_sv.fpr64 >> vi.phys_reg) & 1u))
                fm |= (1u << vi.phys_reg);
        }
        plan.call_saves[cp] = {gm, fm};
        plan.max_call_save_slots
            = std::max(plan.max_call_save_slots, uint32_t(std::popcount(gm) + std::popcount(fm)));
    }
}

void allocate_registers(
    const MachProgram& prog, const RuntimeArchSpec& spec, CompileOptions opts, AllocPlan& plan
) noexcept {
    compile_arena&      arena = prog.arena();
    arena_vec<CfgBlock> bbs(arena);
    arena_vec<uint32_t> label_to_bb(arena), all_calls(arena);
    PrebuiltCfg         pre{};
    if (prog.insts.empty() || build_mach_cfg(prog, spec, bbs, label_to_bb, &all_calls, pre))
        allocate_registers_with_cfg(prog, spec, opts, pre, plan);
}

[[nodiscard]] bool validate_allocated_with_cfg(
    const MachProgram&     prog,
    const RuntimeArchSpec& spec,
    CompileOptions         opts,
    const AllocPlan&       plan,
    const PrebuiltCfg*     pre_cfg,
    const char*&           err
) noexcept {
    compile_arena& arena = prog.arena();
    auto           fail  = [&](const char* msg) noexcept {
        err = msg;
        return false;
    };
    auto failf = [&](const char* fb, const char* fmt, auto a0, auto... rest) noexcept {
        err = fmt_verify_err(arena, fb, fmt, a0, rest...);
        return false;
    };
    if (prog.oom() || arena.oom()) return fail("COMPILE_ARENA_OOM");
    const uint16_t nv    = prog.num_vregs;
    const uint32_t ninst = uint32_t(prog.insts.size());
    if (plan.vregs.size() != nv || plan.remat_def.size() != nv || plan.call_saves.size() != ninst
        || (ninst > 0u && plan.layout.empty()))
        return fail("REGALLOC_PLAN_SIZE_MISMATCH");

    const uint32_t alloc_gpr_mask = reg_list_mask(spec.alloc_gprs.data(), spec.num_alloc_gprs);
    const uint32_t alloc_fpr_mask = reg_list_mask(spec.alloc_fprs.data(), spec.num_alloc_fprs);
    if (prog.needs_tls && prog.tls_vreg != kInvalidVReg && prog.tls_vreg >= nv)
        return fail("REGALLOC_TLS_PIN_VIOLATION");
    uint32_t req_callee_gpr = (prog.needs_tls ? (1u << spec.tls_gpr) : 0u)
                              | ((spec.uses_pinned_const_reg && !prog.const_pool.empty()) ?
                                     (1u << spec.const_pool_gpr) :
                                     0u);
    uint32_t req_callee_fpr = 0u;

    for (uint16_t v = 0u; v < nv; ++v) {
        const auto& vi = plan.vregs[v];
        if (vi.vreg != v || vi.bank != prog.vreg_bank(v))
            return fail("REGALLOC_VREG_META_MISMATCH");
        if (prog.needs_tls && v == prog.tls_vreg) {
            if (vi.bank != VRegBank::Gpr64 || vi.spilled || plan.is_remat(v)
                || vi.phys_reg != spec.tls_gpr)
                return fail("REGALLOC_TLS_PIN_VIOLATION");
            continue;
        }
        if (vi.live_start > vi.live_end) {
            if (vi.spilled || plan.is_remat(v) || vi.phys_reg != 0xFFu)
                return fail("REGALLOC_DEAD_VREG_ASSIGNED");
            continue;
        }
        if (plan.is_remat(v)) {
            const uint32_t di = plan.remat_def[v];
            if (v < prog.num_params || !vi.spilled || di >= ninst || !is_remat_op(prog.insts[di])
                || prog.insts[di].dst != v)
                return fail("REGALLOC_REMAT_INVALID");
            continue;
        }
        if (vi.spilled) {
            if (vi.spill_offset < 0 || (vi.spill_offset & 7) != 0
                || static_cast<uint32_t>(vi.spill_offset >> 3) >= plan.num_spill_slots)
                return fail("REGALLOC_SPILL_OFFSET_OOB");
            continue;
        }
        if (vi.phys_reg == 0xFFu) continue;
        if (vi.phys_reg >= 32u) return fail("REGALLOC_PHYS_REG_OOB");
        if (vi.bank == VRegBank::Gpr64) {
            if (((alloc_gpr_mask >> vi.phys_reg) & 1u) == 0u
                || (prog.needs_tls && vi.phys_reg == spec.tls_gpr))
                return fail("REGALLOC_ILLEGAL_GPR");
            req_callee_gpr |= spec.callee_saved_gpr_mask & (1u << vi.phys_reg);
        } else {
            if (((alloc_fpr_mask >> vi.phys_reg) & 1u) == 0u) return fail("REGALLOC_ILLEGAL_FPR");
            req_callee_fpr |= spec.callee_saved_fpr_mask & (1u << vi.phys_reg);
        }
    }
    if ((plan.used_callee_gpr & req_callee_gpr) != req_callee_gpr
        || (plan.used_callee_fpr & req_callee_fpr) != req_callee_fpr)
        return fail("REGALLOC_CALLEE_SAVE_MISSING");
    if (ninst == 0u) return true;

    const size_t cwords = (size_t(ninst) + 63u) / 64u;
    uint64_t     cov_stk[16]{};
    uint64_t*    cov = cov_stk;
    if (cwords > 16u) {
        auto buf = arena.alloc_array<uint64_t>(cwords);
        if (buf.empty()) return fail("COMPILE_ARENA_OOM");
        std::memset(buf.data(), 0, buf.size_bytes());
        cov = buf.data();
    }
    if (plan.layout[0].start != 0u || plan.layout[0].is_cold)
        return fail("REGALLOC_LAYOUT_INVALID");
    bool seen_cold = false;
    for (size_t p = 0u; p < plan.layout.size(); ++p) {
        const auto& blk = plan.layout[p];
        if ((seen_cold && !blk.is_cold) || blk.start > blk.end || blk.end > ninst
            || (blk.fallthrough_lbl != 0xFFFFu && blk.fallthrough_lbl >= prog.num_labels))
            return fail("REGALLOC_LAYOUT_INVALID");
        seen_cold      = blk.is_cold;
        bool seen_body = false;
        for (uint32_t k = blk.start; k < blk.end; ++k) {
            const uint64_t bit = 1ULL << (k & 63u);
            if ((cov[k >> 6u] & bit) != 0ULL || (prog.insts[k].op == MachOp::Label && seen_body))
                return fail("REGALLOC_LAYOUT_INVALID");
            cov[k >> 6u] |= bit;
            seen_body = seen_body || (prog.insts[k].op != MachOp::Label);
        }
        bool elided_jmp = false;
        if (blk.end < ninst && prog.insts[blk.end].op == MachOp::Jump && p + 1u < plan.layout.size()
            && block_heads_label(
                prog,
                plan.layout[p + 1u].start,
                plan.layout[p + 1u].end,
                prog.insts[blk.end].target_label
            )) {
            if (blk.fallthrough_lbl != 0xFFFFu) return fail("REGALLOC_LAYOUT_INVALID");
            cov[blk.end >> 6u] |= (1ULL << (blk.end & 63u));
            elided_jmp = true;
        }
        if (!elided_jmp) {
            const bool ends_uncond
                = (blk.end > blk.start) && is_uncond_term(prog.insts[blk.end - 1u].op);
            if (ends_uncond) {
                if (blk.fallthrough_lbl != 0xFFFFu) return fail("REGALLOC_LAYOUT_INVALID");
            } else if (blk.fallthrough_lbl == 0xFFFFu) {
                if (p + 1u >= plan.layout.size() || plan.layout[p + 1u].start != blk.end)
                    return fail("REGALLOC_LAYOUT_INVALID");
            } else if (
                blk.end >= ninst || !block_heads_label(prog, blk.end, ninst, blk.fallthrough_lbl)
            ) {
                return fail("REGALLOC_LAYOUT_INVALID");
            }
        }
    }
    for (size_t w = 0u; w + 1u < cwords; ++w)
        if (cov[w] != ~uint64_t{0}) return fail("REGALLOC_LAYOUT_INVALID");
    const uint32_t rem_b = ninst & 63u;
    if (cov[cwords - 1u] != ((rem_b == 0u) ? ~uint64_t{0} : ((1ULL << rem_b) - 1ULL)))
        return fail("REGALLOC_LAYOUT_INVALID");

    arena_vec<CfgBlock> local_bbs(arena);
    arena_vec<uint32_t> local_l2b(arena);
    PrebuiltCfg         local_cfg{};
    if (pre_cfg == nullptr || pre_cfg->bbs.empty()) {
        if (!build_mach_cfg(prog, spec, local_bbs, local_l2b, nullptr, local_cfg))
            return fail("COMPILE_ARENA_OOM");
        pre_cfg = &local_cfg;
    }
    if (plan.max_out_stack_args < pre_cfg->max_out_stack_args)
        return fail("REGALLOC_OUT_ARGS_UNDERFLOW");

    for (uint32_t i = 0u; i < ninst; ++i) {
        const auto& ins = prog.insts[i];
        const auto  sv  = plan.call_saves[i];
        if (!is_returning_call(ins.op)) {
            if (sv.gpr != 0u || sv.fpr64 != 0u) return fail("REGALLOC_CALL_SAVE_INVALID");
            continue;
        }
        if ((sv.gpr & ~alloc_gpr_mask) != 0u || (sv.fpr64 & ~alloc_fpr_mask) != 0u
            || uint32_t(std::popcount(sv.gpr) + std::popcount(sv.fpr64)) > plan.max_call_save_slots)
            return fail("REGALLOC_CALL_SAVE_INVALID");
        if (ins.dst < nv && !plan.vregs[ins.dst].spilled) {
            const auto&    dvi  = plan.vregs[ins.dst];
            const uint32_t dbit = (dvi.phys_reg < 32u) ? (1u << dvi.phys_reg) : 0u;
            if ((dvi.bank == VRegBank::Gpr64 ? (sv.gpr & dbit) : (sv.fpr64 & dbit)) != 0u)
                return fail("REGALLOC_CALL_SAVE_INVALID");
        }
    }

    const auto     bbs = pre_cfg->bbs;
    const uint32_t nb = uint32_t(bbs.size()), nspills = plan.num_spill_slots;
    if (nb == 0u) return fail("REGALLOC_LAYOUT_INVALID");
    if (nv == 0u) return true;
    const size_t rwords = (size_t(nv) + 63u) / 64u;
    if (size_t(nb)
            > (std::numeric_limits<size_t>::max() - size_t(nspills)) / (64u + size_t(nspills))
        || size_t(nb) > (std::numeric_limits<size_t>::max() - rwords) / (rwords + 1u)
        || size_t(nb) > std::numeric_limits<size_t>::max() / 3u) {
        arena.mark_oom();
        return fail("COMPILE_ARENA_OOM");
    }

    struct ValInlineBuf {
        uint64_t occ[32]{}, rem[64]{}, cur_rem[2]{};
        uint16_t regs[32u * 64u], cur_regs[64];
        uint8_t  vis[32]{}, dirty[32]{}, redirty[32]{};
    } stk;
    uint64_t *in_occ = stk.occ, *in_rem = stk.rem, *cur_rem = stk.cur_rem;
    uint16_t *in_regs = stk.regs, *cur_regs = stk.cur_regs, *in_sp = nullptr, *cur_sp = nullptr;
    uint8_t * vis = stk.vis, *dirty = stk.dirty, *redirty = stk.redirty;

    if (nb > 32u || rwords > 2u || nspills > 0u) {
        const size_t n64    = size_t(nb) * (1u + rwords) + rwords;
        const size_t sp_len = (size_t(nb) + 1u) * size_t(nspills);
        auto         b64    = arena.alloc_array<uint64_t>(n64);
        auto         b16    = arena.alloc_array<uint16_t>(size_t(nb) * 64u + sp_len);
        auto         b8     = arena.alloc_array<uint8_t>(size_t(nb) * 3u);
        if (b64.empty() || b16.empty() || b8.empty()) return fail("COMPILE_ARENA_OOM");
        std::memset(b64.data(), 0, b64.size_bytes());
        std::memset(b8.data(), 0, b8.size_bytes());
        in_occ  = b64.data();
        in_rem  = in_occ + nb;
        cur_rem = in_rem + size_t(nb) * rwords;
        in_regs = b16.data();
        if (nspills > 0u) {
            in_sp  = in_regs + size_t(nb) * 64u;
            cur_sp = in_sp + size_t(nb) * size_t(nspills);
            std::fill_n(in_sp, sp_len, kInvalidVReg);
        }
        vis     = b8.data();
        dirty   = vis + nb;
        redirty = dirty + nb;
    }

    auto reg_idx = [](const VRegAllocationInfo& vi) noexcept -> uint32_t {
        return (vi.phys_reg < 32u) ?
                   (uint32_t(vi.bank == VRegBank::Fpr64 ? 32u : 0u) + vi.phys_reg) :
                   64u;
    };

    vis[0] = dirty[0] = 1u;
    for (uint16_t p = 0u; p < prog.num_params && p < nv; ++p) {
        const auto& vi = plan.vregs[p];
        if (vi.live_start > vi.live_end) continue;
        if (vi.spilled) {
            const auto sl = static_cast<uint32_t>(vi.spill_offset >> 3);
            if (sl >= nspills) return fail("REGALLOC_UNASSIGNED_PARAM");
            if (in_sp[sl] != kInvalidVReg) return fail("REGALLOC_PARAM_COLLISION");
            in_sp[sl] = p;
        } else {
            const uint32_t r = reg_idx(vi);
            if (r >= 64u) return fail("REGALLOC_UNASSIGNED_PARAM");
            if ((in_occ[0] & (1ULL << r)) != 0ULL) return fail("REGALLOC_PARAM_COLLISION");
            in_occ[0] |= (1ULL << r);
            in_regs[r] = p;
        }
    }

    uint64_t cur_occ    = 0ULL;
    auto     step_block = [&](uint32_t b, bool verify_uses) noexcept -> bool {
        cur_occ                = in_occ[b];
        const uint16_t* b_regs = &in_regs[size_t(b) * 64u];
        for (uint64_t m = cur_occ; m != 0ULL; m &= (m - 1ULL)) {
            const auto r = static_cast<unsigned>(std::countr_zero(m));
            cur_regs[r]  = b_regs[r];
        }
        if (nspills > 0u)
            std::memcpy(cur_sp, &in_sp[size_t(b) * nspills], nspills * sizeof(uint16_t));
        std::memcpy(cur_rem, &in_rem[size_t(b) * rwords], rwords * sizeof(uint64_t));

        for (uint32_t i = bbs[b].start; i < bbs[b].end; ++i) {
            const auto& ins = prog.insts[i];
            if (ins.op == MachOp::Label) continue;
            if (verify_uses) {
                bool ok = true;
                for_each_use(prog, ins, [&](uint16_t u) {
                    if (!ok) return;
                    if (u >= nv) {
                        ok = fail("REGALLOC_VREG_OOB");
                        return;
                    }
                    if (plan.is_remat(u)) {
                        if (!bit_test(cur_rem, u, nv))
                            ok = failf(
                                "REGALLOC_REMAT_NOT_DOM", "REGALLOC_REMAT_NOT_DOM_V%u_AT_%u", u, i
                            );
                        return;
                    }
                    const auto&    uvi  = plan.vregs[u];
                    const uint32_t r    = reg_idx(uvi);
                    const bool     live = uvi.spilled ? (uint32_t(uvi.spill_offset >> 3) < nspills
                                                         && cur_sp[uvi.spill_offset >> 3] == u) :
                                                        (r < 64u && ((cur_occ >> r) & 1ULL) != 0ULL
                                                         && cur_regs[r] == u);
                    if (!live)
                        ok = failf(
                            "REGALLOC_USE_CLOBBERED", "REGALLOC_USE_CLOBBERED_V%u_AT_%u", u, i
                        );
                });
                if (!ok) return false;
            }
            if (spec.arch == TargetArch::X86_64
                && (ins.op == MachOp::ShlI64 || ins.op == MachOp::SarI64)) {
                if (ins.dst < nv && !plan.vregs[ins.dst].spilled
                    && plan.vregs[ins.dst].phys_reg == 1u)
                    return fail("REGALLOC_ILLEGAL_GPR");
                if ((cur_occ & 2ULL) == 0ULL || cur_regs[1] != ins.rhs) cur_occ &= ~2ULL;
            }
            if (is_returning_call(ins.op)) {
                const CallSaveMasks abi_sv = compute_abi_saved_masks(prog, spec, opts, ins);
                const CallSaveMasks sv     = plan.call_saves[i];
                cur_occ &= (uint64_t(abi_sv.fpr64 | (sv.fpr64 & alloc_fpr_mask)) << 32u)
                           | uint64_t(abi_sv.gpr | (sv.gpr & alloc_gpr_mask));
            }
            if (ins.dst != kInvalidVReg) {
                if (ins.dst >= nv) return fail("REGALLOC_VREG_OOB");
                if (plan.is_remat(ins.dst)) {
                    if (verify_uses && plan.remat_def[ins.dst] != i)
                        return fail("REGALLOC_REMAT_MULTI_DEF");
                    bit_set(cur_rem, ins.dst, nv);
                } else if (plan.vregs[ins.dst].spilled) {
                    const auto sl = static_cast<uint32_t>(plan.vregs[ins.dst].spill_offset >> 3);
                    if (sl >= nspills)
                        return failf(
                            "REGALLOC_UNASSIGNED_DST",
                            "REGALLOC_UNASSIGNED_DST_V%u_AT_%u",
                            ins.dst,
                            i
                        );
                    cur_sp[sl] = ins.dst;
                } else {
                    const uint32_t r = reg_idx(plan.vregs[ins.dst]);
                    if (r >= 64u)
                        return failf(
                            "REGALLOC_UNASSIGNED_DST",
                            "REGALLOC_UNASSIGNED_DST_V%u_AT_%u",
                            ins.dst,
                            i
                        );
                    cur_occ |= (1ULL << r);
                    cur_regs[r] = ins.dst;
                }
            }
        }
        return true;
    };

    auto propagate_succs = [&](uint32_t b, bool mark_redirty, bool& back_chg) noexcept -> bool {
        bool any_dirty = false;
        for (uint32_t s : {bbs[b].succ0, bbs[b].succ1}) {
            if (s >= nb) continue;
            uint16_t* s_regs = &in_regs[size_t(s) * 64u];
            uint64_t* dst_r  = &in_rem[size_t(s) * rwords];
            bool      s_chg  = !vis[s];
            if (!vis[s]) {
                vis[s]    = 1u;
                in_occ[s] = cur_occ;
                for (uint64_t m = cur_occ; m != 0ULL; m &= (m - 1ULL)) {
                    const auto r = static_cast<unsigned>(std::countr_zero(m));
                    s_regs[r]    = cur_regs[r];
                }
                if (nspills > 0u)
                    std::memcpy(&in_sp[size_t(s) * nspills], cur_sp, nspills * sizeof(uint16_t));
                std::memcpy(dst_r, cur_rem, rwords * sizeof(uint64_t));
            } else {
                uint64_t keep = 0ULL;
                for (uint64_t m = in_occ[s] & cur_occ; m != 0ULL; m &= (m - 1ULL)) {
                    const auto r = static_cast<unsigned>(std::countr_zero(m));
                    if (s_regs[r] == cur_regs[r]) keep |= (1ULL << r);
                }
                if (keep != in_occ[s]) {
                    in_occ[s] = keep;
                    s_chg     = true;
                }
                for (uint32_t l = 0u; l < nspills; ++l) {
                    uint16_t& sv = in_sp[size_t(s) * nspills + l];
                    if (sv != kInvalidVReg && sv != cur_sp[l]) {
                        sv    = kInvalidVReg;
                        s_chg = true;
                    }
                }
                for (size_t w = 0u; w < rwords; ++w) {
                    const uint64_t nm = dst_r[w] & cur_rem[w];
                    if (nm != dst_r[w]) {
                        dst_r[w] = nm;
                        s_chg    = true;
                    }
                }
            }
            if (s_chg) {
                dirty[s]  = 1u;
                any_dirty = true;
                if (mark_redirty || s <= b) redirty[s] = 1u;
                if (s <= b) back_chg = true;
            }
        }
        return any_dirty;
    };

    bool back_chg = false;
    for (uint32_t b = 0u; b < nb; ++b) {
        if (!vis[b]) continue;
        dirty[b] = 0u;
        if (!step_block(b, true)) return false;
        (void)propagate_succs(b, false, back_chg);
    }
    if (!back_chg) return true;

    for (bool chg = true; chg;) {
        chg = false;
        for (uint32_t b = 0u; b < nb; ++b) {
            if (!dirty[b]) continue;
            dirty[b] = 0u;
            if (!step_block(b, false)) return false;
            bool loop_hit = false;
            chg           = propagate_succs(b, true, loop_hit) || chg;
        }
    }
    for (uint32_t b = 0u; b < nb; ++b)
        if (redirty[b] && !step_block(b, true)) return false;
    return true;
}

bool validate_allocated_program(
    const MachProgram&     prog,
    const RuntimeArchSpec& spec,
    CompileOptions         opts,
    const AllocPlan&       plan,
    const char*&           err
) noexcept {
    return validate_allocated_with_cfg(prog, spec, opts, plan, nullptr, err);
}

void serialize_deopt_meta(
    const MachProgram& prog,
    const AllocPlan&   plan,
    bool               is_x86_64,
    int32_t            spill_bias,
    int32_t            scratch_bias,
    uint8_t*           raw_cp_base
) noexcept {
    const size_t req_words
        = (sizeof(deopt_meta_header) + prog.deopt_plans.size() * sizeof(deopt_meta_site)
           + prog.deopt_bindings.size() * sizeof(deopt_meta_binding))
          / sizeof(uint64_t);
    if (prog.deopt_plans.empty() || prog.deopt_meta_cp_start == 0xFFFFu
        || prog.deopt_meta_cp_words < req_words
        || static_cast<size_t>(prog.deopt_meta_cp_start) + req_words > prog.const_pool.size()) {
        return;
    }
    uint8_t* dst = raw_cp_base + static_cast<size_t>(prog.deopt_meta_cp_start) * sizeof(uint64_t);
    deopt_meta_header hdr{
        .spill_fn_addr  = prog.deopt_spill_fn_addr,
        .spill_ctx_addr = prog.deopt_spill_ctx_addr,
        .spill_bias     = spill_bias,
        .host_res_off
        = (prog.deopt_frame_flags & DEOPT_FRAME_HAS_HOST_RES) ?
              (scratch_bias + prog.resolve_slot_offset(prog.deopt_host_res_slot_off)) :
              0,
        .out_ptr_home_off
        = (prog.deopt_frame_flags & DEOPT_FRAME_HAS_OUT_PTR) ?
              (scratch_bias + prog.resolve_slot_offset(prog.deopt_out_ptr_slot_off)) :
              0,
        .site_count  = static_cast<uint16_t>(prog.deopt_plans.size()),
        .is_x86_64   = static_cast<uint8_t>(is_x86_64 ? 1u : 0u),
        .frame_flags = prog.deopt_frame_flags,
    };
    std::memcpy(dst, &hdr, sizeof(hdr));
    dst += sizeof(hdr);

    for (const auto& pl : prog.deopt_plans) {
        deopt_meta_site ms{
            .spill_len      = pl.spill_len,
            .binding_offset = pl.binding_start,
            .binding_count  = pl.binding_count,
            .cp_id          = pl.cp_id,
            .fault_kind     = pl.fault_kind,
        };
        std::memcpy(dst, &ms, sizeof(ms));
        dst += sizeof(ms);
    }

    for (const auto& sp : prog.deopt_bindings) {
        deopt_meta_binding mb{};
        mb.slot_idx    = sp.slot_idx;
        mb.rep_tag     = sp.rep_tag;
        const auto& vi = plan.vregs[sp.vreg];
        if (plan.is_remat(sp.vreg)) {
            const auto& def = prog.insts[plan.remat_def[sp.vreg]];
            if (def.op == MachOp::MovImm64) {
                mb.loc_kind = static_cast<uint8_t>(deopt_loc_kind::const_bits);
                mb.imm_bits = static_cast<uint64_t>(static_cast<int64_t>(def.imm64));
            } else if (def.op == MachOp::LoadConstPool || def.op == MachOp::LoadConstF64) {
                mb.loc_kind = static_cast<uint8_t>(deopt_loc_kind::const_bits);
                mb.imm_bits = prog.const_pool[def.const_idx].raw_bits;
            } else {
                mb.loc_kind = static_cast<uint8_t>(deopt_loc_kind::frame_addr);
                mb.byte_off = scratch_bias + prog.resolve_slot_offset(def.imm32);
            }
        } else if (vi.spilled) {
            mb.loc_kind = static_cast<uint8_t>(deopt_loc_kind::spill_slot);
            mb.byte_off = vi.spill_offset;
        } else if (vi.bank == VRegBank::Fpr64) {
            mb.loc_kind = static_cast<uint8_t>(deopt_loc_kind::fpr);
            mb.byte_off = static_cast<int32_t>(vi.phys_reg);
        } else {
            mb.loc_kind = static_cast<uint8_t>(deopt_loc_kind::gpr);
            mb.byte_off = static_cast<int32_t>(vi.phys_reg);
        }
        std::memcpy(dst, &mb, sizeof(mb));
        dst += sizeof(mb);
    }
}

}   // namespace detail

CompiledArtifact compile_mach_program(
    const MachProgram& prog, TargetArch arch, CompileOptions opts, InspectArtifact* inspect_out
) noexcept {
    CompiledArtifact out;
    out.arch             = arch;
    compile_arena& arena = prog.arena();
    if (prog.oom()) {
        out.error = "COMPILE_ARENA_OOM";
        return out;
    }
    if (!detail::verify_mach_program(prog, arch, opts, out.error)) return out;

    const RuntimeArchSpec       spec = get_arch_spec(arch);
    arena_vec<detail::CfgBlock> bbs(arena);
    arena_vec<uint32_t>         label_to_bb(arena), all_calls(arena);
    detail::PrebuiltCfg         pre{};
    if (!prog.insts.empty()
        && !detail::build_mach_cfg(prog, spec, bbs, label_to_bb, &all_calls, pre)) {
        out.error = "COMPILE_ARENA_OOM";
        return out;
    }
    detail::AllocPlan plan(arena);
    detail::allocate_registers_with_cfg(prog, spec, opts, pre, plan);
    if (arena.oom()) {
        out.error = "COMPILE_ARENA_OOM";
        return out;
    }
    if (!detail::validate_allocated_with_cfg(prog, spec, opts, plan, &pre, out.error)) return out;
    out.spill_bytes   = plan.num_spill_slots * 8u;
    out.spilled_vregs = static_cast<uint16_t>(std::min<uint32_t>(plan.num_spill_slots, UINT16_MAX));

    if (inspect_out) [[unlikely]] {
        try {
            inspect_out->reg_alloc.assign(plan.vregs.begin(), plan.vregs.end());
            inspect_out->disasm.clear();
        } catch (...) {
            out.error = "INSPECT_ALLOC_FAILED";
            return out;
        }
    }

    if (arch == TargetArch::X86_64)
        detail::compile_x86_64(prog, spec, plan, opts, out, inspect_out);
    else
        detail::compile_arm64(prog, spec, plan, out, inspect_out);

    if (arena.oom() && out.ok()) out.error = "COMPILE_ARENA_OOM";
    if (!out.ok()) {
        const char* err_msg = out.error;
        out                 = CompiledArtifact{};
        out.arch            = arch;
        out.error           = err_msg;
    }
    return out;
}

CompiledArtifact compile_mach_program(
    const MachProgram& prog, TargetArch arch, InspectArtifact* inspect_out
) noexcept {
    return compile_mach_program(
        prog, arch, CompileOptions{.simd_mode = default_simd_mode(arch)}, inspect_out
    );
}

}   // namespace v16::substrate
