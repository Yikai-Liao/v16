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

constexpr void bit_set(uint64_t* row, uint16_t v, uint16_t nv) noexcept {
    if (v != kInvalidVReg && v < nv) row[v >> 6] |= (1ULL << (v & 63));
}
constexpr void bit_clr(uint64_t* row, uint16_t v, uint16_t nv) noexcept {
    if (v != kInvalidVReg && v < nv) row[v >> 6] &= ~(1ULL << (v & 63));
}
[[nodiscard]] constexpr bool bit_test(const uint64_t* row, uint16_t v, uint16_t nv) noexcept {
    return (v != kInvalidVReg && v < nv) && (((row[v >> 6] >> (v & 63)) & 1ULL) != 0ULL);
}

constexpr uint16_t read_aux_vreg(const MachInst& ins) noexcept {
    return (K_MACH_OP_TABLE[static_cast<uint8_t>(ins.op)].aux_bank != OpBank::None)
        ? ins.fn_vreg : kInvalidVReg;
}

template <typename Fn>
void for_each_use(const MachProgram& prog, const MachInst& ins, Fn&& fn) noexcept {
    if (ins.lhs != kInvalidVReg) fn(ins.lhs);
    if (ins.rhs != kInvalidVReg) fn(ins.rhs);
    const uint16_t aux = read_aux_vreg(ins);
    if (aux != kInvalidVReg) fn(aux);
    for (uint16_t av : prog.call_args_of(ins)) fn(av);
}

[[nodiscard]] constexpr bool inst_marks_cold(const MachInst& ins) noexcept {
    return ins.is_cold_call || (ins.op == MachOp::Label && ins.is_cold_label);
}

template <typename Fn>
void for_each_live_vreg(const uint64_t* row, size_t words, uint16_t nv, uint16_t skip_v,
                        Fn&& fn) noexcept {
    for (size_t w = 0; w < words; ++w) {
        uint64_t m = row[w];
        if (skip_v < nv && (skip_v >> 6) == w) m &= ~(1ULL << (skip_v & 63));
        while (m) {
            fn(static_cast<uint16_t>(w * 64u + static_cast<unsigned>(std::countr_zero(m))));
            m &= (m - 1ULL);
        }
    }
}

[[nodiscard]] constexpr uint32_t reg_list_mask(const uint8_t* regs, uint8_t n) noexcept {
    uint32_t m = 0u;
    for (uint8_t k = 0u; k < n; ++k) m |= (1u << regs[k]);
    return m;
}

constexpr bool bank_matches(VRegBank actual, OpBank want) noexcept {
    return (want == OpBank::Gpr64 && actual == VRegBank::Gpr64) ||
           (want == OpBank::Fpr64 && actual == VRegBank::Fpr64);
}

constexpr bool is_remat_op(const MachInst& ins) noexcept {
    return ins.op == MachOp::MovImm64 || ins.op == MachOp::LoadConstPool ||
           ins.op == MachOp::LoadConstF64 || ins.op == MachOp::StackSlotAddr;
}

constexpr bool is_commutative_op(MachOp op) noexcept {
    return op == MachOp::AddI64 || op == MachOp::MulI64 || op == MachOp::AndI64 ||
           op == MachOp::OrI64 || op == MachOp::XorI64 || op == MachOp::AddI64Ovf ||
           op == MachOp::MulI64Ovf || op == MachOp::AddF64 || op == MachOp::MulF64;
}

template <typename Arg0, typename... Args>
const char* fmt_verify_err(compile_arena& arena, const char* fallback, const char* fmt, Arg0 a0,
                           Args... args) noexcept {
    char buf[96];
    const int n = std::snprintf(buf, sizeof(buf), fmt, a0, args...);
    if (n <= 0) return fallback;
    const auto len = static_cast<size_t>(std::min<int>(n, static_cast<int>(sizeof(buf) - 1)));
    const char* s = arena.dup_cstr({buf, len});
    return s ? s : fallback;
}

[[nodiscard]] bool block_heads_label(const MachProgram& prog, uint32_t start, uint32_t end,
                                     uint16_t lbl) noexcept {
    const uint32_t lim = std::min(end, uint32_t(prog.insts.size()));
    for (uint32_t k = start; k < lim && prog.insts[k].op == MachOp::Label; ++k)
        if (prog.insts[k].target_label == lbl) return true;
    return false;
}

void build_hot_cold_layout(const MachProgram& prog, arena_vec<LayoutBlock>& out) noexcept {
    const uint32_t ninst = uint32_t(prog.insts.size());
    if (ninst == 0) return;

    compile_arena& arena = prog.arena();
    struct RawBlock {
        uint32_t start = 0, end = 0;
        uint16_t entry_lbl = 0xFFFF;
        bool is_cold = false;
        bool ends_uncond = false;
    };
    arena_vec<RawBlock> raw(arena);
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
        if (prog.insts[rb.start].op == MachOp::Label)
            rb.entry_lbl = prog.insts[rb.start].target_label;
        rb.ends_uncond = is_uncond_term(prog.insts[rb.end - 1].op);
        if (b == 0) continue; // Entry block is always Hot.
        for (uint32_t k = rb.start; k < rb.end; ++k)
            if (inst_marks_cold(prog.insts[k])) { rb.is_cold = true; break; }
    }

    arena_vec<uint32_t> order(arena);
    if (!order.reserve(raw.size())) return;
    for (uint32_t b = 0; b < raw.size(); ++b) if (!raw[b].is_cold && !order.push_back(b)) return;
    for (uint32_t b = 0; b < raw.size(); ++b) if (raw[b].is_cold && !order.push_back(b)) return;

    if (!out.reserve(order.size())) return;
    for (size_t p = 0; p < order.size(); ++p) {
        const size_t b = order[p];
        uint32_t eff_end = raw[b].end;
        uint16_t ft = 0xFFFF;
        if (raw[b].ends_uncond && eff_end > raw[b].start &&
            prog.insts[eff_end - 1].op == MachOp::Jump && p + 1 < order.size() &&
            block_heads_label(prog, raw[order[p + 1]].start, raw[order[p + 1]].end,
                              prog.insts[eff_end - 1].target_label)) {
            --eff_end;
        } else if (!raw[b].ends_uncond && b + 1 < raw.size() &&
                   !(p + 1 < order.size() && order[p + 1] == b + 1)) {
            ft = raw[b + 1].entry_lbl;
        }
        if (!out.push_back({raw[b].start, eff_end, ft, raw[b].is_cold})) return;
    }
}

struct CfgBlock {
    uint32_t start = 0, end = 0, succ0 = INVALID_BB, succ1 = INVALID_BB;
    uint8_t loop_depth = 0;
    bool is_cold = false;
};
static_assert(std::is_trivially_copyable_v<CfgBlock> && std::is_trivially_destructible_v<CfgBlock>);

struct OccNode { uint32_t start, end; int32_t next; };
static_assert(std::is_trivially_copyable_v<OccNode> && std::is_trivially_destructible_v<OccNode>);

[[nodiscard]] CallSaveMasks compute_abi_saved_masks(const MachProgram& prog,
                                                    const RuntimeArchSpec& spec,
                                                    CompileOptions opts,
                                                    const MachInst& call_ins) noexcept {
    if (!(opts.allow_pmost_abi && call_ins.is_pmost_call != 0u)) {
        return {spec.callee_saved_gpr_mask, spec.callee_saved_fpr_mask};
    }
    uint32_t arg_mask = 0u;
    uint8_t gi = 0u;
    for (uint16_t av : prog.call_args_of(call_ins)) {
        if (prog.vreg_bank(av) != VRegBank::Fpr64 && gi < spec.num_arg_gprs) {
            arg_mask |= (1u << spec.arg_gprs[gi++]);
        }
    }
    return {spec.pmost_saved_gpr_mask & ~arg_mask, 0u};
}

[[nodiscard]] bool build_mach_cfg(const MachProgram& prog, const RuntimeArchSpec& spec,
                                  arena_vec<CfgBlock>& bbs, arena_vec<uint32_t>& label_to_bb,
                                  arena_vec<uint32_t>* all_calls,
                                  uint32_t& max_out_stack_args) noexcept {
    const uint32_t ninst = uint32_t(prog.insts.size());
    max_out_stack_args = 0u;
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
            for (uint16_t av : prog.call_args_of(ins)) {
                if (prog.vreg_bank(av) == VRegBank::Fpr64) ++cf;
                else ++cg;
            }
            const uint32_t st_args = (cg > spec.num_arg_gprs ? cg - spec.num_arg_gprs : 0u) +
                                     (cf > spec.num_arg_fprs ? cf - spec.num_arg_fprs : 0u);
            if (st_args > max_out_stack_args) max_out_stack_args = st_args;
        }
        if (is_branch_op(ins.op) || is_uncond_term(ins.op)) {
            if (!bbs.push_back(CfgBlock{bb_start, i + 1u, INVALID_BB, INVALID_BB, 0, false}))
                return false;
            bb_start = i + 1u;
        }
    }
    if (bb_start < ninst &&
        !bbs.push_back(CfgBlock{bb_start, ninst, INVALID_BB, INVALID_BB, 0, false}))
        return false;

    const uint32_t nb = uint32_t(bbs.size());
    for (uint32_t b = 0u; b < nb; ++b) {
        auto& bb = bbs[b];
        for (uint32_t k = bb.start; k < bb.end; ++k) {
            const auto& ins = prog.insts[k];
            if (ins.op == MachOp::Label && ins.target_label < prog.num_labels)
                label_to_bb[ins.target_label] = b;
            if (b > 0u && inst_marks_cold(ins)) bb.is_cold = true;
        }
    }
    for (uint32_t b = 0u; b < nb; ++b) {
        auto& bb = bbs[b];
        const auto& last = prog.insts[bb.end - 1u];
        if (!is_uncond_term(last.op) && b + 1u < nb) bb.succ0 = b + 1u;
        if (is_branch_op(last.op) && last.target_label < prog.num_labels) {
            const uint32_t tb = label_to_bb[last.target_label];
            if (tb == INVALID_BB) continue;
            if (bb.succ0 == INVALID_BB) bb.succ0 = tb;
            else if (bb.succ0 != tb) bb.succ1 = tb;
        }
    }
    return true;
}

} // namespace

bool verify_mach_program(const MachProgram& prog, TargetArch arch, CompileOptions opts,
                         const char*& err) noexcept {
    compile_arena& arena = prog.arena();
    auto fail = [&](const char* msg) noexcept { err = msg; return false; };
    auto failf = [&](const char* fb, const char* fmt, auto a0, auto... rest) noexcept {
        err = fmt_verify_err(arena, fb, fmt, a0, rest...);
        return false;
    };
    if (prog.oom()) return fail("COMPILE_ARENA_OOM");
    if (opts.simd_mode == SimdMode::Neon128 && arch != TargetArch::ARM64)
        return fail("VERIFY_SIMD_MODE_ARCH_MISMATCH");
    if ((opts.simd_mode == SimdMode::Sse2_128 || opts.simd_mode == SimdMode::Avx2_256) &&
        arch != TargetArch::X86_64)
        return fail("VERIFY_SIMD_MODE_ARCH_MISMATCH");
    if (prog.vreg_banks.size() != prog.num_vregs) return fail("VERIFY_VREG_TABLE_MISMATCH");
    if (prog.insts.empty()) return fail("VERIFY_EMPTY_PROGRAM");
    if (prog.num_params > prog.num_vregs || prog.num_params > kMaxCallArgs)
        return fail("VERIFY_PARAMS_OOB");
    if (prog.tls_vreg != kInvalidVReg &&
        (!prog.needs_tls || prog.tls_vreg >= prog.num_vregs ||
         prog.vreg_bank(prog.tls_vreg) != VRegBank::Gpr64))
        return fail("VERIFY_TLS_VREG_INVALID");

    arena_vec<uint8_t> label_defined(arena);
    if (!label_defined.resize_zeroed(prog.num_labels)) return fail("COMPILE_ARENA_OOM");

    auto chk_v = [&](uint16_t v, OpBank want, uint32_t idx) noexcept -> bool {
        if (v == kInvalidVReg) return true;
        if (v >= prog.num_vregs) return failf("VERIFY_VREG_OOB", "VERIFY_VREG_OOB_AT_%u", idx);
        if (!bank_matches(prog.vreg_bank(v), want))
            return failf("VERIFY_BANK_MISMATCH", "VERIFY_BANK_MISMATCH_V%u_AT_%u", v, idx);
        return true;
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
        if ((desc.flags & mach_op_flags::CONST_POOL) != 0u &&
            ins.const_idx >= prog.const_pool.size())
            return failf("VERIFY_CONST_IDX_OOB", "VERIFY_CONST_IDX_OOB_AT_%u", i);
        if (ins.op == MachOp::StackSlotAddr) {
            const uint32_t cap = prog.scratch_bytes();
            const int32_t r_off = prog.resolve_slot_offset(ins.imm32);
            if (r_off < 0 || static_cast<uint32_t>(r_off) + 8u > cap)
                return failf("VERIFY_STACK_SLOT_OOB", "VERIFY_STACK_SLOT_OOB_%d_CAP_%u",
                             ins.imm32, cap);
        }
        if (ins.op == MachOp::ShiftImmI64 &&
            (ins.aux > uint8_t(ShiftKind::Sar) || ins.imm32 < 0 || ins.imm32 > 63))
            return failf("VERIFY_SHIFT_IMM_OOB", "VERIFY_SHIFT_IMM_OOB_AT_%u", i);
        if ((ins.op == MachOp::CmpF64 || ins.op == MachOp::BranchCmpF64) &&
            uint8_t(ins.cond) > uint8_t(CondCode::Ge))
            return failf("VERIFY_F64_UNSIGNED_COND", "VERIFY_F64_UNSIGNED_COND_AT_%u", i);
        if ((ins.op == MachOp::CmpI64 || ins.op == MachOp::BranchCmpI64 ||
             ins.op == MachOp::BranchCmpImmI64) && uint8_t(ins.cond) > uint8_t(CondCode::Uge))
            return failf("VERIFY_I64_COND_OOB", "VERIFY_I64_COND_OOB_AT_%u", i);
        if (ins.op == MachOp::CallBundleEntry) {
            if (ins.aux > static_cast<uint8_t>(RetKind::F64) ||
                ins.target_label >= kMaxBundleEntries)
                return failf("VERIFY_BUNDLE_CALL_INVALID", "VERIFY_BUNDLE_CALL_INVALID_AT_%u", i);
            if (static_cast<RetKind>(ins.aux) == RetKind::Void && ins.dst != kInvalidVReg)
                return failf("VERIFY_VOID_CALL_DST", "VERIFY_VOID_CALL_DST_AT_%u", i);
        }
        if (!chk_v(ins.dst, mach_op_dst_bank(ins), i) || !chk_v(ins.lhs, desc.lhs_bank, i) ||
            !chk_v(ins.rhs, desc.rhs_bank, i) || !chk_v(read_aux_vreg(ins), desc.aux_bank, i))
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

    for (uint32_t i = 0; i < prog.insts.size(); ++i) {
        if (is_branch_op(prog.insts[i].op) && !label_defined[prog.insts[i].target_label])
            return failf("VERIFY_UNBOUND_LABEL", "VERIFY_UNBOUND_LABEL_L%u",
                         prog.insts[i].target_label);
    }
    if (!is_uncond_term(prog.insts[prog.insts.size() - 1u].op))
        return fail("VERIFY_MISSING_FINAL_TERM");
    return true;
}

void allocate_registers(const MachProgram& prog, const RuntimeArchSpec& spec, CompileOptions opts,
                        AllocPlan& plan) noexcept {
    compile_arena& arena = prog.arena();
    const uint16_t nv = prog.num_vregs;
    const uint32_t ninst = uint32_t(prog.insts.size());
    if (!plan.vregs.resize_uninit(nv) || !plan.remat_def.resize(nv, K_NO_REMAT) ||
        !plan.call_saves.resize_zeroed(ninst)) {
        return;
    }
    build_hot_cold_layout(prog, plan.layout);
    if (arena.oom()) return;

    for (uint16_t v = 0; v < nv; ++v) {
        const VRegBank bank = prog.vreg_bank(v);
        plan.vregs[v] = {v, bank, bank == VRegBank::Fpr64, false, 0xFF, 0, ninst, 0};
    }

    if (ninst == 0 || nv == 0) return;

    const size_t words = (size_t(nv) + 63u) / 64u;

    // 1. Build Basic Blocks (Maglev BB-granularity CFG) and collect returning calls.
    arena_vec<CfgBlock> bbs(arena);
    arena_vec<uint32_t> label_to_bb(arena);
    arena_vec<uint32_t> all_calls(arena);
    if (!build_mach_cfg(prog, spec, bbs, label_to_bb, &all_calls, plan.max_out_stack_args)) return;
    const uint32_t nb = uint32_t(bbs.size());

    // 2. MIR natural loop-depth detection via predecessor CSR + back-edge reverse walk.
    bool has_backedge = false;
    for (uint32_t b = 0; b < nb && !has_backedge; ++b)
        has_backedge = (bbs[b].succ0 <= b || bbs[b].succ1 <= b);
    if (has_backedge) {
        arena_vec<uint32_t> pred_deg(arena), pred_off(arena), pred_edges(arena), work(arena);
        arena_vec<uint8_t> in_loop(arena);
        if (!pred_deg.resize_zeroed(nb) || !pred_off.resize_zeroed(nb + 1u) ||
            !in_loop.resize_zeroed(nb) || !work.reserve(nb))
            return;
        uint32_t total_edges = 0;
        for (uint32_t b = 0; b < nb; ++b) {
            for (uint32_t s : {bbs[b].succ0, bbs[b].succ1})
                if (s != INVALID_BB) { ++pred_deg[s]; ++total_edges; }
        }
        for (uint32_t b = 0; b < nb; ++b) pred_off[b + 1u] = pred_off[b] + pred_deg[b];
        arena_vec<uint32_t> pred_cur(arena);
        if (!pred_edges.resize_uninit(total_edges) || !pred_cur.resize_uninit(nb)) return;
        std::memcpy(pred_cur.data(), pred_off.data(), nb * sizeof(uint32_t));
        for (uint32_t b = 0; b < nb; ++b) {
            for (uint32_t s : {bbs[b].succ0, bbs[b].succ1})
                if (s != INVALID_BB) pred_edges[pred_cur[s]++] = b;
        }
        auto mark_backedge_loop = [&](uint32_t latch, uint32_t header) noexcept {
            std::memset(in_loop.data(), 0, nb);
            work.clear();
            in_loop[header] = 1u;
            if (!in_loop[latch]) { in_loop[latch] = 1u; (void)work.push_back(latch); }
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
            for (uint32_t k = header; k <= latch; ++k)
                if (in_loop[k] && bbs[k].loop_depth < 4u) ++bbs[k].loop_depth;
        };
        for (uint32_t b = 0; b < nb; ++b)
            for (uint32_t s : {bbs[b].succ0, bbs[b].succ1})
                if (s <= b) mark_backedge_loop(b, s);
    }

    // 3. Maglev BB-granularity backward CFG dataflow liveness (`nb * words`).
    if (size_t(nb) > std::numeric_limits<size_t>::max() / words) {
        arena.mark_oom();
        return;
    }
    const size_t bb_grid = size_t(nb) * words;
    arena_vec<uint64_t> bb_use(arena), bb_kill(arena), bb_in(arena), cur_live(arena);
    if (!bb_use.resize_zeroed(bb_grid) || !bb_kill.resize_zeroed(bb_grid) ||
        !bb_in.resize_zeroed(bb_grid) || !cur_live.resize_zeroed(words))
        return;

    for (uint32_t b = 0; b < nb; ++b) {
        uint64_t* use_r = &bb_use[size_t(b) * words];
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

    if (nb > 1u) {
        for (bool chg = true; chg;) {
            chg = false;
            for (uint32_t b = nb; b-- > 0;) {
                uint64_t* in_r = &bb_in[size_t(b) * words];
                const uint64_t* use_r = &bb_use[size_t(b) * words];
                const uint64_t* kill_r = &bb_kill[size_t(b) * words];
                fill_bb_out(b, cur_live.data());
                for (size_t w = 0; w < words; ++w) {
                    const uint64_t ni = use_r[w] | (cur_live[w] & ~kill_r[w]);
                    if (ni != in_r[w]) { in_r[w] = ni; chg = true; }
                }
            }
        }
    }

    // 4. Single backward pass per BB: exact intervals (EarlyUse=2*i, LateDef=2*i+1),
    //    MIR spill weights, TPDE remat candidates, call-live bitsets, and coalesce hints.
    struct VRegMeta {
        uint32_t ev_start = 0, ev_end = 0, weight = 0;
        uint32_t hot_xcalls = 0, hot_pmost = 0, pmost_clob_gpr = 0, forb_gpr = 0;
        uint32_t def_count = 0, single_def = K_NO_REMAT, remat_cand = K_NO_REMAT;
        uint16_t coal_src = kInvalidVReg, coal_peer = kInvalidVReg;
        int8_t pref_reg = -1;
    };
    const uint32_t max_ev = ninst * 2u + 2u;
    if (all_calls.size() > std::numeric_limits<size_t>::max() / words) {
        arena.mark_oom();
        return;
    }
    arena_vec<VRegMeta> m(arena);
    arena_vec<uint16_t> order(arena);
    arena_vec<uint64_t> call_live(arena);
    arena_vec<uint32_t> inst_to_call_slot(arena);
    const VRegMeta init_m{
        .ev_start = max_ev,
        .forb_gpr = prog.needs_tls ? (1u << spec.tls_gpr) : 0u,
    };
    if (!m.resize(nv, init_m) || !order.reserve(nv) ||
        !call_live.resize_zeroed(all_calls.size() * words) ||
        !inst_to_call_slot.resize(ninst, INVALID_BB))
        return;
    for (uint32_t ci = 0; ci < all_calls.size(); ++ci) inst_to_call_slot[all_calls[ci]] = ci;

    auto touch_ev = [&](uint16_t v, uint32_t idx, uint32_t ev) noexcept {
        if (v != kInvalidVReg && v < nv) {
            plan.vregs[v].live_start = std::min(plan.vregs[v].live_start, idx);
            plan.vregs[v].live_end = std::max(plan.vregs[v].live_end, idx);
            m[v].ev_start = std::min(m[v].ev_start, ev);
            m[v].ev_end = std::max(m[v].ev_end, ev);
        }
    };
    auto add_weight = [&](uint16_t v, uint32_t w) noexcept {
        if (v != kInvalidVReg && v < nv && w > 0u) {
            constexpr uint32_t MAX_W = std::numeric_limits<uint32_t>::max() / 2u;
            m[v].weight = (m[v].weight > MAX_W - w) ? MAX_W : (m[v].weight + w);
        }
    };

    for (uint8_t p = 0; p < prog.num_params && p < nv; ++p) {
        ++m[p].def_count;
        add_weight(p, 1u);
        if (bit_test(&bb_in[0], p, nv)) touch_ev(p, 0u, 0u);
    }

    for (uint32_t b = 0; b < nb; ++b) {
        const auto& bb = bbs[b];
        const uint32_t w_bb = bb.is_cold ? 0u : LOOP_WEIGHT_TABLE[bb.loop_depth];
        const uint64_t* in_r = &bb_in[size_t(b) * words];
        fill_bb_out(b, cur_live.data());

        for_each_live_vreg(in_r, words, nv, kInvalidVReg,
                           [&](uint16_t v) { touch_ev(v, bb.start, bb.start * 2u); });
        for_each_live_vreg(cur_live.data(), words, nv, kInvalidVReg, [&](uint16_t v) {
            touch_ev(v, bb.end - 1u, (bb.end - 1u) * 2u + 1u);
        });
        for (uint32_t i = bb.end; i-- > bb.start;) {
            const auto& ins = prog.insts[i];
            const uint32_t ev_use = i * 2u, ev_def = i * 2u + 1u;

            if (is_returning_call(ins.op)) {
                const bool is_cold = (ins.is_cold_call != 0) || bb.is_cold;
                const bool eff_pmost = opts.allow_pmost_abi && (ins.is_pmost_call != 0u);
                uint64_t* cl_row = &call_live[static_cast<size_t>(inst_to_call_slot[i]) * words];
                std::memcpy(cl_row, cur_live.data(), words * sizeof(uint64_t));
                bit_clr(cl_row, ins.dst, nv);
                if (!is_cold) {
                    if (!eff_pmost) {
                        for_each_live_vreg(cl_row, words, nv, kInvalidVReg,
                                           [&](uint16_t v) { ++m[v].hot_xcalls; });
                    } else {
                        const uint32_t clob_gpr =
                            ~compute_abi_saved_masks(prog, spec, opts, ins).gpr;
                        for_each_live_vreg(cl_row, words, nv, kInvalidVReg, [&](uint16_t v) {
                            if (prog.vreg_bank(v) == VRegBank::Gpr64) {
                                ++m[v].hot_pmost;
                                m[v].pmost_clob_gpr |= clob_gpr;
                            }
                        });
                    }
                }
            }

            if (spec.arch == TargetArch::X86_64 &&
                (ins.op == MachOp::ShlI64 || ins.op == MachOp::SarI64)) {
                if (ins.rhs < nv && m[ins.rhs].pref_reg < 0) m[ins.rhs].pref_reg = 1;
                if (ins.dst < nv) m[ins.dst].forb_gpr |= (1u << 1);
                if (ins.lhs < nv && ins.lhs != ins.rhs) m[ins.lhs].forb_gpr |= (1u << 1);
                for_each_live_vreg(cur_live.data(), words, nv, ins.dst,
                                   [&](uint16_t v) { m[v].forb_gpr |= (1u << 1); });
            }

            if (ins.dst < nv && m[ins.dst].coal_src == kInvalidVReg) {
                const bool x64_two = (spec.arch == TargetArch::X86_64) && is_two_addr_op(ins.op);
                const bool copy_like = (ins.op == MachOp::MovReg || ins.op == MachOp::MovF64);
                const bool three_or_comm =
                    (spec.arch == TargetArch::ARM64) || is_commutative_op(ins.op);
                auto dead_same_bank = [&](uint16_t cand) noexcept -> bool {
                    return cand < nv && cand != ins.dst && cand != prog.tls_vreg &&
                           prog.vreg_bank(cand) == prog.vreg_bank(ins.dst) &&
                           !bit_test(cur_live.data(), cand, nv);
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
                touch_ev(ins.dst, i, ev_def);
                add_weight(ins.dst, w_bb);
                ++m[ins.dst].def_count;
                m[ins.dst].single_def = i;
                bit_clr(cur_live.data(), ins.dst, nv);
            }

            for_each_use(prog, ins, [&](uint16_t u) {
                if (u < nv) {
                    touch_ev(u, i, ev_use);
                    add_weight(u, w_bb);
                    bit_set(cur_live.data(), u, nv);
                }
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

    {
        uint8_t gi = 0, fi = 0;
        for (uint8_t p = 0; p < prog.num_params && p < nv; ++p) {
            if (prog.vreg_bank(p) == VRegBank::Fpr64) {
                if (fi < spec.num_arg_fprs) m[p].pref_reg = int8_t(spec.arg_fprs[fi]);
                ++fi;
            } else {
                if (gi < spec.num_arg_gprs) m[p].pref_reg = int8_t(spec.arg_gprs[gi]);
                ++gi;
            }
        }
    }

    for (uint16_t v = prog.num_params; v < nv; ++v) {
        if (v != prog.tls_vreg && m[v].def_count == 1u && m[v].single_def < ninst &&
            is_remat_op(prog.insts[m[v].single_def]))
            m[v].remat_cand = m[v].single_def;
    }

    if (spec.uses_pinned_const_reg && !prog.const_pool.empty())
        plan.used_callee_gpr |= (1u << spec.const_pool_gpr);
    if (prog.needs_tls) {
        plan.used_callee_gpr |= (1u << spec.tls_gpr);
        if (prog.tls_vreg != kInvalidVReg) {
            plan.vregs[prog.tls_vreg].phys_reg = spec.tls_gpr;
            plan.vregs[prog.tls_vreg].spilled = false;
        }
    }

    for (uint16_t v = 0; v < nv; ++v) {
        if (v != prog.tls_vreg && plan.vregs[v].live_start <= plan.vregs[v].live_end &&
            !order.push_back(v))
            return;
    }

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

    auto allocate_pool = [&](bool fp_pool, const uint8_t* regs, uint8_t nregs, uint32_t cmask,
                             uint32_t& used_c) noexcept {
        const uint32_t pool_mask = reg_list_mask(regs, nregs);
        int32_t occ_head[32];
        for (int32_t& h : occ_head) h = -1;
        occ_nodes.clear();

        auto can_use = [&](uint8_t r, uint32_t s, uint32_t e, uint32_t forb) noexcept -> bool {
            if (!((pool_mask >> r) & 1u) || ((forb >> r) & 1u)) return false;
            for (int32_t cur = occ_head[r]; cur >= 0;
                 cur = occ_nodes[static_cast<size_t>(cur)].next) {
                const auto& iv = occ_nodes[static_cast<size_t>(cur)];
                if (!(iv.end < s || e < iv.start)) return false;
            }
            return true;
        };

        auto commit_reg = [&](uint16_t v, uint8_t ch) noexcept -> bool {
            auto& vi = plan.vregs[v];
            vi.phys_reg = ch;
            vi.spilled = false;
            const auto nid = static_cast<int32_t>(occ_nodes.size());
            if (!occ_nodes.push_back(OccNode{m[v].ev_start, m[v].ev_end, occ_head[ch]}))
                return false;
            occ_head[ch] = nid;
            if ((cmask >> ch) & 1u) used_c |= (1u << ch);
            return true;
        };

        auto in_pool = [&](VRegBank b) noexcept {
            return fp_pool ? (b == VRegBank::Fpr64) : (b == VRegBank::Gpr64);
        };
        auto pick_reg = [&](uint32_t mask, uint32_t s, uint32_t e, uint32_t forb) noexcept -> int {
            if ((mask & pool_mask) == 0u) return -1;
            for (uint8_t k = 0; k < nregs; ++k) {
                const uint8_t r = regs[k];
                if (((mask >> r) & 1u) && can_use(r, s, e, forb)) return r;
            }
            return -1;
        };

        bool any_non_remat_spilled = false;
        for (uint16_t v : order) {
            auto& vi = plan.vregs[v];
            if (!in_pool(vi.bank)) continue;

            const auto& mv = m[v];
            const uint32_t hc = mv.hot_xcalls;
            const uint32_t hp = fp_pool ? 0u : mv.hot_pmost;
            const uint32_t pmost_clob = fp_pool ? ~0u : mv.pmost_clob_gpr;
            const uint32_t pmost_safe_caller = ~cmask & ~pmost_clob;
            const uint32_t forb = (vi.bank == VRegBank::Gpr64) ? mv.forb_gpr : 0u;
            const uint32_t s = mv.ev_start, e = mv.ev_end;
            int ch = -1, hint = -1;

            auto try_peer = [&](uint16_t peer) noexcept {
                if (hint < 0 && peer != kInvalidVReg && !plan.vregs[peer].spilled &&
                    plan.vregs[peer].phys_reg != 0xFF)
                    hint = plan.vregs[peer].phys_reg;
            };
            try_peer(mv.coal_src);
            try_peer(mv.coal_peer);
            if (hint < 0 && mv.pref_reg >= 0) hint = mv.pref_reg;

            if (hint >= 0) {
                const bool hint_callee = ((cmask >> hint) & 1u) != 0u;
                const bool ok_for_calls =
                    (hc > 0u) ? (hint_callee || cmask == 0u) :
                    (hp > 0u) ? (!hint_callee && (((pmost_safe_caller >> hint) & 1u) != 0u)) :
                                !hint_callee;
                if (ok_for_calls && can_use(uint8_t(hint), s, e, forb)) ch = hint;
            }

            if (ch < 0 && hc > 0u) ch = pick_reg(cmask, s, e, forb);
            if (ch < 0 && hc == 0u && hp > 0u) {
                ch = pick_reg(pmost_safe_caller, s, e, forb);
                if (ch < 0) ch = pick_reg(cmask & ~pmost_clob, s, e, forb);
            }
            if (ch < 0 && (hc == 0u || mv.weight > hc * 2u)) ch = pick_reg(~cmask, s, e, forb);
            if (ch < 0) ch = pick_reg(cmask, s, e, forb);

            if (ch >= 0) {
                if (!commit_reg(v, uint8_t(ch))) return;
            } else {
                vi.spilled = true;
                if (mv.remat_cand != K_NO_REMAT) {
                    plan.remat_def[v] = mv.remat_cand;
                    vi.spill_offset = -1;
                } else {
                    any_non_remat_spilled = true;
                }
            }
        }

        if (!any_non_remat_spilled) return;

        for (uint16_t v : order) {
            auto& vi = plan.vregs[v];
            if (!in_pool(vi.bank) || !vi.spilled || plan.is_remat(v)) continue;
            const auto& mv = m[v];
            const uint32_t forb = (vi.bank == VRegBank::Gpr64) ? mv.forb_gpr : 0u;
            int ch = pick_reg(used_c, mv.ev_start, mv.ev_end, forb);
            if (ch < 0 && (mv.hot_xcalls == 0u || mv.weight > mv.hot_xcalls * 2u))
                ch = pick_reg(~cmask, mv.ev_start, mv.ev_end, forb);
            if (ch >= 0 && !commit_reg(v, uint8_t(ch))) return;
        }
    };

    allocate_pool(false, spec.alloc_gprs.data(), spec.num_alloc_gprs,
                  spec.callee_saved_gpr_mask, plan.used_callee_gpr);
    if (arena.oom()) return;
    allocate_pool(true, spec.alloc_fprs.data(), spec.num_alloc_fprs,
                  spec.callee_saved_fpr_mask, plan.used_callee_fpr);
    if (arena.oom()) return;

    for (uint16_t v = 0; v < nv; ++v) {
        auto& vi = plan.vregs[v];
        if (vi.spilled && !plan.is_remat(v))
            vi.spill_offset = static_cast<int32_t>((plan.num_spill_slots++) * 8u);
    }

    for (uint32_t ci = 0; ci < all_calls.size(); ++ci) {
        const uint32_t cp = all_calls[ci];
        const CallSaveMasks abi_sv = compute_abi_saved_masks(prog, spec, opts, prog.insts[cp]);
        const uint64_t* cl_row = &call_live[size_t(ci) * words];
        uint32_t gm = 0, fm = 0;
        for (const auto& vi : plan.vregs) {
            if (vi.spilled || vi.phys_reg == 0xFF || !bit_test(cl_row, vi.vreg, nv)) continue;
            if (vi.bank == VRegBank::Gpr64 && !((abi_sv.gpr >> vi.phys_reg) & 1u))
                gm |= (1u << vi.phys_reg);
            else if (vi.bank == VRegBank::Fpr64 && !((abi_sv.fpr64 >> vi.phys_reg) & 1u))
                fm |= (1u << vi.phys_reg);
        }
        plan.call_saves[cp] = {gm, fm};
        plan.max_call_save_slots = std::max(
            plan.max_call_save_slots, uint32_t(std::popcount(gm) + std::popcount(fm)));
    }
}

bool validate_allocated_program(const MachProgram& prog, const RuntimeArchSpec& spec,
                                CompileOptions opts, const AllocPlan& plan,
                                const char*& err) noexcept {
    compile_arena& arena = prog.arena();
    auto fail = [&](const char* msg) noexcept { err = msg; return false; };
    auto failf = [&](const char* fb, const char* fmt, auto a0, auto... rest) noexcept {
        err = fmt_verify_err(arena, fb, fmt, a0, rest...);
        return false;
    };
    if (prog.oom() || arena.oom()) return fail("COMPILE_ARENA_OOM");
    const uint16_t nv = prog.num_vregs;
    const uint32_t ninst = uint32_t(prog.insts.size());
    if (plan.vregs.size() != nv || plan.remat_def.size() != nv ||
        plan.call_saves.size() != ninst || (ninst > 0u && plan.layout.empty()))
        return fail("REGALLOC_PLAN_SIZE_MISMATCH");

    const uint32_t alloc_gpr_mask = reg_list_mask(spec.alloc_gprs.data(), spec.num_alloc_gprs);
    const uint32_t alloc_fpr_mask = reg_list_mask(spec.alloc_fprs.data(), spec.num_alloc_fprs);
    if (prog.needs_tls && prog.tls_vreg != kInvalidVReg && prog.tls_vreg >= nv)
        return fail("REGALLOC_TLS_PIN_VIOLATION");
    uint32_t req_callee_gpr = prog.needs_tls ? (1u << spec.tls_gpr) : 0u;
    uint32_t req_callee_fpr = 0u;
    if (spec.uses_pinned_const_reg && !prog.const_pool.empty())
        req_callee_gpr |= (1u << spec.const_pool_gpr);

    for (uint16_t v = 0u; v < nv; ++v) {
        const auto& vi = plan.vregs[v];
        if (vi.vreg != v || vi.bank != prog.vreg_bank(v))
            return fail("REGALLOC_VREG_META_MISMATCH");
        if (prog.needs_tls && v == prog.tls_vreg) {
            if (vi.spilled || plan.is_remat(v) || vi.phys_reg != spec.tls_gpr)
                return fail("REGALLOC_TLS_PIN_VIOLATION");
            continue;
        }
        if (plan.is_remat(v)) {
            const uint32_t di = plan.remat_def[v];
            if (v < prog.num_params || !vi.spilled || di >= ninst ||
                !is_remat_op(prog.insts[di]) || prog.insts[di].dst != v)
                return fail("REGALLOC_REMAT_INVALID");
            continue;
        }
        if (vi.spilled) {
            if (vi.spill_offset < 0 || (vi.spill_offset & 7) != 0 ||
                static_cast<uint32_t>(vi.spill_offset >> 3) >= plan.num_spill_slots)
                return fail("REGALLOC_SPILL_OFFSET_OOB");
            continue;
        }
        if (vi.phys_reg == 0xFFu) continue;
        if (vi.phys_reg >= 32u) return fail("REGALLOC_PHYS_REG_OOB");
        if (vi.bank == VRegBank::Gpr64) {
            if (((alloc_gpr_mask >> vi.phys_reg) & 1u) == 0u ||
                (prog.needs_tls && vi.phys_reg == spec.tls_gpr))
                return fail("REGALLOC_ILLEGAL_GPR");
            if ((spec.callee_saved_gpr_mask >> vi.phys_reg) & 1u)
                req_callee_gpr |= (1u << vi.phys_reg);
        } else {
            if (((alloc_fpr_mask >> vi.phys_reg) & 1u) == 0u)
                return fail("REGALLOC_ILLEGAL_FPR");
            if ((spec.callee_saved_fpr_mask >> vi.phys_reg) & 1u)
                req_callee_fpr |= (1u << vi.phys_reg);
        }
    }
    if ((plan.used_callee_gpr & req_callee_gpr) != req_callee_gpr ||
        (plan.used_callee_fpr & req_callee_fpr) != req_callee_fpr)
        return fail("REGALLOC_CALLEE_SAVE_MISSING");
    if (ninst == 0u || nv == 0u) return true;
    arena_vec<uint8_t> cov(arena);
    if (!cov.resize_zeroed(ninst)) return fail("COMPILE_ARENA_OOM");
    if (plan.layout[0].start != 0u || plan.layout[0].is_cold)
        return fail("REGALLOC_LAYOUT_INVALID");
    bool seen_cold = false;
    for (size_t p = 0u; p < plan.layout.size(); ++p) {
        const auto& blk = plan.layout[p];
        if ((seen_cold && !blk.is_cold) || blk.start > blk.end || blk.end > ninst ||
            (blk.fallthrough_lbl != 0xFFFFu && blk.fallthrough_lbl >= prog.num_labels))
            return fail("REGALLOC_LAYOUT_INVALID");
        seen_cold = blk.is_cold;
        bool seen_body = false;
        for (uint32_t k = blk.start; k < blk.end; ++k) {
            if (cov[k]++ != 0u || (prog.insts[k].op == MachOp::Label && seen_body))
                return fail("REGALLOC_LAYOUT_INVALID");
            seen_body = seen_body || (prog.insts[k].op != MachOp::Label);
        }
        if (blk.end < ninst && prog.insts[blk.end].op == MachOp::Jump &&
            p + 1u < plan.layout.size() &&
            block_heads_label(prog, plan.layout[p + 1u].start, plan.layout[p + 1u].end,
                              prog.insts[blk.end].target_label)) {
            cov[blk.end] = 1u;
        }
    }
    for (uint32_t k = 0u; k < ninst; ++k)
        if (cov[k] == 0u) return fail("REGALLOC_LAYOUT_INVALID");

    arena_vec<CfgBlock> bbs(arena);
    arena_vec<uint32_t> label_to_bb(arena);
    uint32_t req_out_args = 0u;
    if (!build_mach_cfg(prog, spec, bbs, label_to_bb, nullptr, req_out_args))
        return fail("COMPILE_ARENA_OOM");
    if (plan.max_out_stack_args < req_out_args) return fail("REGALLOC_OUT_ARGS_UNDERFLOW");

    for (uint32_t i = 0u; i < ninst; ++i) {
        const auto& ins = prog.insts[i];
        const auto sv = plan.call_saves[i];
        if (!is_returning_call(ins.op)) {
            if (sv.gpr != 0u || sv.fpr64 != 0u) return fail("REGALLOC_CALL_SAVE_INVALID");
            continue;
        }
        if ((sv.gpr & ~alloc_gpr_mask) != 0u || (sv.fpr64 & ~alloc_fpr_mask) != 0u ||
            uint32_t(std::popcount(sv.gpr) + std::popcount(sv.fpr64)) > plan.max_call_save_slots)
            return fail("REGALLOC_CALL_SAVE_INVALID");
        if (ins.dst != kInvalidVReg && ins.dst < nv && !plan.vregs[ins.dst].spilled) {
            const auto& dvi = plan.vregs[ins.dst];
            const uint32_t dbit = (dvi.phys_reg < 32u) ? (1u << dvi.phys_reg) : 0u;
            if ((dvi.bank == VRegBank::Gpr64 ? (sv.gpr & dbit) : (sv.fpr64 & dbit)) != 0u)
                return fail("REGALLOC_CALL_SAVE_INVALID");
        }
    }

    // Rideau-Leroy symbolic location-map fixed-point over GPR[0..31], FPR[0..31], and spill slots.
    const uint32_t nb = uint32_t(bbs.size());
    const size_t nlocs = 64u + size_t(plan.num_spill_slots);
    const size_t rwords = (size_t(nv) + 63u) / 64u;
    if (size_t(nb) > std::numeric_limits<size_t>::max() / nlocs ||
        size_t(nb) > std::numeric_limits<size_t>::max() / rwords) {
        arena.mark_oom();
        return fail("COMPILE_ARENA_OOM");
    }

    arena_vec<uint16_t> in_state(arena), cur_state(arena);
    arena_vec<uint64_t> in_remat(arena), cur_remat(arena);
    arena_vec<uint8_t> visited(arena);
    if (!in_state.resize(size_t(nb) * nlocs, kInvalidVReg) ||
        !cur_state.resize(nlocs, kInvalidVReg) ||
        !in_remat.resize_zeroed(size_t(nb) * rwords) ||
        !cur_remat.resize_zeroed(rwords) || !visited.resize_zeroed(nb))
        return fail("COMPILE_ARENA_OOM");

    auto loc_of = [&](uint16_t v) noexcept -> size_t {
        const auto& vi = plan.vregs[v];
        if (vi.spilled) return 64u + size_t(vi.spill_offset >> 3);
        return (vi.phys_reg < 32u)
            ? (size_t(vi.bank == VRegBank::Fpr64 ? 32u : 0u) + vi.phys_reg) : nlocs;
    };

    visited[0] = 1u;
    for (uint16_t p = 0u; p < prog.num_params && p < nv; ++p) {
        if (plan.vregs[p].live_start > plan.vregs[p].live_end) continue;
        const size_t loc = loc_of(p);
        if (loc >= nlocs) return fail("REGALLOC_UNASSIGNED_PARAM");
        if (in_state[loc] != kInvalidVReg) return fail("REGALLOC_PARAM_COLLISION");
        in_state[loc] = p;
    }

    auto step_block = [&](uint32_t b, bool verify_uses) noexcept -> bool {
        std::memcpy(cur_state.data(), &in_state[size_t(b) * nlocs], nlocs * sizeof(uint16_t));
        std::memcpy(cur_remat.data(), &in_remat[size_t(b) * rwords], rwords * sizeof(uint64_t));

        for (uint32_t i = bbs[b].start; i < bbs[b].end; ++i) {
            const auto& ins = prog.insts[i];
            if (ins.op == MachOp::Label) continue;
            if (verify_uses) {
                bool ok = true;
                for_each_use(prog, ins, [&](uint16_t u) {
                    if (!ok) return;
                    if (u >= nv) { ok = fail("REGALLOC_VREG_OOB"); return; }
                    if (plan.is_remat(u)) {
                        if (((cur_remat[u >> 6] >> (u & 63)) & 1ULL) == 0ULL)
                            ok = failf("REGALLOC_REMAT_NOT_DOM",
                                       "REGALLOC_REMAT_NOT_DOM_V%u_AT_%u", u, i);
                        return;
                    }
                    const size_t loc = loc_of(u);
                    if (loc >= nlocs || cur_state[loc] != u)
                        ok = failf("REGALLOC_USE_CLOBBERED",
                                   "REGALLOC_USE_CLOBBERED_V%u_AT_%u", u, i);
                });
                if (!ok) return false;
            }
            if (spec.arch == TargetArch::X86_64 &&
                (ins.op == MachOp::ShlI64 || ins.op == MachOp::SarI64) &&
                cur_state[1] != ins.rhs) {
                cur_state[1] = kInvalidVReg;
            }
            if (is_returning_call(ins.op)) {
                const CallSaveMasks abi_sv = compute_abi_saved_masks(prog, spec, opts, ins);
                const CallSaveMasks sv = plan.call_saves[i];
                const uint32_t pres_gpr = abi_sv.gpr | (sv.gpr & alloc_gpr_mask);
                const uint32_t pres_fpr = abi_sv.fpr64 | (sv.fpr64 & alloc_fpr_mask);
                for (uint8_t r = 0u; r < 32u; ++r) {
                    if (((pres_gpr >> r) & 1u) == 0u) cur_state[r] = kInvalidVReg;
                    if (((pres_fpr >> r) & 1u) == 0u) cur_state[32u + r] = kInvalidVReg;
                }
            }
            if (ins.dst != kInvalidVReg) {
                if (ins.dst >= nv) return fail("REGALLOC_VREG_OOB");
                if (plan.is_remat(ins.dst)) {
                    if (verify_uses && plan.remat_def[ins.dst] != i)
                        return fail("REGALLOC_REMAT_MULTI_DEF");
                    cur_remat[ins.dst >> 6] |= (1ULL << (ins.dst & 63));
                } else {
                    const size_t loc = loc_of(ins.dst);
                    if (loc >= nlocs)
                        return failf("REGALLOC_UNASSIGNED_DST",
                                     "REGALLOC_UNASSIGNED_DST_V%u_AT_%u", ins.dst, i);
                    cur_state[loc] = ins.dst;
                }
            }
        }
        return true;
    };

    for (bool chg = true; chg;) {
        chg = false;
        for (uint32_t b = 0u; b < nb; ++b) {
            if (!visited[b]) continue;
            if (!step_block(b, false)) return false;
            for (uint32_t s : {bbs[b].succ0, bbs[b].succ1}) {
                if (s >= nb) continue;
                uint16_t* dst_s = &in_state[size_t(s) * nlocs];
                uint64_t* dst_r = &in_remat[size_t(s) * rwords];
                if (!visited[s]) {
                    visited[s] = 1u;
                    std::memcpy(dst_s, cur_state.data(), nlocs * sizeof(uint16_t));
                    std::memcpy(dst_r, cur_remat.data(), rwords * sizeof(uint64_t));
                    chg = true;
                    continue;
                }
                for (size_t l = 0u; l < nlocs; ++l) {
                    if (dst_s[l] != kInvalidVReg && dst_s[l] != cur_state[l]) {
                        dst_s[l] = kInvalidVReg;
                        chg = true;
                    }
                }
                for (size_t w = 0u; w < rwords; ++w) {
                    const uint64_t m = dst_r[w] & cur_remat[w];
                    if (m != dst_r[w]) {
                        dst_r[w] = m;
                        chg = true;
                    }
                }
            }
        }
    }

    for (uint32_t b = 0u; b < nb; ++b) {
        if (visited[b] && !step_block(b, true)) return false;
    }
    return true;
}

} // namespace detail

CompiledArtifact compile_mach_program(
    const MachProgram& prog, TargetArch arch, CompileOptions opts,
    InspectArtifact* inspect_out) noexcept {
    CompiledArtifact out;
    out.arch = arch;
    compile_arena& arena = prog.arena();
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
    if (!detail::validate_allocated_program(prog, spec, opts, plan, out.error)) return out;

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
    if (!out.ok()) out = CompiledArtifact{.arch = arch, .error = out.error};
    return out;
}

CompiledArtifact compile_mach_program(
    const MachProgram& prog, TargetArch arch, InspectArtifact* inspect_out) noexcept {
    return compile_mach_program(
        prog, arch, CompileOptions{.simd_mode = default_simd_mode(arch)}, inspect_out);
}

} // namespace v16::substrate
