#pragma once

// ============================================================================
// Unified64 Register Allocator & Shared Emitter Utilities
// ----------------------------------------------------------------------------
// Computes backward-loop-closed live intervals, prefers callee-saved registers
// across hot calls while utilizing caller-saved registers before spilling, and
// derives exact per-call-site caller-saved preservation bitmasks.
// ============================================================================

#include "substrate/mach_ir.hpp"

#include <algorithm>
#include <array>
#include <cstring>

namespace fulmen::substrate::detail {

inline std::string hex_enc(const uint8_t* p, size_t n) {
    static constexpr char kH[] = "0123456789abcdef";
    std::string s;
    s.reserve(n * 2);
    for (size_t i = 0; i < n; ++i) {
        s.push_back(kH[p[i] >> 4]);
        s.push_back(kH[p[i] & 0xF]);
    }
    return s;
}

inline bool is_call_op(MachOp op) noexcept {
    return op == MachOp::CallConstPtrI64 || op == MachOp::CallRegI64 ||
           op == MachOp::CallConstPtrF64 || op == MachOp::CallConstPtrBoxF64 ||
           op == MachOp::CallSelfI64 || op == MachOp::CallSelfF64;
}

inline bool is_branch_op(MachOp op) noexcept {
    return op == MachOp::Jump || op == MachOp::BranchZero || op == MachOp::BranchNonZero ||
           op == MachOp::BranchCmpI64 || op == MachOp::BranchCmpImmI64 || op == MachOp::BranchCmpF64 ||
           op == MachOp::AddI64Ovf || op == MachOp::SubI64Ovf || op == MachOp::MulI64Ovf;
}

struct CallSaveMasks { uint32_t gpr = 0, fpr = 0; };
struct Fixup { uint32_t off = 0, di = 0; uint16_t lbl = 0; uint8_t kind = 0; };

struct AllocPlan {
    std::vector<VRegAllocationInfo> vregs;
    std::vector<CallSaveMasks> call_saves;
    uint32_t num_spill_slots = 0, max_call_save_slots = 0, used_callee_gpr = 0, used_callee_fpr = 0;
};

inline void note_use(std::vector<VRegAllocationInfo>& info, uint16_t v, uint32_t idx) {
    if (v != kInvalidVReg && v < info.size()) {
        if (idx < info[v].live_start) info[v].live_start = idx;
        if (idx > info[v].live_end) info[v].live_end = idx;
    }
}

inline AllocPlan allocate_registers(const MachProgram& prog, const RuntimeArchSpec& spec) {
    AllocPlan plan;
    const uint16_t nv = prog.num_vregs;
    const uint32_t ninst = uint32_t(prog.insts.size());
    plan.vregs.resize(nv);
    plan.call_saves.resize(ninst);
    for (uint16_t v = 0; v < nv; ++v)
        plan.vregs[v] = {v, prog.vreg_is_float[v], false, 0xFF, 0, ninst, 0};
    for (uint8_t p = 0; p < prog.num_params && p < nv; ++p)
        plan.vregs[p].live_start = 0;

    std::vector<uint32_t> label_pos(prog.num_labels, ninst), hot_calls;
    for (uint32_t i = 0; i < ninst; ++i) {
        const auto& ins = prog.insts[i];
        if (ins.op == MachOp::Label && ins.target_label < prog.num_labels)
            label_pos[ins.target_label] = i;
        if (is_call_op(ins.op) && !ins.is_cold_call)
            hot_calls.push_back(i);
        note_use(plan.vregs, ins.dst, i);
        note_use(plan.vregs, ins.lhs, i);
        note_use(plan.vregs, ins.rhs, i);
        note_use(plan.vregs, ins.fn_vreg, i);
        for (uint8_t k = 0; k < ins.num_call_args && k < 6; ++k)
            note_use(plan.vregs, ins.call_args[k], i);
    }

    for (bool chg = true; chg;) {
        chg = false;
        for (uint32_t i = 0; i < ninst; ++i) {
            const auto& ins = prog.insts[i];
            if (!is_branch_op(ins.op) || ins.target_label >= prog.num_labels) continue;
            const uint32_t tgt = label_pos[ins.target_label];
            if (tgt < i) {
                for (auto& vi : plan.vregs) {
                    if (vi.live_start <= tgt && vi.live_end >= tgt && vi.live_end < i) {
                        vi.live_end = i;
                        chg = true;
                    }
                }
            }
        }
    }

    if (spec.uses_pinned_const_reg && !prog.const_pool.empty())
        plan.used_callee_gpr |= (1u << spec.const_pool_gpr);

    std::vector<uint16_t> order;
    order.reserve(nv);
    for (uint16_t v = 0; v < nv; ++v)
        if (plan.vregs[v].live_start <= plan.vregs[v].live_end) order.push_back(v);
    std::sort(order.begin(), order.end(), [&](uint16_t a, uint16_t b) {
        return plan.vregs[a].live_start < plan.vregs[b].live_start;
    });

    auto run_bank = [&](bool flt, const uint8_t* regs, uint8_t nregs, uint32_t cmask, uint32_t& used_c) {
        std::array<uint32_t, 32> free_after{};
        std::array<bool, 32> used{};
        for (uint16_t v : order) {
            auto& vi = plan.vregs[v];
            if (vi.is_float != flt) continue;
            bool xcall = false;
            for (uint32_t cp : hot_calls)
                if (vi.live_start < cp && cp < vi.live_end) { xcall = true; break; }
            int ch = -1;
            if (xcall && cmask != 0) {
                for (uint8_t k = 0; k < nregs; ++k) {
                    uint8_t r = regs[k];
                    if (!((cmask >> r) & 1u)) continue;
                    if (!used[r] || free_after[r] < vi.live_start) { ch = r; break; }
                }
            }
            if (ch < 0) {
                for (uint8_t k = 0; k < nregs; ++k) {
                    uint8_t r = regs[k];
                    if (xcall && ((cmask >> r) & 1u)) continue;
                    if (!used[r] || free_after[r] < vi.live_start) { ch = r; break; }
                }
            }
            if (ch >= 0) {
                vi.phys_reg = uint8_t(ch);
                used[ch] = true;
                free_after[ch] = vi.live_end;
                if ((cmask >> ch) & 1u) used_c |= (1u << ch);
            } else {
                vi.spilled = true;
                vi.spill_offset = int32_t(plan.num_spill_slots++) * 8;
            }
        }
    };
    run_bank(false, spec.alloc_gprs.data(), spec.num_alloc_gprs, spec.callee_saved_gpr_mask, plan.used_callee_gpr);
    run_bank(true, spec.alloc_fprs.data(), spec.num_alloc_fprs, spec.callee_saved_fpr_mask, plan.used_callee_fpr);

    for (uint32_t i = 0; i < ninst; ++i) {
        const auto& ins = prog.insts[i];
        if (!is_call_op(ins.op)) continue;
        uint32_t gm = 0, fm = 0;
        for (const auto& vi : plan.vregs) {
            if (vi.spilled || vi.phys_reg == 0xFF || vi.vreg == ins.dst) continue;
            if (vi.live_start < i && i < vi.live_end) {
                if (!vi.is_float && !((spec.callee_saved_gpr_mask >> vi.phys_reg) & 1u))
                    gm |= (1u << vi.phys_reg);
                else if (vi.is_float && !((spec.callee_saved_fpr_mask >> vi.phys_reg) & 1u))
                    fm |= (1u << vi.phys_reg);
            }
        }
        plan.call_saves[i] = {gm, fm};
        uint32_t cnt = uint32_t(__builtin_popcount(gm) + __builtin_popcount(fm));
        if (cnt > plan.max_call_save_slots) plan.max_call_save_slots = cnt;
    }
    return plan;
}

void compile_arm64(const MachProgram& prog, const RuntimeArchSpec& spec, const AllocPlan& plan, CompiledArtifact& out, bool dis);
void compile_x86_64(const MachProgram& prog, const RuntimeArchSpec& spec, const AllocPlan& plan, CompiledArtifact& out, bool dis);

} // namespace fulmen::substrate::detail
