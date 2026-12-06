#pragma once

// ============================================================================
// Unified64 IR Verifier, CFG Dataflow Liveness & Register Allocator
// ----------------------------------------------------------------------------
// 1. `verify_mach_program`: enforces GPR/FPR bank typing, vreg/label/const_pool
//    bounds, and scratch-frame bounds BEFORE emitting a single byte of code.
// 2. `allocate_registers`: computes exact CFG basic-block `live_in`/`live_out`
//    fixed-point dataflow (eliminating linear-interval holes on loops/diamonds)
//    and derives exact per-call caller-saved preservation masks.
// ============================================================================

#include "substrate/mach_ir.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <string>
#include <vector>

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

inline bool is_uncond_term(MachOp op) noexcept {
    return op == MachOp::Jump || op == MachOp::RetI64 || op == MachOp::RetF64;
}

inline bool verify_mach_program(const MachProgram& prog, std::string& err) {
    if (prog.vreg_is_float.size() != prog.num_vregs) {
        err = "VERIFY_VREG_TABLE_MISMATCH";
        return false;
    }
    if (prog.num_params > prog.num_vregs) { err = "VERIFY_PARAMS_OOB"; return false; }
    uint8_t pg = 0, pf = 0;
    for (uint8_t p = 0; p < prog.num_params; ++p) {
        if (prog.vreg_is_float[p]) ++pf; else ++pg;
    }
    if (pg > 6 || pf > 4) { err = "VERIFY_PARAM_ABI_CAP"; return false; }
    std::vector<bool> label_defined(prog.num_labels, false);

    auto dst_flt = [](MachOp op) -> int {
        switch (op) {
            case MachOp::LoadConstF64: case MachOp::MovF64: case MachOp::LoadF64:
            case MachOp::CvtI64ToF64: case MachOp::BitcastI64ToF64:
            case MachOp::AddF64: case MachOp::SubF64: case MachOp::MulF64: case MachOp::DivF64:
            case MachOp::NegF64: case MachOp::SqrtF64: case MachOp::AbsF64: case MachOp::SelectF64:
            case MachOp::CallConstPtrF64: case MachOp::CallSelfF64:
                return 1;
            default: return 0;
        }
    };
    auto lhs_flt = [](MachOp op) -> int {
        switch (op) {
            case MachOp::MovF64: case MachOp::CvtF64ToI64: case MachOp::BitcastF64ToI64:
            case MachOp::AddF64: case MachOp::SubF64: case MachOp::MulF64: case MachOp::DivF64:
            case MachOp::NegF64: case MachOp::SqrtF64: case MachOp::AbsF64: case MachOp::SelectF64:
            case MachOp::CmpF64: case MachOp::BranchCmpF64: case MachOp::RetF64:
                return 1;
            default: return 0;
        }
    };
    auto rhs_flt = [](MachOp op) -> int {
        switch (op) {
            case MachOp::StoreF64: case MachOp::AddF64: case MachOp::SubF64:
            case MachOp::MulF64: case MachOp::DivF64: case MachOp::SelectF64:
            case MachOp::CmpF64: case MachOp::BranchCmpF64:
                return 1;
            default: return 0;
        }
    };
    auto chk_v = [&](uint16_t v, bool want_flt, bool allow_any, uint32_t idx) -> bool {
        if (v == kInvalidVReg) return true;
        if (v >= prog.num_vregs) {
            err = "VERIFY_VREG_OOB_AT_" + std::to_string(idx);
            return false;
        }
        if (!allow_any && prog.vreg_is_float[v] != want_flt) {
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
        if (!chk_v(ins.dst, dst_flt(ins.op) != 0, false, i) ||
            !chk_v(ins.lhs, lhs_flt(ins.op) != 0, false, i) ||
            !chk_v(ins.rhs, rhs_flt(ins.op) != 0, false, i) ||
            !chk_v(ins.fn_vreg, false, false, i))
            return false;
        if (is_call_op(ins.op)) {
            if (ins.num_call_args > 6) { err = "VERIFY_CALL_ARITY_OOB"; return false; }
            uint8_t cg = 0, cf = 0;
            for (uint8_t k = 0; k < ins.num_call_args; ++k) {
                if (!chk_v(ins.call_args[k], false, true, i)) return false;
                if (ins.call_args[k] != kInvalidVReg) {
                    if (prog.vreg_is_float[ins.call_args[k]]) ++cf; else ++cg;
                }
            }
            if (cg > 6 || cf > 4) { err = "VERIFY_CALL_ABI_BANK_OOB"; return false; }
        }
    }

    for (uint32_t i = 0; i < prog.insts.size(); ++i) {
        const auto& ins = prog.insts[i];
        if (is_branch_op(ins.op) && !label_defined[ins.target_label]) {
            err = "VERIFY_UNBOUND_LABEL_L" + std::to_string(ins.target_label);
            return false;
        }
    }
    return true;
}

struct CallSaveMasks { uint32_t gpr = 0, fpr = 0; };
struct Fixup { uint32_t off = 0, di = 0; uint16_t lbl = 0; uint8_t kind = 0; };

struct AllocPlan {
    std::vector<VRegAllocationInfo> vregs;
    std::vector<CallSaveMasks> call_saves;
    uint32_t num_spill_slots = 0, max_call_save_slots = 0, used_callee_gpr = 0, used_callee_fpr = 0;
};

inline AllocPlan allocate_registers(const MachProgram& prog, const RuntimeArchSpec& spec) {
    AllocPlan plan;
    const uint16_t nv = prog.num_vregs;
    const uint32_t ninst = uint32_t(prog.insts.size());
    plan.vregs.resize(nv);
    plan.call_saves.resize(ninst);
    for (uint16_t v = 0; v < nv; ++v)
        plan.vregs[v] = {v, prog.vreg_is_float[v], false, 0xFF, 0, ninst, 0};

    if (ninst == 0 || nv == 0) return plan;

    const size_t words = (size_t(nv) + 63u) / 64u;
    std::vector<uint32_t> label_pos(prog.num_labels, ninst), all_calls;
    for (uint32_t i = 0; i < ninst; ++i) {
        const auto& ins = prog.insts[i];
        if (ins.op == MachOp::Label && ins.target_label < prog.num_labels)
            label_pos[ins.target_label] = i;
        if (is_call_op(ins.op))
            all_calls.push_back(i);
    }

    // Per-instruction exact backward dataflow liveness over the full CFG!
    std::vector<uint64_t> live_in(size_t(ninst) * words, 0ULL);
    std::vector<uint64_t> live_out(size_t(ninst) * words, 0ULL);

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

            std::vector<uint64_t> new_in(out_r, out_r + words);
            clr_bit(new_in.data(), ins.dst);
            set_bit(new_in.data(), ins.lhs);
            set_bit(new_in.data(), ins.rhs);
            set_bit(new_in.data(), ins.fn_vreg);
            for (uint8_t k = 0; k < ins.num_call_args && k < 6; ++k)
                set_bit(new_in.data(), ins.call_args[k]);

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
        touch(ins.lhs, i); bump_touch(ins.lhs);
        touch(ins.rhs, i); bump_touch(ins.rhs);
        touch(ins.fn_vreg, i); bump_touch(ins.fn_vreg);
        for (uint8_t k = 0; k < ins.num_call_args && k < 6; ++k) {
            touch(ins.call_args[k], i);
            bump_touch(ins.call_args[k]);
        }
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

    std::vector<uint32_t> hot_xcalls(nv, 0u);
    for (uint32_t cp : all_calls) {
        if (prog.insts[cp].is_cold_call) continue;
        const uint64_t* in_r  = &live_in[size_t(cp) * words];
        const uint64_t* out_r = &live_out[size_t(cp) * words];
        const uint16_t cdst = prog.insts[cp].dst;
        for (size_t w = 0; w < words; ++w) {
            uint64_t m = in_r[w] & out_r[w];
            while (m) {
                uint16_t v = uint16_t(w * 64 + unsigned(__builtin_ctzll(m)));
                if (v < nv && v != cdst) ++hot_xcalls[v];
                m &= (m - 1ULL);
            }
        }
    }

    std::vector<uint16_t> order;
    order.reserve(nv);
    for (uint16_t v = 0; v < nv; ++v)
        if (plan.vregs[v].live_start <= plan.vregs[v].live_end) order.push_back(v);
    std::sort(order.begin(), order.end(), [&](uint16_t a, uint16_t b) {
        const bool xa = hot_xcalls[a] > 0, xb = hot_xcalls[b] > 0;
        if (xa != xb) return xa > xb;
        if (xa && touch_cnt[a] != touch_cnt[b]) return touch_cnt[a] > touch_cnt[b];
        return plan.vregs[a].live_start < plan.vregs[b].live_start;
    });

    auto run_bank = [&](bool flt, const uint8_t* regs, uint8_t nregs, uint32_t cmask, uint32_t& used_c) {
        std::array<std::vector<std::pair<uint32_t, uint32_t>>, 32> occ{};
        auto can_use = [&](uint8_t r, uint32_t s, uint32_t e) -> bool {
            for (const auto& iv : occ[r])
                if (!(iv.second < s || e < iv.first)) return false;
            return true;
        };
        for (uint16_t v : order) {
            auto& vi = plan.vregs[v];
            if (vi.is_float != flt) continue;
            const uint32_t hc = hot_xcalls[v];
            int ch = -1;
            if (hc > 0 && cmask != 0) {
                for (uint8_t k = 0; k < nregs; ++k) {
                    uint8_t r = regs[k];
                    if (((cmask >> r) & 1u) && can_use(r, vi.live_start, vi.live_end)) { ch = r; break; }
                }
            }
            if (ch < 0 && (hc == 0 || hc * 2u < touch_cnt[v])) {
                for (uint8_t k = 0; k < nregs; ++k) {
                    uint8_t r = regs[k];
                    if (((cmask >> r) & 1u) != 0) continue;
                    if (can_use(r, vi.live_start, vi.live_end)) { ch = r; break; }
                }
            }
            if (ch < 0 && hc == 0 && cmask != 0) {
                for (uint8_t k = 0; k < nregs; ++k) {
                    uint8_t r = regs[k];
                    if (((cmask >> r) & 1u) && can_use(r, vi.live_start, vi.live_end)) { ch = r; break; }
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
        uint32_t gm = 0, fm = 0;
        for (const auto& vi : plan.vregs) {
            if (vi.spilled || vi.phys_reg == 0xFF || vi.vreg == ins.dst) continue;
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

void compile_arm64(const MachProgram& prog, const RuntimeArchSpec& spec, const AllocPlan& plan, CompiledArtifact& out, bool dis);
void compile_x86_64(const MachProgram& prog, const RuntimeArchSpec& spec, const AllocPlan& plan, CompiledArtifact& out, bool dis);

} // namespace fulmen::substrate::detail
