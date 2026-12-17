// SPDX-License-Identifier: MIT
#pragma once

// Internal Unified64 IR verifier, register allocator, parallel move resolver, and emitters.

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <type_traits>

#include "substrate/mach_ir.hpp"

namespace v16::substrate::detail {

inline constexpr uint32_t K_NO_REMAT = 0xFFFFFFFFu;

struct CallSaveMasks {
    uint32_t gpr   = 0;
    uint32_t fpr64 = 0;
};
static_assert(std::is_trivially_copyable_v<CallSaveMasks>);

struct Fixup {
    uint32_t off  = 0;
    uint32_t di   = 0;
    uint16_t lbl  = 0;
    uint8_t  kind = 0;
};
static_assert(std::is_trivially_copyable_v<Fixup>);

struct LayoutBlock {
    uint32_t start           = 0;
    uint32_t end             = 0;
    uint16_t fallthrough_lbl = 0xFFFF;
    bool     is_cold         = false;
};
static_assert(std::is_trivially_copyable_v<LayoutBlock>);

struct AllocPlan {
    arena_vec<VRegAllocationInfo> vregs;
    arena_vec<uint32_t>           remat_def;
    arena_vec<CallSaveMasks>      call_saves;
    arena_vec<LayoutBlock>        layout;
    uint32_t                      num_spill_slots     = 0;
    uint32_t                      max_call_save_slots = 0;
    uint32_t                      max_out_stack_args  = 0;
    uint32_t                      used_callee_gpr     = 0;
    uint32_t                      used_callee_fpr     = 0;

    explicit AllocPlan(compile_arena& arena) noexcept :
        vregs(arena), remat_def(arena), call_saves(arena), layout(arena) {}

    [[nodiscard]] bool is_remat(uint16_t v) const noexcept {
        return v < remat_def.size() && remat_def[v] != K_NO_REMAT;
    }
    [[nodiscard]] uint8_t dst_reg(uint16_t v, uint8_t sc) const noexcept {
        return vregs[v].spilled ? sc : vregs[v].phys_reg;
    }
};

struct MoveLoc {
    enum class Kind : uint8_t { Reg = 0, Mem = 1, Remat = 2 };
    Kind    kind   = Kind::Reg;
    uint8_t reg    = 0;
    int32_t offset = 0;
    uint8_t tag    = 0;

    [[nodiscard]] constexpr bool operator==(const MoveLoc& o) const noexcept {
        if (kind != o.kind) return false;
        return kind == Kind::Reg ? reg == o.reg : (offset == o.offset && tag == o.tag);
    }
};

struct ParallelMove {
    MoveLoc dst;
    MoveLoc src;
};

/// Resolve parallel register/memory moves into an ordered sequential schedule using scratch_reg.
template<typename EmitFn>
void resolve_parallel_moves(
    std::span<ParallelMove> moves, uint8_t scratch_reg, EmitFn&& emit_one
) noexcept {
    size_t n = 0;
    for (const auto& mv : moves) {
        if (!(mv.dst == mv.src)) moves[n++] = mv;
    }
    const MoveLoc tmp{MoveLoc::Kind::Reg, scratch_reg, 0, 0};
    while (n > 0u) {
        size_t ready = n;
        for (size_t i = 0; i < n; ++i) {
            bool busy = false;
            for (size_t j = 0; j < n && !busy; ++j) busy = (moves[j].src == moves[i].dst);
            if (!busy) {
                ready = i;
                break;
            }
        }
        if (ready < n) {
            const ParallelMove m = moves[ready];
            moves[ready]         = moves[--n];
            emit_one(m.dst, m.src);
            continue;
        }
        const MoveLoc start = moves[0].dst;
        emit_one(tmp, start);
        for (MoveLoc cur = start; n > 0u;) {
            size_t k = 0;
            while (k < n && !(moves[k].dst == cur)) ++k;
            if (k == n) break;
            const MoveLoc nxt = moves[k].src;
            moves[k]          = moves[--n];
            if (nxt == start) {
                emit_one(cur, tmp);
                break;
            }
            emit_one(cur, nxt);
            cur = nxt;
        }
    }
}

enum class AbiMoveDir : uint8_t { Params = 0, CallArgs = 1 };

/// Emit ABI parameter entry or outgoing call argument moves across GPR and FPR banks.
template<typename Emitter, typename EmitFn>
void emit_abi_moves(
    AbiMoveDir                dir,
    const Emitter&            e,
    std::span<const uint16_t> args,
    uint8_t                   gpr_sc,
    uint8_t                   fpr_sc,
    EmitFn&&                  emit_pmove
) noexcept {
    ParallelMove gm[kMaxCallArgs]{};
    ParallelMove fm[kMaxCallArgs]{};
    size_t       ng = 0;
    size_t       nf = 0;
    uint8_t      gi = 0;
    uint8_t      fi = 0;
    uint8_t      si = 0;
    const bool   in = (dir == AbiMoveDir::Params);
    const size_t n
        = in ? (e.prog.num_params < e.prog.num_vregs ? e.prog.num_params : e.prog.num_vregs) :
               args.size();
    for (size_t i = 0; i < n; ++i) {
        const uint16_t v      = in ? static_cast<uint16_t>(i) : args[i];
        const bool     flt    = e.prog.vreg_bank(v) == VRegBank::Fpr64;
        const bool     in_reg = flt ? (fi < e.spec.num_arg_fprs) : (gi < e.spec.num_arg_gprs);
        const uint8_t  ar     = in_reg ? (flt ? e.spec.arg_fprs[fi++] : e.spec.arg_gprs[gi++]) : 0u;
        const MoveLoc  abi
            = in_reg ? MoveLoc{MoveLoc::Kind::Reg, ar, 0, 0} :
                       MoveLoc{MoveLoc::Kind::Mem, 0, int32_t(si++) * 8, uint8_t(in ? 1u : 2u)};
        const auto& vi = e.plan.vregs[v];
        if (in && vi.live_start > vi.live_end) continue;
        MoveLoc vloc = vi.spilled ? MoveLoc{MoveLoc::Kind::Mem, 0, vi.spill_offset, 0u} :
                                    MoveLoc{MoveLoc::Kind::Reg, vi.phys_reg, 0, 0};
        if (!in && e.plan.is_remat(v)) vloc = {MoveLoc::Kind::Remat, 0, int32_t(v), 0};
        (flt ? fm[nf++] : gm[ng++]) = in ? ParallelMove{vloc, abi} : ParallelMove{abi, vloc};
    }
    resolve_parallel_moves({gm, ng}, gpr_sc, [&](const MoveLoc& d, const MoveLoc& s) {
        emit_pmove(false, d, s);
    });
    resolve_parallel_moves({fm, nf}, fpr_sc, [&](const MoveLoc& d, const MoveLoc& s) {
        emit_pmove(true, d, s);
    });
}

std::string hex_enc(const uint8_t* p, size_t n);
bool        verify_mach_program(
    const MachProgram& prog, TargetArch arch, CompileOptions opts, const char*& err
) noexcept;
void allocate_registers(
    const MachProgram& prog, const RuntimeArchSpec& spec, CompileOptions opts, AllocPlan& plan
) noexcept;
bool validate_allocated_program(
    const MachProgram&     prog,
    const RuntimeArchSpec& spec,
    CompileOptions         opts,
    const AllocPlan&       plan,
    const char*&           err
) noexcept;
void serialize_deopt_meta(
    const MachProgram& prog,
    const AllocPlan&   plan,
    bool               is_x86_64,
    int32_t            spill_bias,
    int32_t            scratch_bias,
    uint8_t*           raw_cp_base
) noexcept;
void compile_arm64(
    const MachProgram&     prog,
    const RuntimeArchSpec& spec,
    const AllocPlan&       plan,
    CompiledArtifact&      out,
    InspectArtifact*       inspect_out
) noexcept;
void compile_x86_64(
    const MachProgram&     prog,
    const RuntimeArchSpec& spec,
    const AllocPlan&       plan,
    CompileOptions         opts,
    CompiledArtifact&      out,
    InspectArtifact*       inspect_out
) noexcept;

}   // namespace v16::substrate::detail
