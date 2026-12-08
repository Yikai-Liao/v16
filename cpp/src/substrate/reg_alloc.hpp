// SPDX-License-Identifier: MIT
#pragma once

// ============================================================================
// Unified64 IR Verifier, Hot/Cold Layout, BB Liveness, RegAlloc & Emitters
// ----------------------------------------------------------------------------
// Thin internal header declaring the separately compiled `reg_alloc.cpp`,
// `emit_arm64.cpp`, `emit_vec_arm64.cpp`, `emit_x86_64.cpp`, and
// `emit_vec_x86_64.cpp` TUs:
//   1. `verify_mach_program`: bank typing, (MachOp, VecElem, SimdMode) matrix,
//      vreg/label/const_pool/call_arg_pool, and 8B/32B scratch-frame validation.
//   2. `allocate_registers`: Maglev BB-granularity CFG liveness, MIR loop-depth
//      spill weights (10^depth, cold=0), JSC EarlyUse/LateDef + FixObviousSpills,
//      TPDE trivially-recomputable rematerialization (`ra_remat`), unified
//      FPR+Vec coloring with ARM64 v8..v15 `any_xcalls` rules, and exact
//      per-call `CallSaveMasks{gpr, fpr64, vec}`.
//   3. `resolve_parallel_moves`: QBE cycle-breaking parallel move resolver
//      eliminating `stage_base` stack round-trips on entry and calls.
//
// All scratch structures are arena-backed via `CompileArena` (zero heap allocs
// in Production).
// ============================================================================

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <type_traits>

#include "substrate/mach_ir.hpp"

namespace v16::substrate::detail {

inline constexpr uint32_t K_NO_REMAT = 0xFFFFFFFFu;

struct CallSaveMasks {
    uint32_t gpr = 0;
    uint32_t fpr64 = 0;
    uint32_t vec = 0;
};
static_assert(std::is_trivially_copyable_v<CallSaveMasks> &&
              std::is_trivially_destructible_v<CallSaveMasks>);

struct Fixup {
    uint32_t off = 0, di = 0;
    uint16_t lbl = 0;
    uint8_t kind = 0;
};
static_assert(std::is_trivially_copyable_v<Fixup> && std::is_trivially_destructible_v<Fixup>);

struct LayoutBlock {
    uint32_t start = 0;
    uint32_t end = 0;
    uint16_t fallthrough_lbl = 0xFFFF;
    bool is_cold = false;
};
static_assert(std::is_trivially_copyable_v<LayoutBlock> &&
              std::is_trivially_destructible_v<LayoutBlock>);

struct AllocPlan {
    ArenaVec<VRegAllocationInfo> vregs;
    ArenaVec<uint32_t> remat_def; // Defining instruction index for TPDE `ra_remat`, else `K_NO_REMAT`.
    ArenaVec<CallSaveMasks> call_saves;
    ArenaVec<LayoutBlock> layout;
    uint32_t num_spill_slots = 0;
    uint32_t num_vec_spill_slots = 0;
    uint32_t max_call_save_slots = 0;
    uint32_t max_vec_call_save_slots = 0;
    uint32_t max_out_stack_args = 0;
    uint32_t used_callee_gpr = 0;
    uint32_t used_callee_fpr = 0;
    uint32_t used_callee_vec = 0; // ARM64 q8..q15 bits used by Vec vregs (saved/restored as 128-bit q).
    bool uses_ymm256 = false;

    explicit AllocPlan(CompileArena& arena) noexcept
        : vregs(arena), remat_def(arena), call_saves(arena), layout(arena) {}

    [[nodiscard]] bool is_remat(uint16_t v) const noexcept {
        return v < remat_def.size() && remat_def[v] != K_NO_REMAT;
    }
    [[nodiscard]] uint8_t dst_reg(uint16_t v, uint8_t sc) const noexcept {
        return vregs[v].spilled ? sc : vregs[v].phys_reg;
    }
};

struct MoveLoc {
    enum class Kind : uint8_t { Reg = 0, Mem = 1, Remat = 2 };
    Kind kind = Kind::Reg;
    uint8_t reg = 0;
    int32_t offset = 0;
    uint8_t tag = 0;

    [[nodiscard]] constexpr bool operator==(const MoveLoc& o) const noexcept {
        if (kind != o.kind) return false;
        return (kind == Kind::Reg) ? (reg == o.reg) : (offset == o.offset && tag == o.tag);
    }
};
static_assert(std::is_trivially_copyable_v<MoveLoc> && std::is_trivially_destructible_v<MoveLoc>);

struct ParallelMove {
    MoveLoc dst;
    MoveLoc src;
};
static_assert(std::is_trivially_copyable_v<ParallelMove> &&
              std::is_trivially_destructible_v<ParallelMove>);

/**
 * QBE-style cycle-breaking parallel move resolver.
 *
 * Emits an equivalent sequential move list for parallel assignments `moves`
 * (with distinct `dst` locations) using `scratch_reg` solely to break pure
 * register permutation cycles, avoiding stack staging round-trips.
 */
template <typename EmitFn>
void resolve_parallel_moves(std::span<ParallelMove> moves, uint8_t scratch_reg,
                            EmitFn&& emit_one) noexcept {
    size_t n = 0;
    for (size_t i = 0; i < moves.size(); ++i) {
        if (!(moves[i].dst == moves[i].src)) {
            moves[n++] = moves[i];
        }
    }
    const MoveLoc tmp{MoveLoc::Kind::Reg, scratch_reg, 0, 0};

    while (n > 0u) {
        size_t ready = n;
        for (size_t i = 0; i < n; ++i) {
            bool read_by_other = false;
            for (size_t j = 0; j < n; ++j) {
                if (moves[j].src == moves[i].dst) {
                    read_by_other = true;
                    break;
                }
            }
            if (!read_by_other) {
                ready = i;
                break;
            }
        }
        if (ready < n) {
            const ParallelMove m = moves[ready];
            moves[ready] = moves[--n];
            emit_one(m.dst, m.src);
            continue;
        }
        // Every remaining pending move lies in a pure disjoint permutation cycle.
        const MoveLoc start = moves[0].dst;
        emit_one(tmp, start);
        MoveLoc cur = start;
        while (n > 0u) {
            size_t found = n;
            for (size_t k = 0; k < n; ++k) {
                if (moves[k].dst == cur) {
                    found = k;
                    break;
                }
            }
            if (found == n) break;
            const MoveLoc nxt = moves[found].src;
            moves[found] = moves[--n];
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

template<typename Emitter, typename EmitFn>
void emit_abi_moves(
    AbiMoveDir                dir,
    const Emitter&            e,
    std::span<const uint16_t> args,
    uint8_t                   gpr_sc,
    uint8_t                   fpr_sc,
    EmitFn&&                  emit_pmove
) noexcept {
    ParallelMove gm[kMaxCallArgs]{}, fm[kMaxCallArgs]{};
    size_t       ng = 0, nf = 0;
    uint8_t      gi = 0, fi = 0, si = 0;
    const bool   incoming = (dir == AbiMoveDir::Params);
    const size_t n
        = incoming ? (e.prog.num_params < e.prog.num_vregs ? e.prog.num_params : e.prog.num_vregs) :
                     args.size();
    auto reg_loc = [](uint8_t r) noexcept { return MoveLoc{MoveLoc::Kind::Reg, r, 0, 0}; };
    auto mem_loc
        = [](int32_t o, uint8_t t) noexcept { return MoveLoc{MoveLoc::Kind::Mem, 0, o, t}; };
    for (size_t i = 0; i < n; ++i) {
        const uint16_t v      = incoming ? static_cast<uint16_t>(i) : args[i];
        const bool     flt    = e.prog.vreg_bank(v) == VRegBank::Fpr64;
        const bool     in_reg = flt ? (fi < e.spec.num_arg_fprs) : (gi < e.spec.num_arg_gprs);
        const uint8_t  ar     = in_reg ? (flt ? e.spec.arg_fprs[fi++] : e.spec.arg_gprs[gi++]) : 0u;
        const int32_t  so     = in_reg ? 0 : static_cast<int32_t>(si++) * 8;
        const MoveLoc  abi    = in_reg ? reg_loc(ar) : mem_loc(so, incoming ? 1u : 2u);
        const auto&    vi     = e.plan.vregs[v];
        if (incoming && vi.live_start > vi.live_end) continue;
        MoveLoc vloc = vi.spilled ? mem_loc(vi.spill_offset, 0u) : reg_loc(vi.phys_reg);
        if (!incoming && e.plan.is_remat(v)) {
            vloc = {MoveLoc::Kind::Remat, 0, static_cast<int32_t>(v), 0};
        }
        (flt ? fm[nf++] : gm[ng++]) = incoming ? ParallelMove{vloc, abi} : ParallelMove{abi, vloc};
    }
    resolve_parallel_moves({gm, ng}, gpr_sc, [&](const MoveLoc& d, const MoveLoc& s) {
        emit_pmove(false, d, s);
    });
    resolve_parallel_moves({fm, nf}, fpr_sc, [&](const MoveLoc& d, const MoveLoc& s) {
        emit_pmove(true, d, s);
    });
}

std::string hex_enc(const uint8_t* p, size_t n);

bool verify_mach_program(const MachProgram& prog, TargetArch arch, CompileOptions opts,
                         const char*& err) noexcept;
void allocate_registers(const MachProgram& prog, const RuntimeArchSpec& spec, CompileOptions opts,
                        AllocPlan& plan) noexcept;

// Internal emitter contexts shared between scalar (`emit_*.cpp`) and SIMD (`emit_vec_*.cpp`) TUs.
struct Arm64Emitter {
    const MachProgram& prog;
    const RuntimeArchSpec& spec;
    const AllocPlan& plan;
    CompileOptions opts;
    CompiledArtifact& out;
    InspectArtifact* inspect_out;
    ArenaVec<uint8_t>& raw;
    ArenaVec<Fixup>& fxs;
    uint32_t cp_bytes = 0;
    uint32_t hdr = 0;
    uint32_t scratch_off = 0;
    uint32_t vec_scratch_off = 0;
    uint32_t vec_spill_off = 0;
    uint32_t save_off = 0;
    uint32_t vec_save_off = 0;
    uint32_t ssa = 0;
    uint32_t line = 0;

    [[nodiscard]] uint32_t code_pos() const noexcept { return uint32_t(raw.size() - cp_bytes); }
    void push_disasm(uint32_t off, const uint8_t b[4], std::string m) noexcept;
    uint32_t emit32(uint32_t w, const char* m) noexcept;
    uint32_t emit32_reg(uint32_t w, const char* pfx, uint8_t d, bool flt, int s = -1) noexcept;
    uint32_t emit32_lbl(uint32_t w, const char* nm, uint16_t lbl, bool bundle = false) noexcept;
    void mov_imm(uint8_t d, int64_t val) noexcept;
    void emit_mem(uint32_t opc_sc, uint32_t opc_unsc, uint8_t sh, uint8_t rt, uint8_t rn,
                  int32_t off, const char* nm) noexcept;
    void mov_r(uint8_t d, uint8_t s) noexcept;
    void mov_f(uint8_t d, uint8_t s) noexcept;
    void mov_v(uint8_t d, uint8_t s) noexcept;
    void emit_remat_g(uint16_t v, uint8_t d) noexcept;
    void emit_remat_f(uint16_t v, uint8_t d) noexcept;
    void emit_remat_v(uint16_t v, uint8_t d) noexcept;
    uint8_t ld_g(uint16_t v, uint8_t sc) noexcept;
    void st_g(uint16_t v, uint8_t s) noexcept;
    uint8_t ld_f(uint16_t v, uint8_t sc) noexcept;
    void st_f(uint16_t v, uint8_t s) noexcept;
    uint8_t ld_v(uint16_t v, uint8_t sc) noexcept;
    void st_v(uint16_t v, uint8_t s) noexcept;
    void bcond(uint8_t cc, uint16_t lbl, const char* nm) noexcept;
};

struct X64Emitter {
    const MachProgram& prog;
    const RuntimeArchSpec& spec;
    const AllocPlan& plan;
    CompileOptions opts;
    CompiledArtifact& out;
    InspectArtifact* inspect_out;
    ArenaVec<uint8_t>& raw;
    ArenaVec<Fixup>& fxs;
    bool use_vex = false;
    uint32_t cp_bytes = 0;
    int32_t spill_base = 0;
    int32_t scratch_low = 0;
    int32_t save_base = 0;
    uint32_t vec_base = 0;
    uint32_t vec_spill_base = 0;
    uint32_t vec_save_base = 0;
    uint32_t ssa = 0;
    uint32_t line = 0;

    [[nodiscard]] uint32_t code_pos() const noexcept { return uint32_t(raw.size() - cp_bytes); }
    [[nodiscard]] static constexpr uint8_t rex(bool w, uint8_t r, uint8_t b, uint8_t x = 0) noexcept {
        return uint8_t(0x40u | (w ? 8u : 0u) | (((r >> 3) & 1u) << 2) | (((x >> 3) & 1u) << 1) |
                       ((b >> 3) & 1u));
    }
    static size_t encode_vex_hdr(uint8_t* buf, bool l256, uint8_t pp, uint8_t mm, bool w, uint8_t r,
                                 uint8_t vvvv, uint8_t b, uint8_t x = 0) noexcept;

    void push_disasm(uint32_t off, const uint8_t* p, size_t n, std::string m) noexcept;
    uint32_t emit_v(const uint8_t* p, size_t n, const char* m) noexcept;
    uint32_t emit_b(std::initializer_list<uint8_t> bs, const char* m) noexcept;
    uint32_t emit_b_lbl(std::initializer_list<uint8_t> bs, const char* nm, uint16_t lbl) noexcept;
    uint32_t emit_b_bundle(std::initializer_list<uint8_t> bs, const char* pfx, uint16_t tgt) noexcept;

    void rex_rr(uint8_t op, uint8_t rf, uint8_t rmf, const char* m) noexcept;
    void sse_rr(uint8_t pfx, bool w, uint8_t op, uint8_t rf, uint8_t rmf, const char* m) noexcept;
    void sse_rri(uint8_t pfx, bool w, uint8_t op, uint8_t rf, uint8_t rmf, uint8_t imm8,
                 const char* m) noexcept;
    void vex_rr(bool l256, uint8_t pp, uint8_t mm, bool w, uint8_t op, uint8_t r, uint8_t vvvv,
                uint8_t rm, const char* m) noexcept;
    void vex_rri(bool l256, uint8_t pp, uint8_t mm, bool w, uint8_t op, uint8_t r, uint8_t vvvv,
                 uint8_t rm, uint8_t imm8, const char* m) noexcept;
    void emit_mem(uint8_t pfx, bool w, bool force_rex, uint8_t op1, uint8_t op2, bool two_op,
                  uint8_t rf, uint8_t base, int32_t disp, const char* m) noexcept;
    void vex_mem(bool l256, uint8_t pp, uint8_t mm, bool w, uint8_t op, uint8_t rf, uint8_t vvvv,
                 uint8_t base, int32_t disp, const char* m) noexcept;
    void emit_mov_imm64(uint8_t d, int32_t imm64, bool preserve_flags = false) noexcept;
    void emit_load_const_pool(uint8_t d, uint16_t const_idx) noexcept;
    void emit_load_const_f64(uint8_t d, uint16_t const_idx) noexcept;
    void emit_slot_addr(uint8_t d, int32_t sym_off) noexcept;
    void mov_f(uint8_t d, uint8_t s) noexcept;
    void load_f_mem(uint8_t d, uint8_t base, int32_t disp, const char* m) noexcept;
    void store_f_mem(uint8_t v, uint8_t base, int32_t disp, const char* m) noexcept;
    void mov_v(uint8_t d, uint8_t s) noexcept;
    void load_v_aligned(uint8_t d, uint8_t base, int32_t disp, const char* m) noexcept;
    void store_v_aligned(uint8_t v, uint8_t base, int32_t disp, const char* m) noexcept;
    void emit_remat_g(uint16_t v, uint8_t d, bool preserve_flags = false) noexcept;
    void emit_remat_f(uint16_t v, uint8_t d) noexcept;
    void emit_remat_v(uint16_t v, uint8_t d) noexcept;
    uint8_t ld_g(uint16_t v, uint8_t sc, bool preserve_flags = false) noexcept;
    void st_g(uint16_t v, uint8_t s) noexcept;
    uint8_t ld_f(uint16_t v, uint8_t sc) noexcept;
    void st_f(uint16_t v, uint8_t s) noexcept;
    uint8_t ld_v(uint16_t v, uint8_t sc) noexcept;
    void st_v(uint16_t v, uint8_t s) noexcept;
    void jcc32(uint8_t cc2, uint16_t lbl, const char* nm) noexcept;
};

void emit_vec_arm64(Arm64Emitter& e, const MachInst& ins) noexcept;
void emit_vec_x86_64(X64Emitter& e, const MachInst& ins) noexcept;

void compile_arm64(const MachProgram& prog, const RuntimeArchSpec& spec, const AllocPlan& plan,
                   CompileOptions opts, CompiledArtifact& out,
                   InspectArtifact* inspect_out) noexcept;
void compile_x86_64(const MachProgram& prog, const RuntimeArchSpec& spec, const AllocPlan& plan,
                    CompileOptions opts, CompiledArtifact& out,
                    InspectArtifact* inspect_out) noexcept;

} // namespace v16::substrate::detail
