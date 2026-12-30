// SPDX-License-Identifier: MIT
#pragma once

// Internal Unified64 IR verifier, register allocator, parallel move resolver, and emitters.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <string>
#include <string_view>

#include "substrate/mach_ir.hpp"

namespace v16::substrate::detail {

inline constexpr uint32_t K_NO_REMAT = 0xFFFFFFFFu;

struct CallSaveMasks {
    uint32_t gpr = 0, fpr64 = 0;
};
struct Fixup {
    uint32_t off = 0, di = 0;
    uint16_t lbl  = 0;
    uint8_t  kind = 0;
};
struct LayoutBlock {
    uint32_t start = 0, end = 0;
    uint16_t fallthrough_lbl = 0xFFFF;
    bool     is_cold         = false;
};

struct AllocPlan {
    arena_vec<VRegAllocationInfo> vregs;
    arena_vec<uint32_t>           remat_def;
    arena_vec<CallSaveMasks>      call_saves;
    arena_vec<LayoutBlock>        layout;
    uint32_t num_spill_slots = 0, max_call_save_slots = 0, max_out_stack_args = 0;
    uint32_t used_callee_gpr = 0, used_callee_fpr = 0;

    explicit AllocPlan(compile_arena& a) noexcept :
        vregs(a), remat_def(a), call_saves(a), layout(a) {}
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
    MoveLoc dst, src;
};

/// Resolve parallel register/memory moves into a sequential schedule using scratch register sc.
template<typename EmitFn>
void resolve_parallel_moves(std::span<ParallelMove> mvs, uint8_t sc, EmitFn&& emit_one) noexcept {
    size_t n = 0;
    for (const auto& mv : mvs)
        if (!(mv.dst == mv.src)) mvs[n++] = mv;
    const MoveLoc tmp{MoveLoc::Kind::Reg, sc, 0, 0};
    while (n > 0u) {
        size_t rdy = n;
        for (size_t i = 0; i < n; ++i) {
            bool busy = false;
            for (size_t j = 0; j < n && !busy; ++j) busy = (mvs[j].src == mvs[i].dst);
            if (!busy) {
                rdy = i;
                break;
            }
        }
        if (rdy < n) {
            const auto m = mvs[rdy];
            mvs[rdy]     = mvs[--n];
            emit_one(m.dst, m.src);
            continue;
        }
        const MoveLoc st = mvs[0].dst;
        emit_one(tmp, st);
        for (MoveLoc cur = st; n > 0u;) {
            size_t k = 0;
            while (k < n && !(mvs[k].dst == cur)) ++k;
            if (k == n) break;
            const MoveLoc nxt = mvs[k].src;
            mvs[k]            = mvs[--n];
            if (nxt == st) {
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
template<typename Emitter>
void emit_abi_moves(
    AbiMoveDir dir, Emitter& e, std::span<const uint16_t> args, uint8_t gsc, uint8_t fsc
) noexcept {
    ParallelMove gm[kMaxCallArgs]{}, fm[kMaxCallArgs]{};
    size_t       ng = 0, nf = 0;
    uint8_t      gi = 0, fi = 0, si = 0;
    const bool   in = dir == AbiMoveDir::Params;
    const size_t np = e.prog.num_params < e.prog.num_vregs ? e.prog.num_params : e.prog.num_vregs;
    const size_t n  = in ? np : args.size();
    for (size_t i = 0; i < n; ++i) {
        const uint16_t v   = in ? uint16_t(i) : args[i];
        const bool     flt = e.prog.vreg_bank(v) == VRegBank::Fpr64;
        const bool     reg = flt ? (fi < e.spec.num_arg_fprs) : (gi < e.spec.num_arg_gprs);
        const uint8_t  ar  = reg ? (flt ? e.spec.arg_fprs[fi++] : e.spec.arg_gprs[gi++]) : 0u;
        const uint8_t  tag = in ? 1u : 2u;
        const MoveLoc  abi = reg ? MoveLoc{MoveLoc::Kind::Reg, ar, 0, 0} :
                                   MoveLoc{MoveLoc::Kind::Mem, 0, int32_t(si++) * 8, tag};
        const auto&    vi  = e.plan.vregs[v];
        if (in && vi.live_start > vi.live_end) continue;
        MoveLoc vl = vi.spilled ? MoveLoc{MoveLoc::Kind::Mem, 0, vi.spill_offset, 0u} :
                                  MoveLoc{MoveLoc::Kind::Reg, vi.phys_reg, 0, 0};
        if (!in && e.plan.is_remat(v)) vl = {MoveLoc::Kind::Remat, 0, int32_t(v), 0};
        (flt ? fm[nf++] : gm[ng++]) = in ? ParallelMove{vl, abi} : ParallelMove{abi, vl};
    }
    auto eg = [&](const MoveLoc& d, const MoveLoc& s) { e.pmove(false, d, s); };
    auto ef = [&](const MoveLoc& d, const MoveLoc& s) { e.pmove(true, d, s); };
    resolve_parallel_moves({gm, ng}, gsc, eg);
    resolve_parallel_moves({fm, nf}, fsc, ef);
}

std::string hex_enc(const uint8_t* p, size_t n);
[[nodiscard]] bool is_forbidden_nop_arm64(uint32_t word) noexcept;
[[nodiscard]] bool is_forbidden_nop_x86_64(const uint8_t* bytes, size_t len) noexcept;

/// Shared machine-code buffer, constant-pool initializer, and hot/cold block layout driver.
struct EmitBuf {
    const MachProgram&      prog;
    const RuntimeArchSpec&  spec;
    const AllocPlan&        plan;
    CompiledArtifact&       out;
    InspectArtifact*        insp;
    arena_vec<uint8_t>      raw;
    arena_vec<Fixup>        fxs;
    arena_vec<uint32_t>     loff, trelocs;
    arena_vec<mach_pc_mark> marks;
    uint32_t                cp_bytes, ssa = 0, line = 0;
    uint16_t                deopt_lbl;
    bool                    hot_done = false;

    EmitBuf(
        const MachProgram&     p,
        const RuntimeArchSpec& s,
        const AllocPlan&       pl,
        CompiledArtifact&      o,
        InspectArtifact*       io
    ) noexcept :
        prog(p), spec(s), plan(pl), out(o), insp(io), raw(p.arena()), fxs(p.arena()),
        loff(p.arena()), trelocs(p.arena()), marks(p.arena()),
        cp_bytes(uint32_t(p.const_pool.size() * 8u)), deopt_lbl(p.num_labels) {}

    [[nodiscard]] uint32_t code_pos() const noexcept { return uint32_t(raw.size() - cp_bytes); }
    [[nodiscard]] bool     fail_err(const char* e) noexcept {
        out.error = e;
        return false;
    }

    [[nodiscard]] bool init_cp() noexcept {
        out.const_pool_bytes = out.entry_offset = cp_bytes;
        if (!raw.reserve(size_t(cp_bytes) + prog.insts.size() * 8u + 128u)
            || !raw.resize_uninit(cp_bytes) || !marks.reserve(prog.insts.size() * 2u + 16u)
            || !loff.resize(size_t(prog.num_labels) + 1u, 0xFFFFFFFFu))
            return fail_err("COMPILE_ARENA_OOM");
        for (size_t i = 0; i < prog.const_pool.size(); ++i)
            std::memcpy(raw.data() + i * 8u, &prog.const_pool[i].raw_bits, 8u);
        return true;
    }

    void push_disasm(uint32_t off, const uint8_t* p, size_t n, std::string_view m) noexcept {
        if (!insp) return;
        try {
            insp->disasm.push_back({off, ssa, line, hex_enc(p, n), std::string(m)});
        } catch (...) { out.error = "INSPECT_ALLOC_FAILED"; }
    }

    void close_hot() noexcept {
        if (hot_done) return;
        out.hot_code_bytes = code_pos();
        hot_done           = true;
    }

    template<typename Self>
    [[nodiscard]] bool run_layout(Self& self) noexcept {
        for (const auto& blk : plan.layout) {
            if (blk.is_cold) close_hot();
            for (uint32_t idx = blk.start; idx < blk.end; ++idx) {
                if (prog.arena().oom()) return fail_err("COMPILE_ARENA_OOM");
                if (!self.emit_inst(prog.insts[idx], idx)) return false;
            }
            if (blk.fallthrough_lbl != 0xFFFF) self.jmp(blk.fallthrough_lbl);
        }
        return true;
    }

    void begin_deopt_stub() noexcept {
        close_hot();
        ssa = line      = 0;
        loff[deopt_lbl] = code_pos();
    }

    void finish_spans() noexcept {
        if (!hot_done) out.hot_code_bytes = code_pos();
        out.raw_buffer   = raw.span();
        out.tramp_relocs = trelocs.span();
        out.pc_marks     = marks.span();
    }
};

using ArchSpec = RuntimeArchSpec;
bool verify_mach_program(
    const MachProgram& p, TargetArch a, CompileOptions o, const char*& e
) noexcept;
void allocate_registers(
    const MachProgram& p, const ArchSpec& s, CompileOptions o, AllocPlan& pl
) noexcept;
bool validate_allocated_program(
    const MachProgram& p, const ArchSpec& s, CompileOptions o, const AllocPlan& pl, const char*& e
) noexcept;
void serialize_deopt_meta(
    const MachProgram& p, const AllocPlan& pl, bool x64, int32_t sb, int32_t scb, uint8_t* base
) noexcept;
void compile_arm64(
    const MachProgram& p,
    const ArchSpec&    s,
    const AllocPlan&   pl,
    CompiledArtifact&  o,
    InspectArtifact*   io
) noexcept;
void compile_x86_64(
    const MachProgram& p,
    const ArchSpec&    s,
    const AllocPlan&   pl,
    CompileOptions     opt,
    CompiledArtifact&  o,
    InspectArtifact*   io
) noexcept;

}   // namespace v16::substrate::detail
