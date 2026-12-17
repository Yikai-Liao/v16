// SPDX-License-Identifier: MIT
#include "reg_alloc.hpp"

#include <cstdio>
#include <cstring>

namespace v16::substrate::detail {

namespace {
struct Arm64Emitter {
    const MachProgram&       prog;
    const RuntimeArchSpec&   spec;
    const AllocPlan&         plan;
    CompiledArtifact&        out;
    InspectArtifact*         inspect_out;
    arena_vec<uint8_t>&      raw;
    arena_vec<Fixup>&        fxs;
    arena_vec<mach_pc_mark>& pc_marks;
    uint32_t cp_bytes = 0, spill_off = 0, scratch_off = 0, save_off = 0, ssa = 0, line = 0;

    [[nodiscard]] uint32_t code_pos() const noexcept { return uint32_t(raw.size() - cp_bytes); }
    void                   push_disasm(uint32_t off, const uint8_t b[4], std::string m) noexcept;
    uint32_t               emit32(uint32_t w, const char* m) noexcept;
    uint32_t emit32_reg(uint32_t w, const char* pfx, uint8_t d, bool flt, int s = -1) noexcept;
    uint32_t emit32_lbl(uint32_t w, const char* nm, uint16_t lbl) noexcept;
    void     mov_imm(uint8_t d, int64_t val) noexcept;
    void     emit_mem(
        uint32_t    opc_sc,
        uint32_t    opc_unsc,
        uint8_t     sh,
        uint8_t     rt,
        uint8_t     rn,
        int32_t     off,
        const char* nm
    ) noexcept;
    void    mov_r(uint8_t d, uint8_t s) noexcept;
    void    mov_f(uint8_t d, uint8_t s) noexcept;
    void    emit_slot_addr(uint8_t d, int32_t sym_off) noexcept;
    void    emit_remat_g(uint16_t v, uint8_t d) noexcept;
    void    emit_remat_f(uint16_t v, uint8_t d) noexcept;
    uint8_t ld_g(uint16_t v, uint8_t sc) noexcept;
    void    st_g(uint16_t v, uint8_t s) noexcept;
    uint8_t ld_f(uint16_t v, uint8_t sc) noexcept;
    void    st_f(uint16_t v, uint8_t s) noexcept;
    void    bcond(uint8_t cc, uint16_t lbl, const char* nm) noexcept;
};
}   // namespace

namespace {

bool encode_arm64_bitmask64(uint64_t val, uint32_t& out_bits) noexcept {
    if (val == 0 || val == ~0ULL) return false;
    uint32_t ones = 0, rot_left = 0;
    if ((val & 1ULL) == 0) {
        const uint32_t tz = static_cast<uint32_t>(__builtin_ctzll(val));
        const uint64_t sh = val >> tz;
        if ((sh & (sh + 1ULL)) != 0) return false;
        ones     = static_cast<uint32_t>(__builtin_popcountll(sh));
        rot_left = tz;
    } else {
        const uint64_t inv = ~val;
        const uint32_t tz  = static_cast<uint32_t>(__builtin_ctzll(inv));
        const uint64_t sh  = inv >> tz;
        if ((sh & (sh + 1ULL)) != 0) return false;
        const uint32_t zeros = static_cast<uint32_t>(__builtin_popcountll(sh));
        ones                 = 64u - zeros;
        rot_left             = (tz + zeros) & 63u;
    }
    const uint32_t immr = (64u - rot_left) & 63u;
    const uint32_t imms = ones - 1u;
    out_bits            = (immr << 16) | (imms << 10);
    return true;
}

}   // namespace

void Arm64Emitter::push_disasm(uint32_t off, const uint8_t b[4], std::string m) noexcept {
    if (!inspect_out) return;
    try {
        inspect_out->disasm.push_back({off, ssa, line, hex_enc(b, 4), std::move(m)});
    } catch (...) { out.error = "INSPECT_ALLOC_FAILED"; }
}

uint32_t Arm64Emitter::emit32(uint32_t w, const char* m) noexcept {
    const uint32_t off  = code_pos();
    const uint8_t  b[4] = {uint8_t(w), uint8_t(w >> 8), uint8_t(w >> 16), uint8_t(w >> 24)};
    (void)raw.append(b, 4);
    (void)pc_marks.push_back({off, ssa});
    if (inspect_out) [[unlikely]]
        push_disasm(off, b, std::string(m));
    return off;
}

uint32_t Arm64Emitter::emit32_reg(uint32_t w, const char* nm, uint8_t d, bool flt, int s) noexcept {
    if (!inspect_out) [[likely]]
        return emit32(w, nm);
    const auto dn = flt ? fpr_name(TargetArch::ARM64, d) : gpr_name(TargetArch::ARM64, d);
    const int  dl = static_cast<int>(dn.size());
    char       mbuf[48];
    if (s < 0) {
        std::snprintf(mbuf, sizeof(mbuf), "%s %.*s", nm, dl, dn.data());
    } else {
        const auto sr = static_cast<uint8_t>(s);
        const auto sn = flt ? fpr_name(TargetArch::ARM64, sr) : gpr_name(TargetArch::ARM64, sr);
        const int  sl = static_cast<int>(sn.size());
        std::snprintf(mbuf, sizeof(mbuf), "%s %.*s, %.*s", nm, dl, dn.data(), sl, sn.data());
    }
    return emit32(w, mbuf);
}

uint32_t Arm64Emitter::emit32_lbl(uint32_t w, const char* nm, uint16_t lbl) noexcept {
    if (!inspect_out) [[likely]]
        return emit32(w, nm);
    char mbuf[48];
    std::snprintf(mbuf, sizeof(mbuf), "%s L%u", nm, unsigned{lbl});
    return emit32(w, mbuf);
}

void Arm64Emitter::mov_imm(uint8_t d, int64_t val) noexcept {
    const uint64_t u = static_cast<uint64_t>(val);
    if (val < 0 && val >= -65536) {
        emit32_reg(0x92800000u | (uint32_t(~u & 0xFFFFu) << 5) | d, "movn", d, false);
        return;
    }
    emit32_reg(0xD2800000u | (uint32_t(u & 0xFFFFu) << 5) | d, "movz", d, false);
    for (uint32_t hw = 1; hw < 4; ++hw) {
        if (const uint16_t c = uint16_t((u >> (hw * 16)) & 0xFFFFu)) {
            emit32_reg(0xF2800000u | (hw << 21) | (uint32_t(c) << 5) | d, "movk", d, false);
        }
    }
}

void Arm64Emitter::emit_mem(
    uint32_t    opc_sc,
    uint32_t    opc_unsc,
    uint8_t     sh,
    uint8_t     rt,
    uint8_t     rn,
    int32_t     off,
    const char* nm
) noexcept {
    const int32_t unit = 1 << sh;
    if (off >= 0 && (off % unit == 0) && (off / unit < 4096)) {
        emit32(opc_sc | (uint32_t(off / unit) << 10) | (uint32_t(rn) << 5) | rt, nm);
    } else if (off >= -256 && off <= 255) {
        emit32(opc_unsc | ((uint32_t(off) & 0x1FFu) << 12) | (uint32_t(rn) << 5) | rt, nm);
    } else {
        mov_imm(8, int64_t(off));
        if (rn == 31u)
            emit32(0x8B2863E8u, "add x8, sp, x8");
        else
            emit32(0x8B080008u | (uint32_t(rn) << 5), "add x8");
        emit32(opc_sc | (8u << 5) | rt, nm);
    }
}

void Arm64Emitter::mov_r(uint8_t d, uint8_t s) noexcept {
    if (d != s) emit32_reg(0xAA0003E0u | (static_cast<uint32_t>(s) << 16) | d, "mov", d, false, s);
}

void Arm64Emitter::mov_f(uint8_t d, uint8_t s) noexcept {
    if (d != s) emit32_reg(0x1E604000u | (static_cast<uint32_t>(s) << 5) | d, "fmov", d, true, s);
}

void Arm64Emitter::emit_slot_addr(uint8_t d, int32_t sym_off) noexcept {
    const int32_t off = static_cast<int32_t>(scratch_off) + prog.resolve_slot_offset(sym_off);
    if (off >= 0 && off < 4096) {
        emit32(0x91000000u | (static_cast<uint32_t>(off) << 10) | (31u << 5) | d, "add slot_addr");
    } else {
        mov_imm(d, off);
        emit32(0x8B2063E0u | (static_cast<uint32_t>(d) << 16) | d, "add slot_addr");
    }
}

void Arm64Emitter::emit_remat_g(uint16_t v, uint8_t d) noexcept {
    const auto& def = prog.insts[plan.remat_def[v]];
    if (def.op == MachOp::MovImm64) {
        mov_imm(d, int64_t(def.imm64));
    } else if (def.op == MachOp::LoadConstPool) {
        const auto off = static_cast<int32_t>(def.const_idx * 8u);
        emit_mem(0xF9400000u, 0xF8400000u, 3, d, 20, off, "ldr x, [x20] remat");
    } else if (def.op == MachOp::StackSlotAddr) {
        emit_slot_addr(d, def.imm32);
    }
}

void Arm64Emitter::emit_remat_f(uint16_t v, uint8_t d) noexcept {
    const auto& def = prog.insts[plan.remat_def[v]];
    if (def.op == MachOp::LoadConstF64) {
        const auto off = static_cast<int32_t>(def.const_idx * 8u);
        emit_mem(0xFD400000u, 0xFC400000u, 3, d, 20, off, "ldr d, [x20] remat");
    }
}

uint8_t Arm64Emitter::ld_g(uint16_t v, uint8_t sc) noexcept {
    const auto& vi = plan.vregs[v];
    if (!vi.spilled) return vi.phys_reg;
    if (plan.is_remat(v)) {
        emit_remat_g(v, sc);
        return sc;
    }
    const int32_t off = static_cast<int32_t>(spill_off) + vi.spill_offset;
    emit_mem(0xF9400000u, 0xF8400000u, 3, sc, 31, off, "ldr spill_x");
    return sc;
}

void Arm64Emitter::st_g(uint16_t v, uint8_t s) noexcept {
    const auto& vi = plan.vregs[v];
    if (!vi.spilled) {
        mov_r(vi.phys_reg, s);
        return;
    }
    if (plan.is_remat(v)) return;
    const int32_t off = static_cast<int32_t>(spill_off) + vi.spill_offset;
    emit_mem(0xF9000000u, 0xF8000000u, 3, s, 31, off, "str spill_x");
}

uint8_t Arm64Emitter::ld_f(uint16_t v, uint8_t sc) noexcept {
    const auto& vi = plan.vregs[v];
    if (!vi.spilled) return vi.phys_reg;
    if (plan.is_remat(v)) {
        emit_remat_f(v, sc);
        return sc;
    }
    const int32_t off = static_cast<int32_t>(spill_off) + vi.spill_offset;
    emit_mem(0xFD400000u, 0xFC400000u, 3, sc, 31, off, "ldr spill_d");
    return sc;
}

void Arm64Emitter::st_f(uint16_t v, uint8_t s) noexcept {
    const auto& vi = plan.vregs[v];
    if (!vi.spilled) {
        mov_f(vi.phys_reg, s);
        return;
    }
    if (plan.is_remat(v)) return;
    const int32_t off = static_cast<int32_t>(spill_off) + vi.spill_offset;
    emit_mem(0xFD000000u, 0xFC000000u, 3, s, 31, off, "str spill_d");
}

void Arm64Emitter::bcond(uint8_t cc, uint16_t lbl, const char* nm) noexcept {
    const uint32_t di  = inspect_out ? static_cast<uint32_t>(inspect_out->disasm.size()) : 0u;
    const uint32_t off = emit32_lbl(0x54000000u | cc, nm, lbl);
    [[maybe_unused]] const bool ok = fxs.push_back({off, di, lbl, 1});
}

void compile_arm64(
    const MachProgram&     prog,
    const RuntimeArchSpec& spec,
    const AllocPlan&       plan,
    CompiledArtifact&      out,
    InspectArtifact*       inspect_out
) noexcept {
    compile_arena& arena    = prog.arena();
    const uint32_t cp_bytes = uint32_t(prog.const_pool.size() * sizeof(uint64_t));
    out.const_pool_bytes    = cp_bytes;
    out.entry_offset        = cp_bytes;

    arena_vec<uint8_t>      raw(arena);
    arena_vec<Fixup>        fxs(arena);
    arena_vec<uint32_t>     loff(arena);
    arena_vec<uint32_t>     tramp_relocs(arena);
    arena_vec<mach_pc_mark> pc_marks(arena);
    const uint16_t          deopt_bridge_lbl = prog.num_labels;
    const size_t            est_bytes        = size_t(cp_bytes) + prog.insts.size() * 8u + 128u;
    if (!raw.reserve(est_bytes) || !raw.resize_uninit(cp_bytes)
        || !pc_marks.reserve(prog.insts.size() * 2u + 16u)
        || !loff.resize(static_cast<size_t>(prog.num_labels) + 1u, 0xFFFFFFFFu)) {
        out.error = "COMPILE_ARENA_OOM";
        return;
    }
    for (size_t i = 0; i < prog.const_pool.size(); ++i) {
        std::memcpy(raw.data() + i * 8u, &prog.const_pool[i].raw_bits, 8u);
    }

    uint8_t sg[10];
    uint8_t nsg = 0;
    uint8_t sf[8];
    uint8_t nsf = 0;
    for (uint8_t r = 19; r <= 28; ++r) {
        if ((plan.used_callee_gpr >> r) & 1u) sg[nsg++] = r;
    }
    for (uint8_t r = 8; r <= 15; ++r) {
        if ((plan.used_callee_fpr >> r) & 1u) sf[nsf++] = r;
    }

    // Top-of-frame layout matching .eh_frame CFA = x29 + 16:
    //   [x29, x29 + 16)                  -> saved {x29, x30} at caller_sp - 16
    //   [sp, x29) = sub_bytes (16B-algn) -> out_args, callee saves, spills, scratch, call saves
    const uint32_t out_arg_bytes  = ((plan.max_out_stack_args * 8u) + 15u) & ~15u;
    const uint32_t callee_gpr_off = out_arg_bytes;
    const uint32_t callee_fpr_off = callee_gpr_off + static_cast<uint32_t>(nsg) * 8u;
    const uint32_t spill_off      = (callee_fpr_off + static_cast<uint32_t>(nsf) * 8u + 15u) & ~15u;
    const uint32_t scratch_off    = spill_off + plan.num_spill_slots * 8u;
    const uint32_t save_off       = scratch_off + ((prog.scratch_bytes() + 7u) & ~7u);
    const uint32_t sub_bytes      = (save_off + plan.max_call_save_slots * 8u + 15u) & ~15u;
    serialize_deopt_meta(
        prog,
        plan,
        false,
        static_cast<int32_t>(spill_off),
        static_cast<int32_t>(scratch_off),
        raw.data()
    );

    Arm64Emitter e{
        prog,
        spec,
        plan,
        out,
        inspect_out,
        raw,
        fxs,
        pc_marks,
        cp_bytes,
        spill_off,
        scratch_off,
        save_off,
        0,
        0
    };

    auto emit_add_sp = [&](bool sub, uint32_t bytes) noexcept {
        if (bytes <= 4080u) {
            e.emit32(
                (sub ? 0xD10003FFu : 0x910003FFu) | ((bytes & 0xFFFu) << 10),
                sub ? "sub sp" : "add sp"
            );
        } else {
            e.mov_imm(16, bytes);
            e.emit32(sub ? 0xCB3063FFu : 0x8B3063FFu, sub ? "sub sp, sp, x16" : "add sp, sp, x16");
        }
    };

    e.emit32(0xA9BF7BFDu, "stp x29, x30, [sp, #-16]!");
    e.emit32(0x910003FDu, "mov x29, sp");
    if (sub_bytes > 0u) emit_add_sp(true, sub_bytes);

    for (uint8_t i = 0; i < nsg; ++i) {
        e.emit_mem(
            0xF9000000u,
            0xF8000000u,
            3,
            sg[i],
            31,
            static_cast<int32_t>(callee_gpr_off + i * 8u),
            "str callee_x"
        );
    }
    for (uint8_t j = 0; j < nsf; ++j) {
        e.emit_mem(
            0xFD000000u,
            0xFC000000u,
            3,
            sf[j],
            31,
            static_cast<int32_t>(callee_fpr_off + j * 8u),
            "str callee_d"
        );
    }
    if (!prog.const_pool.empty()) {
        const int64_t rel = -int64_t(raw.size());
        if (rel < -(1LL << 20) || rel >= (1LL << 20)) {
            out.error = "BRANCH_DISP_OVERFLOW_ARM64_ADR";
            return;
        }
        const auto rel32 = static_cast<int32_t>(rel);
        e.emit32(
            0x10000000u | ((uint32_t(rel32) & 3u) << 29) | ((uint32_t(rel32 >> 2) & 0x7FFFFu) << 5)
                | 20u,
            "adr x20, R_CONST"
        );
    }

    // `st` must be an AArch64 scaled unsigned-offset store base with bit 24 = 1 and opc[0] = 0
    // (STR Xt = 0xF9000000, STR Dt = 0xFD000000, STR Qt = 0x3D800000): setting bit 22 (0x00400000)
    // selects the matching LDR, and clearing bit 24 (- 0x01000000) yields unscaled STUR/LDUR.
    auto rw_mem = [&](uint32_t    st,
                      bool        ld,
                      uint8_t     sh,
                      uint8_t     r,
                      int32_t     off,
                      const char* nm,
                      uint8_t     rn = 31u) noexcept {
        const uint32_t sc = st | (ld ? 0x00400000u : 0u);
        e.emit_mem(sc, sc - 0x01000000u, sh, r, rn, off, nm);
    };
    auto emit_pmove = [&](bool flt, const MoveLoc& dst, const MoveLoc& src) noexcept {
        struct FrameAddr {
            uint8_t base;
            int32_t off;
        };
        auto addr = [&](const MoveLoc& m) noexcept -> FrameAddr {
            if (m.tag == 2u) return {31u, m.offset};
            if (m.tag == 1u) return {29u, 16 + m.offset};
            return {31u, static_cast<int32_t>(spill_off) + m.offset};
        };
        const uint32_t st        = flt ? 0xFD000000u : 0xF9000000u;
        auto           load_into = [&](uint8_t r) noexcept {
            if (src.kind == MoveLoc::Kind::Reg) {
                flt ? e.mov_f(r, src.reg) : e.mov_r(r, src.reg);
            } else if (src.kind == MoveLoc::Kind::Remat) {
                const auto rv = static_cast<uint16_t>(src.offset);
                flt ? e.emit_remat_f(rv, r) : e.emit_remat_g(rv, r);
            } else {
                const FrameAddr a = addr(src);
                rw_mem(st, true, 3, r, a.off, flt ? "ldr pmove_d" : "ldr pmove_x", a.base);
            }
        };
        if (dst.kind == MoveLoc::Kind::Reg) return load_into(dst.reg);
        const uint8_t sreg = (src.kind == MoveLoc::Kind::Reg) ? src.reg : 16u;
        if (src.kind != MoveLoc::Kind::Reg) load_into(16u);
        const FrameAddr da = addr(dst);
        rw_mem(st, false, 3, sreg, da.off, flt ? "str pmove_d" : "str pmove_x", da.base);
    };
    auto xfer_call_saves = [&](bool ld, const CallSaveMasks& sv) noexcept {
        uint32_t sslot = 0;
        auto     soff  = [&]() noexcept { return static_cast<int32_t>(save_off + (sslot++) * 8u); };
        for (uint8_t r = 0; r < 31; ++r)
            if ((sv.gpr >> r) & 1u)
                rw_mem(0xF9000000u, ld, 3, r, soff(), ld ? "rest caller_x" : "save caller_x");
        for (uint8_t r = 0; r < 32; ++r)
            if ((sv.fpr64 >> r) & 1u)
                rw_mem(0xFD000000u, ld, 3, r, soff(), ld ? "rest caller_d" : "save caller_d");
    };
    emit_abi_moves(AbiMoveDir::Params, e, {}, 16u, 16u, emit_pmove);

    static constexpr uint8_t ARM64_ICC[10] = {0x0, 0x1, 0xB, 0xD, 0xC, 0xA, 0x3, 0x9, 0x8, 0x2};
    static constexpr uint8_t ARM64_FCC[6]  = {0x0, 0x1, 0x4, 0x9, 0xC, 0xA};

    auto emit_jmp = [&](uint16_t lbl) noexcept {
        const uint32_t di  = inspect_out ? uint32_t(inspect_out->disasm.size()) : 0u;
        const uint32_t off = e.emit32_lbl(0x14000000u, "b", lbl);
        (void)fxs.push_back({off, di, lbl, 0});
    };
    auto emit_epilogue = [&]() noexcept {
        for (uint8_t j = 0; j < nsf; ++j) {
            e.emit_mem(
                0xFD400000u,
                0xFC400000u,
                3,
                sf[j],
                31,
                static_cast<int32_t>(callee_fpr_off + j * 8u),
                "ldr callee_d"
            );
        }
        for (uint8_t i = 0; i < nsg; ++i) {
            e.emit_mem(
                0xF9400000u,
                0xF8400000u,
                3,
                sg[i],
                31,
                static_cast<int32_t>(callee_gpr_off + i * 8u),
                "ldr callee_x"
            );
        }
        if (sub_bytes > 0u) emit_add_sp(false, sub_bytes);
        e.emit32(0xA8C17BFDu, "ldp x29, x30, [sp], #16");
        e.emit32(0xD65F03C0u, "ret");
    };

    bool recorded_hot_end = false;
    for (const auto& blk : plan.layout) {
        if (blk.is_cold && !recorded_hot_end) {
            out.hot_code_bytes = e.code_pos();
            recorded_hot_end   = true;
        }
        for (uint32_t idx = blk.start; idx < blk.end; ++idx) {
            if (arena.oom()) {
                out.error = "COMPILE_ARENA_OOM";
                return;
            }
            const auto& ins = prog.insts[idx];
            e.ssa           = ins.ssa_id;
            e.line          = ins.py_line;
            switch (ins.op) {
            case MachOp::Label:
                if (ins.target_label < loff.size()) loff[ins.target_label] = e.code_pos();
                break;
            case MachOp::MovImm64: {
                if (plan.is_remat(ins.dst)) break;
                const uint8_t d = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg;
                e.mov_imm(d, int64_t(ins.imm64));
                if (plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d);
                break;
            }
            case MachOp::LoadConstPool: {
                if (plan.is_remat(ins.dst)) break;
                const uint8_t d = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg;
                e.emit_mem(
                    0xF9400000u, 0xF8400000u, 3, d, 20, int32_t(ins.const_idx * 8), "ldr x, [x20]"
                );
                if (plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d);
                break;
            }
            case MachOp::LoadConstF64: {
                if (plan.is_remat(ins.dst)) break;
                const uint8_t d = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg;
                e.emit_mem(
                    0xFD400000u, 0xFC400000u, 3, d, 20, int32_t(ins.const_idx * 8), "ldr d, [x20]"
                );
                if (plan.vregs[ins.dst].spilled) e.st_f(ins.dst, d);
                break;
            }
            case MachOp::MovReg: e.st_g(ins.dst, e.ld_g(ins.lhs, 16)); break;
            case MachOp::MovF64: e.st_f(ins.dst, e.ld_f(ins.lhs, 16)); break;
            case MachOp::StackSlotAddr: {
                if (plan.is_remat(ins.dst)) break;
                const uint8_t d = plan.dst_reg(ins.dst, 16);
                e.emit_slot_addr(d, ins.imm32);
                if (plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d);
                break;
            }
            case MachOp::LoadI64:
            case MachOp::LoadU32:
            case MachOp::LoadS32:
            case MachOp::LoadU16:
            case MachOp::LoadS16:
            case MachOp::LoadU8:
            case MachOp::LoadS8: {
                const uint8_t  b = e.ld_g(ins.lhs, 16), d = plan.dst_reg(ins.dst, 17);
                const uint32_t sc = (ins.op == MachOp::LoadI64) ? 0xF9400000u :
                                    (ins.op == MachOp::LoadU32) ? 0xB9400000u :
                                    (ins.op == MachOp::LoadS32) ? 0xB9800000u :
                                    (ins.op == MachOp::LoadU16) ? 0x79400000u :
                                    (ins.op == MachOp::LoadS16) ? 0x79800000u :
                                    (ins.op == MachOp::LoadS8)  ? 0x39800000u :
                                                                  0x39400000u;
                const uint8_t  sh = (ins.op == MachOp::LoadI64)                              ? 3u :
                                    (ins.op == MachOp::LoadU32 || ins.op == MachOp::LoadS32) ? 2u :
                                    (ins.op == MachOp::LoadU16 || ins.op == MachOp::LoadS16) ? 1u :
                                                                                               0u;
                const char*    mn = (ins.op == MachOp::LoadI64) ? "ldr x" :
                                    (ins.op == MachOp::LoadU32) ? "ldr w" :
                                    (ins.op == MachOp::LoadS32) ? "ldrsw" :
                                    (ins.op == MachOp::LoadU16) ? "ldrh" :
                                    (ins.op == MachOp::LoadS16) ? "ldrsh" :
                                    (ins.op == MachOp::LoadS8)  ? "ldrsb" :
                                                                  "ldrb";
                e.emit_mem(sc, sc - 0x01000000u, sh, d, b, ins.imm32, mn);
                if (plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d);
                break;
            }
            case MachOp::StoreI64:
            case MachOp::StoreI32:
            case MachOp::StoreI16:
            case MachOp::StoreU8: {
                const uint8_t  b = e.ld_g(ins.lhs, 16), v = e.ld_g(ins.rhs, 17);
                const uint32_t sc = (ins.op == MachOp::StoreI64) ? 0xF9000000u :
                                    (ins.op == MachOp::StoreI32) ? 0xB9000000u :
                                    (ins.op == MachOp::StoreI16) ? 0x79000000u :
                                                                   0x39000000u;
                const uint8_t  sh = (ins.op == MachOp::StoreI64) ? 3u :
                                    (ins.op == MachOp::StoreI32) ? 2u :
                                    (ins.op == MachOp::StoreI16) ? 1u :
                                                                   0u;
                const char*    mn = (ins.op == MachOp::StoreI64) ? "str x" :
                                    (ins.op == MachOp::StoreI32) ? "str w" :
                                    (ins.op == MachOp::StoreI16) ? "strh" :
                                                                   "strb";
                e.emit_mem(sc, sc - 0x01000000u, sh, v, b, ins.imm32, mn);
                break;
            }
            case MachOp::LoadF64: {
                const uint8_t b = e.ld_g(ins.lhs, 16);
                const uint8_t d = plan.dst_reg(ins.dst, 16);
                e.emit_mem(0xFD400000u, 0xFC400000u, 3, d, b, ins.imm32, "ldr d");
                if (plan.vregs[ins.dst].spilled) e.st_f(ins.dst, d);
                break;
            }
            case MachOp::LoadF32AsF64: {
                const uint8_t b = e.ld_g(ins.lhs, 16);
                const uint8_t d = plan.dst_reg(ins.dst, 16);
                e.emit_mem(0xBD400000u, 0xBC400000u, 2, d, b, ins.imm32, "ldr s");
                e.emit32(0x1E22C000u | (static_cast<uint32_t>(d) << 5) | d, "fcvt d, s");
                if (plan.vregs[ins.dst].spilled) e.st_f(ins.dst, d);
                break;
            }
            case MachOp::StoreF64: {
                const uint8_t b = e.ld_g(ins.lhs, 16);
                const uint8_t v = e.ld_f(ins.rhs, 16);
                e.emit_mem(0xFD000000u, 0xFC000000u, 3, v, b, ins.imm32, "str d");
                break;
            }
            case MachOp::StoreF64AsF32: {
                const uint8_t b = e.ld_g(ins.lhs, 16);
                const uint8_t v = e.ld_f(ins.rhs, 17);
                e.emit32(0x1E624000u | (static_cast<uint32_t>(v) << 5) | 16u, "fcvt s16, d");
                e.emit_mem(0xBD000000u, 0xBC000000u, 2, 16u, b, ins.imm32, "str s");
                break;
            }
            case MachOp::AddImmI64: {
                const uint8_t a   = e.ld_g(ins.lhs, 16);
                const uint8_t d   = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg;
                bool          sub = false;
                int64_t       v   = ins.imm32;
                if (v < 0) {
                    sub = true;
                    v   = -v;
                }
                if (v >= 0 && v < 4096) {
                    const uint32_t opc = sub ? 0xD1000000u : 0x91000000u;
                    e.emit32(
                        opc | (static_cast<uint32_t>(v) << 10) | (static_cast<uint32_t>(a) << 5)
                            | d,
                        sub ? "sub imm" : "add imm"
                    );
                } else {
                    e.mov_imm(17, ins.imm32);
                    e.emit32(0x8B110000u | (static_cast<uint32_t>(a) << 5) | d, "add imm");
                }
                if (plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d);
                break;
            }
            case MachOp::AndImmI64: {
                const uint8_t  a = e.ld_g(ins.lhs, 16),
                               d = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg;
                const uint64_t mask = uint64_t(int64_t(ins.imm32));
                uint32_t       bits = 0;
                if (mask == 0)
                    e.mov_imm(d, 0);
                else if (mask == ~0ULL)
                    e.mov_r(d, a);
                else if (encode_arm64_bitmask64(mask, bits))
                    e.emit32(0x92400000u | bits | (uint32_t(a) << 5) | d, "and imm");
                else {
                    e.mov_imm(17, int64_t(ins.imm32));
                    e.emit32(0x8A110000u | (uint32_t(a) << 5) | d, "and x17");
                }
                if (plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d);
                break;
            }
            case MachOp::ShiftImmI64: {
                const uint8_t  a  = e.ld_g(ins.lhs, 16),
                               d  = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg;
                const uint32_t sh = uint32_t(ins.imm32) & 63u;
                if (sh == 0)
                    e.mov_r(d, a);
                else if (ins.aux == uint8_t(ShiftKind::Shl))
                    e.emit32(
                        0xD3400000u | (((64u - sh) & 63u) << 16) | ((63u - sh) << 10)
                            | (uint32_t(a) << 5) | d,
                        "lsl imm"
                    );
                else if (ins.aux == uint8_t(ShiftKind::ShrU))
                    e.emit32(0xD340FC00u | (sh << 16) | (uint32_t(a) << 5) | d, "lsr imm");
                else
                    e.emit32(0x9340FC00u | (sh << 16) | (uint32_t(a) << 5) | d, "asr imm");
                if (plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d);
                break;
            }
            case MachOp::AddI64:
            case MachOp::SubI64:
            case MachOp::MulI64:
            case MachOp::AndI64:
            case MachOp::OrI64:
            case MachOp::XorI64:
            case MachOp::ShlI64:
            case MachOp::SarI64: {
                const auto    a   = static_cast<uint32_t>(e.ld_g(ins.lhs, 16));
                const auto    b   = static_cast<uint32_t>(e.ld_g(ins.rhs, 17));
                const uint8_t d   = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg;
                uint32_t      opc = 0x9AC02800u;
                if (ins.op == MachOp::AddI64)
                    opc = 0x8B000000u;
                else if (ins.op == MachOp::SubI64)
                    opc = 0xCB000000u;
                else if (ins.op == MachOp::MulI64)
                    opc = 0x9B007C00u;
                else if (ins.op == MachOp::AndI64)
                    opc = 0x8A000000u;
                else if (ins.op == MachOp::OrI64)
                    opc = 0xAA000000u;
                else if (ins.op == MachOp::XorI64)
                    opc = 0xCA000000u;
                else if (ins.op == MachOp::ShlI64)
                    opc = 0x9AC02000u;
                e.emit32_reg(opc | (b << 16) | (a << 5) | d, "alu", d, false);
                if (plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d);
                break;
            }
            case MachOp::NegI64: {
                const uint8_t a = e.ld_g(ins.lhs, 16),
                              d = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg;
                e.emit32_reg(0xCB0003E0u | (uint32_t(a) << 16) | d, "neg", d, false);
                if (plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d);
                break;
            }
            case MachOp::SelectI64: {
                const uint8_t rc = e.ld_g(ins.fn_vreg, 16);
                e.emit32(0xF100001Fu | (uint32_t(rc) << 5), "cmp cond, #0");
                const uint8_t a = e.ld_g(ins.lhs, 16), b = e.ld_g(ins.rhs, 17),
                              d = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg;
                e.emit32_reg(
                    0x9A801000u | (uint32_t(b) << 16) | (uint32_t(a) << 5) | d, "csel", d, false
                );
                if (plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d);
                break;
            }
            case MachOp::AddI64Ovf:
            case MachOp::SubI64Ovf: {
                const uint8_t a = e.ld_g(ins.lhs, 16), b = e.ld_g(ins.rhs, 17),
                              d = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg;
                e.emit32(
                    ((ins.op == MachOp::AddI64Ovf) ? 0xAB000000u : 0xEB000000u)
                        | (uint32_t(b) << 16) | (uint32_t(a) << 5) | d,
                    "adds/subs"
                );
                if (plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d);
                e.bcond(0x6u, ins.target_label, "b.vs");
                break;
            }
            case MachOp::MulI64Ovf: {
                const uint8_t a = e.ld_g(ins.lhs, 16), b = e.ld_g(ins.rhs, 17),
                              d = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg;
                e.emit32(0x9B407C00u | (uint32_t(b) << 16) | (uint32_t(a) << 5) | 8u, "smulh x8");
                e.emit32_reg(
                    0x9B007C00u | (uint32_t(b) << 16) | (uint32_t(a) << 5) | d, "mul", d, false
                );
                e.emit32(0xEB80FC1Fu | (uint32_t(d) << 16) | (8u << 5), "cmp x8, asr #63");
                if (plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d);
                e.bcond(0x1u, ins.target_label, "b.ne");
                break;
            }
            case MachOp::CvtI64ToF64: {
                const auto    a = static_cast<uint32_t>(e.ld_g(ins.lhs, 16));
                const uint8_t d = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg;
                e.emit32(0x9E620000u | (a << 5) | d, "scvtf");
                if (plan.vregs[ins.dst].spilled) e.st_f(ins.dst, d);
                break;
            }
            case MachOp::BitcastF64ToI64: {
                const auto    a = static_cast<uint32_t>(e.ld_f(ins.lhs, 16));
                const uint8_t d = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg;
                e.emit32(0x9E660000u | (a << 5) | d, "fmov x, d");
                if (plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d);
                break;
            }
            case MachOp::AddF64:
            case MachOp::SubF64:
            case MachOp::MulF64:
            case MachOp::DivF64: {
                const uint8_t  fa = e.ld_f(ins.lhs, 16), fb_r = e.ld_f(ins.rhs, 17),
                               fd = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg;
                const uint32_t opc
                    = ins.op == MachOp::AddF64 ?
                          0x1E602800u :
                          (ins.op == MachOp::SubF64 ?
                               0x1E603800u :
                               (ins.op == MachOp::MulF64 ? 0x1E600800u : 0x1E601800u));
                e.emit32_reg(
                    opc | (uint32_t(fb_r) << 16) | (uint32_t(fa) << 5) | fd, "fop", fd, true
                );
                if (plan.vregs[ins.dst].spilled) e.st_f(ins.dst, fd);
                break;
            }
            case MachOp::NegF64:
            case MachOp::SqrtF64:
            case MachOp::AbsF64: {
                const uint8_t  fa = e.ld_f(ins.lhs, 16),
                               fd = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg;
                const uint32_t opc = ins.op == MachOp::SqrtF64 ?
                                         0x1E61C000u :
                                         (ins.op == MachOp::AbsF64 ? 0x1E60C000u : 0x1E614000u);
                e.emit32_reg(opc | (uint32_t(fa) << 5) | fd, "funary", fd, true);
                if (plan.vregs[ins.dst].spilled) e.st_f(ins.dst, fd);
                break;
            }
            case MachOp::SelectF64: {
                const uint8_t rc = e.ld_g(ins.fn_vreg, 16);
                e.emit32(0xF100001Fu | (uint32_t(rc) << 5), "cmp cond, #0");
                const uint8_t fa = e.ld_f(ins.lhs, 16), fb_r = e.ld_f(ins.rhs, 17),
                              fd = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg;
                e.emit32_reg(
                    0x1E601C00u | (uint32_t(fb_r) << 16) | (uint32_t(fa) << 5) | fd,
                    "fcsel",
                    fd,
                    true
                );
                if (plan.vregs[ins.dst].spilled) e.st_f(ins.dst, fd);
                break;
            }
            case MachOp::CmpI64: {
                const uint8_t a = e.ld_g(ins.lhs, 16), b = e.ld_g(ins.rhs, 17),
                              d = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg;
                e.emit32(0xEB00001Fu | (uint32_t(b) << 16) | (uint32_t(a) << 5), "cmp");
                e.emit32(
                    0x9A9F07E0u | (uint32_t(ARM64_ICC[uint8_t(ins.cond)] ^ 1u) << 12) | d, "cset"
                );
                if (plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d);
                break;
            }
            case MachOp::CmpF64: {
                const uint8_t fa = e.ld_f(ins.lhs, 16), fb_r = e.ld_f(ins.rhs, 17),
                              d = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg;
                e.emit32(0x1E602000u | (uint32_t(fb_r) << 16) | (uint32_t(fa) << 5), "fcmp");
                e.emit32(
                    0x9A9F07E0u | (uint32_t(ARM64_FCC[uint8_t(ins.cond)] ^ 1u) << 12) | d, "cset"
                );
                if (plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d);
                break;
            }
            case MachOp::Jump: emit_jmp(ins.target_label); break;
            case MachOp::BranchZero:
            case MachOp::BranchNonZero: {
                const uint8_t  r  = e.ld_g(ins.lhs, 16);
                const bool     nz = (ins.op == MachOp::BranchNonZero);
                const uint32_t di = inspect_out ? uint32_t(inspect_out->disasm.size()) : 0u;
                const uint32_t off
                    = e.emit32((nz ? 0xB5000000u : 0xB4000000u) | r, nz ? "cbnz" : "cbz");
                (void)fxs.push_back({off, di, ins.target_label, 1});
                break;
            }
            case MachOp::BranchCmpI64: {
                const uint8_t a = e.ld_g(ins.lhs, 16), b = e.ld_g(ins.rhs, 17);
                e.emit32(0xEB00001Fu | (uint32_t(b) << 16) | (uint32_t(a) << 5), "cmp");
                e.bcond(ARM64_ICC[uint8_t(ins.cond)], ins.target_label, "b.cc");
                break;
            }
            case MachOp::BranchCmpImmI64: {
                const uint8_t a = e.ld_g(ins.lhs, 16);
                if (ins.imm32 >= 0 && ins.imm32 < 4096)
                    e.emit32(
                        0xF100001Fu | (uint32_t(ins.imm32) << 10) | (uint32_t(a) << 5), "cmp imm"
                    );
                else {
                    e.mov_imm(17, ins.imm32);
                    e.emit32(0xEB11001Fu | (uint32_t(a) << 5), "cmp");
                }
                e.bcond(ARM64_ICC[uint8_t(ins.cond)], ins.target_label, "b.cc");
                break;
            }
            case MachOp::BranchCmpF64: {
                const uint8_t fa = e.ld_f(ins.lhs, 16), fb_r = e.ld_f(ins.rhs, 17);
                e.emit32(0x1E602000u | (uint32_t(fb_r) << 16) | (uint32_t(fa) << 5), "fcmp");
                e.bcond(ARM64_FCC[uint8_t(ins.cond)], ins.target_label, "b.fcc");
                break;
            }
            case MachOp::CallConstPtrI64:
            case MachOp::CallConstPtrF64:
            case MachOp::CallConstPtrBoxF64:
            case MachOp::CallIndirectI64:
            case MachOp::CallSelfI64: {
                const auto sv      = plan.call_saves[idx];
                const auto args    = prog.call_args_of(ins);
                const bool ret_flt = mach_op_dst_bank(ins) == OpBank::Fpr64;

                xfer_call_saves(false, sv);
                const uint8_t indirect_source
                    = (ins.op == MachOp::CallIndirectI64) ? e.ld_g(ins.lhs, 17) : 17u;
                if (ins.op == MachOp::CallIndirectI64 && indirect_source != 17u) {
                    e.mov_r(17u, indirect_source);
                }
                emit_abi_moves(AbiMoveDir::CallArgs, e, args, 16u, 16u, emit_pmove);

                if (ins.op == MachOp::CallIndirectI64) {
                    e.emit32(0xD63F0220u, "blr x17");
                } else if (ins.op == MachOp::CallSelfI64) {
                    const int64_t dw = -static_cast<int64_t>(e.code_pos() / 4u);
                    if (dw < -(1LL << 25) || dw >= (1LL << 25)) {
                        out.error = "BRANCH_DISP_OVERFLOW_ARM64";
                        return;
                    }
                    const auto dw_u = static_cast<uint32_t>(static_cast<int32_t>(dw));
                    e.emit32(0x94000000u | (dw_u & 0x03FFFFFFu), "bl self");
                } else {
                    e.emit_mem(
                        0xF9400000u,
                        0xF8400000u,
                        3,
                        16,
                        20,
                        static_cast<int32_t>(ins.const_idx * 8u),
                        "ldr x16, [x20]"
                    );
                    e.emit32(0xD63F0200u, "blr x16");
                }

                if (ins.dst != kInvalidVReg) {
                    if (ret_flt)
                        e.mov_f(16, 0);
                    else
                        e.mov_r(16, 0);
                }
                xfer_call_saves(true, sv);
                if (ins.dst != kInvalidVReg) {
                    if (ret_flt)
                        e.st_f(ins.dst, 16);
                    else
                        e.st_g(ins.dst, 16);
                }
                break;
            }
            case MachOp::MemBarrier: {
                if (ins.aux == 1u) {
                    e.emit32(0xD50339BFu, "dmb ishld");
                } else {
                    e.emit32(0xD5033BBFu, "dmb ish");
                }
                break;
            }
            case MachOp::DeoptSpill: {
                e.mov_imm(16, ins.imm32);
                const uint32_t di
                    = inspect_out ? static_cast<uint32_t>(inspect_out->disasm.size()) : 0u;
                const uint32_t boff = e.emit32_lbl(0x94000000u, "bl", deopt_bridge_lbl);
                (void)fxs.push_back({boff, di, deopt_bridge_lbl, 0});
                break;
            }
            case MachOp::RetI64: {
                if (ins.lhs != kInvalidVReg) e.mov_r(0, e.ld_g(ins.lhs, 16));
                emit_epilogue();
                break;
            }
            case MachOp::RetF64: {
                if (ins.lhs != kInvalidVReg) e.mov_f(0, e.ld_f(ins.lhs, 16));
                emit_epilogue();
                break;
            }
            default: break;
            }
        }
        if (blk.fallthrough_lbl != 0xFFFF) emit_jmp(blk.fallthrough_lbl);
    }
    if (!prog.deopt_plans.empty()) {
        if (!recorded_hot_end) {
            out.hot_code_bytes = e.code_pos();
            recorded_hot_end   = true;
        }
        e.ssa                   = 0;
        e.line                  = 0;
        loff[deopt_bridge_lbl]  = e.code_pos();
        const uint32_t meta_off = static_cast<uint32_t>(prog.deopt_meta_cp_start) * 8u;
        if (meta_off < 4096u) {
            e.emit32(0x91000000u | (meta_off << 10) | (20u << 5) | 17u, "add x17, x20, #meta");
        } else {
            e.mov_imm(17, meta_off);
            e.emit32(0x8B110291u, "add x17, x20, x17");
        }
        const uint32_t toff = e.emit32(0x14000000u, "b slab_trampoline");
        (void)tramp_relocs.push_back(toff);
    }
    if (arena.oom()) {
        out.error = "COMPILE_ARENA_OOM";
        return;
    }
    if (!recorded_hot_end) out.hot_code_bytes = e.code_pos();

    uint8_t* const code_base = raw.data() + cp_bytes;
    const size_t   csz       = raw.size() - cp_bytes;
    for (const auto& fx : fxs) {
        if (fx.lbl >= loff.size() || loff[fx.lbl] == 0xFFFFFFFFu) {
            out.error = "UNRESOLVED_LABEL_ARM64";
            return;
        }
        if (size_t(fx.off) + 4u > csz) {
            out.error = "COMPILE_ARENA_OOM";
            return;
        }
        const int64_t dw = (int64_t(loff[fx.lbl]) - int64_t(fx.off)) / 4;
        if (fx.kind == 0) {
            if (dw < -(1LL << 25) || dw >= (1LL << 25)) {
                out.error = "BRANCH_DISP_OVERFLOW_ARM64";
                return;
            }
        } else {
            if (dw < -(1LL << 18) || dw >= (1LL << 18)) {
                out.error = "BRANCH_DISP_OVERFLOW_ARM64_COND";
                return;
            }
        }
        uint32_t w = 0;
        std::memcpy(&w, code_base + fx.off, 4);
        w |= (fx.kind == 0) ? (uint32_t(static_cast<int32_t>(dw)) & 0x03FFFFFFu) :
                              ((uint32_t(static_cast<int32_t>(dw)) & 0x7FFFFu) << 5);
        std::memcpy(code_base + fx.off, &w, 4);
        if (inspect_out && fx.di < inspect_out->disasm.size()) [[unlikely]] {
            try {
                inspect_out->disasm[fx.di].hex_bytes = hex_enc(code_base + fx.off, 4);
            } catch (...) {
                out.error = "INSPECT_ALLOC_FAILED";
                return;
            }
        }
    }
    out.raw_buffer   = raw.span();
    out.tramp_relocs = tramp_relocs.span();
    out.pc_marks     = pc_marks.span();
}

}   // namespace v16::substrate::detail
