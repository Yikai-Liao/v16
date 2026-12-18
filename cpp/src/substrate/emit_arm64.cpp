// SPDX-License-Identifier: MIT
#include "reg_alloc.hpp"

#include <cstdio>
#include <cstring>

namespace v16::substrate::detail {
namespace {

/// Encode a 64-bit logical immediate into AArch64 N=1 immr:imms bitfield format.
bool encode_arm64_bitmask64(uint64_t val, uint32_t& out_bits) noexcept {
    if (val == 0 || val == ~0ULL) return false;
    const bool     low0 = (val & 1ULL) == 0;
    const uint64_t base = low0 ? val : ~val;
    const uint32_t tz   = uint32_t(__builtin_ctzll(base));
    const uint64_t sh   = base >> tz;
    if ((sh & (sh + 1ULL)) != 0) return false;
    const uint32_t run  = uint32_t(__builtin_popcountll(sh));
    const uint32_t ones = low0 ? run : (64u - run);
    const uint32_t rot  = low0 ? tz : ((tz + run) & 63u);
    out_bits            = (((64u - rot) & 63u) << 16) | ((ones - 1u) << 10);
    return true;
}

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

    void push_disasm(uint32_t off, const uint8_t b[4], std::string m) noexcept {
        if (!inspect_out) return;
        try {
            inspect_out->disasm.push_back({off, ssa, line, hex_enc(b, 4), std::move(m)});
        } catch (...) { out.error = "INSPECT_ALLOC_FAILED"; }
    }

    uint32_t emit32(uint32_t w, const char* m) noexcept {
        const uint32_t off  = code_pos();
        const uint8_t  b[4] = {uint8_t(w), uint8_t(w >> 8), uint8_t(w >> 16), uint8_t(w >> 24)};
        (void)raw.append(b, 4);
        (void)pc_marks.push_back({off, ssa});
        if (inspect_out) push_disasm(off, b, std::string(m));
        return off;
    }

    uint32_t emit32_reg(uint32_t w, const char* nm, uint8_t d, bool flt, int s = -1) noexcept {
        if (!inspect_out) return emit32(w, nm);
        const auto dn = flt ? fpr_name(TargetArch::ARM64, d) : gpr_name(TargetArch::ARM64, d);
        char       mb[48];
        if (s < 0) {
            std::snprintf(mb, sizeof(mb), "%s %.*s", nm, int(dn.size()), dn.data());
        } else {
            const auto sn = flt ? fpr_name(TargetArch::ARM64, uint8_t(s)) :
                                  gpr_name(TargetArch::ARM64, uint8_t(s));
            std::snprintf(
                mb,
                sizeof(mb),
                "%s %.*s, %.*s",
                nm,
                int(dn.size()),
                dn.data(),
                int(sn.size()),
                sn.data()
            );
        }
        return emit32(w, mb);
    }

    uint32_t emit32_lbl(uint32_t w, const char* nm, uint16_t lbl) noexcept {
        if (!inspect_out) return emit32(w, nm);
        char mb[48];
        std::snprintf(mb, sizeof(mb), "%s L%u", nm, unsigned{lbl});
        return emit32(w, mb);
    }

    void mov_imm(uint8_t d, int64_t val) noexcept {
        const uint64_t u = uint64_t(val);
        if (val < 0 && val >= -65536) {
            emit32_reg(0x92800000u | (uint32_t(~u & 0xFFFFu) << 5) | d, "movn", d, false);
            return;
        }
        emit32_reg(0xD2800000u | (uint32_t(u & 0xFFFFu) << 5) | d, "movz", d, false);
        for (uint32_t hw = 1; hw < 4; ++hw)
            if (const auto c = uint16_t((u >> (hw * 16)) & 0xFFFFu))
                emit32_reg(0xF2800000u | (hw << 21) | (uint32_t(c) << 5) | d, "movk", d, false);
    }

    void mem(
        uint32_t sc, uint8_t sh, uint8_t rt, uint8_t rn, int32_t off, const char* nm
    ) noexcept {
        const int32_t unit = 1 << sh;
        if (off >= 0 && (off % unit == 0) && (off / unit < 4096)) {
            emit32(sc | (uint32_t(off / unit) << 10) | (uint32_t(rn) << 5) | rt, nm);
        } else if (off >= -256 && off <= 255) {
            emit32(
                (sc - 0x01000000u) | ((uint32_t(off) & 0x1FFu) << 12) | (uint32_t(rn) << 5) | rt, nm
            );
        } else {
            mov_imm(8, off);
            emit32(
                rn == 31u ? 0x8B2863E8u : (0x8B080008u | (uint32_t(rn) << 5)),
                rn == 31u ? "add x8, sp, x8" : "add x8"
            );
            emit32(sc | (8u << 5) | rt, nm);
        }
    }

    void mov_r(uint8_t d, uint8_t s) noexcept {
        if (d != s) emit32_reg(0xAA0003E0u | (uint32_t(s) << 16) | d, "mov", d, false, s);
    }
    void mov_f(uint8_t d, uint8_t s) noexcept {
        if (d != s) emit32_reg(0x1E604000u | (uint32_t(s) << 5) | d, "fmov", d, true, s);
    }

    void emit_slot_addr(uint8_t d, int32_t sym_off) noexcept {
        const int32_t off = int32_t(scratch_off) + prog.resolve_slot_offset(sym_off);
        if (off >= 0 && off < 4096) {
            emit32(0x91000000u | (uint32_t(off) << 10) | (31u << 5) | d, "add slot_addr");
        } else {
            mov_imm(d, off);
            emit32(0x8B2063E0u | (uint32_t(d) << 16) | d, "add slot_addr");
        }
    }

    void emit_remat_g(uint16_t v, uint8_t d) noexcept {
        const auto& def = prog.insts[plan.remat_def[v]];
        if (def.op == MachOp::MovImm64)
            mov_imm(d, def.imm64);
        else if (def.op == MachOp::LoadConstPool)
            mem(0xF9400000u, 3, d, 20, int32_t(def.const_idx * 8u), "ldr x, [x20] remat");
        else if (def.op == MachOp::StackSlotAddr)
            emit_slot_addr(d, def.imm32);
    }
    void emit_remat_f(uint16_t v, uint8_t d) noexcept {
        const auto& def = prog.insts[plan.remat_def[v]];
        if (def.op == MachOp::LoadConstF64)
            mem(0xFD400000u, 3, d, 20, int32_t(def.const_idx * 8u), "ldr d, [x20] remat");
    }

    uint8_t ld_g(uint16_t v, uint8_t sc) noexcept {
        const auto& vi = plan.vregs[v];
        if (!vi.spilled) return vi.phys_reg;
        if (plan.is_remat(v)) return emit_remat_g(v, sc), sc;
        return mem(0xF9400000u, 3, sc, 31, int32_t(spill_off) + vi.spill_offset, "ldr spill_x"), sc;
    }
    void st_g(uint16_t v, uint8_t s) noexcept {
        const auto& vi = plan.vregs[v];
        if (!vi.spilled) return mov_r(vi.phys_reg, s);
        if (!plan.is_remat(v))
            mem(0xF9000000u, 3, s, 31, int32_t(spill_off) + vi.spill_offset, "str spill_x");
    }
    uint8_t ld_f(uint16_t v, uint8_t sc) noexcept {
        const auto& vi = plan.vregs[v];
        if (!vi.spilled) return vi.phys_reg;
        if (plan.is_remat(v)) return emit_remat_f(v, sc), sc;
        return mem(0xFD400000u, 3, sc, 31, int32_t(spill_off) + vi.spill_offset, "ldr spill_d"), sc;
    }
    void st_f(uint16_t v, uint8_t s) noexcept {
        const auto& vi = plan.vregs[v];
        if (!vi.spilled) return mov_f(vi.phys_reg, s);
        if (!plan.is_remat(v))
            mem(0xFD000000u, 3, s, 31, int32_t(spill_off) + vi.spill_offset, "str spill_d");
    }

    void bcond(uint8_t cc, uint16_t lbl, const char* nm) noexcept {
        const uint32_t di = inspect_out ? uint32_t(inspect_out->disasm.size()) : 0u;
        (void)fxs.push_back({emit32_lbl(0x54000000u | cc, nm, lbl), di, lbl, 1});
    }
    void jmp(uint16_t lbl, uint32_t opc = 0x14000000u, const char* nm = "b") noexcept {
        const uint32_t di = inspect_out ? uint32_t(inspect_out->disasm.size()) : 0u;
        (void)fxs.push_back({emit32_lbl(opc, nm, lbl), di, lbl, 0});
    }
};

}   // namespace

/// Lower register-allocated Unified64 MachProgram into AArch64 machine code.
void compile_arm64(
    const MachProgram&     prog,
    const RuntimeArchSpec& spec,
    const AllocPlan&       plan,
    CompiledArtifact&      out,
    InspectArtifact*       inspect_out
) noexcept {
    compile_arena& arena = prog.arena();
    const uint32_t cpb   = uint32_t(prog.const_pool.size() * 8u);
    out.const_pool_bytes = out.entry_offset = cpb;

    arena_vec<uint8_t>      raw(arena);
    arena_vec<Fixup>        fxs(arena);
    arena_vec<uint32_t>     loff(arena), trelocs(arena);
    arena_vec<mach_pc_mark> marks(arena);
    const uint16_t          deopt_lbl = prog.num_labels;
    if (!raw.reserve(size_t(cpb) + prog.insts.size() * 8u + 128u) || !raw.resize_uninit(cpb)
        || !marks.reserve(prog.insts.size() * 2u + 16u)
        || !loff.resize(size_t(prog.num_labels) + 1u, 0xFFFFFFFFu)) {
        out.error = "COMPILE_ARENA_OOM";
        return;
    }
    for (size_t i = 0; i < prog.const_pool.size(); ++i)
        std::memcpy(raw.data() + i * 8u, &prog.const_pool[i].raw_bits, 8u);

    uint8_t sg[10], sf[8], nsg = 0, nsf = 0;
    for (uint8_t r = 19; r <= 28; ++r)
        if ((plan.used_callee_gpr >> r) & 1u) sg[nsg++] = r;
    for (uint8_t r = 8; r <= 15; ++r)
        if ((plan.used_callee_fpr >> r) & 1u) sf[nsf++] = r;

    const uint32_t cg_off      = ((plan.max_out_stack_args * 8u) + 15u) & ~15u;
    const uint32_t cf_off      = cg_off + uint32_t(nsg) * 8u;
    const uint32_t spill_off   = (cf_off + uint32_t(nsf) * 8u + 15u) & ~15u;
    const uint32_t scratch_off = spill_off + plan.num_spill_slots * 8u;
    const uint32_t save_off    = scratch_off + ((prog.scratch_bytes() + 7u) & ~7u);
    const uint32_t sub_bytes   = (save_off + plan.max_call_save_slots * 8u + 15u) & ~15u;
    serialize_deopt_meta(prog, plan, false, int32_t(spill_off), int32_t(scratch_off), raw.data());

    Arm64Emitter e{
        prog,
        spec,
        plan,
        out,
        inspect_out,
        raw,
        fxs,
        marks,
        cpb,
        spill_off,
        scratch_off,
        save_off,
        0,
        0
    };

    auto adj_sp = [&](bool sub) noexcept {
        if (sub_bytes == 0u) return;
        if (sub_bytes <= 4080u) {
            e.emit32(
                (sub ? 0xD10003FFu : 0x910003FFu) | ((sub_bytes & 0xFFFu) << 10),
                sub ? "sub sp" : "add sp"
            );
        } else {
            e.mov_imm(16, sub_bytes);
            e.emit32(sub ? 0xCB3063FFu : 0x8B3063FFu, sub ? "sub sp, sp, x16" : "add sp, sp, x16");
        }
    };

    e.emit32(0xA9BF7BFDu, "stp x29, x30, [sp, #-16]!");
    e.emit32(0x910003FDu, "mov x29, sp");
    adj_sp(true);
    for (uint8_t i = 0; i < nsg; ++i)
        e.mem(0xF9000000u, 3, sg[i], 31, int32_t(cg_off + i * 8u), "str callee_x");
    for (uint8_t j = 0; j < nsf; ++j)
        e.mem(0xFD000000u, 3, sf[j], 31, int32_t(cf_off + j * 8u), "str callee_d");
    if (!prog.const_pool.empty()) {
        const int64_t rel = -int64_t(raw.size());
        if (rel < -(1LL << 20) || rel >= (1LL << 20)) {
            out.error = "BRANCH_DISP_OVERFLOW_ARM64_ADR";
            return;
        }
        const auto r32 = int32_t(rel);
        e.emit32(
            0x10000000u | ((uint32_t(r32) & 3u) << 29) | ((uint32_t(r32 >> 2) & 0x7FFFFu) << 5)
                | 20u,
            "adr x20, R_CONST"
        );
    }

    auto pmove = [&](bool flt, const MoveLoc& dst, const MoveLoc& src) noexcept {
        auto base_of
            = [&](const MoveLoc& m) noexcept -> uint8_t { return m.tag == 1u ? 29u : 31u; };
        auto off_of = [&](const MoveLoc& m) noexcept -> int32_t {
            return m.tag == 2u ? m.offset :
                                 (m.tag == 1u ? 16 + m.offset : int32_t(spill_off) + m.offset);
        };
        const uint32_t st    = flt ? 0xFD000000u : 0xF9000000u;
        auto           ld_to = [&](uint8_t r) noexcept {
            if (src.kind == MoveLoc::Kind::Reg)
                flt ? e.mov_f(r, src.reg) : e.mov_r(r, src.reg);
            else if (src.kind == MoveLoc::Kind::Remat)
                flt ? e.emit_remat_f(uint16_t(src.offset), r) :
                      e.emit_remat_g(uint16_t(src.offset), r);
            else
                e.mem(
                    st | 0x00400000u,
                    3,
                    r,
                    base_of(src),
                    off_of(src),
                    flt ? "ldr pmove_d" : "ldr pmove_x"
                );
        };
        if (dst.kind == MoveLoc::Kind::Reg) return ld_to(dst.reg);
        const uint8_t sr = (src.kind == MoveLoc::Kind::Reg) ? src.reg : (ld_to(16u), uint8_t{16u});
        e.mem(st, 3, sr, base_of(dst), off_of(dst), flt ? "str pmove_d" : "str pmove_x");
    };
    auto xfer_saves = [&](bool ld, const CallSaveMasks& sv) noexcept {
        uint32_t       sl = 0;
        const uint32_t lb = ld ? 0x00400000u : 0u;
        for (uint8_t r = 0; r < 31; ++r)
            if ((sv.gpr >> r) & 1u)
                e.mem(
                    0xF9000000u | lb,
                    3,
                    r,
                    31,
                    int32_t(save_off + (sl++) * 8u),
                    ld ? "rest caller_x" : "save caller_x"
                );
        for (uint8_t r = 0; r < 32; ++r)
            if ((sv.fpr64 >> r) & 1u)
                e.mem(
                    0xFD000000u | lb,
                    3,
                    r,
                    31,
                    int32_t(save_off + (sl++) * 8u),
                    ld ? "rest caller_d" : "save caller_d"
                );
    };
    auto epilogue = [&]() noexcept {
        for (uint8_t j = 0; j < nsf; ++j)
            e.mem(0xFD400000u, 3, sf[j], 31, int32_t(cf_off + j * 8u), "ldr callee_d");
        for (uint8_t i = 0; i < nsg; ++i)
            e.mem(0xF9400000u, 3, sg[i], 31, int32_t(cg_off + i * 8u), "ldr callee_x");
        adj_sp(false);
        e.emit32(0xA8C17BFDu, "ldp x29, x30, [sp], #16");
        e.emit32(0xD65F03C0u, "ret");
    };

    emit_abi_moves(AbiMoveDir::Params, e, {}, 16u, 16u, pmove);

    static constexpr uint8_t kIcc[10] = {0x0, 0x1, 0xB, 0xD, 0xC, 0xA, 0x3, 0x9, 0x8, 0x2};
    static constexpr uint8_t kFcc[6]  = {0x0, 0x1, 0x4, 0x9, 0xC, 0xA};

    bool hot_done = false;
    for (const auto& blk : plan.layout) {
        if (blk.is_cold && !hot_done) {
            out.hot_code_bytes = e.code_pos();
            hot_done           = true;
        }
        for (uint32_t idx = blk.start; idx < blk.end; ++idx) {
            if (arena.oom()) return void(out.error = "COMPILE_ARENA_OOM");
            const auto& ins = prog.insts[idx];
            e.ssa           = ins.ssa_id;
            e.line          = ins.py_line;
            switch (ins.op) {
            case MachOp::Label:
                if (ins.target_label < loff.size()) loff[ins.target_label] = e.code_pos();
                break;
            case MachOp::MovImm64:
            case MachOp::LoadConstPool:
            case MachOp::StackSlotAddr: {
                if (plan.is_remat(ins.dst)) break;
                const uint8_t d = plan.dst_reg(ins.dst, 16);
                if (ins.op == MachOp::MovImm64)
                    e.mov_imm(d, ins.imm64);
                else if (ins.op == MachOp::LoadConstPool)
                    e.mem(0xF9400000u, 3, d, 20, int32_t(ins.const_idx * 8), "ldr x, [x20]");
                else
                    e.emit_slot_addr(d, ins.imm32);
                e.st_g(ins.dst, d);
                break;
            }
            case MachOp::LoadConstF64:
                if (!plan.is_remat(ins.dst)) {
                    const uint8_t d = plan.dst_reg(ins.dst, 16);
                    e.mem(0xFD400000u, 3, d, 20, int32_t(ins.const_idx * 8), "ldr d, [x20]");
                    e.st_f(ins.dst, d);
                }
                break;
            case MachOp::MovReg: e.st_g(ins.dst, e.ld_g(ins.lhs, 16)); break;
            case MachOp::MovF64: e.st_f(ins.dst, e.ld_f(ins.lhs, 16)); break;
            case MachOp::LoadI64:
            case MachOp::LoadU32:
            case MachOp::LoadS32:
            case MachOp::LoadU16:
            case MachOp::LoadS16:
            case MachOp::LoadU8:
            case MachOp::LoadS8: {
                const uint8_t             k = uint8_t(ins.op) - uint8_t(MachOp::LoadI64);
                static constexpr uint32_t kSc[7]
                    = {0xF9400000u,
                       0xB9400000u,
                       0xB9800000u,
                       0x79400000u,
                       0x79800000u,
                       0x39400000u,
                       0x39800000u};
                static constexpr uint8_t     kSh[7] = {3, 2, 2, 1, 1, 0, 0};
                static constexpr const char* kMn[7]
                    = {"ldr x", "ldr w", "ldrsw", "ldrh", "ldrsh", "ldrb", "ldrsb"};
                const uint8_t b = e.ld_g(ins.lhs, 16), d = plan.dst_reg(ins.dst, 17);
                e.mem(kSc[k], kSh[k], d, b, ins.imm32, kMn[k]);
                e.st_g(ins.dst, d);
                break;
            }
            case MachOp::StoreI64:
            case MachOp::StoreI32:
            case MachOp::StoreI16:
            case MachOp::StoreU8: {
                const uint8_t             k = uint8_t(ins.op) - uint8_t(MachOp::StoreI64);
                static constexpr uint32_t kSc[4]
                    = {0xF9000000u, 0xB9000000u, 0x79000000u, 0x39000000u};
                static constexpr uint8_t     kSh[4] = {3, 2, 1, 0};
                static constexpr const char* kMn[4] = {"str x", "str w", "strh", "strb"};
                e.mem(kSc[k], kSh[k], e.ld_g(ins.rhs, 17), e.ld_g(ins.lhs, 16), ins.imm32, kMn[k]);
                break;
            }
            case MachOp::LoadF64:
            case MachOp::LoadF32AsF64: {
                const uint8_t b = e.ld_g(ins.lhs, 16), d = plan.dst_reg(ins.dst, 16);
                const bool    f32 = ins.op == MachOp::LoadF32AsF64;
                e.mem(
                    f32 ? 0xBD400000u : 0xFD400000u,
                    f32 ? 2 : 3,
                    d,
                    b,
                    ins.imm32,
                    f32 ? "ldr s" : "ldr d"
                );
                if (f32) e.emit32(0x1E22C000u | (uint32_t(d) << 5) | d, "fcvt d, s");
                e.st_f(ins.dst, d);
                break;
            }
            case MachOp::StoreF64:
                e.mem(0xFD000000u, 3, e.ld_f(ins.rhs, 16), e.ld_g(ins.lhs, 16), ins.imm32, "str d");
                break;
            case MachOp::StoreF64AsF32: {
                const uint8_t b = e.ld_g(ins.lhs, 16), v = e.ld_f(ins.rhs, 17);
                e.emit32(0x1E624000u | (uint32_t(v) << 5) | 16u, "fcvt s16, d");
                e.mem(0xBD000000u, 2, 16u, b, ins.imm32, "str s");
                break;
            }
            case MachOp::AddImmI64: {
                const uint8_t a = e.ld_g(ins.lhs, 16), d = plan.dst_reg(ins.dst, 16);
                const int64_t v = ins.imm32 < 0 ? -int64_t(ins.imm32) : int64_t(ins.imm32);
                if (v < 4096) {
                    const bool sub = ins.imm32 < 0;
                    e.emit32(
                        (sub ? 0xD1000000u : 0x91000000u) | (uint32_t(v) << 10) | (uint32_t(a) << 5)
                            | d,
                        sub ? "sub imm" : "add imm"
                    );
                } else {
                    e.mov_imm(17, ins.imm32);
                    e.emit32(0x8B110000u | (uint32_t(a) << 5) | d, "add imm");
                }
                e.st_g(ins.dst, d);
                break;
            }
            case MachOp::AndImmI64: {
                const uint8_t  a = e.ld_g(ins.lhs, 16), d = plan.dst_reg(ins.dst, 16);
                const uint64_t m    = uint64_t(int64_t(ins.imm32));
                uint32_t       bits = 0;
                if (m == 0)
                    e.mov_imm(d, 0);
                else if (m == ~0ULL)
                    e.mov_r(d, a);
                else if (encode_arm64_bitmask64(m, bits))
                    e.emit32(0x92400000u | bits | (uint32_t(a) << 5) | d, "and imm");
                else {
                    e.mov_imm(17, ins.imm32);
                    e.emit32(0x8A110000u | (uint32_t(a) << 5) | d, "and x17");
                }
                e.st_g(ins.dst, d);
                break;
            }
            case MachOp::ShiftImmI64: {
                const uint8_t  a = e.ld_g(ins.lhs, 16), d = plan.dst_reg(ins.dst, 16);
                const uint32_t s = uint32_t(ins.imm32) & 63u;
                if (s == 0)
                    e.mov_r(d, a);
                else if (ins.aux == uint8_t(ShiftKind::Shl))
                    e.emit32(
                        0xD3400000u | (((64u - s) & 63u) << 16) | ((63u - s) << 10)
                            | (uint32_t(a) << 5) | d,
                        "lsl imm"
                    );
                else
                    e.emit32(
                        (ins.aux == uint8_t(ShiftKind::ShrU) ? 0xD340FC00u : 0x9340FC00u)
                            | (s << 16) | (uint32_t(a) << 5) | d,
                        ins.aux == uint8_t(ShiftKind::ShrU) ? "lsr imm" : "asr imm"
                    );
                e.st_g(ins.dst, d);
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
                static constexpr uint32_t kOp[8]
                    = {0x8B000000u,
                       0xCB000000u,
                       0x9B007C00u,
                       0x8A000000u,
                       0xAA000000u,
                       0xCA000000u,
                       0x9AC02000u,
                       0x9AC02800u};
                const uint32_t a = e.ld_g(ins.lhs, 16), b = e.ld_g(ins.rhs, 17);
                const uint8_t  d = plan.dst_reg(ins.dst, 16);
                e.emit32_reg(
                    kOp[uint8_t(ins.op) - uint8_t(MachOp::AddI64)] | (b << 16) | (a << 5) | d,
                    "alu",
                    d,
                    false
                );
                e.st_g(ins.dst, d);
                break;
            }
            case MachOp::NegI64: {
                const uint8_t a = e.ld_g(ins.lhs, 16), d = plan.dst_reg(ins.dst, 16);
                e.emit32_reg(0xCB0003E0u | (uint32_t(a) << 16) | d, "neg", d, false);
                e.st_g(ins.dst, d);
                break;
            }
            case MachOp::SelectI64:
            case MachOp::SelectF64: {
                const bool flt = ins.op == MachOp::SelectF64;
                e.emit32(0xF100001Fu | (uint32_t(e.ld_g(ins.fn_vreg, 16)) << 5), "cmp cond, #0");
                const uint8_t a = flt ? e.ld_f(ins.lhs, 16) : e.ld_g(ins.lhs, 16);
                const uint8_t b = flt ? e.ld_f(ins.rhs, 17) : e.ld_g(ins.rhs, 17);
                const uint8_t d = plan.dst_reg(ins.dst, 16);
                e.emit32_reg(
                    (flt ? 0x1E601C00u : 0x9A801000u) | (uint32_t(b) << 16) | (uint32_t(a) << 5)
                        | d,
                    flt ? "fcsel" : "csel",
                    d,
                    flt
                );
                flt ? e.st_f(ins.dst, d) : e.st_g(ins.dst, d);
                break;
            }
            case MachOp::AddI64Ovf:
            case MachOp::SubI64Ovf: {
                const uint8_t a = e.ld_g(ins.lhs, 16), b = e.ld_g(ins.rhs, 17),
                              d = plan.dst_reg(ins.dst, 16);
                e.emit32(
                    (ins.op == MachOp::AddI64Ovf ? 0xAB000000u : 0xEB000000u) | (uint32_t(b) << 16)
                        | (uint32_t(a) << 5) | d,
                    "adds/subs"
                );
                e.st_g(ins.dst, d);
                e.bcond(0x6u, ins.target_label, "b.vs");
                break;
            }
            case MachOp::MulI64Ovf: {
                const uint8_t a = e.ld_g(ins.lhs, 16), b = e.ld_g(ins.rhs, 17),
                              d = plan.dst_reg(ins.dst, 16);
                e.emit32(0x9B407C00u | (uint32_t(b) << 16) | (uint32_t(a) << 5) | 8u, "smulh x8");
                e.emit32_reg(
                    0x9B007C00u | (uint32_t(b) << 16) | (uint32_t(a) << 5) | d, "mul", d, false
                );
                e.emit32(0xEB80FC1Fu | (uint32_t(d) << 16) | (8u << 5), "cmp x8, asr #63");
                e.st_g(ins.dst, d);
                e.bcond(0x1u, ins.target_label, "b.ne");
                break;
            }
            case MachOp::CvtI64ToF64: {
                const uint8_t a = e.ld_g(ins.lhs, 16), d = plan.dst_reg(ins.dst, 16);
                e.emit32(0x9E620000u | (uint32_t(a) << 5) | d, "scvtf");
                e.st_f(ins.dst, d);
                break;
            }
            case MachOp::BitcastF64ToI64: {
                const uint8_t a = e.ld_f(ins.lhs, 16), d = plan.dst_reg(ins.dst, 16);
                e.emit32(0x9E660000u | (uint32_t(a) << 5) | d, "fmov x, d");
                e.st_g(ins.dst, d);
                break;
            }
            case MachOp::AddF64:
            case MachOp::SubF64:
            case MachOp::MulF64:
            case MachOp::DivF64: {
                static constexpr uint32_t kFp[4]
                    = {0x1E602800u, 0x1E603800u, 0x1E600800u, 0x1E601800u};
                const uint8_t fa = e.ld_f(ins.lhs, 16), fb = e.ld_f(ins.rhs, 17),
                              fd = plan.dst_reg(ins.dst, 16);
                e.emit32_reg(
                    kFp[uint8_t(ins.op) - uint8_t(MachOp::AddF64)] | (uint32_t(fb) << 16)
                        | (uint32_t(fa) << 5) | fd,
                    "fop",
                    fd,
                    true
                );
                e.st_f(ins.dst, fd);
                break;
            }
            case MachOp::NegF64:
            case MachOp::SqrtF64:
            case MachOp::AbsF64: {
                const uint8_t  fa = e.ld_f(ins.lhs, 16), fd = plan.dst_reg(ins.dst, 16);
                const uint32_t op = ins.op == MachOp::SqrtF64 ?
                                        0x1E61C000u :
                                        (ins.op == MachOp::AbsF64 ? 0x1E60C000u : 0x1E614000u);
                e.emit32_reg(op | (uint32_t(fa) << 5) | fd, "funary", fd, true);
                e.st_f(ins.dst, fd);
                break;
            }
            case MachOp::CmpI64:
            case MachOp::CmpF64: {
                const bool    flt = ins.op == MachOp::CmpF64;
                const uint8_t a   = flt ? e.ld_f(ins.lhs, 16) : e.ld_g(ins.lhs, 16);
                const uint8_t b   = flt ? e.ld_f(ins.rhs, 17) : e.ld_g(ins.rhs, 17);
                const uint8_t d   = plan.dst_reg(ins.dst, 16);
                const uint8_t cc  = (flt ? kFcc[uint8_t(ins.cond)] : kIcc[uint8_t(ins.cond)]) ^ 1u;
                e.emit32(
                    (flt ? 0x1E602000u : 0xEB00001Fu) | (uint32_t(b) << 16) | (uint32_t(a) << 5),
                    flt ? "fcmp" : "cmp"
                );
                e.emit32(0x9A9F07E0u | (uint32_t(cc) << 12) | d, "cset");
                e.st_g(ins.dst, d);
                break;
            }
            case MachOp::Jump: e.jmp(ins.target_label); break;
            case MachOp::BranchZero:
            case MachOp::BranchNonZero: {
                const bool     nz = ins.op == MachOp::BranchNonZero;
                const uint32_t di = inspect_out ? uint32_t(inspect_out->disasm.size()) : 0u;
                const uint32_t o  = e.emit32(
                    (nz ? 0xB5000000u : 0xB4000000u) | e.ld_g(ins.lhs, 16), nz ? "cbnz" : "cbz"
                );
                (void)fxs.push_back({o, di, ins.target_label, 1});
                break;
            }
            case MachOp::BranchCmpI64:
                e.emit32(
                    0xEB00001Fu | (uint32_t(e.ld_g(ins.rhs, 17)) << 16)
                        | (uint32_t(e.ld_g(ins.lhs, 16)) << 5),
                    "cmp"
                );
                e.bcond(kIcc[uint8_t(ins.cond)], ins.target_label, "b.cc");
                break;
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
                e.bcond(kIcc[uint8_t(ins.cond)], ins.target_label, "b.cc");
                break;
            }
            case MachOp::BranchCmpF64:
                e.emit32(
                    0x1E602000u | (uint32_t(e.ld_f(ins.rhs, 17)) << 16)
                        | (uint32_t(e.ld_f(ins.lhs, 16)) << 5),
                    "fcmp"
                );
                e.bcond(kFcc[uint8_t(ins.cond)], ins.target_label, "b.fcc");
                break;
            case MachOp::CallConstPtrI64:
            case MachOp::CallConstPtrF64:
            case MachOp::CallConstPtrBoxF64:
            case MachOp::CallIndirectI64:
            case MachOp::CallSelfI64: {
                const auto sv  = plan.call_saves[idx];
                const bool flt = mach_op_dst_bank(ins) == OpBank::Fpr64;
                xfer_saves(false, sv);
                if (ins.op == MachOp::CallIndirectI64) e.mov_r(17u, e.ld_g(ins.lhs, 17));
                emit_abi_moves(AbiMoveDir::CallArgs, e, prog.call_args_of(ins), 16u, 16u, pmove);
                if (ins.op == MachOp::CallIndirectI64) {
                    e.emit32(0xD63F0220u, "blr x17");
                } else if (ins.op == MachOp::CallSelfI64) {
                    const int64_t dw = -int64_t(e.code_pos() / 4u);
                    if (dw < -(1LL << 25) || dw >= (1LL << 25))
                        return void(out.error = "BRANCH_DISP_OVERFLOW_ARM64");
                    e.emit32(0x94000000u | (uint32_t(int32_t(dw)) & 0x03FFFFFFu), "bl self");
                } else {
                    e.mem(0xF9400000u, 3, 16, 20, int32_t(ins.const_idx * 8u), "ldr x16, [x20]");
                    e.emit32(0xD63F0200u, "blr x16");
                }
                if (ins.dst != kInvalidVReg) flt ? e.mov_f(16, 0) : e.mov_r(16, 0);
                xfer_saves(true, sv);
                if (ins.dst != kInvalidVReg) flt ? e.st_f(ins.dst, 16) : e.st_g(ins.dst, 16);
                break;
            }
            case MachOp::MemBarrier:
                e.emit32(
                    ins.aux == 1u ? 0xD50339BFu : 0xD5033BBFu,
                    ins.aux == 1u ? "dmb ishld" : "dmb ish"
                );
                break;
            case MachOp::DeoptSpill:
                e.mov_imm(16, ins.imm32);
                e.jmp(deopt_lbl, 0x94000000u, "bl");
                break;
            case MachOp::RetI64:
                if (ins.lhs != kInvalidVReg) e.mov_r(0, e.ld_g(ins.lhs, 16));
                epilogue();
                break;
            case MachOp::RetF64:
                if (ins.lhs != kInvalidVReg) e.mov_f(0, e.ld_f(ins.lhs, 16));
                epilogue();
                break;
            default: break;
            }
        }
        if (blk.fallthrough_lbl != 0xFFFF) e.jmp(blk.fallthrough_lbl);
    }
    if (!prog.deopt_plans.empty()) {
        if (!hot_done) {
            out.hot_code_bytes = e.code_pos();
            hot_done           = true;
        }
        e.ssa = e.line      = 0;
        loff[deopt_lbl]     = e.code_pos();
        const uint32_t moff = uint32_t(prog.deopt_meta_cp_start) * 8u;
        if (moff < 4096u)
            e.emit32(0x91000000u | (moff << 10) | (20u << 5) | 17u, "add x17, x20, #meta");
        else {
            e.mov_imm(17, moff);
            e.emit32(0x8B110291u, "add x17, x20, x17");
        }
        (void)trelocs.push_back(e.emit32(0x14000000u, "b slab_trampoline"));
    }
    if (arena.oom()) return void(out.error = "COMPILE_ARENA_OOM");
    if (!hot_done) out.hot_code_bytes = e.code_pos();

    uint8_t* const cb  = raw.data() + cpb;
    const size_t   csz = raw.size() - cpb;
    for (const auto& fx : fxs) {
        if (fx.lbl >= loff.size() || loff[fx.lbl] == 0xFFFFFFFFu)
            return void(out.error = "UNRESOLVED_LABEL_ARM64");
        if (size_t(fx.off) + 4u > csz) return void(out.error = "COMPILE_ARENA_OOM");
        const int64_t dw  = (int64_t(loff[fx.lbl]) - int64_t(fx.off)) / 4;
        const int64_t lim = 1LL << (fx.kind == 0 ? 25 : 18);
        if (dw < -lim || dw >= lim)
            return void(
                out.error
                = fx.kind == 0 ? "BRANCH_DISP_OVERFLOW_ARM64" : "BRANCH_DISP_OVERFLOW_ARM64_COND"
            );
        uint32_t w = 0;
        std::memcpy(&w, cb + fx.off, 4);
        w |= fx.kind == 0 ? (uint32_t(int32_t(dw)) & 0x03FFFFFFu) :
                            ((uint32_t(int32_t(dw)) & 0x7FFFFu) << 5);
        std::memcpy(cb + fx.off, &w, 4);
        if (inspect_out && fx.di < inspect_out->disasm.size()) {
            try {
                inspect_out->disasm[fx.di].hex_bytes = hex_enc(cb + fx.off, 4);
            } catch (...) { return void(out.error = "INSPECT_ALLOC_FAILED"); }
        }
    }
    out.raw_buffer   = raw.span();
    out.tramp_relocs = trelocs.span();
    out.pc_marks     = marks.span();
}

}   // namespace v16::substrate::detail
