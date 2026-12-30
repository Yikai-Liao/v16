// SPDX-License-Identifier: MIT
#include "reg_alloc.hpp"

#include <cstdio>
#include <cstring>

namespace v16::substrate::detail {
namespace {

constexpr uint8_t kIcc[10] = {0x0, 0x1, 0xB, 0xD, 0xC, 0xA, 0x3, 0x9, 0x8, 0x2};
constexpr uint8_t kFcc[6]  = {0x0, 0x1, 0x4, 0x9, 0xC, 0xA};

bool encode_arm64_bitmask64(uint64_t val, uint32_t& out_bits) noexcept {
    if (val == 0 || val == ~0ULL) return false;
    const bool     low0 = (val & 1ULL) == 0;
    const uint64_t base = low0 ? val : ~val;
    const uint32_t tz   = uint32_t(__builtin_ctzll(base));
    const uint64_t sh   = base >> tz;
    if ((sh & (sh + 1ULL)) != 0) return false;
    const uint32_t run  = uint32_t(__builtin_popcountll(sh));
    const uint32_t ones = low0 ? run : (64u - run), rot = low0 ? tz : ((tz + run) & 63u);
    return out_bits = (((64u - rot) & 63u) << 16) | ((ones - 1u) << 10), true;
}

struct Arm64Emitter : EmitBuf {
    uint32_t spill_off = 0, scratch_off = 0, save_off = 0, cg_off = 0, cf_off = 0, sub_bytes = 0;
    uint8_t  sg[10]{}, sf[8]{}, nsg = 0, nsf = 0;

    uint32_t emit32(uint32_t w, const char* m) noexcept {
        if (is_forbidden_nop_arm64(w)) out.error = "VERIFY_FORBIDDEN_NOP_ARM64";
        const uint32_t off  = code_pos();
        const uint8_t  b[4] = {uint8_t(w), uint8_t(w >> 8), uint8_t(w >> 16), uint8_t(w >> 24)};
        (void)raw.append(b, 4);
        (void)marks.push_back({off, ssa});
        if (insp) push_disasm(off, b, 4, m);
        return off;
    }
    uint32_t emit32_reg(uint32_t w, const char* nm, uint8_t d, bool flt, int s = -1) noexcept {
        if (!insp) return emit32(w, nm);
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
        if (!insp) return emit32(w, nm);
        char mb[48];
        std::snprintf(mb, sizeof(mb), "%s L%u", nm, unsigned{lbl});
        return emit32(w, mb);
    }

    void adj_sp(bool sub) noexcept {
        if (sub_bytes == 0u) return;
        if (sub_bytes <= 4080u) {
            const uint32_t op = (sub ? 0xD10003FFu : 0x910003FFu) | ((sub_bytes & 0xFFFu) << 10);
            emit32(op, sub ? "sub sp" : "add sp");
        } else {
            mov_imm(16, sub_bytes);
            emit32(sub ? 0xCB3063FFu : 0x8B3063FFu, sub ? "sub sp, sp, x16" : "add sp, sp, x16");
        }
    }
    void mov_imm(uint8_t d, int64_t val) noexcept {
        const uint64_t u = uint64_t(val);
        if (val < 0 && val >= -65536)
            return void(
                emit32_reg(0x92800000u | (uint32_t(~u & 0xFFFFu) << 5) | d, "movn", d, false)
            );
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
            const uint32_t op = (sc - 0x01000000u) | ((uint32_t(off) & 0x1FFu) << 12);
            emit32(op | (uint32_t(rn) << 5) | rt, nm);
        } else {
            mov_imm(8, off);
            const uint32_t add = rn == 31u ? 0x8B2863E8u : (0x8B080008u | (uint32_t(rn) << 5));
            emit32(add, rn == 31u ? "add x8, sp, x8" : "add x8");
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
        if (off >= 0 && off < 4096)
            emit32(0x91000000u | (uint32_t(off) << 10) | (31u << 5) | d, "add slot_addr");
        else
            mov_imm(d, off), emit32(0x8B2063E0u | (uint32_t(d) << 16) | d, "add slot_addr");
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
        const uint32_t di = insp ? uint32_t(insp->disasm.size()) : 0u;
        (void)fxs.push_back({emit32_lbl(0x54000000u | cc, nm, lbl), di, lbl, 1});
    }
    void jmp(uint16_t lbl, uint32_t opc = 0x14000000u, const char* nm = "b") noexcept {
        const uint32_t di = insp ? uint32_t(insp->disasm.size()) : 0u;
        (void)fxs.push_back({emit32_lbl(opc, nm, lbl), di, lbl, 0});
    }

    void pmove(bool flt, const MoveLoc& dst, const MoveLoc& src) noexcept {
        auto base_of = [](const MoveLoc& m) noexcept -> uint8_t { return m.tag == 1u ? 29u : 31u; };
        auto off_of  = [&](const MoveLoc& m) noexcept -> int32_t {
            return m.tag == 2u ? m.offset :
                                 (m.tag == 1u ? 16 + m.offset : int32_t(spill_off) + m.offset);
        };
        const uint32_t st    = flt ? 0xFD000000u : 0xF9000000u;
        auto           ld_to = [&](uint8_t r) noexcept {
            if (src.kind == MoveLoc::Kind::Reg)
                flt ? mov_f(r, src.reg) : mov_r(r, src.reg);
            else if (src.kind == MoveLoc::Kind::Remat)
                flt ? emit_remat_f(uint16_t(src.offset), r) : emit_remat_g(uint16_t(src.offset), r);
            else
                mem(st | 0x00400000u,
                    3,
                    r,
                    base_of(src),
                    off_of(src),
                    flt ? "ldr pmove_d" : "ldr pmove_x");
        };
        if (dst.kind == MoveLoc::Kind::Reg) return ld_to(dst.reg);
        const uint8_t sr = src.kind == MoveLoc::Kind::Reg ? src.reg : (ld_to(16u), uint8_t{16u});
        mem(st, 3, sr, base_of(dst), off_of(dst), flt ? "str pmove_d" : "str pmove_x");
    }

    void xfer_saves(bool ld, const CallSaveMasks& sv) noexcept {
        uint32_t       sl = 0;
        const uint32_t lb = ld ? 0x00400000u : 0u;
        for (uint8_t r = 0; r < 31; ++r)
            if ((sv.gpr >> r) & 1u) {
                const auto o = int32_t(save_off + (sl++) * 8u);
                mem(0xF9000000u | lb, 3, r, 31, o, ld ? "rest caller_x" : "save caller_x");
            }
        for (uint8_t r = 0; r < 32; ++r)
            if ((sv.fpr64 >> r) & 1u) {
                const auto o = int32_t(save_off + (sl++) * 8u);
                mem(0xFD000000u | lb, 3, r, 31, o, ld ? "rest caller_d" : "save caller_d");
            }
    }

    void epilogue() noexcept {
        for (uint8_t j = 0; j < nsf; ++j)
            mem(0xFD400000u, 3, sf[j], 31, int32_t(cf_off + j * 8u), "ldr callee_d");
        for (uint8_t i = 0; i < nsg; ++i)
            mem(0xF9400000u, 3, sg[i], 31, int32_t(cg_off + i * 8u), "ldr callee_x");
        adj_sp(false);
        emit32(0xA8C17BFDu, "ldp x29, x30, [sp], #16");
        emit32(0xD65F03C0u, "ret");
    }

    bool emit_inst(const MachInst& ins, uint32_t idx) noexcept {
        ssa = ins.ssa_id, line = ins.py_line;
        switch (ins.op) {
        case MachOp::Label:
            if (ins.target_label < loff.size()) loff[ins.target_label] = code_pos();
            return true;
        case MachOp::MovImm64:
        case MachOp::LoadConstPool:
        case MachOp::StackSlotAddr: {
            if (plan.is_remat(ins.dst)) return true;
            const uint8_t d = plan.dst_reg(ins.dst, 16);
            if (ins.op == MachOp::MovImm64)
                mov_imm(d, ins.imm64);
            else if (ins.op == MachOp::LoadConstPool)
                mem(0xF9400000u, 3, d, 20, int32_t(ins.const_idx * 8), "ldr x, [x20]");
            else
                emit_slot_addr(d, ins.imm32);
            return st_g(ins.dst, d), true;
        }
        case MachOp::LoadConstF64:
            if (!plan.is_remat(ins.dst)) {
                const uint8_t d = plan.dst_reg(ins.dst, 16);
                mem(0xFD400000u, 3, d, 20, int32_t(ins.const_idx * 8), "ldr d, [x20]");
                st_f(ins.dst, d);
            }
            return true;
        case MachOp::MovReg: return st_g(ins.dst, ld_g(ins.lhs, 16)), true;
        case MachOp::MovF64: return st_f(ins.dst, ld_f(ins.lhs, 16)), true;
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
            const uint8_t b = ld_g(ins.lhs, 16), d = plan.dst_reg(ins.dst, 17);
            mem(kSc[k], kSh[k], d, b, ins.imm32, kMn[k]);
            return st_g(ins.dst, d), true;
        }
        case MachOp::StoreI64:
        case MachOp::StoreI32:
        case MachOp::StoreI16:
        case MachOp::StoreU8: {
            const uint8_t             k      = uint8_t(ins.op) - uint8_t(MachOp::StoreI64);
            static constexpr uint32_t kSc[4] = {0xF9000000u, 0xB9000000u, 0x79000000u, 0x39000000u};
            static constexpr uint8_t  kSh[4] = {3, 2, 1, 0};
            static constexpr const char* kMn[4] = {"str x", "str w", "strh", "strb"};
            mem(kSc[k], kSh[k], ld_g(ins.rhs, 17), ld_g(ins.lhs, 16), ins.imm32, kMn[k]);
            return true;
        }
        case MachOp::LoadF64:
        case MachOp::LoadF32AsF64: {
            const uint8_t b = ld_g(ins.lhs, 16), d = plan.dst_reg(ins.dst, 16);
            const bool    f32 = ins.op == MachOp::LoadF32AsF64;
            mem(f32 ? 0xBD400000u : 0xFD400000u,
                f32 ? 2 : 3,
                d,
                b,
                ins.imm32,
                f32 ? "ldr s" : "ldr d");
            if (f32) emit32(0x1E22C000u | (uint32_t(d) << 5) | d, "fcvt d, s");
            return st_f(ins.dst, d), true;
        }
        case MachOp::StoreF64:
            mem(0xFD000000u, 3, ld_f(ins.rhs, 16), ld_g(ins.lhs, 16), ins.imm32, "str d");
            return true;
        case MachOp::StoreF64AsF32: {
            const uint8_t b = ld_g(ins.lhs, 16), v = ld_f(ins.rhs, 17);
            emit32(0x1E624000u | (uint32_t(v) << 5) | 16u, "fcvt s16, d");
            return mem(0xBD000000u, 2, 16u, b, ins.imm32, "str s"), true;
        }
        case MachOp::AddImmI64: {
            const uint8_t a = ld_g(ins.lhs, 16), d = plan.dst_reg(ins.dst, 16);
            const int64_t v = ins.imm32 < 0 ? -int64_t(ins.imm32) : int64_t(ins.imm32);
            if (v < 4096) {
                const bool     sub = ins.imm32 < 0;
                const uint32_t op  = (sub ? 0xD1000000u : 0x91000000u) | (uint32_t(v) << 10);
                emit32(op | (uint32_t(a) << 5) | d, sub ? "sub imm" : "add imm");
            } else {
                mov_imm(17, ins.imm32);
                emit32(0x8B110000u | (uint32_t(a) << 5) | d, "add imm");
            }
            return st_g(ins.dst, d), true;
        }
        case MachOp::AndImmI64: {
            const uint8_t  a = ld_g(ins.lhs, 16), d = plan.dst_reg(ins.dst, 16);
            const uint64_t m    = uint64_t(int64_t(ins.imm32));
            uint32_t       bits = 0;
            if (m == 0)
                mov_imm(d, 0);
            else if (m == ~0ULL)
                mov_r(d, a);
            else if (encode_arm64_bitmask64(m, bits))
                emit32(0x92400000u | bits | (uint32_t(a) << 5) | d, "and imm");
            else
                mov_imm(17, ins.imm32), emit32(0x8A110000u | (uint32_t(a) << 5) | d, "and x17");
            return st_g(ins.dst, d), true;
        }
        case MachOp::ShiftImmI64: {
            const uint8_t  a = ld_g(ins.lhs, 16), d = plan.dst_reg(ins.dst, 16);
            const uint32_t s = uint32_t(ins.imm32) & 63u;
            if (s == 0) {
                mov_r(d, a);
            } else if (ins.aux == uint8_t(ShiftKind::Shl)) {
                const uint32_t op = 0xD3400000u | (((64u - s) & 63u) << 16) | ((63u - s) << 10);
                emit32(op | (uint32_t(a) << 5) | d, "lsl imm");
            } else {
                const bool     u  = ins.aux == uint8_t(ShiftKind::ShrU);
                const uint32_t op = (u ? 0xD340FC00u : 0x9340FC00u) | (s << 16);
                emit32(op | (uint32_t(a) << 5) | d, u ? "lsr imm" : "asr imm");
            }
            return st_g(ins.dst, d), true;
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
            const uint32_t a = ld_g(ins.lhs, 16), b = ld_g(ins.rhs, 17);
            const uint8_t  d = plan.dst_reg(ins.dst, 16);
            const uint32_t op
                = kOp[uint8_t(ins.op) - uint8_t(MachOp::AddI64)] | (b << 16) | (a << 5) | d;
            emit32_reg(op, "alu", d, false);
            return st_g(ins.dst, d), true;
        }
        case MachOp::NegI64: {
            const uint8_t a = ld_g(ins.lhs, 16), d = plan.dst_reg(ins.dst, 16);
            emit32_reg(0xCB0003E0u | (uint32_t(a) << 16) | d, "neg", d, false);
            return st_g(ins.dst, d), true;
        }
        case MachOp::SelectI64:
        case MachOp::SelectF64: {
            const bool flt = ins.op == MachOp::SelectF64;
            emit32(0xF100001Fu | (uint32_t(ld_g(ins.fn_vreg, 16)) << 5), "cmp cond, #0");
            const uint8_t  a = flt ? ld_f(ins.lhs, 16) : ld_g(ins.lhs, 16);
            const uint8_t  b = flt ? ld_f(ins.rhs, 17) : ld_g(ins.rhs, 17);
            const uint8_t  d = plan.dst_reg(ins.dst, 16);
            const uint32_t op
                = (flt ? 0x1E601C00u : 0x9A801000u) | (uint32_t(b) << 16) | (uint32_t(a) << 5) | d;
            emit32_reg(op, flt ? "fcsel" : "csel", d, flt);
            return flt ? st_f(ins.dst, d) : st_g(ins.dst, d), true;
        }
        case MachOp::AddI64Ovf:
        case MachOp::SubI64Ovf: {
            const uint8_t  a = ld_g(ins.lhs, 16), b = ld_g(ins.rhs, 17),
                           d    = plan.dst_reg(ins.dst, 16);
            const uint32_t base = ins.op == MachOp::AddI64Ovf ? 0xAB000000u : 0xEB000000u;
            emit32(base | (uint32_t(b) << 16) | (uint32_t(a) << 5) | d, "adds/subs");
            st_g(ins.dst, d);
            return bcond(0x6u, ins.target_label, "b.vs"), true;
        }
        case MachOp::MulI64Ovf: {
            const uint8_t a = ld_g(ins.lhs, 16), b = ld_g(ins.rhs, 17),
                          d = plan.dst_reg(ins.dst, 16);
            emit32(0x9B407C00u | (uint32_t(b) << 16) | (uint32_t(a) << 5) | 8u, "smulh x8");
            emit32_reg(0x9B007C00u | (uint32_t(b) << 16) | (uint32_t(a) << 5) | d, "mul", d, false);
            emit32(0xEB80FC1Fu | (uint32_t(d) << 16) | (8u << 5), "cmp x8, asr #63");
            st_g(ins.dst, d);
            return bcond(0x1u, ins.target_label, "b.ne"), true;
        }
        case MachOp::CvtI64ToF64: {
            const uint8_t a = ld_g(ins.lhs, 16), d = plan.dst_reg(ins.dst, 16);
            emit32(0x9E620000u | (uint32_t(a) << 5) | d, "scvtf");
            return st_f(ins.dst, d), true;
        }
        case MachOp::BitcastF64ToI64: {
            const uint8_t a = ld_f(ins.lhs, 16), d = plan.dst_reg(ins.dst, 16);
            emit32(0x9E660000u | (uint32_t(a) << 5) | d, "fmov x, d");
            return st_g(ins.dst, d), true;
        }
        case MachOp::AddF64:
        case MachOp::SubF64:
        case MachOp::MulF64:
        case MachOp::DivF64: {
            static constexpr uint32_t kFp[4] = {0x1E602800u, 0x1E603800u, 0x1E600800u, 0x1E601800u};
            const uint8_t             fa = ld_f(ins.lhs, 16), fb = ld_f(ins.rhs, 17),
                                      fd = plan.dst_reg(ins.dst, 16);
            const uint32_t            op = kFp[uint8_t(ins.op) - uint8_t(MachOp::AddF64)]
                                           | (uint32_t(fb) << 16) | (uint32_t(fa) << 5) | fd;
            emit32_reg(op, "fop", fd, true);
            return st_f(ins.dst, fd), true;
        }
        case MachOp::NegF64:
        case MachOp::SqrtF64:
        case MachOp::AbsF64: {
            const uint8_t  fa = ld_f(ins.lhs, 16), fd = plan.dst_reg(ins.dst, 16);
            const uint32_t op = ins.op == MachOp::SqrtF64 ? 0x1E61C000u :
                                ins.op == MachOp::AbsF64  ? 0x1E60C000u :
                                                            0x1E614000u;
            emit32_reg(op | (uint32_t(fa) << 5) | fd, "funary", fd, true);
            return st_f(ins.dst, fd), true;
        }
        case MachOp::CmpI64:
        case MachOp::CmpF64: {
            const bool     flt = ins.op == MachOp::CmpF64;
            const uint8_t  a   = flt ? ld_f(ins.lhs, 16) : ld_g(ins.lhs, 16);
            const uint8_t  b   = flt ? ld_f(ins.rhs, 17) : ld_g(ins.rhs, 17);
            const uint8_t  d   = plan.dst_reg(ins.dst, 16);
            const uint8_t  cc  = (flt ? kFcc[uint8_t(ins.cond)] : kIcc[uint8_t(ins.cond)]) ^ 1u;
            const uint32_t cmp
                = (flt ? 0x1E602000u : 0xEB00001Fu) | (uint32_t(b) << 16) | (uint32_t(a) << 5);
            emit32(cmp, flt ? "fcmp" : "cmp");
            emit32(0x9A9F07E0u | (uint32_t(cc) << 12) | d, "cset");
            return st_g(ins.dst, d), true;
        }
        case MachOp::Jump: return jmp(ins.target_label), true;
        case MachOp::BranchZero:
        case MachOp::BranchNonZero: {
            const bool     nz = ins.op == MachOp::BranchNonZero;
            const uint32_t di = insp ? uint32_t(insp->disasm.size()) : 0u;
            const uint32_t o
                = emit32((nz ? 0xB5000000u : 0xB4000000u) | ld_g(ins.lhs, 16), nz ? "cbnz" : "cbz");
            return (void)fxs.push_back({o, di, ins.target_label, 1}), true;
        }
        case MachOp::BranchCmpI64: {
            const uint32_t a = ld_g(ins.lhs, 16), b = ld_g(ins.rhs, 17);
            emit32(0xEB00001Fu | (b << 16) | (a << 5), "cmp");
            return bcond(kIcc[uint8_t(ins.cond)], ins.target_label, "b.cc"), true;
        }
        case MachOp::BranchCmpImmI64: {
            const uint8_t a = ld_g(ins.lhs, 16);
            if (ins.imm32 >= 0 && ins.imm32 < 4096)
                emit32(0xF100001Fu | (uint32_t(ins.imm32) << 10) | (uint32_t(a) << 5), "cmp imm");
            else
                mov_imm(17, ins.imm32), emit32(0xEB11001Fu | (uint32_t(a) << 5), "cmp");
            return bcond(kIcc[uint8_t(ins.cond)], ins.target_label, "b.cc"), true;
        }
        case MachOp::BranchCmpF64: {
            const uint32_t a = ld_f(ins.lhs, 16), b = ld_f(ins.rhs, 17);
            emit32(0x1E602000u | (b << 16) | (a << 5), "fcmp");
            return bcond(kFcc[uint8_t(ins.cond)], ins.target_label, "b.fcc"), true;
        }
        case MachOp::CallConstPtrI64:
        case MachOp::CallConstPtrF64:
        case MachOp::CallConstPtrBoxF64:
        case MachOp::CallIndirectI64:
        case MachOp::CallSelfI64: {
            const auto sv  = plan.call_saves[idx];
            const bool flt = mach_op_dst_bank(ins) == OpBank::Fpr64;
            xfer_saves(false, sv);
            if (ins.op == MachOp::CallIndirectI64) mov_r(17u, ld_g(ins.lhs, 17));
            emit_abi_moves(AbiMoveDir::CallArgs, *this, prog.call_args_of(ins), 16u, 16u);
            if (ins.op == MachOp::CallIndirectI64) {
                emit32(0xD63F0220u, "blr x17");
            } else if (ins.op == MachOp::CallSelfI64) {
                const int64_t dw = -int64_t(code_pos() / 4u);
                if (dw < -(1LL << 25) || dw >= (1LL << 25))
                    return out.error = "BRANCH_DISP_OVERFLOW_ARM64", false;
                emit32(0x94000000u | (uint32_t(int32_t(dw)) & 0x03FFFFFFu), "bl self");
            } else {
                mem(0xF9400000u, 3, 16, 20, int32_t(ins.const_idx * 8u), "ldr x16, [x20]");
                emit32(0xD63F0200u, "blr x16");
            }
            if (ins.dst != kInvalidVReg) flt ? mov_f(16, 0) : mov_r(16, 0);
            xfer_saves(true, sv);
            if (ins.dst != kInvalidVReg) flt ? st_f(ins.dst, 16) : st_g(ins.dst, 16);
            return true;
        }
        case MachOp::MemBarrier:
            emit32(
                ins.aux == 1u ? 0xD50339BFu : 0xD5033BBFu, ins.aux == 1u ? "dmb ishld" : "dmb ish"
            );
            return true;
        case MachOp::DeoptSpill:
            mov_imm(16, ins.imm32);
            return jmp(deopt_lbl, 0x94000000u, "bl"), true;
        case MachOp::RetI64:
            if (ins.lhs != kInvalidVReg) mov_r(0, ld_g(ins.lhs, 16));
            return epilogue(), true;
        case MachOp::RetF64:
            if (ins.lhs != kInvalidVReg) mov_f(0, ld_f(ins.lhs, 16));
            return epilogue(), true;
        default: return true;
        }
    }
};

}   // namespace

/// Lower register-allocated Unified64 MachProgram into AArch64 machine code.
void compile_arm64(
    const MachProgram& prog,
    const ArchSpec&    spec,
    const AllocPlan&   plan,
    CompiledArtifact&  out,
    InspectArtifact*   inspect_out
) noexcept {
    Arm64Emitter e{{prog, spec, plan, out, inspect_out}};
    if (!e.init_cp()) return;
    for (uint8_t r = 19; r <= 28; ++r)
        if ((plan.used_callee_gpr >> r) & 1u) e.sg[e.nsg++] = r;
    for (uint8_t r = 8; r <= 15; ++r)
        if ((plan.used_callee_fpr >> r) & 1u) e.sf[e.nsf++] = r;

    e.cg_off      = ((plan.max_out_stack_args * 8u) + 15u) & ~15u;
    e.cf_off      = e.cg_off + uint32_t(e.nsg) * 8u;
    e.spill_off   = (e.cf_off + uint32_t(e.nsf) * 8u + 15u) & ~15u;
    e.scratch_off = e.spill_off + plan.num_spill_slots * 8u;
    e.save_off    = e.scratch_off + prog.scratch_bytes();
    e.sub_bytes   = (e.save_off + plan.max_call_save_slots * 8u + 15u) & ~15u;
    serialize_deopt_meta(
        prog, plan, false, int32_t(e.spill_off), int32_t(e.scratch_off), e.raw.data()
    );

    e.emit32(0xA9BF7BFDu, "stp x29, x30, [sp, #-16]!");
    e.emit32(0x910003FDu, "mov x29, sp");
    e.adj_sp(true);
    for (uint8_t i = 0; i < e.nsg; ++i)
        e.mem(0xF9000000u, 3, e.sg[i], 31, int32_t(e.cg_off + i * 8u), "str callee_x");
    for (uint8_t j = 0; j < e.nsf; ++j)
        e.mem(0xFD000000u, 3, e.sf[j], 31, int32_t(e.cf_off + j * 8u), "str callee_d");
    if (!prog.const_pool.empty()) {
        const int64_t rel = -int64_t(e.raw.size());
        if (rel < -(1LL << 20) || rel >= (1LL << 20))
            return void(out.error = "BRANCH_DISP_OVERFLOW_ARM64_ADR");
        const auto     r32 = int32_t(rel);
        const uint32_t adr
            = 0x10000000u | ((uint32_t(r32) & 3u) << 29) | ((uint32_t(r32 >> 2) & 0x7FFFFu) << 5);
        e.emit32(adr | 20u, "adr x20, R_CONST");
    }
    emit_abi_moves(AbiMoveDir::Params, e, {}, 16u, 16u);

    if (!e.run_layout(e)) return;
    if (!prog.deopt_plans.empty()) {
        e.begin_deopt_stub();
        const uint32_t moff = uint32_t(prog.deopt_meta_cp_start) * 8u;
        if (moff < 4096u)
            e.emit32(0x91000000u | (moff << 10) | (20u << 5) | 17u, "add x17, x20, #meta");
        else
            e.mov_imm(17, moff), e.emit32(0x8B110291u, "add x17, x20, x17");
        (void)e.trelocs.push_back(e.emit32(0x14000000u, "b slab_trampoline"));
    }
    if (prog.arena().oom()) return void(out.error = "COMPILE_ARENA_OOM");

    uint8_t* const cb  = e.raw.data() + e.cp_bytes;
    const size_t   csz = e.raw.size() - e.cp_bytes;
    for (const auto& fx : e.fxs) {
        if (fx.lbl >= e.loff.size() || e.loff[fx.lbl] == 0xFFFFFFFFu)
            return void(out.error = "UNRESOLVED_LABEL_ARM64");
        if (size_t(fx.off) + 4u > csz) return void(out.error = "COMPILE_ARENA_OOM");
        const int64_t dw  = (int64_t(e.loff[fx.lbl]) - int64_t(fx.off)) / 4;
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
    e.finish_spans();
}

}   // namespace v16::substrate::detail
