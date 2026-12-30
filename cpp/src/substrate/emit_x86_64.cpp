// SPDX-License-Identifier: MIT
#include "reg_alloc.hpp"

#include <cstdio>
#include <cstring>

namespace v16::substrate::detail {
namespace {

constexpr uint8_t kJcc[10]   = {0x84, 0x85, 0x8C, 0x8E, 0x8F, 0x8D, 0x82, 0x86, 0x87, 0x83};
constexpr uint8_t kSetcc[10] = {0x94, 0x95, 0x9C, 0x9E, 0x9F, 0x9D, 0x92, 0x96, 0x97, 0x93};

struct MemEnc {
    uint8_t pfx, op1, op2;
    bool    w, frex;
};

void append_modrm(uint8_t* buf, size_t& n, uint8_t rf, uint8_t base, int32_t disp) noexcept {
    const uint8_t m    = uint8_t(((rf & 7u) << 3) | (base & 7u));
    const bool    sib  = (base & 7u) == 4u;
    const bool    zero = disp == 0 && (base & 7u) != 5u;
    const bool    i8   = !zero && disp >= -128 && disp <= 127;
    buf[n++]           = uint8_t((zero ? 0u : (i8 ? 0x40u : 0x80u)) | m);
    if (sib) buf[n++] = 0x24u;
    if (i8)
        buf[n++] = uint8_t(int8_t(disp));
    else if (!zero)
        std::memcpy(buf + n, &disp, 4), n += 4;
}

struct X64Emitter : EmitBuf {
    bool    use_vex    = false;
    int32_t spill_base = 0, scratch_low = 0, save_base = 0;
    uint8_t sg[5]{}, nsg = 0;

    [[nodiscard]] static constexpr uint8_t rex(bool w, uint8_t r, uint8_t b) noexcept {
        return uint8_t(0x40u | (w ? 8u : 0u) | (((r >> 3) & 1u) << 2) | ((b >> 3) & 1u));
    }
    static size_t vex_hdr(
        uint8_t* b, uint8_t pp, bool w, uint8_t r, uint8_t v, uint8_t rm
    ) noexcept {
        const uint8_t ri = uint8_t((~(r >> 3) & 1u) << 7), bi = uint8_t((~(rm >> 3) & 1u) << 5);
        const uint8_t vi = uint8_t((~v & 0xFu) << 3);
        if (!w && bi != 0u) return b[0] = 0xC5u, b[1] = uint8_t(ri | vi | (pp & 3u)), 2u;
        b[0] = 0xC4u, b[1] = uint8_t(ri | 0x40u | bi | 1u);
        b[2] = uint8_t((w ? 0x80u : 0u) | vi | (pp & 3u));
        return 3u;
    }

    uint32_t emit_v(const uint8_t* p, size_t n, const char* m) noexcept {
        if (is_forbidden_nop_x86_64(p, n)) out.error = "VERIFY_FORBIDDEN_NOP_X86_64";
        const uint32_t off = code_pos();
        (void)raw.append(p, n);
        (void)marks.push_back({off, ssa});
        if (insp) push_disasm(off, p, n, m);
        return off;
    }
    uint32_t emit_b(std::initializer_list<uint8_t> bs, const char* m) noexcept {
        return emit_v(bs.begin(), bs.size(), m);
    }
    uint32_t emit_i32(std::initializer_list<uint8_t> pfx, int32_t v, const char* m) noexcept {
        uint8_t buf[16];
        std::memcpy(buf, pfx.begin(), pfx.size());
        std::memcpy(buf + pfx.size(), &v, 4);
        return emit_v(buf, pfx.size() + 4u, m);
    }
    uint32_t emit_lbl(std::initializer_list<uint8_t> bs, const char* nm, uint16_t lbl) noexcept {
        if (!insp) return emit_b(bs, nm);
        char mb[48];
        std::snprintf(mb, sizeof(mb), "%s L%u", nm, unsigned(lbl));
        return emit_b(bs, mb);
    }

    void rex_rr(uint8_t op, uint8_t rf, uint8_t rmf, const char* m) noexcept {
        emit_b({rex(true, rf, rmf), op, uint8_t(0xC0u | ((rf & 7u) << 3) | (rmf & 7u))}, m);
    }
    void mov_r(uint8_t d, uint8_t s, const char* m = "mov") noexcept {
        if (d != s) rex_rr(0x89, s, d, m);
    }
    void alu_imm(uint8_t ext, uint8_t reg, int32_t imm, const char* m) noexcept {
        const uint8_t rx = rex(true, 0, reg), mr = uint8_t(ext | (reg & 7u));
        if (imm >= -128 && imm <= 127)
            emit_b({rx, 0x83, mr, uint8_t(int8_t(imm))}, m);
        else
            emit_i32({rx, 0x81, mr}, imm, m);
    }
    void sse_rr(uint8_t pfx, bool w, uint8_t op, uint8_t rf, uint8_t rmf, const char* m) noexcept {
        uint8_t       buf[6];
        size_t        n  = 0;
        const uint8_t rx = rex(w, rf, rmf);
        if (pfx) buf[n++] = pfx;
        if (rx != 0x40u) buf[n++] = rx;
        buf[n++] = 0x0Fu, buf[n++] = op;
        buf[n++] = uint8_t(0xC0u | ((rf & 7u) << 3) | (rmf & 7u));
        emit_v(buf, n, m);
    }
    void vex_rr(
        uint8_t pp, bool w, uint8_t op, uint8_t r, uint8_t v, uint8_t rm, const char* m
    ) noexcept {
        uint8_t buf[8];
        size_t  n = vex_hdr(buf, pp, w, r, v, rm);
        buf[n++] = op, buf[n++] = uint8_t(0xC0u | ((r & 7u) << 3) | (rm & 7u));
        emit_v(buf, n, m);
    }
    void vex_sd(uint8_t op, uint8_t d, uint8_t v, uint8_t rm, const char* m) noexcept {
        vex_rr(3u, false, op, d, v, rm, m);
    }
    void sse_sd(uint8_t op, uint8_t d, uint8_t rm, const char* m) noexcept {
        sse_rr(0xF2u, false, op, d, rm, m);
    }
    void ucomisd(uint8_t rf, uint8_t rmf, const char* m) noexcept {
        use_vex ? vex_rr(1u, false, 0x2Eu, rf, 0u, rmf, m) :
                  sse_rr(0x66u, false, 0x2Eu, rf, rmf, m);
    }

    void emit_mem(MemEnc e, uint8_t rf, uint8_t base, int32_t disp, const char* m) noexcept {
        uint8_t       buf[16];
        size_t        n  = 0;
        const uint8_t rx = rex(e.w, rf, base);
        if (e.pfx) buf[n++] = e.pfx;
        if (rx != 0x40u || e.frex) buf[n++] = rx;
        buf[n++] = e.op1;
        if (e.op2) buf[n++] = e.op2;
        append_modrm(buf, n, rf, base, disp);
        emit_v(buf, n, m);
    }
    void vex_mem(
        uint8_t pp, uint8_t op, uint8_t rf, uint8_t v, uint8_t b, int32_t disp, const char* m
    ) noexcept {
        uint8_t buf[16];
        size_t  n = vex_hdr(buf, pp, false, rf, v, b);
        buf[n++]  = op;
        append_modrm(buf, n, rf, b, disp);
        emit_v(buf, n, m);
    }
    void mem64(uint8_t op, uint8_t r, uint8_t base, int32_t disp, const char* m) noexcept {
        emit_mem({0, op, 0, true, true}, r, base, disp, m);
    }

    void mov_imm64(uint8_t d, int32_t imm, bool keep_flags = false) noexcept {
        if (imm == 0 && !keep_flags) {
            const uint8_t mr = uint8_t(0xC0u | ((d & 7u) << 3) | (d & 7u));
            d >= 8 ? emit_b({0x45, 0x31, mr}, "xor r32,r32") : emit_b({0x31, mr}, "xor r32,r32");
        } else if (imm >= 0) {
            d >= 8 ? emit_i32({0x41, uint8_t(0xB8u + (d & 7u))}, imm, "mov r32, imm") :
                     emit_i32({uint8_t(0xB8u + d)}, imm, "mov r32, imm");
        } else {
            emit_i32({rex(true, 0, d), 0xC7, uint8_t(0xC0u | (d & 7u))}, imm, "mov r64, imm32");
        }
    }
    void ld_cp(uint8_t d, uint16_t ci) noexcept {
        const int32_t disp = int32_t(ci * 8u) - int32_t(raw.size() + 7u);
        emit_i32({rex(true, d, 0), 0x8B, uint8_t(0x05u | ((d & 7u) << 3))}, disp, "mov [rip]");
    }
    void ld_cp_f64(uint8_t d, uint16_t ci) noexcept {
        const uint8_t mr = uint8_t(0x05u | ((d & 7u) << 3));
        const int32_t b8 = int32_t(ci * 8u) - int32_t(raw.size() + 8u);
        if (use_vex)
            emit_i32(
                {0xC5u, uint8_t(((~(d >> 3) & 1u) << 7) | 0x7Bu), 0x10u, mr}, b8, "vmovsd [rip]"
            );
        else if (d >= 8)
            emit_i32({0xF2, 0x44, 0x0F, 0x10, mr}, b8 - 1, "movsd [rip]");
        else
            emit_i32({0xF2, 0x0F, 0x10, mr}, b8, "movsd [rip]");
    }
    void slot_addr(uint8_t d, int32_t sym_off) noexcept {
        mem64(0x8D, d, 5, -scratch_low + prog.resolve_slot_offset(sym_off), "lea slot_addr");
    }

    void mov_f(uint8_t d, uint8_t s) noexcept {
        if (d != s)
            use_vex ? vex_rr(1u, false, 0x28u, d, 0u, s, "vmovapd") : sse_sd(0x10, d, s, "movsd");
    }
    void load_f_mem(uint8_t d, uint8_t b, int32_t disp, const char* m) noexcept {
        use_vex ? vex_mem(3u, 0x10u, d, 0u, b, disp, m) :
                  emit_mem({0xF2, 0x0F, 0x10, false, false}, d, b, disp, m);
    }
    void store_f_mem(uint8_t v, uint8_t b, int32_t disp, const char* m) noexcept {
        use_vex ? vex_mem(3u, 0x11u, v, 0u, b, disp, m) :
                  emit_mem({0xF2, 0x0F, 0x11, false, false}, v, b, disp, m);
    }

    void emit_remat_g(uint16_t v, uint8_t d, bool keep_flags = false) noexcept {
        const auto& def = prog.insts[plan.remat_def[v]];
        if (def.op == MachOp::MovImm64)
            mov_imm64(d, def.imm64, keep_flags);
        else if (def.op == MachOp::LoadConstPool)
            ld_cp(d, def.const_idx);
        else if (def.op == MachOp::StackSlotAddr)
            slot_addr(d, def.imm32);
    }
    void emit_remat_f(uint16_t v, uint8_t d) noexcept {
        const auto& def = prog.insts[plan.remat_def[v]];
        if (def.op == MachOp::LoadConstF64) ld_cp_f64(d, def.const_idx);
    }

    uint8_t ld_g(uint16_t v, uint8_t sc, bool keep_flags = false) noexcept {
        const auto& vi = plan.vregs[v];
        if (!vi.spilled) return vi.phys_reg;
        if (plan.is_remat(v)) return emit_remat_g(v, sc, keep_flags), sc;
        return mem64(0x8B, sc, 5, -(spill_base + vi.spill_offset), "ld spill gpr"), sc;
    }
    void st_g(uint16_t v, uint8_t s) noexcept {
        const auto& vi = plan.vregs[v];
        if (!vi.spilled) return mov_r(vi.phys_reg, s);
        if (!plan.is_remat(v)) mem64(0x89, s, 5, -(spill_base + vi.spill_offset), "st spill gpr");
    }
    uint8_t ld_f(uint16_t v, uint8_t sc) noexcept {
        const auto& vi = plan.vregs[v];
        if (!vi.spilled) return vi.phys_reg;
        if (plan.is_remat(v)) return emit_remat_f(v, sc), sc;
        return load_f_mem(sc, 5, -(spill_base + vi.spill_offset), "ld spill fpr"), sc;
    }
    void st_f(uint16_t v, uint8_t s) noexcept {
        const auto& vi = plan.vregs[v];
        if (!vi.spilled) return mov_f(vi.phys_reg, s);
        if (!plan.is_remat(v)) store_f_mem(s, 5, -(spill_base + vi.spill_offset), "st spill fpr");
    }

    void jcc32(uint8_t cc2, uint16_t lbl, const char* nm) noexcept {
        const uint32_t di = insp ? uint32_t(insp->disasm.size()) : 0u;
        (void)fxs.push_back({emit_lbl({0x0F, cc2, 0, 0, 0, 0}, nm, lbl), di, lbl, 1});
    }
    void jmp(uint16_t lbl, uint8_t op = 0xE9, const char* nm = "jmp") noexcept {
        const uint32_t di = insp ? uint32_t(insp->disasm.size()) : 0u;
        (void)fxs.push_back({emit_lbl({op, 0, 0, 0, 0}, nm, lbl), di, lbl, 0});
    }

    void pmove(bool flt, const MoveLoc& dst, const MoveLoc& src) noexcept {
        auto base_of = [](const MoveLoc& m) noexcept -> uint8_t { return m.tag == 2u ? 4u : 5u; };
        auto off_of  = [&](const MoveLoc& m) noexcept -> int32_t {
            return m.tag == 2u ? m.offset :
                                 (m.tag == 1u ? 16 + m.offset : -(spill_base + m.offset));
        };
        auto ld_to = [&](uint8_t r) noexcept {
            if (src.kind == MoveLoc::Kind::Reg)
                flt ? mov_f(r, src.reg) : mov_r(r, src.reg, "mov pmove");
            else if (src.kind == MoveLoc::Kind::Remat)
                flt ? emit_remat_f(uint16_t(src.offset), r) : emit_remat_g(uint16_t(src.offset), r);
            else if (flt)
                load_f_mem(r, base_of(src), off_of(src), "ld pmove_xmm");
            else
                mem64(0x8Bu, r, base_of(src), off_of(src), "ld pmove_gpr");
        };
        if (dst.kind == MoveLoc::Kind::Reg) return ld_to(dst.reg);
        const uint8_t sc = flt ? 14u : 10u;
        const uint8_t sr = src.kind == MoveLoc::Kind::Reg ? src.reg : (ld_to(sc), sc);
        flt ? store_f_mem(sr, base_of(dst), off_of(dst), "st pmove_xmm") :
              mem64(0x89u, sr, base_of(dst), off_of(dst), "st pmove_gpr");
    }

    void xfer_saves(bool ld, const CallSaveMasks& sv) noexcept {
        int32_t sl = 0;
        for (uint8_t r = 0; r < 16; ++r)
            if ((sv.gpr >> r) & 1u) {
                const int32_t o = -(save_base + (sl++) * 8);
                mem64(ld ? 0x8Bu : 0x89u, r, 5, o, ld ? "rest caller_gpr" : "save caller_gpr");
            }
        for (uint8_t r = 0; r < 16; ++r)
            if ((sv.fpr64 >> r) & 1u) {
                const int32_t o = -(save_base + (sl++) * 8);
                ld ? load_f_mem(r, 5, o, "rest caller_xmm") :
                     store_f_mem(r, 5, o, "save caller_xmm");
            }
    }

    void epilogue() noexcept {
        for (uint8_t i = 0; i < nsg; ++i)
            mem64(0x8B, sg[i], 5, -int32_t((i + 1u) * 8u), "rest callee");
        emit_b({0x48, 0x89, 0xEC, 0x5D, 0xC3}, "leave; ret");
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
            const uint8_t d = plan.dst_reg(ins.dst, 10);
            if (ins.op == MachOp::MovImm64)
                mov_imm64(d, ins.imm64);
            else if (ins.op == MachOp::LoadConstPool)
                ld_cp(d, ins.const_idx);
            else
                slot_addr(d, ins.imm32);
            return st_g(ins.dst, d), true;
        }
        case MachOp::LoadConstF64:
            if (!plan.is_remat(ins.dst)) {
                const uint8_t d = plan.dst_reg(ins.dst, 14);
                ld_cp_f64(d, ins.const_idx), st_f(ins.dst, d);
            }
            return true;
        case MachOp::MovReg: return st_g(ins.dst, ld_g(ins.lhs, 10)), true;
        case MachOp::MovF64: return st_f(ins.dst, ld_f(ins.lhs, 14)), true;
        case MachOp::LoadI64:
        case MachOp::LoadU32:
        case MachOp::LoadS32:
        case MachOp::LoadU16:
        case MachOp::LoadS16:
        case MachOp::LoadU8:
        case MachOp::LoadS8: {
            const uint8_t                k      = uint8_t(ins.op) - uint8_t(MachOp::LoadI64);
            static constexpr uint8_t     kO1[7] = {0x8B, 0x8B, 0x63, 0x0F, 0x0F, 0x0F, 0x0F};
            static constexpr uint8_t     kO2[7] = {0, 0, 0, 0xB7, 0xBF, 0xB6, 0xBE};
            static constexpr const char* kMn[7]
                = {"mov r64,[m]",
                   "mov r32,[m]",
                   "movsxd",
                   "movzx u16",
                   "movsx s16",
                   "movzx u8",
                   "movsx s8"};
            const uint8_t b = ld_g(ins.lhs, 10), d = plan.dst_reg(ins.dst, 11);
            const bool    w = ins.op != MachOp::LoadU32;
            emit_mem({0, kO1[k], kO2[k], w, w}, d, b, ins.imm32, kMn[k]);
            return st_g(ins.dst, d), true;
        }
        case MachOp::StoreI64:
        case MachOp::StoreI32:
        case MachOp::StoreI16:
        case MachOp::StoreU8: {
            const bool   is64 = ins.op == MachOp::StoreI64, is16 = ins.op == MachOp::StoreI16;
            const bool   is8 = ins.op == MachOp::StoreU8;
            const char*  mn  = is64 ? "mov [m],r64" :
                                      (is16 ? "mov [m],r16" : (is8 ? "mov [m],r8" : "mov [m],r32"));
            const MemEnc enc{
                uint8_t(is16 ? 0x66u : 0u), uint8_t(is8 ? 0x88u : 0x89u), 0, is64, is64 || is8
            };
            emit_mem(enc, ld_g(ins.rhs, 11), ld_g(ins.lhs, 10), ins.imm32, mn);
            return true;
        }
        case MachOp::LoadF64: {
            const uint8_t b = ld_g(ins.lhs, 10), d = plan.dst_reg(ins.dst, 14);
            load_f_mem(d, b, ins.imm32, use_vex ? "vmovsd xmm,[m]" : "movsd xmm,[m]");
            return st_f(ins.dst, d), true;
        }
        case MachOp::LoadF32AsF64: {
            const uint8_t b = ld_g(ins.lhs, 10), d = plan.dst_reg(ins.dst, 14);
            if (use_vex) {
                vex_rr(1u, false, 0x57u, d, d, d, "vxorpd");
                vex_mem(2u, 0x5Au, d, d, b, ins.imm32, "vcvtss2sd xmm,[m]");
            } else {
                emit_mem({0xF3u, 0x0Fu, 0x5Au, false, false}, d, b, ins.imm32, "cvtss2sd xmm,[m]");
            }
            return st_f(ins.dst, d), true;
        }
        case MachOp::StoreF64: {
            const char* mn = use_vex ? "vmovsd [m],xmm" : "movsd [m],xmm";
            return store_f_mem(ld_f(ins.rhs, 14), ld_g(ins.lhs, 10), ins.imm32, mn), true;
        }
        case MachOp::StoreF64AsF32: {
            const uint8_t b = ld_g(ins.lhs, 10), v = ld_f(ins.rhs, 15);
            if (use_vex) {
                vex_sd(0x5Au, 14u, v, v, "vcvtsd2ss");
                vex_mem(2u, 0x11u, 14u, 0u, b, ins.imm32, "vmovss [m],xmm");
            } else {
                sse_sd(0x5Au, 14u, v, "cvtsd2ss");
                emit_mem({0xF3u, 0x0Fu, 0x11u, false, false}, 14u, b, ins.imm32, "movss [m],xmm");
            }
            return true;
        }
        case MachOp::AddImmI64:
        case MachOp::AndImmI64: {
            const uint8_t a = ld_g(ins.lhs, 10), d = plan.dst_reg(ins.dst, 10);
            mov_r(d, a);
            const bool ia = ins.op == MachOp::AndImmI64;
            alu_imm(ia ? 0xE0u : 0xC0u, d, ins.imm32, ia ? "and imm" : "add imm");
            return st_g(ins.dst, d), true;
        }
        case MachOp::ShiftImmI64: {
            const uint8_t a = ld_g(ins.lhs, 10), d = plan.dst_reg(ins.dst, 10);
            const uint8_t sh = uint8_t(ins.imm32 & 63);
            mov_r(d, a);
            if (sh != 0) {
                const uint8_t ext = ins.aux == uint8_t(ShiftKind::Shl)  ? 0xE0u :
                                    ins.aux == uint8_t(ShiftKind::ShrU) ? 0xE8u :
                                                                          0xF8u;
                emit_b({rex(true, 0, d), 0xC1, uint8_t(ext | (d & 7u)), sh}, "shift imm");
            }
            return st_g(ins.dst, d), true;
        }
        case MachOp::AddI64:
        case MachOp::SubI64:
        case MachOp::AndI64:
        case MachOp::OrI64:
        case MachOp::XorI64:
        case MachOp::AddI64Ovf:
        case MachOp::SubI64Ovf:
        case MachOp::MulI64:
        case MachOp::MulI64Ovf: {
            const uint8_t a = ld_g(ins.lhs, 10), d = plan.dst_reg(ins.dst, 10);
            uint8_t       b = ld_g(ins.rhs, 11);
            if (d != a) {
                if (d == b) mov_r(11, b, "mov r11"), b = 11;
                mov_r(d, a);
            }
            if (ins.op == MachOp::MulI64 || ins.op == MachOp::MulI64Ovf) {
                sse_rr(0, true, 0xAF, d, b, "imul");
            } else {
                const uint8_t op = (ins.op == MachOp::SubI64 || ins.op == MachOp::SubI64Ovf) ?
                                       0x29 :
                                   ins.op == MachOp::AndI64 ? 0x21 :
                                   ins.op == MachOp::OrI64  ? 0x09 :
                                   ins.op == MachOp::XorI64 ? 0x31 :
                                                              0x01;
                rex_rr(op, b, d, "alu64");
            }
            st_g(ins.dst, d);
            if (ins.op == MachOp::AddI64Ovf || ins.op == MachOp::SubI64Ovf
                || ins.op == MachOp::MulI64Ovf)
                jcc32(0x80, ins.target_label, "jo");
            return true;
        }
        case MachOp::ShlI64:
        case MachOp::SarI64: {
            uint8_t       a = ld_g(ins.lhs, 10);
            const uint8_t b = ld_g(ins.rhs, 11), d = plan.dst_reg(ins.dst, 10);
            if (a == 1) mov_r(10, 1, "mov r10, rcx"), a = 10;
            mov_r(1, b, "mov rcx"), mov_r(d, a);
            const bool    shl = ins.op == MachOp::ShlI64;
            const uint8_t mr  = uint8_t((shl ? 0xE0u : 0xF8u) | (d & 7u));
            emit_b({rex(true, 0, d), 0xD3, mr}, shl ? "shl cl" : "sar cl");
            return st_g(ins.dst, d), true;
        }
        case MachOp::NegI64: {
            const uint8_t a = ld_g(ins.lhs, 10), d = plan.dst_reg(ins.dst, 10);
            mov_r(d, a);
            emit_b({rex(true, 0, d), 0xF7, uint8_t(0xD8u | (d & 7u))}, "neg");
            return st_g(ins.dst, d), true;
        }
        case MachOp::SelectI64: {
            const uint8_t rc = ld_g(ins.fn_vreg, 10);
            rex_rr(0x85, rc, rc, "test cond");
            uint8_t       a = ld_g(ins.lhs, 10, true);
            const uint8_t b = ld_g(ins.rhs, 11, true), d = plan.dst_reg(ins.dst, 11);
            if (d != b) {
                if (d == a) mov_r(10, a, "mov r10"), a = 10;
                mov_r(d, b);
            }
            sse_rr(0, true, 0x45, d, a, "cmovnz");
            return st_g(ins.dst, d), true;
        }
        case MachOp::CvtI64ToF64: {
            const uint8_t a = ld_g(ins.lhs, 10), d = plan.dst_reg(ins.dst, 14);
            if (use_vex) {
                vex_rr(1u, false, 0x57u, d, d, d, "vxorpd");
                vex_rr(3u, true, 0x2Au, d, d, a, "vcvtsi2sd");
            } else {
                sse_rr(0xF2, true, 0x2A, d, a, "cvtsi2sd");
            }
            return st_f(ins.dst, d), true;
        }
        case MachOp::BitcastF64ToI64: {
            const uint8_t a = ld_f(ins.lhs, 14), d = plan.dst_reg(ins.dst, 10);
            use_vex ? vex_rr(1u, true, 0x7Eu, a, 0u, d, "vmovq r64, xmm") :
                      sse_rr(0x66, true, 0x7E, a, d, "movq r64, xmm");
            return st_g(ins.dst, d), true;
        }
        case MachOp::AddF64:
        case MachOp::SubF64:
        case MachOp::MulF64:
        case MachOp::DivF64: {
            static constexpr uint8_t kOp[4] = {0x58, 0x5C, 0x59, 0x5E};
            const uint8_t            fa = ld_f(ins.lhs, 14), fd = plan.dst_reg(ins.dst, 14);
            uint8_t                  fb = ld_f(ins.rhs, 15);
            const uint8_t            op = kOp[uint8_t(ins.op) - uint8_t(MachOp::AddF64)];
            if (use_vex) {
                vex_sd(op, fd, fa, fb, "vfop_sd");
            } else {
                if (fd != fa) {
                    if (fd == fb) sse_sd(0x10, 15, fb, "movsd xmm15"), fb = 15;
                    sse_sd(0x10, fd, fa, "movsd");
                }
                sse_sd(op, fd, fb, "fop_sd");
            }
            return st_f(ins.dst, fd), true;
        }
        case MachOp::SqrtF64: {
            const uint8_t fa = ld_f(ins.lhs, 14), fd = plan.dst_reg(ins.dst, 14);
            use_vex ? vex_sd(0x51u, fd, fa, fa, "vsqrtsd") : sse_sd(0x51, fd, fa, "sqrtsd");
            return st_f(ins.dst, fd), true;
        }
        case MachOp::NegF64:
        case MachOp::AbsF64: {
            const uint8_t fa = ld_f(ins.lhs, 14), fd = plan.dst_reg(ins.dst, 14);
            const bool    neg = ins.op == MachOp::NegF64;
            use_vex ? vex_rr(1u, true, 0x7Eu, fa, 0u, 10u, "vmovq r10, xmm") :
                      sse_rr(0x66, true, 0x7E, fa, 10, "movq r10, xmm");
            emit_b(
                {0x49, 0x0F, 0xBA, uint8_t(neg ? 0xFAu : 0xF2u), 0x3F},
                neg ? "btc r10,63" : "btr r10,63"
            );
            use_vex ? vex_rr(1u, true, 0x6Eu, fd, 0u, 10u, "vmovq xmm, r10") :
                      sse_rr(0x66, true, 0x6E, fd, 10, "movq xmm, r10");
            return st_f(ins.dst, fd), true;
        }
        case MachOp::SelectF64: {
            mov_f(14, ld_f(ins.lhs, 14)), mov_f(15, ld_f(ins.rhs, 15));
            const uint8_t rc = ld_g(ins.fn_vreg, 10);
            rex_rr(0x85, rc, rc, "test cond");
            const uint32_t di  = insp ? uint32_t(insp->disasm.size()) : 0u;
            const uint32_t off = emit_b({0x75, 0x00}, "jnz +skip");
            mov_f(14, 15);
            raw[size_t(cp_bytes) + off + 1u] = uint8_t(code_pos() - (off + 2u));
            if (insp && di < insp->disasm.size()) {
                try {
                    insp->disasm[di].hex_bytes = hex_enc(raw.data() + cp_bytes + off, 2);
                } catch (...) { return out.error = "INSPECT_ALLOC_FAILED", false; }
            }
            return st_f(ins.dst, 14), true;
        }
        case MachOp::CmpI64: {
            const uint8_t a = ld_g(ins.lhs, 10), b = ld_g(ins.rhs, 11),
                          d = plan.dst_reg(ins.dst, 10);
            rex_rr(0x39, b, a, "cmp");
            emit_b({0x41, 0x0F, kSetcc[uint8_t(ins.cond)], 0xC2}, "setcc r10b");
            sse_rr(0, true, 0xB6, d, 10, "movzx r64, r10b");
            return st_g(ins.dst, d), true;
        }
        case MachOp::CmpF64: {
            const uint8_t fa = ld_f(ins.lhs, 14), fb = ld_f(ins.rhs, 15),
                          d  = plan.dst_reg(ins.dst, 10);
            const bool    sw = ins.cond == CondCode::Lt || ins.cond == CondCode::Le;
            ucomisd(sw ? fb : fa, sw ? fa : fb, sw ? "ucomisd b, a" : "ucomisd a, b");
            if (sw || ins.cond == CondCode::Gt || ins.cond == CondCode::Ge) {
                const bool st = ins.cond == CondCode::Lt || ins.cond == CondCode::Gt;
                emit_b({0x41, 0x0F, uint8_t(st ? 0x97u : 0x93u), 0xC2}, "seta/ae r10b");
            } else if (ins.cond == CondCode::Eq) {
                emit_b(
                    {0x41, 0x0F, 0x94, 0xC2, 0x41, 0x0F, 0x9B, 0xC3, 0x45, 0x20, 0xDA}, "sete&setnp"
                );
            } else {
                emit_b(
                    {0x41, 0x0F, 0x95, 0xC2, 0x41, 0x0F, 0x9A, 0xC3, 0x45, 0x08, 0xDA}, "setne|setp"
                );
            }
            sse_rr(0, true, 0xB6, d, 10, "movzx r64, r10b");
            return st_g(ins.dst, d), true;
        }
        case MachOp::Jump: return jmp(ins.target_label), true;
        case MachOp::BranchZero:
        case MachOp::BranchNonZero: {
            const uint8_t r  = ld_g(ins.lhs, 10);
            const bool    nz = ins.op == MachOp::BranchNonZero;
            rex_rr(0x85, r, r, "test");
            return jcc32(nz ? 0x85 : 0x84, ins.target_label, nz ? "jnz" : "jz"), true;
        }
        case MachOp::BranchCmpI64:
            rex_rr(0x39, ld_g(ins.rhs, 11), ld_g(ins.lhs, 10), "cmp");
            return jcc32(kJcc[uint8_t(ins.cond)], ins.target_label, "jcc"), true;
        case MachOp::BranchCmpImmI64:
            alu_imm(0xF8u, ld_g(ins.lhs, 10), ins.imm32, "cmp imm");
            return jcc32(kJcc[uint8_t(ins.cond)], ins.target_label, "jcc"), true;
        case MachOp::BranchCmpF64: {
            const uint8_t fa = ld_f(ins.lhs, 14), fb = ld_f(ins.rhs, 15);
            const bool    sw = ins.cond == CondCode::Lt || ins.cond == CondCode::Le;
            ucomisd(sw ? fb : fa, sw ? fa : fb, sw ? "ucomisd b, a" : "ucomisd a, b");
            if (sw || ins.cond == CondCode::Gt || ins.cond == CondCode::Ge) {
                const bool st = ins.cond == CondCode::Lt || ins.cond == CondCode::Gt;
                jcc32(st ? 0x87 : 0x83, ins.target_label, "ja/ae");
            } else if (ins.cond == CondCode::Eq) {
                emit_b({0x7A, 0x06}, "jp +6"), jcc32(0x84, ins.target_label, "je");
            } else {
                jcc32(0x8A, ins.target_label, "jp"), jcc32(0x85, ins.target_label, "jne");
            }
            return true;
        }
        case MachOp::CallConstPtrI64:
        case MachOp::CallConstPtrF64:
        case MachOp::CallConstPtrBoxF64:
        case MachOp::CallIndirectI64:
        case MachOp::CallSelfI64: {
            const auto sv  = plan.call_saves[idx];
            const bool flt = mach_op_dst_bank(ins) == OpBank::Fpr64;
            xfer_saves(false, sv);
            if (ins.op == MachOp::CallIndirectI64) mov_r(11u, ld_g(ins.lhs, 11), "mov r11, target");
            emit_abi_moves(AbiMoveDir::CallArgs, *this, prog.call_args_of(ins), 10u, 14u);
            if (ins.op == MachOp::CallIndirectI64) {
                emit_b({0x41, 0xFF, 0xD3}, "call r11");
            } else if (ins.op == MachOp::CallSelfI64) {
                const int64_t rel64 = -int64_t(code_pos() + 5u);
                if (rel64 < INT32_MIN || rel64 > INT32_MAX)
                    return out.error = "BRANCH_DISP_OVERFLOW_X86_64", false;
                emit_i32({0xE8}, int32_t(rel64), "call self");
            } else {
                const int32_t disp = int32_t(ins.const_idx * 8u) - int32_t(raw.size() + 6u);
                emit_i32({0xFF, 0x15}, disp, "call [rip]");
            }
            if (ins.dst != kInvalidVReg) flt ? mov_f(14, 0) : rex_rr(0x89, 0, 10, "mov r10, rax");
            xfer_saves(true, sv);
            if (ins.dst != kInvalidVReg) flt ? st_f(ins.dst, 14) : st_g(ins.dst, 10);
            return true;
        }
        case MachOp::MemBarrier:
            if (ins.aux == 0u || ins.aux >= 3u) emit_b({0x0F, 0xAE, 0xF0}, "mfence");
            return true;
        case MachOp::DeoptSpill:
            emit_i32({0x41, 0xBA}, ins.imm32, "mov r10d, plan_idx");
            return jmp(deopt_lbl, 0xE8, "call"), true;
        case MachOp::RetI64:
            if (ins.lhs != kInvalidVReg) mov_r(0, ld_g(ins.lhs, 10), "mov rax");
            return epilogue(), true;
        case MachOp::RetF64:
            if (ins.lhs != kInvalidVReg) mov_f(0, ld_f(ins.lhs, 14));
            return epilogue(), true;
        default: return true;
        }
    }
};

}   // namespace

/// Lower register-allocated Unified64 MachProgram into System V / Win64 x86-64 machine code.
void compile_x86_64(
    const MachProgram& prog,
    const ArchSpec&    spec,
    const AllocPlan&   plan,
    CompileOptions     opts,
    CompiledArtifact&  out,
    InspectArtifact*   inspect_out
) noexcept {
    X64Emitter e{{prog, spec, plan, out, inspect_out}, opts.simd_mode == SimdMode::Avx2_256};
    if (!e.init_cp()) return;
    for (uint8_t r : {uint8_t(3), uint8_t(12), uint8_t(13), uint8_t(14), uint8_t(15)})
        if ((plan.used_callee_gpr >> r) & 1u) e.sg[e.nsg++] = r;

    e.spill_base  = int32_t(e.nsg * 8u + 8u);
    e.scratch_low = e.spill_base + int32_t(plan.num_spill_slots * 8u + prog.scratch_bytes());
    e.save_base   = e.scratch_low + 8;
    const uint32_t rbp_z
        = (uint32_t(e.save_base + int32_t(plan.max_call_save_slots) * 8) + 15u) & ~15u;
    const uint32_t fb = (rbp_z + (((plan.max_out_stack_args * 8u) + 15u) & ~15u) + 15u) & ~15u;
    serialize_deopt_meta(prog, plan, true, e.spill_base, -e.scratch_low, e.raw.data());

    e.emit_b({0x55}, "push rbp");
    e.emit_b({0x48, 0x89, 0xE5}, "mov rbp, rsp");
    if (fb > 0) e.alu_imm(0xE8u, 4, int32_t(fb), "sub rsp, fb");
    for (uint8_t i = 0; i < e.nsg; ++i)
        e.mem64(0x89, e.sg[i], 5, -int32_t((i + 1u) * 8u), "save callee");
    emit_abi_moves(AbiMoveDir::Params, e, {}, 10u, 14u);

    if (!e.run_layout(e)) return;
    if (!prog.deopt_plans.empty()) {
        e.begin_deopt_stub();
        const int32_t mdisp = int32_t(prog.deopt_meta_cp_start * 8u) - int32_t(e.raw.size() + 7u);
        e.emit_i32({0x4C, 0x8D, 0x1D}, mdisp, "lea r11, [rip+meta]");
        (void)e.trelocs.push_back(e.emit_b({0xE9, 0, 0, 0, 0}, "jmp slab_trampoline") + 1u);
    }
    if (prog.arena().oom()) return void(out.error = "COMPILE_ARENA_OOM");

    uint8_t* const cb  = e.raw.data() + e.cp_bytes;
    const size_t   csz = e.raw.size() - e.cp_bytes;
    for (const auto& fx : e.fxs) {
        if (fx.lbl >= e.loff.size() || e.loff[fx.lbl] == 0xFFFFFFFFu)
            return void(out.error = "UNRESOLVED_LABEL_X86_64");
        const uint32_t len = fx.kind == 0 ? 5u : 6u;
        if (size_t(fx.off) + len > csz) return void(out.error = "COMPILE_ARENA_OOM");
        const int64_t rel64 = int64_t(e.loff[fx.lbl]) - int64_t(fx.off + len);
        if (rel64 < INT32_MIN || rel64 > INT32_MAX)
            return void(out.error = "BRANCH_DISP_OVERFLOW_X86_64");
        const auto rel = int32_t(rel64);
        std::memcpy(cb + fx.off + (len - 4u), &rel, 4);
        if (inspect_out && fx.di < inspect_out->disasm.size()) {
            try {
                inspect_out->disasm[fx.di].hex_bytes = hex_enc(cb + fx.off, len);
            } catch (...) { return void(out.error = "INSPECT_ALLOC_FAILED"); }
        }
    }
    e.finish_spans();
}

}   // namespace v16::substrate::detail
