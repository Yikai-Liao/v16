#include "reg_alloc.hpp"

namespace fulmen::substrate::detail {

void compile_x86_64(const MachProgram& prog, const RuntimeArchSpec& spec, const AllocPlan& plan, CompiledArtifact& out, bool dis) {
    std::vector<uint8_t> code;
    code.reserve(prog.insts.size() * 8 + 96);
    uint32_t ssa = 0, line = 0;
    auto emit_v = [&](const uint8_t* p, size_t n, std::string m) -> uint32_t {
        uint32_t off = uint32_t(code.size());
        code.insert(code.end(), p, p + n);
        if (dis) out.disasm.push_back({off, ssa, line, hex_enc(p, n), std::move(m)});
        return off;
    };
    auto emit_b = [&](std::initializer_list<uint8_t> bs, std::string m) -> uint32_t { return emit_v(bs.begin(), bs.size(), std::move(m)); };
    auto rex = [](bool w, uint8_t r, uint8_t b) -> uint8_t { return uint8_t(0x40u | (w ? 8u : 0u) | (((r >> 3) & 1u) << 2) | ((b >> 3) & 1u)); };
    auto rex_rr = [&](uint8_t op, uint8_t rf, uint8_t rmf, std::string m) { emit_b({rex(true, rf, rmf), op, uint8_t(0xC0u | ((rf & 7u) << 3) | (rmf & 7u))}, std::move(m)); };
    auto sse_rr = [&](uint8_t pfx, bool w, uint8_t op, uint8_t rf, uint8_t rmf, std::string m) {
        uint8_t rx = rex(w, rf, rmf);
        if (pfx) {
            if (rx != 0x40u) emit_b({pfx, rx, 0x0Fu, op, uint8_t(0xC0u | ((rf & 7u) << 3) | (rmf & 7u))}, std::move(m));
            else emit_b({pfx, 0x0Fu, op, uint8_t(0xC0u | ((rf & 7u) << 3) | (rmf & 7u))}, std::move(m));
        } else {
            emit_b({rx, 0x0Fu, op, uint8_t(0xC0u | ((rf & 7u) << 3) | (rmf & 7u))}, std::move(m));
        }
    };
    auto emit_mem = [&](uint8_t pfx, bool w, bool force_rex, uint8_t op1, uint8_t op2, bool two_op, uint8_t rf, uint8_t base, int32_t disp, std::string m) {
        uint8_t buf[16]; size_t n = 0;
        if (pfx) buf[n++] = pfx;
        uint8_t rx = rex(w, rf, base);
        if (rx != 0x40u || force_rex) buf[n++] = rx;
        buf[n++] = op1;
        if (two_op) buf[n++] = op2;
        buf[n++] = uint8_t(0x80u | ((rf & 7u) << 3) | (base & 7u));
        if ((base & 7u) == 4u) buf[n++] = 0x24u;
        std::memcpy(buf + n, &disp, 4); n += 4;
        emit_v(buf, n, std::move(m));
    };

    std::vector<uint8_t> sg;
    for (uint8_t r : {3, 12, 13, 14, 15}) if ((plan.used_callee_gpr >> r) & 1u) sg.push_back(r);

    const int32_t spill_base = int32_t(sg.size() * 8 + 8);
    const int32_t scratch_aligned = int32_t((prog.scratch_bytes() + 7u) & ~7u);
    const int32_t scratch_low = spill_base + int32_t(plan.num_spill_slots * 8) + scratch_aligned;
    const int32_t stage_base = scratch_low + 8;
    const int32_t save_base = stage_base + 56;
    const uint32_t fb = ((uint32_t(save_base + int32_t(plan.max_call_save_slots) * 8) + 15u) & ~15u);

    emit_b({0x55}, "push rbp");
    emit_b({0x48, 0x89, 0xE5}, "mov rbp, rsp");
    emit_b({0x48, 0x81, 0xEC, uint8_t(fb), uint8_t(fb >> 8), uint8_t(fb >> 16), uint8_t(fb >> 24)}, "sub rsp, fb");
    for (size_t i = 0; i < sg.size(); ++i) emit_mem(0, true, true, 0x89, 0, false, sg[i], 5, -int32_t((i + 1) * 8), "save callee");

    auto ld_g = [&](uint16_t v, uint8_t sc) -> uint8_t {
        const auto& vi = plan.vregs[v];
        if (!vi.spilled) return vi.phys_reg;
        emit_mem(0, true, true, 0x8B, 0, false, sc, 5, -(spill_base + vi.spill_offset), "ld spill gpr");
        return sc;
    };
    auto st_g = [&](uint16_t v, uint8_t s) {
        const auto& vi = plan.vregs[v];
        if (!vi.spilled) { if (vi.phys_reg != s) rex_rr(0x89, s, vi.phys_reg, "mov"); return; }
        emit_mem(0, true, true, 0x89, 0, false, s, 5, -(spill_base + vi.spill_offset), "st spill gpr");
    };
    auto ld_f = [&](uint16_t v, uint8_t sc) -> uint8_t {
        const auto& vi = plan.vregs[v];
        if (!vi.spilled) return vi.phys_reg;
        emit_mem(0xF2, false, false, 0x0F, 0x10, true, sc, 5, -(spill_base + vi.spill_offset), "ld spill fpr");
        return sc;
    };
    auto st_f = [&](uint16_t v, uint8_t s) {
        const auto& vi = plan.vregs[v];
        if (!vi.spilled) { if (vi.phys_reg != s) sse_rr(0xF2, false, 0x10, vi.phys_reg, s, "movsd"); return; }
        emit_mem(0xF2, false, false, 0x0F, 0x11, true, s, 5, -(spill_base + vi.spill_offset), "st spill fpr");
    };

    {
        uint8_t gi = 0, fi = 0;
        for (uint8_t p = 0; p < prog.num_params && p < prog.num_vregs; ++p) {
            bool flt = prog.vreg_is_float[p];
            uint8_t src = flt ? spec.arg_fprs[fi++] : spec.arg_gprs[gi++];
            if (plan.vregs[p].live_start > plan.vregs[p].live_end) continue;
            if (flt) emit_mem(0xF2, false, false, 0x0F, 0x11, true, src, 5, -(stage_base + int32_t(p * 8)), "stage param_xmm");
            else     emit_mem(0, true, true, 0x89, 0, false, src, 5, -(stage_base + int32_t(p * 8)), "stage param_gpr");
        }
        for (uint8_t p = 0; p < prog.num_params && p < prog.num_vregs; ++p) {
            if (plan.vregs[p].live_start > plan.vregs[p].live_end) continue;
            if (prog.vreg_is_float[p]) {
                uint8_t d = plan.vregs[p].spilled ? 14 : plan.vregs[p].phys_reg;
                emit_mem(0xF2, false, false, 0x0F, 0x10, true, d, 5, -(stage_base + int32_t(p * 8)), "ld param_xmm");
                if (plan.vregs[p].spilled) st_f(p, d);
            } else {
                uint8_t d = plan.vregs[p].spilled ? 10 : plan.vregs[p].phys_reg;
                emit_mem(0, true, true, 0x8B, 0, false, d, 5, -(stage_base + int32_t(p * 8)), "ld param_gpr");
                if (plan.vregs[p].spilled) st_g(p, d);
            }
        }
    }

    std::vector<uint32_t> loff(prog.num_labels, 0xFFFFFFFFu);
    std::vector<Fixup> fxs;
    auto jcc32 = [&](uint8_t cc2, uint16_t lbl, const char* nm) {
        uint32_t di = uint32_t(out.disasm.size()), off = emit_b({0x0F, cc2, 0, 0, 0, 0}, std::string(nm) + " L" + std::to_string(lbl));
        fxs.push_back({off, di, lbl, 1});
    };
    auto emit_epilogue = [&]() {
        for (size_t i = 0; i < sg.size(); ++i) emit_mem(0, true, true, 0x8B, 0, false, sg[i], 5, -int32_t((i + 1) * 8), "rest callee");
        emit_b({0x48, 0x89, 0xEC, 0x5D, 0xC3}, "leave; ret");
    };
    static constexpr uint8_t kJcc[6] = {0x84, 0x85, 0x8C, 0x8E, 0x8F, 0x8D};
    static constexpr uint8_t kSetcc[6] = {0x94, 0x95, 0x9C, 0x9E, 0x9F, 0x9D};

    for (uint32_t idx = 0; idx < prog.insts.size(); ++idx) {
        const auto& ins = prog.insts[idx];
        ssa = ins.ssa_id; line = ins.py_line;
        switch (ins.op) {
            case MachOp::Label: if (ins.target_label < loff.size()) loff[ins.target_label] = uint32_t(code.size()); break;
            case MachOp::MovImm64: {
                uint8_t d = plan.vregs[ins.dst].spilled ? 10 : plan.vregs[ins.dst].phys_reg;
                uint64_t u = uint64_t(ins.imm64);
                emit_b({uint8_t(0x48u | ((d >> 3) & 1u)), uint8_t(0xB8u + (d & 7u)),
                        uint8_t(u), uint8_t(u >> 8), uint8_t(u >> 16), uint8_t(u >> 24),
                        uint8_t(u >> 32), uint8_t(u >> 40), uint8_t(u >> 48), uint8_t(u >> 56)}, "movabs");
                if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d);
                break;
            }
            case MachOp::LoadConstPool: {
                uint8_t d = plan.vregs[ins.dst].spilled ? 10 : plan.vregs[ins.dst].phys_reg;
                int32_t disp = int32_t(ins.const_idx * 8) - int32_t(out.entry_offset + code.size() + 7);
                emit_b({rex(true, d, 0), 0x8B, uint8_t(0x05u | ((d & 7u) << 3)), uint8_t(disp), uint8_t(disp >> 8), uint8_t(disp >> 16), uint8_t(disp >> 24)}, "mov [rip]");
                if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d);
                break;
            }
            case MachOp::LoadConstF64: {
                uint8_t d = plan.vregs[ins.dst].spilled ? 14 : plan.vregs[ins.dst].phys_reg;
                bool hi = (d >= 8); uint32_t ilen = hi ? 9u : 8u;
                int32_t disp = int32_t(ins.const_idx * 8) - int32_t(out.entry_offset + code.size() + ilen);
                if (hi) emit_b({0xF2, 0x44, 0x0F, 0x10, uint8_t(0x05u | ((d & 7u) << 3)), uint8_t(disp), uint8_t(disp >> 8), uint8_t(disp >> 16), uint8_t(disp >> 24)}, "movsd [rip]");
                else    emit_b({0xF2, 0x0F, 0x10, uint8_t(0x05u | ((d & 7u) << 3)), uint8_t(disp), uint8_t(disp >> 8), uint8_t(disp >> 16), uint8_t(disp >> 24)}, "movsd [rip]");
                if (plan.vregs[ins.dst].spilled) st_f(ins.dst, d);
                break;
            }
            case MachOp::MovReg: st_g(ins.dst, ld_g(ins.lhs, 10)); break;
            case MachOp::MovF64: st_f(ins.dst, ld_f(ins.lhs, 14)); break;
            case MachOp::StackSlotAddr: {
                uint8_t d = plan.vregs[ins.dst].spilled ? 10 : plan.vregs[ins.dst].phys_reg;
                emit_mem(0, true, true, 0x8D, 0, false, d, 5, -scratch_low + prog.resolve_slot_offset(ins.imm32), "lea slot_addr");
                if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d);
                break;
            }
            case MachOp::LoadI64:  { uint8_t b = ld_g(ins.lhs, 10), d = plan.vregs[ins.dst].spilled ? 11 : plan.vregs[ins.dst].phys_reg; emit_mem(0, true, true, 0x8B, 0, false, d, b, ins.imm32, "mov r64,[m]"); if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d); break; }
            case MachOp::LoadU32:  { uint8_t b = ld_g(ins.lhs, 10), d = plan.vregs[ins.dst].spilled ? 11 : plan.vregs[ins.dst].phys_reg; emit_mem(0, false, false, 0x8B, 0, false, d, b, ins.imm32, "mov r32,[m]"); if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d); break; }
            case MachOp::LoadS32:  { uint8_t b = ld_g(ins.lhs, 10), d = plan.vregs[ins.dst].spilled ? 11 : plan.vregs[ins.dst].phys_reg; emit_mem(0, true, true, 0x63, 0, false, d, b, ins.imm32, "movsxd"); if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d); break; }
            case MachOp::LoadU8:   { uint8_t b = ld_g(ins.lhs, 10), d = plan.vregs[ins.dst].spilled ? 11 : plan.vregs[ins.dst].phys_reg; emit_mem(0, true, true, 0x0F, 0xB6, true, d, b, ins.imm32, "movzx u8"); if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d); break; }
            case MachOp::StoreI64: { uint8_t b = ld_g(ins.lhs, 10), v = ld_g(ins.rhs, 11); emit_mem(0, true, true, 0x89, 0, false, v, b, ins.imm32, "mov [m],r64"); break; }
            case MachOp::StoreI32: { uint8_t b = ld_g(ins.lhs, 10), v = ld_g(ins.rhs, 11); emit_mem(0, false, false, 0x89, 0, false, v, b, ins.imm32, "mov [m],r32"); break; }
            case MachOp::StoreU8:  { uint8_t b = ld_g(ins.lhs, 10), v = ld_g(ins.rhs, 11); emit_mem(0, false, true, 0x88, 0, false, v, b, ins.imm32, "mov [m],r8"); break; }
            case MachOp::LoadF64:  { uint8_t b = ld_g(ins.lhs, 10), d = plan.vregs[ins.dst].spilled ? 14 : plan.vregs[ins.dst].phys_reg; emit_mem(0xF2, false, false, 0x0F, 0x10, true, d, b, ins.imm32, "movsd xmm,[m]"); if (plan.vregs[ins.dst].spilled) st_f(ins.dst, d); break; }
            case MachOp::StoreF64: { uint8_t b = ld_g(ins.lhs, 10), v = ld_f(ins.rhs, 14); emit_mem(0xF2, false, false, 0x0F, 0x11, true, v, b, ins.imm32, "movsd [m],xmm"); break; }
            case MachOp::AddImmI64: case MachOp::SubImmI64: {
                uint8_t a = ld_g(ins.lhs, 10), d = plan.vregs[ins.dst].spilled ? 10 : plan.vregs[ins.dst].phys_reg;
                if (d != a) rex_rr(0x89, a, d, "mov");
                uint8_t ext = (ins.op == MachOp::SubImmI64) ? 0xE8u : 0xC0u;
                uint32_t u = uint32_t(ins.imm32);
                emit_b({rex(true, 0, d), 0x81, uint8_t(ext | (d & 7u)), uint8_t(u), uint8_t(u >> 8), uint8_t(u >> 16), uint8_t(u >> 24)}, "alu imm32");
                if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d);
                break;
            }
            case MachOp::AddI64: case MachOp::SubI64: case MachOp::AndI64: case MachOp::OrI64: case MachOp::XorI64:
            case MachOp::AddI64Ovf: case MachOp::SubI64Ovf: {
                uint8_t a = ld_g(ins.lhs, 10), b = ld_g(ins.rhs, 11), d = plan.vregs[ins.dst].spilled ? 10 : plan.vregs[ins.dst].phys_reg;
                if (d != a) { if (d == b) { rex_rr(0x89, b, 11, "mov r11"); b = 11; } rex_rr(0x89, a, d, "mov"); }
                uint8_t op = (ins.op == MachOp::SubI64 || ins.op == MachOp::SubI64Ovf) ? 0x29 : (ins.op == MachOp::AndI64 ? 0x21 : (ins.op == MachOp::OrI64 ? 0x09 : (ins.op == MachOp::XorI64 ? 0x31 : 0x01)));
                rex_rr(op, b, d, "alu64");
                if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d);
                if (ins.op == MachOp::AddI64Ovf || ins.op == MachOp::SubI64Ovf) jcc32(0x80, ins.target_label, "jo");
                break;
            }
            case MachOp::MulI64: case MachOp::MulI64Ovf: {
                uint8_t a = ld_g(ins.lhs, 10), b = ld_g(ins.rhs, 11), d = plan.vregs[ins.dst].spilled ? 10 : plan.vregs[ins.dst].phys_reg;
                if (d != a) { if (d == b) { rex_rr(0x89, b, 11, "mov r11"); b = 11; } rex_rr(0x89, a, d, "mov"); }
                sse_rr(0, true, 0xAF, d, b, "imul");
                if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d);
                if (ins.op == MachOp::MulI64Ovf) jcc32(0x80, ins.target_label, "jo");
                break;
            }
            case MachOp::ShlI64: case MachOp::SarI64: {
                uint8_t a = ld_g(ins.lhs, 10), b = ld_g(ins.rhs, 11), d = plan.vregs[ins.dst].spilled ? 10 : plan.vregs[ins.dst].phys_reg;
                rex_rr(0x89, b, 1, "mov rcx");
                if (d != a) rex_rr(0x89, a, d, "mov");
                emit_b({rex(true, 0, d), 0xD3, uint8_t((ins.op == MachOp::ShlI64 ? 0xE0u : 0xF8u) | (d & 7u))}, ins.op == MachOp::ShlI64 ? "shl cl" : "sar cl");
                if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d);
                break;
            }
            case MachOp::NegI64: {
                uint8_t a = ld_g(ins.lhs, 10), d = plan.vregs[ins.dst].spilled ? 10 : plan.vregs[ins.dst].phys_reg;
                if (d != a) rex_rr(0x89, a, d, "mov");
                emit_b({rex(true, 0, d), 0xF7, uint8_t(0xD8u | (d & 7u))}, "neg");
                if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d);
                break;
            }
            case MachOp::SelectI64: {
                uint8_t a = ld_g(ins.lhs, 10), b = ld_g(ins.rhs, 11);
                rex_rr(0x89, b, 1, "mov rcx, rhs");
                if (a != 10) rex_rr(0x89, a, 10, "mov r10, lhs");
                uint8_t rc = ld_g(ins.fn_vreg, 11);
                rex_rr(0x85, rc, rc, "test cond");
                sse_rr(0, true, 0x45, 1, 10, "cmovnz rcx, r10");
                st_g(ins.dst, 1);
                break;
            }
            case MachOp::CvtI64ToF64:     { uint8_t a = ld_g(ins.lhs, 10), d = plan.vregs[ins.dst].spilled ? 14 : plan.vregs[ins.dst].phys_reg; sse_rr(0xF2, true, 0x2A, d, a, "cvtsi2sd"); if (plan.vregs[ins.dst].spilled) st_f(ins.dst, d); break; }
            case MachOp::CvtF64ToI64:     { uint8_t a = ld_f(ins.lhs, 14), d = plan.vregs[ins.dst].spilled ? 10 : plan.vregs[ins.dst].phys_reg; sse_rr(0xF2, true, 0x2C, d, a, "cvttsd2si"); if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d); break; }
            case MachOp::BitcastF64ToI64: { uint8_t a = ld_f(ins.lhs, 14), d = plan.vregs[ins.dst].spilled ? 10 : plan.vregs[ins.dst].phys_reg; sse_rr(0x66, true, 0x7E, a, d, "movq r64, xmm"); if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d); break; }
            case MachOp::BitcastI64ToF64: { uint8_t a = ld_g(ins.lhs, 10), d = plan.vregs[ins.dst].spilled ? 14 : plan.vregs[ins.dst].phys_reg; sse_rr(0x66, true, 0x6E, d, a, "movq xmm, r64"); if (plan.vregs[ins.dst].spilled) st_f(ins.dst, d); break; }
            case MachOp::AddF64: case MachOp::SubF64: case MachOp::MulF64: case MachOp::DivF64: {
                uint8_t fa = ld_f(ins.lhs, 14), fb = ld_f(ins.rhs, 15), fd = plan.vregs[ins.dst].spilled ? 14 : plan.vregs[ins.dst].phys_reg;
                if (fd != fa) { if (fd == fb) { sse_rr(0xF2, false, 0x10, 15, fb, "movsd xmm15"); fb = 15; } sse_rr(0xF2, false, 0x10, fd, fa, "movsd"); }
                uint8_t op = ins.op == MachOp::AddF64 ? 0x58 : (ins.op == MachOp::SubF64 ? 0x5C : (ins.op == MachOp::MulF64 ? 0x59 : 0x5E));
                sse_rr(0xF2, false, op, fd, fb, "fop_sd");
                if (plan.vregs[ins.dst].spilled) st_f(ins.dst, fd);
                break;
            }
            case MachOp::SqrtF64: { uint8_t fa = ld_f(ins.lhs, 14), fd = plan.vregs[ins.dst].spilled ? 14 : plan.vregs[ins.dst].phys_reg; sse_rr(0xF2, false, 0x51, fd, fa, "sqrtsd"); if (plan.vregs[ins.dst].spilled) st_f(ins.dst, fd); break; }
            case MachOp::NegF64: case MachOp::AbsF64: {
                uint8_t fa = ld_f(ins.lhs, 14), fd = plan.vregs[ins.dst].spilled ? 14 : plan.vregs[ins.dst].phys_reg;
                sse_rr(0x66, true, 0x7E, fa, 10, "movq r10, xmm");
                emit_b({0x49, 0x0F, 0xBA, uint8_t(ins.op == MachOp::NegF64 ? 0xFAu : 0xF2u), 0x3F}, ins.op == MachOp::NegF64 ? "btc r10,63" : "btr r10,63");
                sse_rr(0x66, true, 0x6E, fd, 10, "movq xmm, r10");
                if (plan.vregs[ins.dst].spilled) st_f(ins.dst, fd);
                break;
            }
            case MachOp::SelectF64: {
                uint8_t fa = ld_f(ins.lhs, 14), fb = ld_f(ins.rhs, 15);
                if (fa != 14) sse_rr(0xF2, false, 0x10, 14, fa, "movsd xmm14, lhs");
                if (fb != 15) sse_rr(0xF2, false, 0x10, 15, fb, "movsd xmm15, rhs");
                uint8_t rc = ld_g(ins.fn_vreg, 10);
                rex_rr(0x85, rc, rc, "test cond");
                emit_b({0x75, 0x05}, "jnz +5");
                sse_rr(0xF2, false, 0x10, 14, 15, "movsd xmm14, xmm15");
                st_f(ins.dst, 14);
                break;
            }
            case MachOp::CmpI64: {
                uint8_t a = ld_g(ins.lhs, 10), b = ld_g(ins.rhs, 11), d = plan.vregs[ins.dst].spilled ? 10 : plan.vregs[ins.dst].phys_reg;
                rex_rr(0x39, b, a, "cmp");
                emit_b({0x41, 0x0F, kSetcc[uint8_t(ins.cond)], 0xC2}, "setcc r10b");
                sse_rr(0, true, 0xB6, d, 10, "movzx r64, r10b");
                if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d);
                break;
            }
            case MachOp::CmpF64: {
                uint8_t fa = ld_f(ins.lhs, 14), fb = ld_f(ins.rhs, 15), d = plan.vregs[ins.dst].spilled ? 10 : plan.vregs[ins.dst].phys_reg;
                if (ins.cond == CondCode::Lt || ins.cond == CondCode::Le) {
                    sse_rr(0x66, false, 0x2E, fb, fa, "ucomisd b, a");
                    emit_b({0x41, 0x0F, uint8_t(ins.cond == CondCode::Lt ? 0x97u : 0x93u), 0xC2}, "seta/ae r10b");
                } else if (ins.cond == CondCode::Gt || ins.cond == CondCode::Ge) {
                    sse_rr(0x66, false, 0x2E, fa, fb, "ucomisd a, b");
                    emit_b({0x41, 0x0F, uint8_t(ins.cond == CondCode::Gt ? 0x97u : 0x93u), 0xC2}, "seta/ae r10b");
                } else if (ins.cond == CondCode::Eq) {
                    sse_rr(0x66, false, 0x2E, fa, fb, "ucomisd a, b");
                    emit_b({0x41, 0x0F, 0x94, 0xC2, 0x41, 0x0F, 0x9B, 0xC3, 0x45, 0x20, 0xDA}, "sete&setnp");
                } else {
                    sse_rr(0x66, false, 0x2E, fa, fb, "ucomisd a, b");
                    emit_b({0x41, 0x0F, 0x95, 0xC2, 0x41, 0x0F, 0x9A, 0xC3, 0x45, 0x08, 0xDA}, "setne|setp");
                }
                sse_rr(0, true, 0xB6, d, 10, "movzx r64, r10b");
                if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d);
                break;
            }
            case MachOp::Jump: { uint32_t di = uint32_t(out.disasm.size()), off = emit_b({0xE9, 0, 0, 0, 0}, "jmp"); fxs.push_back({off, di, ins.target_label, 0}); break; }
            case MachOp::BranchZero: case MachOp::BranchNonZero: {
                uint8_t r = ld_g(ins.lhs, 10); rex_rr(0x85, r, r, "test");
                jcc32(ins.op == MachOp::BranchNonZero ? 0x85 : 0x84, ins.target_label, ins.op == MachOp::BranchNonZero ? "jnz" : "jz");
                break;
            }
            case MachOp::BranchCmpI64: {
                uint8_t a = ld_g(ins.lhs, 10), b = ld_g(ins.rhs, 11); rex_rr(0x39, b, a, "cmp");
                jcc32(kJcc[uint8_t(ins.cond)], ins.target_label, "jcc");
                break;
            }
            case MachOp::BranchCmpImmI64: {
                uint8_t a = ld_g(ins.lhs, 10);
                uint32_t u = uint32_t(ins.imm32);
                emit_b({rex(true, 0, a), 0x81, uint8_t(0xF8u | (a & 7u)), uint8_t(u), uint8_t(u >> 8), uint8_t(u >> 16), uint8_t(u >> 24)}, "cmp imm32");
                jcc32(kJcc[uint8_t(ins.cond)], ins.target_label, "jcc");
                break;
            }
            case MachOp::BranchCmpF64: {
                uint8_t fa = ld_f(ins.lhs, 14), fb = ld_f(ins.rhs, 15);
                if (ins.cond == CondCode::Lt || ins.cond == CondCode::Le) {
                    sse_rr(0x66, false, 0x2E, fb, fa, "ucomisd b, a");
                    jcc32(ins.cond == CondCode::Lt ? 0x87 : 0x83, ins.target_label, "ja/ae");
                } else if (ins.cond == CondCode::Gt || ins.cond == CondCode::Ge) {
                    sse_rr(0x66, false, 0x2E, fa, fb, "ucomisd a, b");
                    jcc32(ins.cond == CondCode::Gt ? 0x87 : 0x83, ins.target_label, "ja/ae");
                } else if (ins.cond == CondCode::Eq) {
                    sse_rr(0x66, false, 0x2E, fa, fb, "ucomisd a, b");
                    emit_b({0x7A, 0x06}, "jp +6");
                    jcc32(0x84, ins.target_label, "je");
                } else {
                    sse_rr(0x66, false, 0x2E, fa, fb, "ucomisd a, b");
                    jcc32(0x8A, ins.target_label, "jp");
                    jcc32(0x85, ins.target_label, "jne");
                }
                break;
            }
            case MachOp::CallConstPtrI64: case MachOp::CallRegI64:
            case MachOp::CallConstPtrF64: case MachOp::CallConstPtrBoxF64:
            case MachOp::CallSelfI64:     case MachOp::CallSelfF64: {
                const auto sv = plan.call_saves[idx];
                const bool ret_flt = (ins.op == MachOp::CallConstPtrF64 || ins.op == MachOp::CallSelfF64);
                if (ins.op == MachOp::CallRegI64)
                    emit_mem(0, true, true, 0x89, 0, false, ld_g(ins.fn_vreg, 10), 5, -(stage_base + 48), "stage fn");
                for (uint8_t k = 0; k < ins.num_call_args && k < 6; ++k) {
                    uint16_t av = ins.call_args[k];
                    if (prog.vreg_is_float[av]) emit_mem(0xF2, false, false, 0x0F, 0x11, true, ld_f(av, 14), 5, -(stage_base + int32_t(k * 8)), "stage arg_xmm");
                    else                        emit_mem(0, true, true, 0x89, 0, false, ld_g(av, 10), 5, -(stage_base + int32_t(k * 8)), "stage arg_gpr");
                }
                int32_t sslot = 0;
                for (uint8_t r = 0; r < 16; ++r) if ((sv.gpr >> r) & 1u) emit_mem(0, true, true, 0x89, 0, false, r, 5, -(save_base + (sslot++) * 8), "save caller_gpr");
                for (uint8_t r = 0; r < 16; ++r) if ((sv.fpr >> r) & 1u) emit_mem(0xF2, false, false, 0x0F, 0x11, true, r, 5, -(save_base + (sslot++) * 8), "save caller_xmm");
                uint8_t gi = 0, fi = 0;
                for (uint8_t k = 0; k < ins.num_call_args && k < 6; ++k) {
                    if (prog.vreg_is_float[ins.call_args[k]]) emit_mem(0xF2, false, false, 0x0F, 0x10, true, spec.arg_fprs[fi++], 5, -(stage_base + int32_t(k * 8)), "ld arg_xmm");
                    else                                      emit_mem(0, true, true, 0x8B, 0, false, spec.arg_gprs[gi++], 5, -(stage_base + int32_t(k * 8)), "ld arg_gpr");
                }
                if (ins.op == MachOp::CallSelfI64 || ins.op == MachOp::CallSelfF64) {
                    int32_t rel = -int32_t(code.size() + 5);
                    emit_b({0xE8, uint8_t(rel), uint8_t(rel >> 8), uint8_t(rel >> 16), uint8_t(rel >> 24)}, "call self");
                } else if (ins.op == MachOp::CallRegI64) {
                    emit_mem(0, true, true, 0x8B, 0, false, 10, 5, -(stage_base + 48), "mov r10, fn");
                    emit_b({0x41, 0xFF, 0xD2}, "call r10");
                } else {
                    int32_t disp = int32_t(ins.const_idx * 8) - int32_t(out.entry_offset + code.size() + 6);
                    emit_b({0xFF, 0x15, uint8_t(disp), uint8_t(disp >> 8), uint8_t(disp >> 16), uint8_t(disp >> 24)}, "call [rip]");
                }
                if (ins.dst != kInvalidVReg) { if (ret_flt) sse_rr(0xF2, false, 0x10, 14, 0, "movsd xmm14, xmm0"); else rex_rr(0x89, 0, 10, "mov r10, rax"); }
                sslot = 0;
                for (uint8_t r = 0; r < 16; ++r) if ((sv.gpr >> r) & 1u) emit_mem(0, true, true, 0x8B, 0, false, r, 5, -(save_base + (sslot++) * 8), "rest caller_gpr");
                for (uint8_t r = 0; r < 16; ++r) if ((sv.fpr >> r) & 1u) emit_mem(0xF2, false, false, 0x0F, 0x10, true, r, 5, -(save_base + (sslot++) * 8), "rest caller_xmm");
                if (ins.dst != kInvalidVReg) { if (ret_flt) st_f(ins.dst, 14); else st_g(ins.dst, 10); }
                break;
            }
            case MachOp::RetI64: { if (ins.lhs != kInvalidVReg) { uint8_t r = ld_g(ins.lhs, 10); if (r != 0) rex_rr(0x89, r, 0, "mov rax"); } emit_epilogue(); break; }
            case MachOp::RetF64: { if (ins.lhs != kInvalidVReg) { uint8_t r = ld_f(ins.lhs, 14); if (r != 0) sse_rr(0xF2, false, 0x10, 0, r, "movsd xmm0"); } emit_epilogue(); break; }
        }
    }
    for (const auto& fx : fxs) {
        if (fx.lbl >= loff.size() || loff[fx.lbl] == 0xFFFFFFFFu) { out.error = "UNRESOLVED_LABEL_X86_64"; return; }
        uint32_t len = (fx.kind == 0) ? 5u : 6u;
        int32_t rel = int32_t(loff[fx.lbl]) - int32_t(fx.off + len);
        std::memcpy(code.data() + fx.off + (len - 4u), &rel, 4);
        if (dis && fx.di < out.disasm.size()) out.disasm[fx.di].hex_bytes = hex_enc(code.data() + fx.off, len);
    }
    out.raw_buffer.insert(out.raw_buffer.end(), code.begin(), code.end());
}

} // namespace fulmen::substrate::detail
