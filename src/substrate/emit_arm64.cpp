#include "reg_alloc.hpp"

namespace fulmen::substrate {

namespace detail {

void compile_arm64(const MachProgram& prog, const RuntimeArchSpec& spec, const AllocPlan& plan, CompiledArtifact& out, bool dis) {
    std::vector<uint8_t> code;
    code.reserve(prog.insts.size() * 8 + 96);
    uint32_t ssa = 0, line = 0;
    auto emit32 = [&](uint32_t w, std::string m) -> uint32_t {
        uint32_t off = uint32_t(code.size());
        uint8_t b[4] = {uint8_t(w), uint8_t(w >> 8), uint8_t(w >> 16), uint8_t(w >> 24)};
        code.insert(code.end(), b, b + 4);
        if (dis) out.disasm.push_back({off, ssa, line, hex_enc(b, 4), std::move(m)});
        return off;
    };
    auto rg = [](uint8_t r) { return std::string(gpr_name(TargetArch::ARM64, r)); };
    auto rf = [](uint8_t r) { return std::string(fpr_name(TargetArch::ARM64, r)); };

    std::vector<uint8_t> sg, sf;
    for (uint8_t r = 19; r <= 28; ++r) if ((plan.used_callee_gpr >> r) & 1u) sg.push_back(r);
    for (uint8_t r = 8; r <= 15; ++r)  if ((plan.used_callee_fpr >> r) & 1u) sf.push_back(r);

    const uint32_t hdr = ((uint32_t(2 + sg.size() + sf.size()) * 8u) + 15u) & ~15u;
    const uint32_t scratch_off = hdr + plan.num_spill_slots * 8u;
    const uint32_t stage_off = scratch_off + ((prog.scratch_bytes() + 7u) & ~7u);
    const uint32_t save_off = stage_off + 56u;
    const uint32_t fb = (save_off + plan.max_call_save_slots * 8u + 15u) & ~15u;

    auto mov_imm = [&](uint8_t d, int64_t val) {
        uint64_t u = uint64_t(val);
        if (val < 0 && val >= -65536) {
            emit32(0x92800000u | (uint32_t(~u & 0xFFFFu) << 5) | d, "movn " + rg(d));
            return;
        }
        emit32(0xD2800000u | (uint32_t(u & 0xFFFFu) << 5) | d, "movz " + rg(d));
        for (uint32_t hw = 1; hw < 4; ++hw)
            if (uint16_t c = uint16_t((u >> (hw * 16)) & 0xFFFFu))
                emit32(0xF2800000u | (hw << 21) | (uint32_t(c) << 5) | d, "movk " + rg(d));
    };

    auto emit_mem64 = [&](uint32_t opc_sc, uint32_t opc_unsc, uint8_t sh, uint8_t rt, uint8_t rn, int32_t off, const char* nm) {
        const int32_t unit = 1 << sh;
        if (off >= 0 && (off % unit == 0) && (off / unit < 4096)) {
            emit32(opc_sc | (uint32_t(off / unit) << 10) | (uint32_t(rn) << 5) | rt, nm);
        } else if (off >= -256 && off <= 255) {
            emit32(opc_unsc | ((uint32_t(off) & 0x1FFu) << 12) | (uint32_t(rn) << 5) | rt, nm);
        } else {
            mov_imm(8, off);
            emit32(0x8B080008u | (uint32_t(rn) << 5), "add x8");
            emit32(opc_sc | (8u << 5) | rt, nm);
        }
    };

    if (fb <= 504u) emit32(0xA9800000u | ((uint32_t(-int32_t(fb / 8)) & 0x7Fu) << 15) | (30u << 10) | (31u << 5) | 29u, "stp x29, x30, [sp, #-fb]!");
    else if (fb <= 4080u) { emit32(0xD10003FFu | ((fb & 0xFFFu) << 10), "sub sp"); emit32(0xA9007BFDu, "stp x29, x30, [sp]"); }
    else { mov_imm(16, fb); emit32(0xCB3063FFu, "sub sp, sp, x16"); emit32(0xA9007BFDu, "stp x29, x30, [sp]"); }
    emit32(0x910003FDu, "mov x29, sp");

    for (size_t i = 0; i < sg.size(); ++i) emit_mem64(0xF9000000u, 0xF8000000u, 3, sg[i], 29, int32_t(16 + i * 8), "str callee_x");
    const uint32_t fbase = uint32_t(16 + sg.size() * 8);
    for (size_t j = 0; j < sf.size(); ++j) emit_mem64(0xFD000000u, 0xFC000000u, 3, sf[j], 29, int32_t(fbase + j * 8), "str callee_d");
    if (!prog.const_pool.empty()) {
        int32_t rel = -int32_t(out.entry_offset + code.size());
        emit32(0x10000000u | ((uint32_t(rel) & 3u) << 29) | ((uint32_t(rel >> 2) & 0x7FFFFu) << 5) | 20u, "adr x20, R_CONST");
    }

    auto mov_r = [&](uint8_t d, uint8_t s) { if (d != s) emit32(0xAA0003E0u | (uint32_t(s) << 16) | d, "mov " + rg(d) + ", " + rg(s)); };
    auto mov_f = [&](uint8_t d, uint8_t s) { if (d != s) emit32(0x1E604000u | (uint32_t(s) << 5) | d, "fmov " + rf(d) + ", " + rf(s)); };
    auto ld_g = [&](uint16_t v, uint8_t sc) -> uint8_t {
        const auto& vi = plan.vregs[v];
        if (!vi.spilled) return vi.phys_reg;
        emit_mem64(0xF9400000u, 0xF8400000u, 3, sc, 29, int32_t(hdr) + vi.spill_offset, "ldr spill_x");
        return sc;
    };
    auto st_g = [&](uint16_t v, uint8_t s) {
        const auto& vi = plan.vregs[v];
        if (!vi.spilled) { mov_r(vi.phys_reg, s); return; }
        emit_mem64(0xF9000000u, 0xF8000000u, 3, s, 29, int32_t(hdr) + vi.spill_offset, "str spill_x");
    };
    auto ld_f = [&](uint16_t v, uint8_t sc) -> uint8_t {
        const auto& vi = plan.vregs[v];
        if (!vi.spilled) return vi.phys_reg;
        emit_mem64(0xFD400000u, 0xFC400000u, 3, sc, 29, int32_t(hdr) + vi.spill_offset, "ldr spill_d");
        return sc;
    };
    auto st_f = [&](uint16_t v, uint8_t s) {
        const auto& vi = plan.vregs[v];
        if (!vi.spilled) { mov_f(vi.phys_reg, s); return; }
        emit_mem64(0xFD000000u, 0xFC000000u, 3, s, 29, int32_t(hdr) + vi.spill_offset, "str spill_d");
    };

    {
        uint8_t gi = 0, fi = 0;
        for (uint8_t p = 0; p < prog.num_params && p < prog.num_vregs; ++p) {
            bool flt = prog.vreg_is_float[p];
            uint8_t src = flt ? spec.arg_fprs[fi++] : spec.arg_gprs[gi++];
            if (plan.vregs[p].live_start > plan.vregs[p].live_end) continue;
            if (flt) emit_mem64(0xFD000000u, 0xFC000000u, 3, src, 29, int32_t(stage_off + p * 8u), "stage param_d");
            else     emit_mem64(0xF9000000u, 0xF8000000u, 3, src, 29, int32_t(stage_off + p * 8u), "stage param_x");
        }
        for (uint8_t p = 0; p < prog.num_params && p < prog.num_vregs; ++p) {
            if (plan.vregs[p].live_start > plan.vregs[p].live_end) continue;
            if (prog.vreg_is_float[p]) {
                uint8_t d = plan.vregs[p].spilled ? 16 : plan.vregs[p].phys_reg;
                emit_mem64(0xFD400000u, 0xFC400000u, 3, d, 29, int32_t(stage_off + p * 8u), "load param_d");
                if (plan.vregs[p].spilled) st_f(p, d);
            } else {
                uint8_t d = plan.vregs[p].spilled ? 16 : plan.vregs[p].phys_reg;
                emit_mem64(0xF9400000u, 0xF8400000u, 3, d, 29, int32_t(stage_off + p * 8u), "load param_x");
                if (plan.vregs[p].spilled) st_g(p, d);
            }
        }
    }

    std::vector<uint32_t> loff(prog.num_labels, 0xFFFFFFFFu);
    std::vector<Fixup> fxs;
    static constexpr uint8_t kICc[6] = {0x0, 0x1, 0xB, 0xD, 0xC, 0xA};
    static constexpr uint8_t kFCc[6] = {0x0, 0x1, 0x4, 0x9, 0xC, 0xA};
    auto bcond = [&](uint8_t cc, uint16_t lbl, const char* nm) {
        uint32_t di = uint32_t(out.disasm.size()), off = emit32(0x54000000u | cc, std::string(nm) + " L" + std::to_string(lbl));
        fxs.push_back({off, di, lbl, 1});
    };
    auto emit_epilogue = [&]() {
        for (size_t j = 0; j < sf.size(); ++j) emit_mem64(0xFD400000u, 0xFC400000u, 3, sf[j], 29, int32_t(fbase + j * 8), "ldr callee_d");
        for (size_t i = 0; i < sg.size(); ++i) emit_mem64(0xF9400000u, 0xF8400000u, 3, sg[i], 29, int32_t(16 + i * 8), "ldr callee_x");
        if (fb <= 504u) emit32(0xA8C00000u | (((fb / 8u) & 0x7Fu) << 15) | (30u << 10) | (31u << 5) | 29u, "ldp x29, x30");
        else if (fb <= 4080u) { emit32(0xA9407BFDu, "ldp x29, x30"); emit32(0x910003FFu | ((fb & 0xFFFu) << 10), "add sp"); }
        else { emit32(0xA9407BFDu, "ldp x29, x30"); mov_imm(16, fb); emit32(0x8B3063FFu, "add sp, sp, x16"); }
        emit32(0xD65F03C0u, "ret");
    };

    for (uint32_t idx = 0; idx < prog.insts.size(); ++idx) {
        const auto& ins = prog.insts[idx];
        ssa = ins.ssa_id; line = ins.py_line;
        switch (ins.op) {
            case MachOp::Label: if (ins.target_label < loff.size()) loff[ins.target_label] = uint32_t(code.size()); break;
            case MachOp::MovImm64: { uint8_t d = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg; mov_imm(d, ins.imm64); if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d); break; }
            case MachOp::LoadConstPool: { uint8_t d = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg; emit_mem64(0xF9400000u, 0xF8400000u, 3, d, 20, int32_t(ins.const_idx * 8), "ldr x, [x20]"); if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d); break; }
            case MachOp::LoadConstF64:  { uint8_t d = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg; emit_mem64(0xFD400000u, 0xFC400000u, 3, d, 20, int32_t(ins.const_idx * 8), "ldr d, [x20]"); if (plan.vregs[ins.dst].spilled) st_f(ins.dst, d); break; }
            case MachOp::MovReg: st_g(ins.dst, ld_g(ins.lhs, 16)); break;
            case MachOp::MovF64: st_f(ins.dst, ld_f(ins.lhs, 16)); break;
            case MachOp::StackSlotAddr: {
                uint8_t d = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg;
                int32_t off = int32_t(scratch_off) + prog.resolve_slot_offset(ins.imm32);
                if (off >= 0 && off < 4096) emit32(0x91000000u | (uint32_t(off) << 10) | (29u << 5) | d, "add slot_addr");
                else { mov_imm(d, off); emit32(0x8B0003A0u | (uint32_t(d) << 16) | d, "add slot_addr"); }
                if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d);
                break;
            }
            case MachOp::LoadI64:  { uint8_t b = ld_g(ins.lhs, 16), d = plan.vregs[ins.dst].spilled ? 17 : plan.vregs[ins.dst].phys_reg; emit_mem64(0xF9400000u, 0xF8400000u, 3, d, b, ins.imm32, "ldr x"); if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d); break; }
            case MachOp::LoadU32:  { uint8_t b = ld_g(ins.lhs, 16), d = plan.vregs[ins.dst].spilled ? 17 : plan.vregs[ins.dst].phys_reg; emit_mem64(0xB9400000u, 0xB8400000u, 2, d, b, ins.imm32, "ldr w"); if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d); break; }
            case MachOp::LoadS32:  { uint8_t b = ld_g(ins.lhs, 16), d = plan.vregs[ins.dst].spilled ? 17 : plan.vregs[ins.dst].phys_reg; emit_mem64(0xB9800000u, 0xB8800000u, 2, d, b, ins.imm32, "ldrsw"); if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d); break; }
            case MachOp::LoadU8:   { uint8_t b = ld_g(ins.lhs, 16), d = plan.vregs[ins.dst].spilled ? 17 : plan.vregs[ins.dst].phys_reg; emit_mem64(0x39400000u, 0x38400000u, 0, d, b, ins.imm32, "ldrb"); if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d); break; }
            case MachOp::StoreI64: { uint8_t b = ld_g(ins.lhs, 16), v = ld_g(ins.rhs, 17); emit_mem64(0xF9000000u, 0xF8000000u, 3, v, b, ins.imm32, "str x"); break; }
            case MachOp::StoreI32: { uint8_t b = ld_g(ins.lhs, 16), v = ld_g(ins.rhs, 17); emit_mem64(0xB9000000u, 0xB8000000u, 2, v, b, ins.imm32, "str w"); break; }
            case MachOp::StoreU8:  { uint8_t b = ld_g(ins.lhs, 16), v = ld_g(ins.rhs, 17); emit_mem64(0x39000000u, 0x38000000u, 0, v, b, ins.imm32, "strb"); break; }
            case MachOp::LoadF64:  { uint8_t b = ld_g(ins.lhs, 16), d = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg; emit_mem64(0xFD400000u, 0xFC400000u, 3, d, b, ins.imm32, "ldr d"); if (plan.vregs[ins.dst].spilled) st_f(ins.dst, d); break; }
            case MachOp::StoreF64: { uint8_t b = ld_g(ins.lhs, 16), v = ld_f(ins.rhs, 16); emit_mem64(0xFD000000u, 0xFC000000u, 3, v, b, ins.imm32, "str d"); break; }
            case MachOp::AddImmI64: case MachOp::SubImmI64: {
                uint8_t a = ld_g(ins.lhs, 16), d = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg;
                bool sub = (ins.op == MachOp::SubImmI64);
                int64_t v = ins.imm32;
                if (v < 0) { sub = !sub; v = -v; }
                if (v >= 0 && v < 4096) emit32((sub ? 0xD1000000u : 0x91000000u) | (uint32_t(v) << 10) | (uint32_t(a) << 5) | d, sub ? "sub imm" : "add imm");
                else { mov_imm(17, ins.imm32); emit32((ins.op == MachOp::SubImmI64 ? 0xCB110000u : 0x8B110000u) | (uint32_t(a) << 5) | d, "alu imm"); }
                if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d);
                break;
            }
            case MachOp::AddI64: case MachOp::SubI64: case MachOp::MulI64: case MachOp::AndI64:
            case MachOp::OrI64:  case MachOp::XorI64: case MachOp::ShlI64: case MachOp::SarI64: {
                uint8_t a = ld_g(ins.lhs, 16), b = ld_g(ins.rhs, 17), d = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg;
                uint32_t opc = ins.op == MachOp::AddI64 ? 0x8B000000u : (ins.op == MachOp::SubI64 ? 0xCB000000u : (ins.op == MachOp::MulI64 ? 0x9B007C00u :
                              (ins.op == MachOp::AndI64 ? 0x8A000000u : (ins.op == MachOp::OrI64 ? 0xAA000000u : (ins.op == MachOp::XorI64 ? 0xCA000000u :
                              (ins.op == MachOp::ShlI64 ? 0x9AC02000u : 0x9AC02800u))))));
                emit32(opc | (uint32_t(b) << 16) | (uint32_t(a) << 5) | d, "alu " + rg(d));
                if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d);
                break;
            }
            case MachOp::NegI64: { uint8_t a = ld_g(ins.lhs, 16), d = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg; emit32(0xCB0003E0u | (uint32_t(a) << 16) | d, "neg " + rg(d)); if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d); break; }
            case MachOp::SelectI64: {
                uint8_t rc = ld_g(ins.fn_vreg, 16); emit32(0xF100001Fu | (uint32_t(rc) << 5), "cmp cond, #0");
                uint8_t a = ld_g(ins.lhs, 16), b = ld_g(ins.rhs, 17), d = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg;
                emit32(0x9A801000u | (uint32_t(b) << 16) | (uint32_t(a) << 5) | d, "csel " + rg(d));
                if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d);
                break;
            }
            case MachOp::AddI64Ovf: case MachOp::SubI64Ovf: {
                uint8_t a = ld_g(ins.lhs, 16), b = ld_g(ins.rhs, 17), d = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg;
                emit32(((ins.op == MachOp::AddI64Ovf) ? 0xAB000000u : 0xEB000000u) | (uint32_t(b) << 16) | (uint32_t(a) << 5) | d, "adds/subs");
                if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d);
                bcond(0x6u, ins.target_label, "b.vs");
                break;
            }
            case MachOp::MulI64Ovf: {
                uint8_t a = ld_g(ins.lhs, 16), b = ld_g(ins.rhs, 17), d = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg;
                emit32(0x9B407C00u | (uint32_t(b) << 16) | (uint32_t(a) << 5) | 8u, "smulh x8");
                emit32(0x9B007C00u | (uint32_t(b) << 16) | (uint32_t(a) << 5) | d, "mul " + rg(d));
                emit32(0xEB80FC1Fu | (uint32_t(d) << 16) | (8u << 5), "cmp x8, asr #63");
                if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d);
                bcond(0x1u, ins.target_label, "b.ne");
                break;
            }
            case MachOp::CvtI64ToF64:     { uint8_t a = ld_g(ins.lhs, 16), d = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg; emit32(0x9E620000u | (uint32_t(a) << 5) | d, "scvtf"); if (plan.vregs[ins.dst].spilled) st_f(ins.dst, d); break; }
            case MachOp::CvtF64ToI64:     { uint8_t a = ld_f(ins.lhs, 16), d = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg; emit32(0x9E780000u | (uint32_t(a) << 5) | d, "fcvtzs"); if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d); break; }
            case MachOp::BitcastF64ToI64: { uint8_t a = ld_f(ins.lhs, 16), d = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg; emit32(0x9E660000u | (uint32_t(a) << 5) | d, "fmov x, d"); if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d); break; }
            case MachOp::BitcastI64ToF64: { uint8_t a = ld_g(ins.lhs, 16), d = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg; emit32(0x9E670000u | (uint32_t(a) << 5) | d, "fmov d, x"); if (plan.vregs[ins.dst].spilled) st_f(ins.dst, d); break; }
            case MachOp::AddF64: case MachOp::SubF64: case MachOp::MulF64: case MachOp::DivF64: {
                uint8_t fa = ld_f(ins.lhs, 16), fb = ld_f(ins.rhs, 17), fd = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg;
                uint32_t opc = ins.op == MachOp::AddF64 ? 0x1E602800u : (ins.op == MachOp::SubF64 ? 0x1E603800u : (ins.op == MachOp::MulF64 ? 0x1E600800u : 0x1E601800u));
                emit32(opc | (uint32_t(fb) << 16) | (uint32_t(fa) << 5) | fd, "fop " + rf(fd));
                if (plan.vregs[ins.dst].spilled) st_f(ins.dst, fd);
                break;
            }
            case MachOp::NegF64: case MachOp::SqrtF64: case MachOp::AbsF64: {
                uint8_t fa = ld_f(ins.lhs, 16), fd = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg;
                uint32_t opc = ins.op == MachOp::SqrtF64 ? 0x1E61C000u : (ins.op == MachOp::AbsF64 ? 0x1E60C000u : 0x1E614000u);
                emit32(opc | (uint32_t(fa) << 5) | fd, "funary " + rf(fd));
                if (plan.vregs[ins.dst].spilled) st_f(ins.dst, fd);
                break;
            }
            case MachOp::SelectF64: {
                uint8_t rc = ld_g(ins.fn_vreg, 16); emit32(0xF100001Fu | (uint32_t(rc) << 5), "cmp cond, #0");
                uint8_t fa = ld_f(ins.lhs, 16), fb = ld_f(ins.rhs, 17), fd = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg;
                emit32(0x1E601C00u | (uint32_t(fb) << 16) | (uint32_t(fa) << 5) | fd, "fcsel " + rf(fd));
                if (plan.vregs[ins.dst].spilled) st_f(ins.dst, fd);
                break;
            }
            case MachOp::CmpI64: {
                uint8_t a = ld_g(ins.lhs, 16), b = ld_g(ins.rhs, 17), d = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg;
                emit32(0xEB00001Fu | (uint32_t(b) << 16) | (uint32_t(a) << 5), "cmp");
                emit32(0x9A9F07E0u | (uint32_t(kICc[uint8_t(ins.cond)] ^ 1u) << 12) | d, "cset");
                if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d);
                break;
            }
            case MachOp::CmpF64: {
                uint8_t fa = ld_f(ins.lhs, 16), fb = ld_f(ins.rhs, 17), d = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg;
                emit32(0x1E602000u | (uint32_t(fb) << 16) | (uint32_t(fa) << 5), "fcmp");
                emit32(0x9A9F07E0u | (uint32_t(kFCc[uint8_t(ins.cond)] ^ 1u) << 12) | d, "cset");
                if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d);
                break;
            }
            case MachOp::Jump: { uint32_t di = uint32_t(out.disasm.size()), off = emit32(0x14000000u, "b L" + std::to_string(ins.target_label)); fxs.push_back({off, di, ins.target_label, 0}); break; }
            case MachOp::BranchZero: case MachOp::BranchNonZero: {
                uint8_t r = ld_g(ins.lhs, 16); bool nz = (ins.op == MachOp::BranchNonZero);
                uint32_t di = uint32_t(out.disasm.size()), off = emit32((nz ? 0xB5000000u : 0xB4000000u) | r, nz ? "cbnz" : "cbz");
                fxs.push_back({off, di, ins.target_label, 1});
                break;
            }
            case MachOp::BranchCmpI64: {
                uint8_t a = ld_g(ins.lhs, 16), b = ld_g(ins.rhs, 17);
                emit32(0xEB00001Fu | (uint32_t(b) << 16) | (uint32_t(a) << 5), "cmp");
                bcond(kICc[uint8_t(ins.cond)], ins.target_label, "b.cc");
                break;
            }
            case MachOp::BranchCmpImmI64: {
                uint8_t a = ld_g(ins.lhs, 16);
                if (ins.imm32 >= 0 && ins.imm32 < 4096) emit32(0xF100001Fu | (uint32_t(ins.imm32) << 10) | (uint32_t(a) << 5), "cmp imm");
                else { mov_imm(17, ins.imm32); emit32(0xEB11001Fu | (uint32_t(a) << 5), "cmp"); }
                bcond(kICc[uint8_t(ins.cond)], ins.target_label, "b.cc");
                break;
            }
            case MachOp::BranchCmpF64: {
                uint8_t fa = ld_f(ins.lhs, 16), fb = ld_f(ins.rhs, 17);
                emit32(0x1E602000u | (uint32_t(fb) << 16) | (uint32_t(fa) << 5), "fcmp");
                bcond(kFCc[uint8_t(ins.cond)], ins.target_label, "b.fcc");
                break;
            }
            case MachOp::CallConstPtrI64: case MachOp::CallRegI64:
            case MachOp::CallConstPtrF64: case MachOp::CallConstPtrBoxF64:
            case MachOp::CallSelfI64:     case MachOp::CallSelfF64: {
                const auto sv = plan.call_saves[idx];
                const bool ret_flt = (ins.op == MachOp::CallConstPtrF64 || ins.op == MachOp::CallSelfF64);
                if (ins.op == MachOp::CallRegI64) {
                    uint8_t fr = ld_g(ins.fn_vreg, 16);
                    emit_mem64(0xF9000000u, 0xF8000000u, 3, fr, 29, int32_t(stage_off + 48u), "stage fn");
                }
                for (uint8_t k = 0; k < ins.num_call_args && k < 6; ++k) {
                    uint16_t av = ins.call_args[k];
                    if (prog.vreg_is_float[av]) emit_mem64(0xFD000000u, 0xFC000000u, 3, ld_f(av, 16), 29, int32_t(stage_off + k * 8u), "stage arg_d");
                    else                        emit_mem64(0xF9000000u, 0xF8000000u, 3, ld_g(av, 16), 29, int32_t(stage_off + k * 8u), "stage arg_x");
                }
                uint32_t sslot = 0;
                for (uint8_t r = 0; r < 31; ++r) if ((sv.gpr >> r) & 1u) emit_mem64(0xF9000000u, 0xF8000000u, 3, r, 29, int32_t(save_off + (sslot++) * 8u), "save caller_x");
                for (uint8_t r = 0; r < 32; ++r) if ((sv.fpr >> r) & 1u) emit_mem64(0xFD000000u, 0xFC000000u, 3, r, 29, int32_t(save_off + (sslot++) * 8u), "save caller_d");
                uint8_t gi = 0, fi = 0;
                for (uint8_t k = 0; k < ins.num_call_args && k < 6; ++k) {
                    if (prog.vreg_is_float[ins.call_args[k]]) emit_mem64(0xFD400000u, 0xFC400000u, 3, spec.arg_fprs[fi++], 29, int32_t(stage_off + k * 8u), "ld arg_d");
                    else                                      emit_mem64(0xF9400000u, 0xF8400000u, 3, spec.arg_gprs[gi++], 29, int32_t(stage_off + k * 8u), "ld arg_x");
                }
                if (ins.op == MachOp::CallSelfI64 || ins.op == MachOp::CallSelfF64) {
                    int32_t dw = -int32_t(code.size() / 4);
                    emit32(0x94000000u | (uint32_t(dw) & 0x03FFFFFFu), "bl self");
                } else if (ins.op == MachOp::CallRegI64) {
                    emit_mem64(0xF9400000u, 0xF8400000u, 3, 16, 29, int32_t(stage_off + 48u), "ldr x16, fn");
                    emit32(0xD63F0200u, "blr x16");
                } else {
                    emit_mem64(0xF9400000u, 0xF8400000u, 3, 16, 20, int32_t(ins.const_idx * 8), "ldr x16, [x20]");
                    emit32(0xD63F0200u, "blr x16");
                }
                if (ins.dst != kInvalidVReg) { if (ret_flt) mov_f(16, 0); else mov_r(16, 0); }
                sslot = 0;
                for (uint8_t r = 0; r < 31; ++r) if ((sv.gpr >> r) & 1u) emit_mem64(0xF9400000u, 0xF8400000u, 3, r, 29, int32_t(save_off + (sslot++) * 8u), "rest caller_x");
                for (uint8_t r = 0; r < 32; ++r) if ((sv.fpr >> r) & 1u) emit_mem64(0xFD400000u, 0xFC400000u, 3, r, 29, int32_t(save_off + (sslot++) * 8u), "rest caller_d");
                if (ins.dst != kInvalidVReg) { if (ret_flt) st_f(ins.dst, 16); else st_g(ins.dst, 16); }
                break;
            }
            case MachOp::RetI64: { if (ins.lhs != kInvalidVReg) mov_r(0, ld_g(ins.lhs, 16)); emit_epilogue(); break; }
            case MachOp::RetF64: { if (ins.lhs != kInvalidVReg) mov_f(0, ld_f(ins.lhs, 16)); emit_epilogue(); break; }
        }
    }
    for (const auto& fx : fxs) {
        if (fx.lbl >= loff.size() || loff[fx.lbl] == 0xFFFFFFFFu) { out.error = "UNRESOLVED_LABEL_ARM64"; return; }
        int32_t dw = (int32_t(loff[fx.lbl]) - int32_t(fx.off)) / 4;
        uint32_t w = 0; std::memcpy(&w, code.data() + fx.off, 4);
        w |= (fx.kind == 0) ? (uint32_t(dw) & 0x03FFFFFFu) : ((uint32_t(dw) & 0x7FFFFu) << 5);
        std::memcpy(code.data() + fx.off, &w, 4);
        if (dis && fx.di < out.disasm.size()) out.disasm[fx.di].hex_bytes = hex_enc(code.data() + fx.off, 4);
    }
    out.raw_buffer.insert(out.raw_buffer.end(), code.begin(), code.end());
}

} // namespace detail

CompiledArtifact compile_mach_program(const MachProgram& prog, TargetArch arch, bool record_disasm) {
    CompiledArtifact out;
    out.arch = arch;
    if (!detail::verify_mach_program(prog, out.error)) return out;
    const RuntimeArchSpec spec = get_arch_spec(arch);
    const detail::AllocPlan plan = detail::allocate_registers(prog, spec);
    out.reg_alloc = plan.vregs;

    const uint32_t cp_bytes = uint32_t(prog.const_pool.size() * sizeof(uint64_t));
    out.const_pool_bytes = cp_bytes;
    out.entry_offset = cp_bytes;
    out.raw_buffer.resize(cp_bytes);
    for (size_t i = 0; i < prog.const_pool.size(); ++i)
        std::memcpy(out.raw_buffer.data() + i * 8, &prog.const_pool[i].raw_bits, 8);

    if (arch == TargetArch::X86_64) detail::compile_x86_64(prog, spec, plan, out, record_disasm);
    else                            detail::compile_arm64(prog, spec, plan, out, record_disasm);
    return out;
}

} // namespace fulmen::substrate
