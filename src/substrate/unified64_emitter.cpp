#include "substrate/mach_ir.hpp"

#include <algorithm>
#include <array>
#include <cstring>

namespace fulmen::substrate {

namespace {

std::string hex_enc(const uint8_t* p, size_t n) {
    static constexpr char kH[] = "0123456789abcdef";
    std::string s; s.reserve(n * 2);
    for (size_t i = 0; i < n; ++i) { s.push_back(kH[p[i] >> 4]); s.push_back(kH[p[i] & 0xF]); }
    return s;
}

struct AllocPlan {
    std::vector<VRegAllocationInfo> vregs;
    uint32_t num_spill_slots = 0, used_callee_gpr = 0, used_callee_fpr = 0;
};

inline void note_use(std::vector<VRegAllocationInfo>& info, uint16_t v, uint32_t idx) {
    if (v != kInvalidVReg && v < info.size()) {
        if (idx < info[v].live_start) info[v].live_start = idx;
        if (idx > info[v].live_end) info[v].live_end = idx;
    }
}

AllocPlan allocate_registers(const MachProgram& prog, const RuntimeArchSpec& spec) {
    AllocPlan plan;
    const uint16_t nv = prog.num_vregs;
    const uint32_t ninst = uint32_t(prog.insts.size());
    plan.vregs.resize(nv);
    for (uint16_t v = 0; v < nv; ++v) plan.vregs[v] = {v, prog.vreg_is_float[v], false, 0xFF, 0, ninst, 0};
    for (uint8_t p = 0; p < prog.num_int_params && p < nv; ++p) plan.vregs[p].live_start = 0;

    std::vector<uint32_t> label_pos(prog.num_labels, ninst), hot_calls;
    for (uint32_t i = 0; i < ninst; ++i) {
        const auto& ins = prog.insts[i];
        if (ins.op == MachOp::Label && ins.target_label < prog.num_labels) label_pos[ins.target_label] = i;
        if ((ins.op == MachOp::CallConstPtrI64 || ins.op == MachOp::CallConstPtrF64) && !ins.is_cold_call) hot_calls.push_back(i);
        note_use(plan.vregs, ins.dst, i); note_use(plan.vregs, ins.lhs, i); note_use(plan.vregs, ins.rhs, i);
        note_use(plan.vregs, ins.extra_arg2, i); note_use(plan.vregs, ins.extra_arg3, i);
    }

    for (bool chg = true; chg;) {
        chg = false;
        for (uint32_t i = 0; i < ninst; ++i) {
            const auto& ins = prog.insts[i];
            const bool br = ins.op == MachOp::Jump || ins.op == MachOp::BranchZero || ins.op == MachOp::BranchNonZero ||
                            ins.op == MachOp::BranchCmpI64 || ins.op == MachOp::AddI64Ovf || ins.op == MachOp::SubI64Ovf || ins.op == MachOp::MulI64Ovf;
            if (!br || ins.target_label >= prog.num_labels) continue;
            const uint32_t tgt = label_pos[ins.target_label];
            if (tgt < i) {
                for (auto& vi : plan.vregs)
                    if (vi.live_start <= tgt && vi.live_end >= tgt && vi.live_end < i) { vi.live_end = i; chg = true; }
            }
        }
    }

    if (spec.uses_pinned_const_reg) plan.used_callee_gpr |= (1u << spec.const_pool_gpr);
    std::vector<uint16_t> order;
    for (uint16_t v = 0; v < nv; ++v) if (plan.vregs[v].live_start <= plan.vregs[v].live_end) order.push_back(v);
    std::sort(order.begin(), order.end(), [&](uint16_t a, uint16_t b) { return plan.vregs[a].live_start < plan.vregs[b].live_start; });

    auto run_bank = [&](bool flt, const std::array<uint8_t, 16>& regs, uint8_t nregs, uint32_t cmask, uint32_t& used_c) {
        std::array<uint32_t, 32> free_after{}; std::array<bool, 32> used{};
        for (uint16_t v : order) {
            auto& vi = plan.vregs[v];
            if (vi.is_float != flt) continue;
            bool xcall = false;
            for (uint32_t cp : hot_calls) if (vi.live_start < cp && cp < vi.live_end) { xcall = true; break; }
            int ch = -1;
            for (uint8_t k = 0; k < nregs; ++k) {
                uint8_t r = regs[k];
                if (xcall && !((cmask >> r) & 1u)) continue;
                if (!used[r] || free_after[r] < vi.live_start) { ch = r; break; }
            }
            if (ch >= 0) {
                vi.phys_reg = uint8_t(ch); used[ch] = true; free_after[ch] = vi.live_end;
                if ((cmask >> ch) & 1u) used_c |= (1u << ch);
            } else {
                vi.spilled = true; vi.spill_offset = int32_t(plan.num_spill_slots++) * 8;
            }
        }
    };
    run_bank(false, spec.alloc_gprs, spec.num_alloc_gprs, spec.callee_saved_gpr_mask, plan.used_callee_gpr);
    run_bank(true, spec.alloc_fprs, spec.num_alloc_fprs, spec.callee_saved_fpr_mask, plan.used_callee_fpr);
    return plan;
}

struct Fixup { uint32_t off = 0, di = 0; uint16_t lbl = 0; uint8_t kind = 0, ra = 0, rb = 0, cc = 0; };

// ============================================================================
// 1. ARM64 Backend (100% MachOp coverage, d8-d15 callee FPRs, cold_call stub)
// ============================================================================
void compile_arm64(const MachProgram& prog, const RuntimeArchSpec& spec, const AllocPlan& plan, CompiledArtifact& out, bool dis) {
    std::vector<uint8_t> code; code.reserve(prog.insts.size() * 8 + 64);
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
    const uint32_t fb  = hdr + (((plan.num_spill_slots * 8u) + 15u) & ~15u);

    auto mov_imm = [&](uint8_t d, int64_t val) {
        uint64_t u = uint64_t(val);
        if (val < 0 && val >= -65536) { emit32(0x92800000u | (uint32_t(~u & 0xFFFFu) << 5) | d, "movn " + rg(d)); return; }
        emit32(0xD2800000u | (uint32_t(u & 0xFFFFu) << 5) | d, "movz " + rg(d));
        for (uint32_t hw = 1; hw < 4; ++hw)
            if (uint16_t c = uint16_t((u >> (hw * 16)) & 0xFFFFu)) emit32(0xF2800000u | (hw << 21) | (uint32_t(c) << 5) | d, "movk " + rg(d));
    };

    if (fb <= 504u) emit32(0xA9800000u | ((uint32_t(-int32_t(fb / 8)) & 0x7Fu) << 15) | (30u << 10) | (31u << 5) | 29u, "stp x29, x30, [sp, #-fb]!");
    else if (fb <= 4080u) { emit32(0xD10003FFu | ((fb & 0xFFFu) << 10), "sub sp"); emit32(0xA9007BFDu, "stp x29, x30, [sp]"); }
    else { mov_imm(16, fb); emit32(0xCB3063FFu, "sub sp, sp, x16"); emit32(0xA9007BFDu, "stp x29, x30, [sp]"); }
    emit32(0x910003FDu, "mov x29, sp");

    for (size_t i = 0; i < sg.size(); ++i) emit32(0xF9000000u | ((uint32_t(16 + i * 8) / 8u) << 10) | (29u << 5) | sg[i], "str " + rg(sg[i]));
    const uint32_t fbase = uint32_t(16 + sg.size() * 8);
    for (size_t j = 0; j < sf.size(); ++j) emit32(0xFD000000u | (((fbase + uint32_t(j * 8)) / 8u) << 10) | (29u << 5) | sf[j], "str " + rf(sf[j]));
    if (!prog.const_pool.empty()) {
        int32_t rel = -int32_t(out.entry_offset + code.size());
        emit32(0x10000000u | ((uint32_t(rel) & 3u) << 29) | ((uint32_t(rel >> 2) & 0x7FFFFu) << 5) | 20u, "adr x20, R_CONST");
    }

    auto mov_r = [&](uint8_t d, uint8_t s) { if (d != s) emit32(0xAA0003E0u | (uint32_t(s) << 16) | d, "mov " + rg(d) + ", " + rg(s)); };
    auto ld_g = [&](uint16_t v, uint8_t sc) -> uint8_t {
        const auto& vi = plan.vregs[v]; if (!vi.spilled) return vi.phys_reg;
        emit32(0xF9400000u | (((hdr + uint32_t(vi.spill_offset)) / 8u) << 10) | (29u << 5) | sc, "ldr " + rg(sc) + ", [x29]"); return sc;
    };
    auto st_g = [&](uint16_t v, uint8_t s) {
        const auto& vi = plan.vregs[v]; if (!vi.spilled) { mov_r(vi.phys_reg, s); return; }
        emit32(0xF9000000u | (((hdr + uint32_t(vi.spill_offset)) / 8u) << 10) | (29u << 5) | s, "str " + rg(s) + ", [x29]");
    };
    auto ld_f = [&](uint16_t v, uint8_t sc) -> uint8_t {
        const auto& vi = plan.vregs[v]; if (!vi.spilled) return vi.phys_reg;
        emit32(0xFD400000u | (((hdr + uint32_t(vi.spill_offset)) / 8u) << 10) | (29u << 5) | sc, "ldr " + rf(sc) + ", [x29]"); return sc;
    };
    auto st_f = [&](uint16_t v, uint8_t s) {
        const auto& vi = plan.vregs[v];
        if (!vi.spilled) { if (vi.phys_reg != s) emit32(0x1E604000u | (uint32_t(s) << 5) | vi.phys_reg, "fmov " + rf(vi.phys_reg)); return; }
        emit32(0xFD000000u | (((hdr + uint32_t(vi.spill_offset)) / 8u) << 10) | (29u << 5) | s, "str " + rf(s) + ", [x29]");
    };
    for (uint8_t p = 0; p < prog.num_int_params && p < prog.num_vregs; ++p)
        if (plan.vregs[p].live_start <= plan.vregs[p].live_end) st_g(p, spec.arg_gprs[p]);

    std::vector<uint32_t> loff(prog.num_labels, 0xFFFFFFFFu);
    std::vector<Fixup> fxs;
    static constexpr uint8_t kICc[6] = {0x0, 0x1, 0xB, 0xD, 0xC, 0xA}, kFCc[6] = {0x0, 0x1, 0x4, 0x9, 0xC, 0xA};
    auto bcond = [&](uint8_t cc, uint16_t lbl, const char* nm) {
        uint32_t di = uint32_t(out.disasm.size()), off = emit32(0x54000000u | cc, std::string(nm) + " L" + std::to_string(lbl));
        fxs.push_back({off, di, lbl, 1, 0, 0, cc});
    };

    for (const auto& ins : prog.insts) {
        ssa = ins.ssa_id; line = ins.py_line;
        switch (ins.op) {
            case MachOp::Nop: emit32(0xD503201Fu, "nop"); break;
            case MachOp::Label: if (ins.target_label < loff.size()) loff[ins.target_label] = uint32_t(code.size()); break;
            case MachOp::MovImm64: { uint8_t d = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg; mov_imm(d, ins.imm64); if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d); break; }
            case MachOp::LoadConstPool: { uint8_t d = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg; emit32(0xF9400000u | (uint32_t(ins.const_idx) << 10) | (20u << 5) | d, "ldr " + rg(d) + ", [x20]"); if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d); break; }
            case MachOp::LoadConstF64:  { uint8_t d = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg; emit32(0xFD400000u | (uint32_t(ins.const_idx) << 10) | (20u << 5) | d, "ldr " + rf(d) + ", [x20]"); if (plan.vregs[ins.dst].spilled) st_f(ins.dst, d); break; }
            case MachOp::MovReg: st_g(ins.dst, ld_g(ins.lhs, 16)); break;
            case MachOp::MovF64: st_f(ins.dst, ld_f(ins.lhs, 16)); break;
            case MachOp::LoadI64: {
                uint8_t b = ld_g(ins.lhs, 16), d = plan.vregs[ins.dst].spilled ? 17 : plan.vregs[ins.dst].phys_reg;
                if (ins.imm32 >= 0 && (ins.imm32 % 8 == 0) && (ins.imm32 / 8 < 4096)) emit32(0xF9400000u | (uint32_t(ins.imm32 / 8) << 10) | (uint32_t(b) << 5) | d, "ldr " + rg(d));
                else if (ins.imm32 >= -256 && ins.imm32 <= 255) emit32(0xF8400000u | ((uint32_t(ins.imm32) & 0x1FFu) << 12) | (uint32_t(b) << 5) | d, "ldur " + rg(d));
                else { mov_imm(17, ins.imm32); emit32(0x8B110011u | (uint32_t(b) << 5), "add x17"); emit32(0xF9400220u | d, "ldr " + rg(d)); }
                if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d);
                break;
            }
            case MachOp::LoadU32: case MachOp::LoadS32: case MachOp::LoadU8: {
                uint8_t b = ld_g(ins.lhs, 16), d = plan.vregs[ins.dst].spilled ? 17 : plan.vregs[ins.dst].phys_reg;
                if (ins.op == MachOp::LoadU8) emit32(0x39400000u | (uint32_t(ins.imm32) << 10) | (uint32_t(b) << 5) | d, "ldrb");
                else emit32((ins.op == MachOp::LoadS32 ? 0xB9800000u : 0xB9400000u) | (uint32_t(ins.imm32 / 4) << 10) | (uint32_t(b) << 5) | d, ins.op == MachOp::LoadS32 ? "ldrsw" : "ldr w");
                if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d);
                break;
            }
            case MachOp::StoreI64: case MachOp::StoreI32: {
                uint8_t b = ld_g(ins.lhs, 16), v = ld_g(ins.rhs, 17);
                if (ins.op == MachOp::StoreI64) emit32(0xF9000000u | (uint32_t(ins.imm32 / 8) << 10) | (uint32_t(b) << 5) | v, "str " + rg(v));
                else emit32(0xB9000000u | (uint32_t(ins.imm32 / 4) << 10) | (uint32_t(b) << 5) | v, "str w");
                break;
            }
            case MachOp::LoadF64: { uint8_t b = ld_g(ins.lhs, 16), d = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg; emit32(0xFD400000u | (uint32_t(ins.imm32 / 8) << 10) | (uint32_t(b) << 5) | d, "ldr " + rf(d)); if (plan.vregs[ins.dst].spilled) st_f(ins.dst, d); break; }
            case MachOp::StoreF64: { uint8_t b = ld_g(ins.lhs, 16), v = ld_f(ins.rhs, 16); emit32(0xFD000000u | (uint32_t(ins.imm32 / 8) << 10) | (uint32_t(b) << 5) | v, "str " + rf(v)); break; }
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
                uint8_t rc = ld_g(ins.extra_arg2, 16); emit32(0xF100001Fu | (uint32_t(rc) << 5), "cmp " + rg(rc) + ", #0");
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
            case MachOp::CvtI64ToF64: { uint8_t a = ld_g(ins.lhs, 16), d = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg; emit32(0x9E620000u | (uint32_t(a) << 5) | d, "scvtf"); if (plan.vregs[ins.dst].spilled) st_f(ins.dst, d); break; }
            case MachOp::CvtF64ToI64: { uint8_t a = ld_f(ins.lhs, 16), d = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg; emit32(0x9E780000u | (uint32_t(a) << 5) | d, "fcvtzs"); if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d); break; }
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
                uint8_t rc = ld_g(ins.extra_arg2, 16); emit32(0xF100001Fu | (uint32_t(rc) << 5), "cmp " + rg(rc) + ", #0");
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
            case MachOp::Jump: { uint32_t di = uint32_t(out.disasm.size()), off = emit32(0x14000000u, "b L" + std::to_string(ins.target_label)); fxs.push_back({off, di, ins.target_label, 0, 0, 0, 0}); break; }
            case MachOp::BranchZero: case MachOp::BranchNonZero: {
                uint8_t r = ld_g(ins.lhs, 16); bool nz = (ins.op == MachOp::BranchNonZero);
                uint32_t di = uint32_t(out.disasm.size()), off = emit32((nz ? 0xB5000000u : 0xB4000000u) | r, nz ? "cbnz" : "cbz");
                fxs.push_back({off, di, ins.target_label, nz ? uint8_t(3) : uint8_t(2), r, 0, 0});
                break;
            }
            case MachOp::BranchCmpI64: {
                uint8_t a = ld_g(ins.lhs, 16), b = ld_g(ins.rhs, 17);
                emit32(0xEB00001Fu | (uint32_t(b) << 16) | (uint32_t(a) << 5), "cmp");
                bcond(kICc[uint8_t(ins.cond)], ins.target_label, "b.cc");
                break;
            }
            case MachOp::CallConstPtrI64: {
                if (ins.is_cold_call) {
                    emit32(0xD10203FFu, "sub sp, sp, #128");
                    for (uint8_t k = 0; k < 7; ++k) emit32(0xF9000000u | (uint32_t(k) << 10) | (31u << 5) | (9u + k), "str caller_x");
                    for (uint8_t k = 0; k < 8; ++k) emit32(0xFD000000u | (uint32_t(8 + k) << 10) | (31u << 5) | k, "str caller_d");
                }
                const uint16_t av[4] = {ins.lhs, ins.rhs, ins.extra_arg2, ins.extra_arg3};
                for (uint8_t k = 0; k < ins.num_call_args && k < 4; ++k) mov_r(spec.arg_gprs[k], ld_g(av[k], 16));
                emit32(0xF9400000u | (uint32_t(ins.const_idx) << 10) | (20u << 5) | 16u, "ldr x16, [x20]");
                emit32(0xD63F0200u, "blr x16");
                if (ins.is_cold_call) {
                    mov_r(16, 0);
                    for (uint8_t k = 0; k < 8; ++k) emit32(0xFD400000u | (uint32_t(8 + k) << 10) | (31u << 5) | k, "ldr caller_d");
                    for (uint8_t k = 0; k < 7; ++k) emit32(0xF9400000u | (uint32_t(k) << 10) | (31u << 5) | (9u + k), "ldr caller_x");
                    emit32(0x910203FFu, "add sp, sp, #128");
                    if (ins.dst != kInvalidVReg) st_g(ins.dst, 16);
                } else if (ins.dst != kInvalidVReg) st_g(ins.dst, 0);
                break;
            }
            case MachOp::CallConstPtrF64: {
                uint8_t f1_s = 0xFF;
                if (ins.num_call_args >= 2 && ins.rhs != kInvalidVReg) {
                    uint8_t f1 = ld_f(ins.rhs, 17);
                    if (f1 == 0) { emit32(0x1E604011u, "fmov d17, d0"); f1_s = 17; } else f1_s = f1;
                }
                if (ins.num_call_args >= 1 && ins.lhs != kInvalidVReg) {
                    uint8_t f0 = ld_f(ins.lhs, 16);
                    if (f0 != 0) emit32(0x1E604000u | (uint32_t(f0) << 5), "fmov d0");
                }
                if (f1_s != 0xFF && f1_s != 1) emit32(0x1E604001u | (uint32_t(f1_s) << 5), "fmov d1");
                emit32(0xF9400000u | (uint32_t(ins.const_idx) << 10) | (20u << 5) | 16u, "ldr x16, [x20]");
                emit32(0xD63F0200u, "blr x16");
                if (ins.dst != kInvalidVReg) st_f(ins.dst, 0);
                break;
            }
            case MachOp::RetI64: {
                if (ins.lhs != kInvalidVReg) mov_r(0, ld_g(ins.lhs, 16));
                for (size_t j = 0; j < sf.size(); ++j) emit32(0xFD400000u | (((fbase + uint32_t(j * 8)) / 8u) << 10) | (29u << 5) | sf[j], "ldr " + rf(sf[j]));
                for (size_t i = 0; i < sg.size(); ++i) emit32(0xF9400000u | ((uint32_t(16 + i * 8) / 8u) << 10) | (29u << 5) | sg[i], "ldr " + rg(sg[i]));
                if (fb <= 504u) emit32(0xA8C00000u | (((fb / 8u) & 0x7Fu) << 15) | (30u << 10) | (31u << 5) | 29u, "ldp x29, x30");
                else if (fb <= 4080u) { emit32(0xA9407BFDu, "ldp x29, x30"); emit32(0x910003FFu | ((fb & 0xFFFu) << 10), "add sp"); }
                else { emit32(0xA9407BFDu, "ldp x29, x30"); mov_imm(16, fb); emit32(0x8B3063FFu, "add sp, sp, x16"); }
                emit32(0xD65F03C0u, "ret");
                break;
            }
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

// ============================================================================
// 2. x86-64 System V AMD64 + SSE2 Backend (100% Symmetric MachOp Coverage!)
// ============================================================================
void compile_x86_64(const MachProgram& prog, const RuntimeArchSpec& spec, const AllocPlan& plan, CompiledArtifact& out, bool dis) {
    std::vector<uint8_t> code; code.reserve(prog.insts.size() * 8 + 64);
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
        if ((base & 7u) == 4u) buf[n++] = 0x24u; // SIB for rsp/r12
        std::memcpy(buf + n, &disp, 4); n += 4;
        emit_v(buf, n, std::move(m));
    };

    std::vector<uint8_t> sg;
    for (uint8_t r : {3, 12, 13, 14, 15}) if ((plan.used_callee_gpr >> r) & 1u) sg.push_back(r);
    // Reserve saved_gprs + spill_slots + 4 call-staging slots, rounded to 16 bytes so rsp % 16 == 0 before calls!
    const int32_t spill_base = int32_t(sg.size() * 8 + 8);
    const int32_t stage_base = spill_base + int32_t(plan.num_spill_slots * 8);
    const uint32_t fb = ((uint32_t(stage_base + 32) + 15u) & ~15u);

    emit_b({0x55}, "push rbp");
    emit_b({0x48, 0x89, 0xE5}, "mov rbp, rsp");
    emit_b({0x48, 0x81, 0xEC, uint8_t(fb), uint8_t(fb >> 8), uint8_t(fb >> 16), uint8_t(fb >> 24)}, "sub rsp, fb");
    for (size_t i = 0; i < sg.size(); ++i) emit_mem(0, true, true, 0x89, 0, false, sg[i], 5, -int32_t((i + 1) * 8), "save callee");

    auto ld_g = [&](uint16_t v, uint8_t sc) -> uint8_t {
        const auto& vi = plan.vregs[v]; if (!vi.spilled) return vi.phys_reg;
        emit_mem(0, true, true, 0x8B, 0, false, sc, 5, -(spill_base + vi.spill_offset), "ld spill gpr"); return sc;
    };
    auto st_g = [&](uint16_t v, uint8_t s) {
        const auto& vi = plan.vregs[v]; if (!vi.spilled) { if (vi.phys_reg != s) rex_rr(0x89, s, vi.phys_reg, "mov"); return; }
        emit_mem(0, true, true, 0x89, 0, false, s, 5, -(spill_base + vi.spill_offset), "st spill gpr");
    };
    auto ld_f = [&](uint16_t v, uint8_t sc) -> uint8_t {
        const auto& vi = plan.vregs[v]; if (!vi.spilled) return vi.phys_reg;
        emit_mem(0xF2, false, false, 0x0F, 0x10, true, sc, 5, -(spill_base + vi.spill_offset), "ld spill fpr"); return sc;
    };
    auto st_f = [&](uint16_t v, uint8_t s) {
        const auto& vi = plan.vregs[v]; if (!vi.spilled) { if (vi.phys_reg != s) sse_rr(0xF2, false, 0x10, vi.phys_reg, s, "movsd"); return; }
        emit_mem(0xF2, false, false, 0x0F, 0x11, true, s, 5, -(spill_base + vi.spill_offset), "st spill fpr");
    };
    for (uint8_t p = 0; p < prog.num_int_params && p < prog.num_vregs; ++p)
        if (plan.vregs[p].live_start <= plan.vregs[p].live_end) st_g(p, spec.arg_gprs[p]);

    std::vector<uint32_t> loff(prog.num_labels, 0xFFFFFFFFu);
    std::vector<Fixup> fxs;
    auto jcc32 = [&](uint8_t cc2, uint16_t lbl, const char* nm) {
        uint32_t di = uint32_t(out.disasm.size()), off = emit_b({0x0F, cc2, 0, 0, 0, 0}, std::string(nm) + " L" + std::to_string(lbl));
        fxs.push_back({off, di, lbl, 1, 0, 0, cc2});
    };
    static constexpr uint8_t kJcc[6] = {0x84, 0x85, 0x8C, 0x8E, 0x8F, 0x8D};
    static constexpr uint8_t kSetcc[6] = {0x94, 0x95, 0x9C, 0x9E, 0x9F, 0x9D};

    for (const auto& ins : prog.insts) {
        ssa = ins.ssa_id; line = ins.py_line;
        switch (ins.op) {
            case MachOp::Nop: emit_b({0x90}, "nop"); break;
            case MachOp::Label: if (ins.target_label < loff.size()) loff[ins.target_label] = uint32_t(code.size()); break;
            case MachOp::MovImm64: {
                uint8_t d = plan.vregs[ins.dst].spilled ? 10 : plan.vregs[ins.dst].phys_reg; uint64_t u = uint64_t(ins.imm64);
                emit_b({uint8_t(0x48u | ((d >> 3) & 1u)), uint8_t(0xB8u + (d & 7u)), uint8_t(u), uint8_t(u >> 8), uint8_t(u >> 16), uint8_t(u >> 24), uint8_t(u >> 32), uint8_t(u >> 40), uint8_t(u >> 48), uint8_t(u >> 56)}, "movabs");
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
            case MachOp::LoadI64: { uint8_t b = ld_g(ins.lhs, 10), d = plan.vregs[ins.dst].spilled ? 11 : plan.vregs[ins.dst].phys_reg; emit_mem(0, true, true, 0x8B, 0, false, d, b, ins.imm32, "mov r64,[m]"); if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d); break; }
            case MachOp::LoadU32: { uint8_t b = ld_g(ins.lhs, 10), d = plan.vregs[ins.dst].spilled ? 11 : plan.vregs[ins.dst].phys_reg; emit_mem(0, false, false, 0x8B, 0, false, d, b, ins.imm32, "mov r32,[m]"); if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d); break; }
            case MachOp::LoadS32: { uint8_t b = ld_g(ins.lhs, 10), d = plan.vregs[ins.dst].spilled ? 11 : plan.vregs[ins.dst].phys_reg; emit_mem(0, true, true, 0x63, 0, false, d, b, ins.imm32, "movsxd"); if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d); break; }
            case MachOp::LoadU8:  { uint8_t b = ld_g(ins.lhs, 10), d = plan.vregs[ins.dst].spilled ? 11 : plan.vregs[ins.dst].phys_reg; emit_mem(0, true, true, 0x0F, 0xB6, true, d, b, ins.imm32, "movzx u8"); if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d); break; }
            case MachOp::StoreI64: { uint8_t b = ld_g(ins.lhs, 10), v = ld_g(ins.rhs, 11); emit_mem(0, true, true, 0x89, 0, false, v, b, ins.imm32, "mov [m],r64"); break; }
            case MachOp::StoreI32: { uint8_t b = ld_g(ins.lhs, 10), v = ld_g(ins.rhs, 11); emit_mem(0, false, false, 0x89, 0, false, v, b, ins.imm32, "mov [m],r32"); break; }
            case MachOp::LoadF64:  { uint8_t b = ld_g(ins.lhs, 10), d = plan.vregs[ins.dst].spilled ? 14 : plan.vregs[ins.dst].phys_reg; emit_mem(0xF2, false, false, 0x0F, 0x10, true, d, b, ins.imm32, "movsd xmm,[m]"); if (plan.vregs[ins.dst].spilled) st_f(ins.dst, d); break; }
            case MachOp::StoreF64: { uint8_t b = ld_g(ins.lhs, 10), v = ld_f(ins.rhs, 14); emit_mem(0xF2, false, false, 0x0F, 0x11, true, v, b, ins.imm32, "movsd [m],xmm"); break; }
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
                rex_rr(0x89, b, 1, "mov rcx"); // rcx(1) is dedicated shift/arg3 scratch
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
                uint8_t rc = ld_g(ins.extra_arg2, 11);
                rex_rr(0x85, rc, rc, "test cond");
                sse_rr(0, true, 0x45, 1, 10, "cmovnz rcx, r10");
                st_g(ins.dst, 1);
                break;
            }
            case MachOp::CvtI64ToF64: { uint8_t a = ld_g(ins.lhs, 10), d = plan.vregs[ins.dst].spilled ? 14 : plan.vregs[ins.dst].phys_reg; sse_rr(0xF2, true, 0x2A, d, a, "cvtsi2sd"); if (plan.vregs[ins.dst].spilled) st_f(ins.dst, d); break; }
            case MachOp::CvtF64ToI64: { uint8_t a = ld_f(ins.lhs, 14), d = plan.vregs[ins.dst].spilled ? 10 : plan.vregs[ins.dst].phys_reg; sse_rr(0xF2, true, 0x2C, d, a, "cvttsd2si"); if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d); break; }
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
                uint8_t rc = ld_g(ins.extra_arg2, 10);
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
            case MachOp::Jump: { uint32_t di = uint32_t(out.disasm.size()), off = emit_b({0xE9, 0, 0, 0, 0}, "jmp"); fxs.push_back({off, di, ins.target_label, 0, 0, 0, 0}); break; }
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
            case MachOp::CallConstPtrI64: {
                const uint16_t av[4] = {ins.lhs, ins.rhs, ins.extra_arg2, ins.extra_arg3};
                for (uint8_t k = 0; k < ins.num_call_args && k < 4; ++k)
                    emit_mem(0, true, true, 0x89, 0, false, ld_g(av[k], 10), 5, -(stage_base + int32_t(k * 8)), "stage arg");
                static constexpr uint8_t kCallerG[6] = {0, 2, 6, 7, 8, 9};
                if (ins.is_cold_call) {
                    emit_b({0x48, 0x81, 0xEC, 0xA0, 0x00, 0x00, 0x00}, "sub rsp, 160");
                    for (uint8_t i = 0; i < 6; ++i) emit_mem(0, true, true, 0x89, 0, false, kCallerG[i], 4, int32_t(i * 8), "save caller gpr");
                    for (uint8_t i = 0; i < 14; ++i) emit_mem(0xF2, false, false, 0x0F, 0x11, true, i, 4, int32_t(48 + i * 8), "save caller xmm");
                }
                for (uint8_t k = 0; k < ins.num_call_args && k < 4; ++k)
                    emit_mem(0, true, true, 0x8B, 0, false, spec.arg_gprs[k], 5, -(stage_base + int32_t(k * 8)), "load arg");
                int32_t disp = int32_t(ins.const_idx * 8) - int32_t(out.entry_offset + code.size() + 6);
                emit_b({0xFF, 0x15, uint8_t(disp), uint8_t(disp >> 8), uint8_t(disp >> 16), uint8_t(disp >> 24)}, "call [rip]");
                if (ins.is_cold_call) {
                    rex_rr(0x89, 0, 10, "mov r10, rax");
                    for (uint8_t i = 0; i < 14; ++i) emit_mem(0xF2, false, false, 0x0F, 0x10, true, i, 4, int32_t(48 + i * 8), "rest caller xmm");
                    for (uint8_t i = 0; i < 6; ++i) emit_mem(0, true, true, 0x8B, 0, false, kCallerG[i], 4, int32_t(i * 8), "rest caller gpr");
                    emit_b({0x48, 0x81, 0xC4, 0xA0, 0x00, 0x00, 0x00}, "add rsp, 160");
                    if (ins.dst != kInvalidVReg) st_g(ins.dst, 10);
                } else if (ins.dst != kInvalidVReg) st_g(ins.dst, 0);
                break;
            }
            case MachOp::CallConstPtrF64: {
                if (ins.num_call_args >= 2 && ins.rhs != kInvalidVReg) {
                    uint8_t f1 = ld_f(ins.rhs, 15);
                    if (f1 == 0) { sse_rr(0xF2, false, 0x10, 15, 0, "movsd xmm15, xmm0"); f1 = 15; }
                    if (ins.lhs != kInvalidVReg) { uint8_t f0 = ld_f(ins.lhs, 14); if (f0 != 0) sse_rr(0xF2, false, 0x10, 0, f0, "movsd xmm0"); }
                    if (f1 != 1) sse_rr(0xF2, false, 0x10, 1, f1, "movsd xmm1");
                } else if (ins.num_call_args >= 1 && ins.lhs != kInvalidVReg) {
                    uint8_t f0 = ld_f(ins.lhs, 14); if (f0 != 0) sse_rr(0xF2, false, 0x10, 0, f0, "movsd xmm0");
                }
                int32_t disp = int32_t(ins.const_idx * 8) - int32_t(out.entry_offset + code.size() + 6);
                emit_b({0xFF, 0x15, uint8_t(disp), uint8_t(disp >> 8), uint8_t(disp >> 16), uint8_t(disp >> 24)}, "call [rip]");
                if (ins.dst != kInvalidVReg) st_f(ins.dst, 0);
                break;
            }
            case MachOp::RetI64: {
                if (ins.lhs != kInvalidVReg) { uint8_t r = ld_g(ins.lhs, 10); if (r != 0) rex_rr(0x89, r, 0, "mov rax"); }
                for (size_t i = 0; i < sg.size(); ++i) emit_mem(0, true, true, 0x8B, 0, false, sg[i], 5, -int32_t((i + 1) * 8), "rest callee");
                emit_b({0x48, 0x89, 0xEC, 0x5D, 0xC3}, "leave; ret");
                break;
            }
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

// ============================================================================
// 3. RISC-V 64 & LoongArch64 Integer/Control Emitters (Explicit Error, ZERO nop!)
// ============================================================================
void compile_riscv64(const MachProgram& prog, const RuntimeArchSpec& spec, const AllocPlan& plan, CompiledArtifact& out, bool dis) {
    std::vector<uint8_t> code; uint32_t ssa = 0, line = 0;
    auto emit32 = [&](uint32_t w, std::string m) -> uint32_t {
        uint32_t off = uint32_t(code.size()); uint8_t b[4] = {uint8_t(w), uint8_t(w >> 8), uint8_t(w >> 16), uint8_t(w >> 24)};
        code.insert(code.end(), b, b + 4); if (dis) out.disasm.push_back({off, ssa, line, hex_enc(b, 4), std::move(m)}); return off;
    };
    auto r_ty = [](uint8_t f7, uint8_t s2, uint8_t s1, uint8_t f3, uint8_t rd, uint8_t op) { return (uint32_t(f7) << 25) | (uint32_t(s2) << 20) | (uint32_t(s1) << 15) | (uint32_t(f3) << 12) | (uint32_t(rd) << 7) | op; };
    auto i_ty = [](int32_t im, uint8_t s1, uint8_t f3, uint8_t rd, uint8_t op) { return ((uint32_t(im) & 0xFFFu) << 20) | (uint32_t(s1) << 15) | (uint32_t(f3) << 12) | (uint32_t(rd) << 7) | op; };
    auto s_ty = [](int32_t im, uint8_t s2, uint8_t s1, uint8_t f3, uint8_t op) { uint32_t u = uint32_t(im) & 0xFFFu; return ((u >> 5) << 25) | (uint32_t(s2) << 20) | (uint32_t(s1) << 15) | (uint32_t(f3) << 12) | ((u & 0x1Fu) << 7) | op; };
    auto b_ty = [](int32_t o, uint8_t s2, uint8_t s1, uint8_t f3) { uint32_t u = uint32_t(o); return (((u >> 12) & 1u) << 31) | (((u >> 5) & 0x3Fu) << 25) | (uint32_t(s2) << 20) | (uint32_t(s1) << 15) | (uint32_t(f3) << 12) | (((u >> 1) & 0xFu) << 8) | (((u >> 11) & 1u) << 7) | 0x63u; };
    auto j_ty = [](int32_t o, uint8_t rd) { uint32_t u = uint32_t(o); return (((u >> 20) & 1u) << 31) | (((u >> 1) & 0x3FFu) << 21) | (((u >> 11) & 1u) << 20) | (((u >> 12) & 0xFFu) << 12) | (uint32_t(rd) << 7) | 0x6Fu; };

    const uint32_t fb = 128u + (((plan.num_spill_slots * 8u) + 15u) & ~15u);
    emit32(i_ty(-int32_t(fb), 2, 0, 2, 0x13), "addi sp"); emit32(s_ty(int32_t(fb - 8), 1, 2, 3, 0x23), "sd ra");
    emit32(s_ty(int32_t(fb - 16), 8, 2, 3, 0x23), "sd s0"); emit32(s_ty(int32_t(fb - 24), 9, 2, 3, 0x23), "sd s1");
    if (!prog.const_pool.empty()) {
        int32_t rel = -int32_t(out.entry_offset + code.size()), hi = (rel + 0x800) >> 12, lo = rel - (hi << 12);
        emit32((uint32_t(hi & 0xFFFFFu) << 12) | (9u << 7) | 0x17u, "auipc s1"); emit32(i_ty(lo, 9, 0, 9, 0x13), "addi s1");
    }
    auto ld_v = [&](uint16_t v, uint8_t sc) -> uint8_t { const auto& vi = plan.vregs[v]; if (!vi.spilled) return vi.phys_reg; emit32(i_ty(vi.spill_offset, 2, 3, sc, 0x03), "ld"); return sc; };
    auto st_v = [&](uint16_t v, uint8_t s) { const auto& vi = plan.vregs[v]; if (!vi.spilled) { if (vi.phys_reg != s) emit32(i_ty(0, s, 0, vi.phys_reg, 0x13), "mv"); return; } emit32(s_ty(vi.spill_offset, s, 2, 3, 0x23), "sd"); };
    for (uint8_t p = 0; p < prog.num_int_params && p < prog.num_vregs; ++p) if (plan.vregs[p].live_start <= plan.vregs[p].live_end) st_v(p, spec.arg_gprs[p]);

    std::vector<uint32_t> loff(prog.num_labels, 0xFFFFFFFFu); std::vector<Fixup> fxs;
    auto rvb = [&](uint8_t s1, uint8_t s2, uint8_t f3, uint16_t lbl, const char* nm) { uint32_t di = uint32_t(out.disasm.size()), off = emit32(b_ty(0, s2, s1, f3), nm); fxs.push_back({off, di, lbl, 1, s1, s2, f3}); };

    for (const auto& ins : prog.insts) {
        ssa = ins.ssa_id; line = ins.py_line;
        switch (ins.op) {
            case MachOp::Nop: emit32(0x00000013u, "nop"); break;
            case MachOp::Label: loff[ins.target_label] = uint32_t(code.size()); break;
            case MachOp::MovImm64: { uint8_t d = plan.vregs[ins.dst].spilled ? 5 : plan.vregs[ins.dst].phys_reg; emit32(i_ty(int32_t(ins.imm64), 0, 0, d, 0x13), "addi"); if (plan.vregs[ins.dst].spilled) st_v(ins.dst, d); break; }
            case MachOp::LoadConstPool: { uint8_t d = plan.vregs[ins.dst].spilled ? 5 : plan.vregs[ins.dst].phys_reg; emit32(i_ty(ins.const_idx * 8, 9, 3, d, 0x03), "ld cp"); if (plan.vregs[ins.dst].spilled) st_v(ins.dst, d); break; }
            case MachOp::MovReg: st_v(ins.dst, ld_v(ins.lhs, 5)); break;
            case MachOp::LoadI64: { uint8_t b = ld_v(ins.lhs, 5), d = plan.vregs[ins.dst].spilled ? 6 : plan.vregs[ins.dst].phys_reg; emit32(i_ty(ins.imm32, b, 3, d, 0x03), "ld"); if (plan.vregs[ins.dst].spilled) st_v(ins.dst, d); break; }
            case MachOp::StoreI64: { uint8_t b = ld_v(ins.lhs, 5), v = ld_v(ins.rhs, 6); emit32(s_ty(ins.imm32, v, b, 3, 0x23), "sd"); break; }
            case MachOp::AddI64: case MachOp::SubI64: case MachOp::MulI64: case MachOp::AndI64: case MachOp::OrI64: case MachOp::XorI64: case MachOp::ShlI64: case MachOp::SarI64: {
                uint8_t a = ld_v(ins.lhs, 5), b = ld_v(ins.rhs, 6), d = plan.vregs[ins.dst].spilled ? 5 : plan.vregs[ins.dst].phys_reg;
                uint8_t f7 = (ins.op == MachOp::SubI64 || ins.op == MachOp::SarI64) ? 0x20 : (ins.op == MachOp::MulI64 ? 0x01 : 0x00);
                uint8_t f3 = ins.op == MachOp::AndI64 ? 7 : (ins.op == MachOp::OrI64 ? 6 : (ins.op == MachOp::XorI64 ? 4 : (ins.op == MachOp::ShlI64 ? 1 : (ins.op == MachOp::SarI64 ? 5 : 0))));
                emit32(r_ty(f7, b, a, f3, d, 0x33), "alu.rv64"); if (plan.vregs[ins.dst].spilled) st_v(ins.dst, d); break;
            }
            case MachOp::AddI64Ovf: case MachOp::SubI64Ovf: {
                uint8_t a = ld_v(ins.lhs, 5), b = ld_v(ins.rhs, 6), d = plan.vregs[ins.dst].spilled ? 7 : plan.vregs[ins.dst].phys_reg; bool sub = (ins.op == MachOp::SubI64Ovf);
                emit32(r_ty(sub ? 0x20 : 0x00, b, a, 0, d, 0x33), "add/sub"); emit32(r_ty(0, a, sub ? b : d, 4, 5, 0x33), "xor"); emit32(r_ty(0, sub ? a : b, d, 4, 6, 0x33), "xor"); emit32(r_ty(0, 6, 5, 7, 5, 0x33), "and");
                if (plan.vregs[ins.dst].spilled) st_v(ins.dst, d);
                rvb(5, 0, 4, ins.target_label, "blt"); break;
            }
            case MachOp::MulI64Ovf: {
                uint8_t a = ld_v(ins.lhs, 5), b = ld_v(ins.rhs, 6), d = plan.vregs[ins.dst].spilled ? 7 : plan.vregs[ins.dst].phys_reg;
                emit32(r_ty(0x01, b, a, 1, 5, 0x33), "mulh"); emit32(r_ty(0x01, b, a, 0, d, 0x33), "mul"); emit32(i_ty(0x43F, d, 5, 6, 0x13), "srai");
                if (plan.vregs[ins.dst].spilled) st_v(ins.dst, d);
                rvb(5, 6, 1, ins.target_label, "bne"); break;
            }
            case MachOp::BranchCmpI64: {
                uint8_t a = ld_v(ins.lhs, 5), b = ld_v(ins.rhs, 6);
                if (ins.cond == CondCode::Gt) rvb(b, a, 4, ins.target_label, "blt");
                else if (ins.cond == CondCode::Le) rvb(b, a, 5, ins.target_label, "bge");
                else rvb(a, b, ins.cond == CondCode::Eq ? 0 : (ins.cond == CondCode::Ne ? 1 : (ins.cond == CondCode::Lt ? 4 : 5)), ins.target_label, "bcc");
                break;
            }
            case MachOp::BranchZero: case MachOp::BranchNonZero: rvb(ld_v(ins.lhs, 5), 0, ins.op == MachOp::BranchNonZero ? 1 : 0, ins.target_label, "bz"); break;
            case MachOp::Jump: { uint32_t di = uint32_t(out.disasm.size()), off = emit32(j_ty(0, 0), "jal"); fxs.push_back({off, di, ins.target_label, 0, 0, 0, 0}); break; }
            case MachOp::CallConstPtrI64: {
                const uint16_t av[4] = {ins.lhs, ins.rhs, ins.extra_arg2, ins.extra_arg3};
                for (uint8_t k = 0; k < ins.num_call_args && k < 4; ++k) { uint8_t r = ld_v(av[k], 5); if (r != spec.arg_gprs[k]) emit32(i_ty(0, r, 0, spec.arg_gprs[k], 0x13), "mv arg"); }
                emit32(i_ty(ins.const_idx * 8, 9, 3, 5, 0x03), "ld fn"); emit32(i_ty(0, 5, 0, 1, 0x67), "jalr");
                if (ins.dst != kInvalidVReg) st_v(ins.dst, 10);
                break;
            }
            case MachOp::RetI64: {
                if (ins.lhs != kInvalidVReg) { uint8_t r = ld_v(ins.lhs, 5); if (r != 10) emit32(i_ty(0, r, 0, 10, 0x13), "mv a0"); }
                emit32(i_ty(int32_t(fb - 24), 2, 3, 9, 0x03), "ld s1"); emit32(i_ty(int32_t(fb - 16), 2, 3, 8, 0x03), "ld s0");
                emit32(i_ty(int32_t(fb - 8), 2, 3, 1, 0x03), "ld ra"); emit32(i_ty(int32_t(fb), 2, 0, 2, 0x13), "addi sp"); emit32(i_ty(0, 1, 0, 0, 0x67), "ret");
                break;
            }
            default: out.error = "UNSUPPORTED_MACH_OP_ON_RISCV64"; return;
        }
    }
    for (const auto& fx : fxs) {
        if (fx.lbl >= loff.size() || loff[fx.lbl] == 0xFFFFFFFFu) { out.error = "UNRESOLVED_LABEL_RV64"; return; }
        int32_t d = int32_t(loff[fx.lbl]) - int32_t(fx.off); uint32_t w = (fx.kind == 0) ? j_ty(d, 0) : b_ty(d, fx.rb, fx.ra, fx.cc);
        std::memcpy(code.data() + fx.off, &w, 4); if (dis && fx.di < out.disasm.size()) out.disasm[fx.di].hex_bytes = hex_enc(code.data() + fx.off, 4);
    }
    out.raw_buffer.insert(out.raw_buffer.end(), code.begin(), code.end());
}

void compile_loongarch64(const MachProgram& prog, const RuntimeArchSpec& spec, const AllocPlan& plan, CompiledArtifact& out, bool dis) {
    std::vector<uint8_t> code; uint32_t ssa = 0, line = 0;
    auto emit32 = [&](uint32_t w, std::string m) -> uint32_t {
        uint32_t off = uint32_t(code.size()); uint8_t b[4] = {uint8_t(w), uint8_t(w >> 8), uint8_t(w >> 16), uint8_t(w >> 24)};
        code.insert(code.end(), b, b + 4); if (dis) out.disasm.push_back({off, ssa, line, hex_enc(b, 4), std::move(m)}); return off;
    };
    auto r3 = [](uint32_t o, uint8_t rk, uint8_t rj, uint8_t rd) { return (o << 15) | (uint32_t(rk) << 10) | (uint32_t(rj) << 5) | rd; };
    auto ri12 = [](uint32_t o, int32_t im, uint8_t rj, uint8_t rd) { return (o << 22) | ((uint32_t(im) & 0xFFFu) << 10) | (uint32_t(rj) << 5) | rd; };
    auto br16 = [](uint32_t o, int32_t dw, uint8_t rj, uint8_t rd) { return (o << 26) | ((uint32_t(dw) & 0xFFFFu) << 10) | (uint32_t(rj) << 5) | rd; };

    const uint32_t fb = 128u + (((plan.num_spill_slots * 8u) + 15u) & ~15u);
    emit32(ri12(0x00Bu, -int32_t(fb), 3, 3), "addi.d $sp"); emit32(ri12(0x0A7u, int32_t(fb - 8), 3, 1), "st.d $ra");
    emit32(ri12(0x0A7u, int32_t(fb - 16), 3, 22), "st.d $fp"); emit32(ri12(0x0A7u, int32_t(fb - 24), 3, 24), "st.d $s1");
    if (!prog.const_pool.empty()) emit32(0x18000000u | ((uint32_t(-int32_t((out.entry_offset + code.size()) / 4)) & 0xFFFFFu) << 5) | 24u, "pcaddi $s1");
    auto ld_v = [&](uint16_t v, uint8_t sc) -> uint8_t { const auto& vi = plan.vregs[v]; if (!vi.spilled) return vi.phys_reg; emit32(ri12(0x0A3u, vi.spill_offset, 3, sc), "ld.d"); return sc; };
    auto st_v = [&](uint16_t v, uint8_t s) { const auto& vi = plan.vregs[v]; if (!vi.spilled) { if (vi.phys_reg != s) emit32(r3(0x02Au, 0, s, vi.phys_reg), "or"); return; } emit32(ri12(0x0A7u, vi.spill_offset, 3, s), "st.d"); };
    for (uint8_t p = 0; p < prog.num_int_params && p < prog.num_vregs; ++p) if (plan.vregs[p].live_start <= plan.vregs[p].live_end) st_v(p, spec.arg_gprs[p]);

    std::vector<uint32_t> loff(prog.num_labels, 0xFFFFFFFFu); std::vector<Fixup> fxs;
    auto lab = [&](uint8_t o6, uint8_t rj, uint8_t rd, uint16_t lbl, const char* nm) { uint32_t di = uint32_t(out.disasm.size()), off = emit32(br16(o6, 0, rj, rd), nm); fxs.push_back({off, di, lbl, 1, rj, rd, o6}); };

    for (const auto& ins : prog.insts) {
        ssa = ins.ssa_id; line = ins.py_line;
        switch (ins.op) {
            case MachOp::Nop: emit32(0x03400000u, "nop"); break;
            case MachOp::Label: loff[ins.target_label] = uint32_t(code.size()); break;
            case MachOp::MovImm64: { uint8_t d = plan.vregs[ins.dst].spilled ? 12 : plan.vregs[ins.dst].phys_reg; emit32(ri12(0x00Bu, int32_t(ins.imm64), 0, d), "addi.d"); if (plan.vregs[ins.dst].spilled) st_v(ins.dst, d); break; }
            case MachOp::LoadConstPool: { uint8_t d = plan.vregs[ins.dst].spilled ? 12 : plan.vregs[ins.dst].phys_reg; emit32(ri12(0x0A3u, ins.const_idx * 8, 24, d), "ld.d cp"); if (plan.vregs[ins.dst].spilled) st_v(ins.dst, d); break; }
            case MachOp::MovReg: st_v(ins.dst, ld_v(ins.lhs, 12)); break;
            case MachOp::LoadI64: { uint8_t b = ld_v(ins.lhs, 12), d = plan.vregs[ins.dst].spilled ? 13 : plan.vregs[ins.dst].phys_reg; emit32(ri12(0x0A3u, ins.imm32, b, d), "ld.d"); if (plan.vregs[ins.dst].spilled) st_v(ins.dst, d); break; }
            case MachOp::StoreI64: { uint8_t b = ld_v(ins.lhs, 12), v = ld_v(ins.rhs, 13); emit32(ri12(0x0A7u, ins.imm32, b, v), "st.d"); break; }
            case MachOp::AddI64: case MachOp::SubI64: case MachOp::MulI64: case MachOp::AndI64: case MachOp::OrI64: case MachOp::XorI64: case MachOp::ShlI64: case MachOp::SarI64: {
                uint8_t a = ld_v(ins.lhs, 12), b = ld_v(ins.rhs, 13), d = plan.vregs[ins.dst].spilled ? 12 : plan.vregs[ins.dst].phys_reg;
                uint32_t opc = ins.op == MachOp::SubI64 ? 0x023u : (ins.op == MachOp::MulI64 ? 0x03Bu : (ins.op == MachOp::AndI64 ? 0x029u : (ins.op == MachOp::OrI64 ? 0x02Au : (ins.op == MachOp::XorI64 ? 0x02Bu : (ins.op == MachOp::ShlI64 ? 0x02Fu : (ins.op == MachOp::SarI64 ? 0x031u : 0x021u))))));
                emit32(r3(opc, b, a, d), "alu.la64"); if (plan.vregs[ins.dst].spilled) st_v(ins.dst, d); break;
            }
            case MachOp::AddI64Ovf: case MachOp::SubI64Ovf: {
                uint8_t a = ld_v(ins.lhs, 12), b = ld_v(ins.rhs, 13), d = plan.vregs[ins.dst].spilled ? 14 : plan.vregs[ins.dst].phys_reg; bool sub = (ins.op == MachOp::SubI64Ovf);
                emit32(r3(sub ? 0x023u : 0x021u, b, a, d), "add/sub"); emit32(r3(0x02Bu, a, sub ? b : d, 12), "xor"); emit32(r3(0x02Bu, sub ? a : b, d, 13), "xor"); emit32(r3(0x029u, 13, 12, 12), "and");
                if (plan.vregs[ins.dst].spilled) st_v(ins.dst, d);
                lab(0x18u, 12, 0, ins.target_label, "blt"); break;
            }
            case MachOp::MulI64Ovf: {
                uint8_t a = ld_v(ins.lhs, 12), b = ld_v(ins.rhs, 13), d = plan.vregs[ins.dst].spilled ? 14 : plan.vregs[ins.dst].phys_reg;
                emit32(r3(0x03Cu, b, a, 12), "mulh.d"); emit32(r3(0x03Bu, b, a, d), "mul.d"); emit32((0x0105u << 16) | (63u << 10) | (uint32_t(d) << 5) | 13u, "srai.d");
                if (plan.vregs[ins.dst].spilled) st_v(ins.dst, d);
                lab(0x17u, 12, 13, ins.target_label, "bne"); break;
            }
            case MachOp::BranchCmpI64: {
                uint8_t a = ld_v(ins.lhs, 12), b = ld_v(ins.rhs, 13);
                if (ins.cond == CondCode::Gt) lab(0x18u, b, a, ins.target_label, "blt");
                else if (ins.cond == CondCode::Le) lab(0x19u, b, a, ins.target_label, "bge");
                else lab(ins.cond == CondCode::Eq ? 0x16u : (ins.cond == CondCode::Ne ? 0x17u : (ins.cond == CondCode::Lt ? 0x18u : 0x19u)), a, b, ins.target_label, "bcc");
                break;
            }
            case MachOp::BranchZero: case MachOp::BranchNonZero: lab(ins.op == MachOp::BranchNonZero ? 0x17u : 0x16u, ld_v(ins.lhs, 12), 0, ins.target_label, "bz"); break;
            case MachOp::Jump: { uint32_t di = uint32_t(out.disasm.size()), off = emit32(0x50000000u, "b"); fxs.push_back({off, di, ins.target_label, 0, 0, 0, 0}); break; }
            case MachOp::CallConstPtrI64: {
                const uint16_t av[4] = {ins.lhs, ins.rhs, ins.extra_arg2, ins.extra_arg3};
                for (uint8_t k = 0; k < ins.num_call_args && k < 4; ++k) { uint8_t r = ld_v(av[k], 12); if (r != spec.arg_gprs[k]) emit32(r3(0x02Au, 0, r, spec.arg_gprs[k]), "or arg"); }
                emit32(ri12(0x0A3u, ins.const_idx * 8, 24, 12), "ld.d fn"); emit32(br16(0x13u, 0, 12, 1), "jirl $ra");
                if (ins.dst != kInvalidVReg) st_v(ins.dst, 4);
                break;
            }
            case MachOp::RetI64: {
                if (ins.lhs != kInvalidVReg) { uint8_t r = ld_v(ins.lhs, 12); if (r != 4) emit32(r3(0x02Au, 0, r, 4), "or $a0"); }
                emit32(ri12(0x0A3u, int32_t(fb - 24), 3, 24), "ld.d $s1"); emit32(ri12(0x0A3u, int32_t(fb - 16), 3, 22), "ld.d $fp");
                emit32(ri12(0x0A3u, int32_t(fb - 8), 3, 1), "ld.d $ra"); emit32(ri12(0x00Bu, int32_t(fb), 3, 3), "addi.d $sp"); emit32(br16(0x13u, 0, 1, 0), "jirl");
                break;
            }
            default: out.error = "UNSUPPORTED_MACH_OP_ON_LOONGARCH64"; return;
        }
    }
    for (const auto& fx : fxs) {
        if (fx.lbl >= loff.size() || loff[fx.lbl] == 0xFFFFFFFFu) { out.error = "UNRESOLVED_LABEL_LA64"; return; }
        int32_t dw = (int32_t(loff[fx.lbl]) - int32_t(fx.off)) / 4; uint32_t u = uint32_t(dw) & 0x03FFFFFFu;
        uint32_t w = (fx.kind == 0) ? (0x50000000u | ((u & 0xFFFFu) << 10) | ((u >> 16) & 0x3FFu)) : br16(fx.cc, dw, fx.ra, fx.rb);
        std::memcpy(code.data() + fx.off, &w, 4); if (dis && fx.di < out.disasm.size()) out.disasm[fx.di].hex_bytes = hex_enc(code.data() + fx.off, 4);
    }
    out.raw_buffer.insert(out.raw_buffer.end(), code.begin(), code.end());
}

} // namespace

CompiledArtifact compile_mach_program(const MachProgram& prog, TargetArch arch, bool record_disasm) {
    CompiledArtifact out; out.arch = arch;
    const RuntimeArchSpec spec = get_arch_spec(arch);
    const AllocPlan plan = allocate_registers(prog, spec);
    out.reg_alloc = plan.vregs;

    const uint32_t cp_bytes = uint32_t(prog.const_pool.size() * sizeof(uint64_t));
    out.const_pool_bytes = cp_bytes; out.entry_offset = cp_bytes;
    out.raw_buffer.resize(cp_bytes);
    for (size_t i = 0; i < prog.const_pool.size(); ++i) std::memcpy(out.raw_buffer.data() + i * 8, &prog.const_pool[i].raw_bits, 8);

    switch (arch) {
        case TargetArch::ARM64:       compile_arm64(prog, spec, plan, out, record_disasm); break;
        case TargetArch::X86_64:      compile_x86_64(prog, spec, plan, out, record_disasm); break;
        case TargetArch::RISCV64:     compile_riscv64(prog, spec, plan, out, record_disasm); break;
        case TargetArch::LoongArch64: compile_loongarch64(prog, spec, plan, out, record_disasm); break;
    }
    return out;
}

} // namespace fulmen::substrate
