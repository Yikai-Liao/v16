// SPDX-License-Identifier: MIT
#include "reg_alloc.hpp"

#include <cstdio>
#include <cstring>

namespace v16::substrate::detail {

void compile_x86_64(const MachProgram& prog, const RuntimeArchSpec& spec, const AllocPlan& plan,
                    CompiledArtifact& out, InspectArtifact* inspect_out) noexcept {
    CompileArena& arena = prog.arena();
    const uint32_t cp_bytes = uint32_t(prog.const_pool.size() * sizeof(uint64_t));
    out.const_pool_bytes = cp_bytes;
    out.entry_offset = cp_bytes;

    ArenaVec<uint8_t> raw(arena);
    const size_t est_bytes = size_t(cp_bytes) + prog.insts.size() * 8u + 96u;
    if (!raw.reserve(est_bytes) || !raw.resize_uninit(cp_bytes)) {
        out.error = "COMPILE_ARENA_OOM";
        return;
    }
    for (size_t i = 0; i < prog.const_pool.size(); ++i) {
        std::memcpy(raw.data() + i * 8u, &prog.const_pool[i].raw_bits, 8u);
    }

    auto code_pos = [&]() noexcept -> uint32_t { return uint32_t(raw.size() - cp_bytes); };
    uint32_t ssa = 0, line = 0;
    auto push_disasm = [&](uint32_t off, const uint8_t* p, size_t n, std::string m) noexcept {
        if (!inspect_out) return;
        try {
            inspect_out->disasm.push_back({off, ssa, line, hex_enc(p, n), std::move(m)});
        } catch (...) {
            out.error = "INSPECT_ALLOC_FAILED";
        }
    };
    auto emit_v = [&](const uint8_t* p, size_t n, const char* m) noexcept -> uint32_t {
        const uint32_t off = code_pos();
        (void)raw.append(p, n);
        if (inspect_out) [[unlikely]] push_disasm(off, p, n, std::string(m));
        return off;
    };
    auto emit_b = [&](std::initializer_list<uint8_t> bs, const char* m) noexcept -> uint32_t {
        return emit_v(bs.begin(), bs.size(), m);
    };
    auto emit_b_lbl = [&](std::initializer_list<uint8_t> bs, const char* nm, uint16_t lbl) noexcept -> uint32_t {
        const uint32_t off = code_pos();
        (void)raw.append(bs.begin(), bs.size());
        if (inspect_out) [[unlikely]] {
            char mbuf[48];
            std::snprintf(mbuf, sizeof(mbuf), "%s L%u", nm, unsigned(lbl));
            push_disasm(off, bs.begin(), bs.size(), std::string(mbuf));
        }
        return off;
    };
    auto emit_b_bundle = [&](std::initializer_list<uint8_t> bs, const char* pfx, uint16_t tgt) noexcept -> uint32_t {
        const uint32_t off = code_pos();
        (void)raw.append(bs.begin(), bs.size());
        if (inspect_out) [[unlikely]] {
            char mbuf[48];
            std::snprintf(mbuf, sizeof(mbuf), "%s bundle#%u", pfx, unsigned(tgt));
            push_disasm(off, bs.begin(), bs.size(), std::string(mbuf));
        }
        return off;
    };

    auto rex = [](bool w, uint8_t r, uint8_t b, uint8_t x = 0) noexcept -> uint8_t {
        return uint8_t(0x40u | (w ? 8u : 0u) | (((r >> 3) & 1u) << 2) | (((x >> 3) & 1u) << 1) | ((b >> 3) & 1u));
    };
    auto rex_rr = [&](uint8_t op, uint8_t rf, uint8_t rmf, const char* m) noexcept {
        emit_b({rex(true, rf, rmf), op, uint8_t(0xC0u | ((rf & 7u) << 3) | (rmf & 7u))}, m);
    };
    auto sse_rr = [&](uint8_t pfx, bool w, uint8_t op, uint8_t rf, uint8_t rmf, const char* m) noexcept {
        uint8_t rx = rex(w, rf, rmf);
        if (pfx) {
            if (rx != 0x40u) emit_b({pfx, rx, 0x0Fu, op, uint8_t(0xC0u | ((rf & 7u) << 3) | (rmf & 7u))}, m);
            else emit_b({pfx, 0x0Fu, op, uint8_t(0xC0u | ((rf & 7u) << 3) | (rmf & 7u))}, m);
        } else {
            emit_b({rx, 0x0Fu, op, uint8_t(0xC0u | ((rf & 7u) << 3) | (rmf & 7u))}, m);
        }
    };
    // Compact disp0 / disp8 / disp32 addressing (e.g. 4-byte [rbx + disp8] for TLS hot bins).
    auto emit_mem = [&](uint8_t pfx, bool w, bool force_rex, uint8_t op1, uint8_t op2, bool two_op,
                        uint8_t rf, uint8_t base, int32_t disp, const char* m) noexcept {
        uint8_t buf[16]; size_t n = 0;
        if (pfx) buf[n++] = pfx;
        uint8_t rx = rex(w, rf, base);
        if (rx != 0x40u || force_rex) buf[n++] = rx;
        buf[n++] = op1;
        if (two_op) buf[n++] = op2;
        if (disp == 0 && (base & 7u) != 5u) {
            buf[n++] = uint8_t(((rf & 7u) << 3) | (base & 7u));
            if ((base & 7u) == 4u) buf[n++] = 0x24u;
        } else if (disp >= -128 && disp <= 127) {
            buf[n++] = uint8_t(0x40u | ((rf & 7u) << 3) | (base & 7u));
            if ((base & 7u) == 4u) buf[n++] = 0x24u;
            buf[n++] = uint8_t(int8_t(disp));
        } else {
            buf[n++] = uint8_t(0x80u | ((rf & 7u) << 3) | (base & 7u));
            if ((base & 7u) == 4u) buf[n++] = 0x24u;
            std::memcpy(buf + n, &disp, 4); n += 4;
        }
        emit_v(buf, n, m);
    };
    auto emit_alu_imm = [&](uint8_t ext, uint8_t reg, int32_t imm, const char* m) noexcept {
        if (imm >= -128 && imm <= 127) {
            emit_b({rex(true, 0, reg), 0x83, uint8_t(ext | (reg & 7u)), uint8_t(int8_t(imm))}, m);
        } else {
            uint32_t u = uint32_t(imm);
            emit_b({rex(true, 0, reg), 0x81, uint8_t(ext | (reg & 7u)), uint8_t(u), uint8_t(u >> 8), uint8_t(u >> 16), uint8_t(u >> 24)}, m);
        }
    };
    auto emit_sib_store_u8 = [&](uint8_t base, uint8_t idx, uint8_t val_r, bool use_imm, uint8_t imm8) noexcept {
        if ((idx & 7u) == 4u) {
            if ((base & 7u) != 4u) { uint8_t t = base; base = idx; idx = t; }
            else { rex_rr(0x89, idx, 11, "mov r11, idx"); idx = 11; }
        }
        uint8_t buf[12]; size_t n = 0;
        const uint8_t rf = use_imm ? 0u : val_r;
        const uint8_t rx = rex(false, rf, base, idx);
        if (rx != 0x40u || (!use_imm && val_r >= 4u)) buf[n++] = rx;
        buf[n++] = use_imm ? 0xC6u : 0x88u;
        const bool need_disp0 = ((base & 7u) == 5u);
        buf[n++] = uint8_t((need_disp0 ? 0x44u : 0x04u) | ((rf & 7u) << 3));
        buf[n++] = uint8_t(((idx & 7u) << 3) | (base & 7u));
        if (need_disp0) buf[n++] = 0x00u;
        if (use_imm) buf[n++] = imm8;
        emit_v(buf, n, use_imm ? "mov [b+i], imm8" : "mov [b+i], r8");
    };

    uint8_t sg[5];
    uint8_t nsg = 0;
    for (uint8_t r : {uint8_t(3), uint8_t(12), uint8_t(13), uint8_t(14), uint8_t(15)}) {
        if ((plan.used_callee_gpr >> r) & 1u) sg[nsg++] = r;
    }

    const int32_t spill_base = int32_t(nsg * 8u + 8u);
    const int32_t scratch_aligned = int32_t((prog.scratch_bytes() + 7u) & ~7u);
    const int32_t scratch_low = spill_base + int32_t(plan.num_spill_slots * 8) + scratch_aligned;
    const int32_t stage_base = scratch_low + 8;
    const int32_t save_base = stage_base + int32_t(plan.max_stage_slots * 8);
    const uint32_t out_arg_bytes = ((plan.max_out_stack_args * 8u) + 15u) & ~15u;
    const uint32_t fb = ((uint32_t(save_base + int32_t(plan.max_call_save_slots) * 8) + out_arg_bytes + 15u) & ~15u);

    emit_b({0x55}, "push rbp");
    emit_b({0x48, 0x89, 0xE5}, "mov rbp, rsp");
    if (fb > 0) emit_alu_imm(0xE8u, 4, int32_t(fb), "sub rsp, fb");
    for (uint8_t i = 0; i < nsg; ++i) emit_mem(0, true, true, 0x89, 0, false, sg[i], 5, -int32_t((i + 1u) * 8u), "save callee");

    auto ld_g = [&](uint16_t v, uint8_t sc) noexcept -> uint8_t {
        const auto& vi = plan.vregs[v];
        if (!vi.spilled) return vi.phys_reg;
        emit_mem(0, true, true, 0x8B, 0, false, sc, 5, -(spill_base + vi.spill_offset), "ld spill gpr");
        return sc;
    };
    auto st_g = [&](uint16_t v, uint8_t s) noexcept {
        const auto& vi = plan.vregs[v];
        if (!vi.spilled) { if (vi.phys_reg != s) rex_rr(0x89, s, vi.phys_reg, "mov"); return; }
        emit_mem(0, true, true, 0x89, 0, false, s, 5, -(spill_base + vi.spill_offset), "st spill gpr");
    };
    auto ld_f = [&](uint16_t v, uint8_t sc) noexcept -> uint8_t {
        const auto& vi = plan.vregs[v];
        if (!vi.spilled) return vi.phys_reg;
        emit_mem(0xF2, false, false, 0x0F, 0x10, true, sc, 5, -(spill_base + vi.spill_offset), "ld spill fpr");
        return sc;
    };
    auto st_f = [&](uint16_t v, uint8_t s) noexcept {
        const auto& vi = plan.vregs[v];
        if (!vi.spilled) { if (vi.phys_reg != s) sse_rr(0xF2, false, 0x10, vi.phys_reg, s, "movsd"); return; }
        emit_mem(0xF2, false, false, 0x0F, 0x11, true, s, 5, -(spill_base + vi.spill_offset), "st spill fpr");
    };

    // Incoming parameter staging (registers + [rbp + 16 + si*8] for >6 GPR / >8 XMM args).
    {
        uint8_t gi = 0, fi = 0, si = 0;
        for (uint8_t p = 0; p < prog.num_params && p < prog.num_vregs; ++p) {
            const bool flt = prog.vreg_is_float[p] != 0;
            const bool in_reg = flt ? (fi < spec.num_arg_fprs) : (gi < spec.num_arg_gprs);
            const uint8_t src = in_reg ? (flt ? spec.arg_fprs[fi++] : spec.arg_gprs[gi++]) : 0xFF;
            const uint8_t st_idx = in_reg ? 0xFF : si++;
            if (plan.vregs[p].live_start > plan.vregs[p].live_end) continue;
            if (in_reg) {
                if (flt) emit_mem(0xF2, false, false, 0x0F, 0x11, true, src, 5, -(stage_base + int32_t(p * 8)), "stage param_xmm");
                else     emit_mem(0, true, true, 0x89, 0, false, src, 5, -(stage_base + int32_t(p * 8)), "stage param_gpr");
            } else {
                const int32_t in_off = 16 + int32_t(st_idx * 8u);
                if (flt) { emit_mem(0xF2, false, false, 0x0F, 0x10, true, 14, 5, in_off, "ld stk_xmm"); emit_mem(0xF2, false, false, 0x0F, 0x11, true, 14, 5, -(stage_base + int32_t(p * 8)), "stage param_xmm"); }
                else     { emit_mem(0, true, true, 0x8B, 0, false, 10, 5, in_off, "ld stk_gpr"); emit_mem(0, true, true, 0x89, 0, false, 10, 5, -(stage_base + int32_t(p * 8)), "stage param_gpr"); }
            }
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

    ArenaVec<uint32_t> loff(arena);
    ArenaVec<Fixup> fxs(arena);
    ArenaVec<BundleReloc> relocs(arena);
    if (!loff.resize(prog.num_labels, 0xFFFFFFFFu)) {
        out.error = "COMPILE_ARENA_OOM";
        return;
    }

    auto jcc32 = [&](uint8_t cc2, uint16_t lbl, const char* nm) noexcept {
        const uint32_t di = inspect_out ? uint32_t(inspect_out->disasm.size()) : 0u;
        const uint32_t off = emit_b_lbl({0x0F, cc2, 0, 0, 0, 0}, nm, lbl);
        (void)fxs.push_back({off, di, lbl, 1});
    };
    auto emit_jmp = [&](uint16_t lbl) noexcept {
        const uint32_t di = inspect_out ? uint32_t(inspect_out->disasm.size()) : 0u;
        const uint32_t off = emit_b_lbl({0xE9, 0, 0, 0, 0}, "jmp", lbl);
        (void)fxs.push_back({off, di, lbl, 0});
    };
    auto emit_epilogue = [&](bool do_ret) noexcept {
        for (uint8_t i = 0; i < nsg; ++i) emit_mem(0, true, true, 0x8B, 0, false, sg[i], 5, -int32_t((i + 1u) * 8u), "rest callee");
        if (do_ret) emit_b({0x48, 0x89, 0xEC, 0x5D, 0xC3}, "leave; ret");
        else        emit_b({0x48, 0x89, 0xEC, 0x5D}, "leave");
    };
    static constexpr uint8_t kJcc[10]   = {0x84, 0x85, 0x8C, 0x8E, 0x8F, 0x8D, 0x82, 0x86, 0x87, 0x83};
    static constexpr uint8_t kSetcc[10] = {0x94, 0x95, 0x9C, 0x9E, 0x9F, 0x9D, 0x92, 0x96, 0x97, 0x93};

    bool recorded_hot_end = false;
    for (const auto& blk : plan.layout) {
        if (blk.is_cold && !recorded_hot_end) {
            out.hot_code_bytes = code_pos();
            recorded_hot_end = true;
        }
        for (uint32_t idx = blk.start; idx < blk.end; ++idx) {
            if (arena.oom()) { out.error = "COMPILE_ARENA_OOM"; return; }
            const auto& ins = prog.insts[idx];
            ssa = ins.ssa_id; line = ins.py_line;
            switch (ins.op) {
                case MachOp::Label: if (ins.target_label < loff.size()) loff[ins.target_label] = code_pos(); break;
                case MachOp::MovImm64: {
                    uint8_t d = plan.vregs[ins.dst].spilled ? 10 : plan.vregs[ins.dst].phys_reg;
                    if (ins.imm64 == 0) {
                        if (d >= 8) emit_b({0x45, 0x31, uint8_t(0xC0u | ((d & 7u) << 3) | (d & 7u))}, "xor r32,r32");
                        else        emit_b({0x31, uint8_t(0xC0u | (d << 3) | d)}, "xor r32,r32");
                    } else if (ins.imm64 > 0) {
                        uint32_t u = uint32_t(ins.imm64);
                        if (d >= 8) emit_b({0x41, uint8_t(0xB8u + (d & 7u)), uint8_t(u), uint8_t(u >> 8), uint8_t(u >> 16), uint8_t(u >> 24)}, "mov r32, imm");
                        else        emit_b({uint8_t(0xB8u + d), uint8_t(u), uint8_t(u >> 8), uint8_t(u >> 16), uint8_t(u >> 24)}, "mov r32, imm");
                    } else {
                        uint32_t u = uint32_t(ins.imm64);
                        emit_b({rex(true, 0, d), 0xC7, uint8_t(0xC0u | (d & 7u)), uint8_t(u), uint8_t(u >> 8), uint8_t(u >> 16), uint8_t(u >> 24)}, "mov r64, imm32");
                    }
                    if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d);
                    break;
                }
                case MachOp::LoadConstPool: {
                    uint8_t d = plan.vregs[ins.dst].spilled ? 10 : plan.vregs[ins.dst].phys_reg;
                    int32_t disp = int32_t(ins.const_idx * 8) - int32_t(raw.size() + 7u);
                    emit_b({rex(true, d, 0), 0x8B, uint8_t(0x05u | ((d & 7u) << 3)), uint8_t(disp), uint8_t(disp >> 8), uint8_t(disp >> 16), uint8_t(disp >> 24)}, "mov [rip]");
                    if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d);
                    break;
                }
                case MachOp::LoadConstF64: {
                    uint8_t d = plan.vregs[ins.dst].spilled ? 14 : plan.vregs[ins.dst].phys_reg;
                    bool hi = (d >= 8); uint32_t ilen = hi ? 9u : 8u;
                    int32_t disp = int32_t(ins.const_idx * 8) - int32_t(raw.size() + ilen);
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
                case MachOp::LoadI64:        { uint8_t b = ld_g(ins.lhs, 10), d = plan.vregs[ins.dst].spilled ? 11 : plan.vregs[ins.dst].phys_reg; emit_mem(0, true, true, 0x8B, 0, false, d, b, ins.imm32, "mov r64,[m]"); if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d); break; }
                case MachOp::LoadAcquireI64: { uint8_t b = ld_g(ins.lhs, 10), d = plan.vregs[ins.dst].spilled ? 11 : plan.vregs[ins.dst].phys_reg; emit_mem(0, true, true, 0x8B, 0, false, d, b, ins.imm32, "mov.acq r64,[m]"); if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d); break; }
                case MachOp::LoadU32:        { uint8_t b = ld_g(ins.lhs, 10), d = plan.vregs[ins.dst].spilled ? 11 : plan.vregs[ins.dst].phys_reg; emit_mem(0, false, false, 0x8B, 0, false, d, b, ins.imm32, "mov r32,[m]"); if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d); break; }
                case MachOp::LoadS32:        { uint8_t b = ld_g(ins.lhs, 10), d = plan.vregs[ins.dst].spilled ? 11 : plan.vregs[ins.dst].phys_reg; emit_mem(0, true, true, 0x63, 0, false, d, b, ins.imm32, "movsxd"); if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d); break; }
                case MachOp::LoadU16:        { uint8_t b = ld_g(ins.lhs, 10), d = plan.vregs[ins.dst].spilled ? 11 : plan.vregs[ins.dst].phys_reg; emit_mem(0, true, true, 0x0F, 0xB7, true, d, b, ins.imm32, "movzx u16"); if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d); break; }
                case MachOp::LoadU8:         { uint8_t b = ld_g(ins.lhs, 10), d = plan.vregs[ins.dst].spilled ? 11 : plan.vregs[ins.dst].phys_reg; emit_mem(0, true, true, 0x0F, 0xB6, true, d, b, ins.imm32, "movzx u8"); if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d); break; }
                case MachOp::StoreI64:        { uint8_t b = ld_g(ins.lhs, 10), v = ld_g(ins.rhs, 11); emit_mem(0, true, true, 0x89, 0, false, v, b, ins.imm32, "mov [m],r64"); break; }
                case MachOp::StoreReleaseI64: { uint8_t b = ld_g(ins.lhs, 10), v = ld_g(ins.rhs, 11); emit_mem(0, true, true, 0x89, 0, false, v, b, ins.imm32, "mov.rel [m],r64"); break; }
                case MachOp::StoreI32:        { uint8_t b = ld_g(ins.lhs, 10), v = ld_g(ins.rhs, 11); emit_mem(0, false, false, 0x89, 0, false, v, b, ins.imm32, "mov [m],r32"); break; }
                case MachOp::StoreU8:         { uint8_t b = ld_g(ins.lhs, 10), v = ld_g(ins.rhs, 11); emit_mem(0, false, true, 0x88, 0, false, v, b, ins.imm32, "mov [m],r8"); break; }
                case MachOp::StoreU8Idx: {
                    uint8_t b = ld_g(ins.lhs, 10), ix = ld_g(ins.rhs, 11);
                    if (ins.fn_vreg != kInvalidVReg) {
                        uint8_t v = plan.vregs[ins.fn_vreg].spilled ? 0xFF : plan.vregs[ins.fn_vreg].phys_reg;
                        if (v == 0xFF) {
                            if (b != 10) rex_rr(0x89, b, 10, "mov r10, b");
                            rex_rr(0x01, ix, 10, "add r10, idx");
                            v = ld_g(ins.fn_vreg, 11);
                            emit_mem(0, false, true, 0x88, 0, false, v, 10, 0, "mov [r10], r8");
                        } else {
                            emit_sib_store_u8(b, ix, v, false, 0);
                        }
                    } else {
                        emit_sib_store_u8(b, ix, 0, true, uint8_t(ins.imm32 & 0xFF));
                    }
                    break;
                }
                case MachOp::LoadF64:  { uint8_t b = ld_g(ins.lhs, 10), d = plan.vregs[ins.dst].spilled ? 14 : plan.vregs[ins.dst].phys_reg; emit_mem(0xF2, false, false, 0x0F, 0x10, true, d, b, ins.imm32, "movsd xmm,[m]"); if (plan.vregs[ins.dst].spilled) st_f(ins.dst, d); break; }
                case MachOp::StoreF64: { uint8_t b = ld_g(ins.lhs, 10), v = ld_f(ins.rhs, 14); emit_mem(0xF2, false, false, 0x0F, 0x11, true, v, b, ins.imm32, "movsd [m],xmm"); break; }
                case MachOp::AddImmI64: case MachOp::SubImmI64: case MachOp::AndImmI64: {
                    uint8_t a = ld_g(ins.lhs, 10), d = plan.vregs[ins.dst].spilled ? 10 : plan.vregs[ins.dst].phys_reg;
                    if (d != a) rex_rr(0x89, a, d, "mov");
                    uint8_t ext = (ins.op == MachOp::SubImmI64) ? 0xE8u : (ins.op == MachOp::AndImmI64 ? 0xE0u : 0xC0u);
                    emit_alu_imm(ext, d, ins.imm32, ins.op == MachOp::AndImmI64 ? "and imm" : "alu imm");
                    if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d);
                    break;
                }
                case MachOp::ShiftImmI64: {
                    uint8_t a = ld_g(ins.lhs, 10), d = plan.vregs[ins.dst].spilled ? 10 : plan.vregs[ins.dst].phys_reg;
                    if (d != a) rex_rr(0x89, a, d, "mov");
                    uint8_t sh = uint8_t(ins.imm32 & 63);
                    if (sh != 0) {
                        uint8_t ext = (ins.aux == uint8_t(ShiftKind::Shl)) ? 0xE0u : (ins.aux == uint8_t(ShiftKind::ShrU) ? 0xE8u : 0xF8u);
                        emit_b({rex(true, 0, d), 0xC1, uint8_t(ext | (d & 7u)), sh}, "shift imm");
                    }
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
                case MachOp::ShlI64: case MachOp::ShrU64: case MachOp::SarI64: {
                    // Native x86_64 `bt r_bits, r_idx` peephole (1 cycle, zero rcx clobber) for `(word >> idx) & 1`.
                    if (ins.op == MachOp::ShrU64 && idx + 1 < blk.end) {
                        const auto& nxt = prog.insts[idx + 1];
                        if (nxt.op == MachOp::AndImmI64 && nxt.lhs == ins.dst && nxt.imm32 == 1 &&
                            plan.vregs[ins.dst].live_start == idx && plan.vregs[ins.dst].live_end == idx + 1) {
                            uint8_t r_bits = ld_g(ins.lhs, 10), r_idx = ld_g(ins.rhs, 11);
                            sse_rr(0, true, 0xA3, r_idx, r_bits, "bt");
                            if (idx + 2 < blk.end &&
                                (prog.insts[idx + 2].op == MachOp::BranchNonZero || prog.insts[idx + 2].op == MachOp::BranchZero) &&
                                prog.insts[idx + 2].lhs == nxt.dst &&
                                plan.vregs[nxt.dst].live_start == idx + 1 && plan.vregs[nxt.dst].live_end == idx + 2) {
                                const auto& br = prog.insts[idx + 2];
                                jcc32(br.op == MachOp::BranchNonZero ? 0x82 : 0x83, br.target_label,
                                      br.op == MachOp::BranchNonZero ? "jc" : "jnc");
                                idx += 2;
                                break;
                            }
                            uint8_t d = plan.vregs[nxt.dst].spilled ? 10 : plan.vregs[nxt.dst].phys_reg;
                            emit_b({0x41, 0x0F, 0x92, 0xC2}, "setc r10b");
                            sse_rr(0, true, 0xB6, d, 10, "movzx r64, r10b");
                            if (plan.vregs[nxt.dst].spilled) st_g(nxt.dst, d);
                            idx += 1;
                            break;
                        }
                    }
                    uint8_t a = ld_g(ins.lhs, 10), b = ld_g(ins.rhs, 11), d = plan.vregs[ins.dst].spilled ? 10 : plan.vregs[ins.dst].phys_reg;
                    if (a == 1) { rex_rr(0x89, 1, 10, "mov r10, rcx"); a = 10; }
                    if (b != 1) rex_rr(0x89, b, 1, "mov rcx");
                    if (d != a) rex_rr(0x89, a, d, "mov");
                    uint8_t ext = (ins.op == MachOp::ShlI64) ? 0xE0u : (ins.op == MachOp::ShrU64 ? 0xE8u : 0xF8u);
                    emit_b({rex(true, 0, d), 0xD3, uint8_t(ext | (d & 7u))}, ins.op == MachOp::ShlI64 ? "shl cl" : (ins.op == MachOp::ShrU64 ? "shr cl" : "sar cl"));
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
                    uint8_t rc = ld_g(ins.fn_vreg, 10);
                    rex_rr(0x85, rc, rc, "test cond");
                    uint8_t a = ld_g(ins.lhs, 10), b = ld_g(ins.rhs, 11), d = plan.vregs[ins.dst].spilled ? 11 : plan.vregs[ins.dst].phys_reg;
                    if (d != b) { if (d == a) { rex_rr(0x89, a, 10, "mov r10"); a = 10; } rex_rr(0x89, b, d, "mov"); }
                    sse_rr(0, true, 0x45, d, a, "cmovnz");
                    if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d);
                    break;
                }
                case MachOp::CvtI64ToF64:     { uint8_t a = ld_g(ins.lhs, 10), d = plan.vregs[ins.dst].spilled ? 14 : plan.vregs[ins.dst].phys_reg; sse_rr(0xF2, true, 0x2A, d, a, "cvtsi2sd"); if (plan.vregs[ins.dst].spilled) st_f(ins.dst, d); break; }
                case MachOp::CvtF64ToI64:     { uint8_t a = ld_f(ins.lhs, 14), d = plan.vregs[ins.dst].spilled ? 10 : plan.vregs[ins.dst].phys_reg; sse_rr(0xF2, true, 0x2C, d, a, "cvttsd2si"); if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d); break; }
                case MachOp::BitcastF64ToI64: { uint8_t a = ld_f(ins.lhs, 14), d = plan.vregs[ins.dst].spilled ? 10 : plan.vregs[ins.dst].phys_reg; sse_rr(0x66, true, 0x7E, a, d, "movq r64, xmm"); if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d); break; }
                case MachOp::BitcastI64ToF64: { uint8_t a = ld_g(ins.lhs, 10), d = plan.vregs[ins.dst].spilled ? 14 : plan.vregs[ins.dst].phys_reg; sse_rr(0x66, true, 0x6E, d, a, "movq xmm, r64"); if (plan.vregs[ins.dst].spilled) st_f(ins.dst, d); break; }
                case MachOp::AddF64: case MachOp::SubF64: case MachOp::MulF64: case MachOp::DivF64: {
                    uint8_t fa = ld_f(ins.lhs, 14), fb_r = ld_f(ins.rhs, 15), fd = plan.vregs[ins.dst].spilled ? 14 : plan.vregs[ins.dst].phys_reg;
                    if (fd != fa) { if (fd == fb_r) { sse_rr(0xF2, false, 0x10, 15, fb_r, "movsd xmm15"); fb_r = 15; } sse_rr(0xF2, false, 0x10, fd, fa, "movsd"); }
                    uint8_t op = ins.op == MachOp::AddF64 ? 0x58 : (ins.op == MachOp::SubF64 ? 0x5C : (ins.op == MachOp::MulF64 ? 0x59 : 0x5E));
                    sse_rr(0xF2, false, op, fd, fb_r, "fop_sd");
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
                    uint8_t fa = ld_f(ins.lhs, 14), fb_r = ld_f(ins.rhs, 15);
                    if (fa != 14) sse_rr(0xF2, false, 0x10, 14, fa, "movsd xmm14, lhs");
                    if (fb_r != 15) sse_rr(0xF2, false, 0x10, 15, fb_r, "movsd xmm15, rhs");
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
                    uint8_t fa = ld_f(ins.lhs, 14), fb_r = ld_f(ins.rhs, 15), d = plan.vregs[ins.dst].spilled ? 10 : plan.vregs[ins.dst].phys_reg;
                    if (ins.cond == CondCode::Lt || ins.cond == CondCode::Le) {
                        sse_rr(0x66, false, 0x2E, fb_r, fa, "ucomisd b, a");
                        emit_b({0x41, 0x0F, uint8_t(ins.cond == CondCode::Lt ? 0x97u : 0x93u), 0xC2}, "seta/ae r10b");
                    } else if (ins.cond == CondCode::Gt || ins.cond == CondCode::Ge) {
                        sse_rr(0x66, false, 0x2E, fa, fb_r, "ucomisd a, b");
                        emit_b({0x41, 0x0F, uint8_t(ins.cond == CondCode::Gt ? 0x97u : 0x93u), 0xC2}, "seta/ae r10b");
                    } else if (ins.cond == CondCode::Eq) {
                        sse_rr(0x66, false, 0x2E, fa, fb_r, "ucomisd a, b");
                        emit_b({0x41, 0x0F, 0x94, 0xC2, 0x41, 0x0F, 0x9B, 0xC3, 0x45, 0x20, 0xDA}, "sete&setnp");
                    } else {
                        sse_rr(0x66, false, 0x2E, fa, fb_r, "ucomisd a, b");
                        emit_b({0x41, 0x0F, 0x95, 0xC2, 0x41, 0x0F, 0x9A, 0xC3, 0x45, 0x08, 0xDA}, "setne|setp");
                    }
                    sse_rr(0, true, 0xB6, d, 10, "movzx r64, r10b");
                    if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d);
                    break;
                }
                case MachOp::Jump: emit_jmp(ins.target_label); break;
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
                    emit_alu_imm(0xF8u, a, ins.imm32, "cmp imm");
                    jcc32(kJcc[uint8_t(ins.cond)], ins.target_label, "jcc");
                    break;
                }
                case MachOp::BranchCmpF64: {
                    uint8_t fa = ld_f(ins.lhs, 14), fb_r = ld_f(ins.rhs, 15);
                    if (ins.cond == CondCode::Lt || ins.cond == CondCode::Le) {
                        sse_rr(0x66, false, 0x2E, fb_r, fa, "ucomisd b, a");
                        jcc32(ins.cond == CondCode::Lt ? 0x87 : 0x83, ins.target_label, "ja/ae");
                    } else if (ins.cond == CondCode::Gt || ins.cond == CondCode::Ge) {
                        sse_rr(0x66, false, 0x2E, fa, fb_r, "ucomisd a, b");
                        jcc32(ins.cond == CondCode::Gt ? 0x87 : 0x83, ins.target_label, "ja/ae");
                    } else if (ins.cond == CondCode::Eq) {
                        sse_rr(0x66, false, 0x2E, fa, fb_r, "ucomisd a, b");
                        emit_b({0x7A, 0x06}, "jp +6");
                        jcc32(0x84, ins.target_label, "je");
                    } else {
                        sse_rr(0x66, false, 0x2E, fa, fb_r, "ucomisd a, b");
                        jcc32(0x8A, ins.target_label, "jp");
                        jcc32(0x85, ins.target_label, "jne");
                    }
                    break;
                }
                case MachOp::TailJumpBundleEntry: {
                    const auto args = prog.call_args_of(ins);
                    for (size_t k = 0; k < args.size(); ++k) {
                        if (prog.vreg_is_float[args[k]]) emit_mem(0xF2, false, false, 0x0F, 0x11, true, ld_f(args[k], 14), 5, -(stage_base + int32_t(k * 8)), "stage tail_xmm");
                        else                             emit_mem(0, true, true, 0x89, 0, false, ld_g(args[k], 10), 5, -(stage_base + int32_t(k * 8)), "stage tail_gpr");
                    }
                    uint8_t gi = 0, fi = 0;
                    for (size_t k = 0; k < args.size(); ++k) {
                        if (prog.vreg_is_float[args[k]]) emit_mem(0xF2, false, false, 0x0F, 0x10, true, spec.arg_fprs[fi++], 5, -(stage_base + int32_t(k * 8)), "ld tail_xmm");
                        else                             emit_mem(0, true, true, 0x8B, 0, false, spec.arg_gprs[gi++], 5, -(stage_base + int32_t(k * 8)), "ld tail_gpr");
                    }
                    emit_epilogue(false);
                    const uint32_t off = emit_b_bundle({0xE9, 0, 0, 0, 0}, "jmp", ins.target_label);
                    (void)relocs.push_back({off + 1u, uint8_t(ins.target_label), BundleRelocKind::X64Rel32});
                    break;
                }
                case MachOp::CallConstPtrI64: case MachOp::CallRegI64:
                case MachOp::CallConstPtrF64: case MachOp::CallConstPtrBoxF64:
                case MachOp::CallSelfI64:     case MachOp::CallSelfF64:
                case MachOp::CallBundleEntry: {
                    const auto sv = plan.call_saves[idx];
                    const auto args = prog.call_args_of(ins);
                    const uint16_t dst2 = call_dst2(ins);
                    const bool ret_flt = (ins.op == MachOp::CallConstPtrF64 || ins.op == MachOp::CallSelfF64 ||
                                          (ins.op == MachOp::CallBundleEntry &&
                                           (static_cast<RetKind>(ins.aux) == RetKind::F64 ||
                                            static_cast<RetKind>(ins.aux) == RetKind::F64Status ||
                                            static_cast<RetKind>(ins.aux) == RetKind::PairF64)));
                    const bool ret2_flt = (ins.op == MachOp::CallBundleEntry && static_cast<RetKind>(ins.aux) == RetKind::PairF64);
                    const int32_t fn_stage_off = stage_base + int32_t(args.size() * 8);
                    if (ins.op == MachOp::CallRegI64)
                        emit_mem(0, true, true, 0x89, 0, false, ld_g(ins.fn_vreg, 10), 5, -fn_stage_off, "stage fn");
                    for (size_t k = 0; k < args.size(); ++k) {
                        if (prog.vreg_is_float[args[k]]) emit_mem(0xF2, false, false, 0x0F, 0x11, true, ld_f(args[k], 14), 5, -(stage_base + int32_t(k * 8)), "stage arg_xmm");
                        else                             emit_mem(0, true, true, 0x89, 0, false, ld_g(args[k], 10), 5, -(stage_base + int32_t(k * 8)), "stage arg_gpr");
                    }
                    int32_t sslot = 0;
                    for (uint8_t r = 0; r < 16; ++r) if ((sv.gpr >> r) & 1u) emit_mem(0, true, true, 0x89, 0, false, r, 5, -(save_base + (sslot++) * 8), "save caller_gpr");
                    for (uint8_t r = 0; r < 16; ++r) if ((sv.fpr >> r) & 1u) emit_mem(0xF2, false, false, 0x0F, 0x11, true, r, 5, -(save_base + (sslot++) * 8), "save caller_xmm");
                    uint8_t gi = 0, fi = 0, si = 0;
                    for (size_t k = 0; k < args.size(); ++k) {
                        if (prog.vreg_is_float[args[k]]) {
                            if (fi < spec.num_arg_fprs) emit_mem(0xF2, false, false, 0x0F, 0x10, true, spec.arg_fprs[fi++], 5, -(stage_base + int32_t(k * 8)), "ld arg_xmm");
                            else { emit_mem(0xF2, false, false, 0x0F, 0x10, true, 14, 5, -(stage_base + int32_t(k * 8)), "ld stk_xmm"); emit_mem(0xF2, false, false, 0x0F, 0x11, true, 14, 4, int32_t((si++) * 8), "st out_xmm"); }
                        } else {
                            if (gi < spec.num_arg_gprs) emit_mem(0, true, true, 0x8B, 0, false, spec.arg_gprs[gi++], 5, -(stage_base + int32_t(k * 8)), "ld arg_gpr");
                            else { emit_mem(0, true, true, 0x8B, 0, false, 10, 5, -(stage_base + int32_t(k * 8)), "ld stk_gpr"); emit_mem(0, true, true, 0x89, 0, false, 10, 4, int32_t((si++) * 8), "st out_gpr"); }
                        }
                    }
                    if (ins.op == MachOp::CallSelfI64 || ins.op == MachOp::CallSelfF64) {
                        int32_t rel = -int32_t(code_pos() + 5u);
                        emit_b({0xE8, uint8_t(rel), uint8_t(rel >> 8), uint8_t(rel >> 16), uint8_t(rel >> 24)}, "call self");
                    } else if (ins.op == MachOp::CallBundleEntry) {
                        const uint32_t off = emit_b_bundle({0xE8, 0, 0, 0, 0}, "call", ins.target_label);
                        (void)relocs.push_back({off + 1u, uint8_t(ins.target_label), BundleRelocKind::X64Rel32});
                    } else if (ins.op == MachOp::CallRegI64) {
                        emit_mem(0, true, true, 0x8B, 0, false, 10, 5, -fn_stage_off, "mov r10, fn");
                        emit_b({0x41, 0xFF, 0xD2}, "call r10");
                    } else {
                        int32_t disp = int32_t(ins.const_idx * 8) - int32_t(raw.size() + 6u);
                        emit_b({0xFF, 0x15, uint8_t(disp), uint8_t(disp >> 8), uint8_t(disp >> 16), uint8_t(disp >> 24)}, "call [rip]");
                    }
                    if (ins.dst != kInvalidVReg) { if (ret_flt) sse_rr(0xF2, false, 0x10, 14, 0, "movsd xmm14, xmm0"); else rex_rr(0x89, 0, 10, "mov r10, rax"); }
                    if (dst2 != kInvalidVReg) { if (ret2_flt) sse_rr(0xF2, false, 0x10, 15, 1, "movsd xmm15, xmm1"); else rex_rr(0x89, spec.ret1_gpr, 11, "mov r11, rdx"); }
                    sslot = 0;
                    for (uint8_t r = 0; r < 16; ++r) if ((sv.gpr >> r) & 1u) emit_mem(0, true, true, 0x8B, 0, false, r, 5, -(save_base + (sslot++) * 8), "rest caller_gpr");
                    for (uint8_t r = 0; r < 16; ++r) if ((sv.fpr >> r) & 1u) emit_mem(0xF2, false, false, 0x0F, 0x10, true, r, 5, -(save_base + (sslot++) * 8), "rest caller_xmm");
                    if (ins.dst != kInvalidVReg) { if (ret_flt) st_f(ins.dst, 14); else st_g(ins.dst, 10); }
                    if (dst2 != kInvalidVReg) { if (ret2_flt) st_f(dst2, 15); else st_g(dst2, 11); }
                    break;
                }
                case MachOp::RetI64: { if (ins.lhs != kInvalidVReg) { uint8_t r = ld_g(ins.lhs, 10); if (r != 0) rex_rr(0x89, r, 0, "mov rax"); } emit_epilogue(true); break; }
                case MachOp::RetF64: { if (ins.lhs != kInvalidVReg) { uint8_t r = ld_f(ins.lhs, 14); if (r != 0) sse_rr(0xF2, false, 0x10, 0, r, "movsd xmm0"); } emit_epilogue(true); break; }
                case MachOp::RetPair: {
                    const auto rk = static_cast<RetKind>(ins.aux);
                    if (rk == RetKind::PairF64) {
                        uint8_t f0 = ld_f(ins.lhs, 14), f1 = ld_f(ins.rhs, 15);
                        if (f1 == 0) {
                            if (f0 == 1) { sse_rr(0xF2, false, 0x10, 14, 0, "movsd xmm14,xmm0"); sse_rr(0xF2, false, 0x10, 0, 1, "movsd xmm0,xmm1"); sse_rr(0xF2, false, 0x10, 1, 14, "movsd xmm1,xmm14"); }
                            else { sse_rr(0xF2, false, 0x10, 1, 0, "movsd xmm1,xmm0"); if (f0 != 0) sse_rr(0xF2, false, 0x10, 0, f0, "movsd xmm0"); }
                        } else {
                            if (f0 != 0) sse_rr(0xF2, false, 0x10, 0, f0, "movsd xmm0");
                            if (f1 != 1) sse_rr(0xF2, false, 0x10, 1, f1, "movsd xmm1");
                        }
                    } else if (rk == RetKind::F64Status) {
                        uint8_t rf = ld_f(ins.lhs, 14), rs = ld_g(ins.rhs, 10);
                        if (rf != 0) sse_rr(0xF2, false, 0x10, 0, rf, "movsd xmm0");
                        if (rs != spec.ret1_gpr) rex_rr(0x89, rs, spec.ret1_gpr, "mov rdx");
                    } else {
                        uint8_t r0 = ld_g(ins.lhs, 10), r1 = ld_g(ins.rhs, 11);
                        if (r1 == 0) {
                            if (r0 == spec.ret1_gpr) { rex_rr(0x89, 0, 10, "mov r10, rax"); rex_rr(0x89, spec.ret1_gpr, 0, "mov rax, rdx"); rex_rr(0x89, 10, spec.ret1_gpr, "mov rdx, r10"); }
                            else { rex_rr(0x89, 0, spec.ret1_gpr, "mov rdx, rax"); if (r0 != 0) rex_rr(0x89, r0, 0, "mov rax"); }
                        } else {
                            if (r0 != 0) rex_rr(0x89, r0, 0, "mov rax");
                            if (r1 != spec.ret1_gpr) rex_rr(0x89, r1, spec.ret1_gpr, "mov rdx");
                        }
                    }
                    emit_epilogue(true);
                    break;
                }
            }
        }
        if (blk.fallthrough_lbl != 0xFFFF) emit_jmp(blk.fallthrough_lbl);
    }
    if (arena.oom()) { out.error = "COMPILE_ARENA_OOM"; return; }
    if (!recorded_hot_end) out.hot_code_bytes = code_pos();

    uint8_t* const code_base = raw.data() + cp_bytes;
    const size_t csz = raw.size() - cp_bytes;
    for (const auto& fx : fxs) {
        if (fx.lbl >= loff.size() || loff[fx.lbl] == 0xFFFFFFFFu) { out.error = "UNRESOLVED_LABEL_X86_64"; return; }
        const uint32_t len = (fx.kind == 0) ? 5u : 6u;
        if (size_t(fx.off) + len > csz) { out.error = "COMPILE_ARENA_OOM"; return; }
        int32_t rel = int32_t(loff[fx.lbl]) - int32_t(fx.off + len);
        std::memcpy(code_base + fx.off + (len - 4u), &rel, 4);
        if (inspect_out && fx.di < inspect_out->disasm.size()) [[unlikely]] {
            try {
                inspect_out->disasm[fx.di].hex_bytes = hex_enc(code_base + fx.off, len);
            } catch (...) {
                out.error = "INSPECT_ALLOC_FAILED";
                return;
            }
        }
    }
    out.raw_buffer = raw.span();
    out.bundle_relocs = relocs.span();
}

} // namespace v16::substrate::detail
