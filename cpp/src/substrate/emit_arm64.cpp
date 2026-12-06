// SPDX-License-Identifier: MIT
#include "reg_alloc.hpp"

#include <cstdio>
#include <cstring>

namespace v16::substrate::detail {

namespace {

bool encode_arm64_bitmask64(uint64_t val, uint32_t& out_bits) noexcept {
    if (val == 0 || val == ~0ULL) return false;
    uint32_t ones = 0, rot_left = 0;
    if ((val & 1ULL) == 0) {
        const uint32_t tz = static_cast<uint32_t>(__builtin_ctzll(val));
        const uint64_t sh = val >> tz;
        if ((sh & (sh + 1ULL)) != 0) return false;
        ones = static_cast<uint32_t>(__builtin_popcountll(sh));
        rot_left = tz;
    } else {
        const uint64_t inv = ~val;
        const uint32_t tz = static_cast<uint32_t>(__builtin_ctzll(inv));
        const uint64_t sh = inv >> tz;
        if ((sh & (sh + 1ULL)) != 0) return false;
        const uint32_t zeros = static_cast<uint32_t>(__builtin_popcountll(sh));
        ones = 64u - zeros;
        rot_left = (tz + zeros) & 63u;
    }
    const uint32_t immr = (64u - rot_left) & 63u;
    const uint32_t imms = ones - 1u;
    out_bits = (immr << 16) | (imms << 10);
    return true;
}

} // namespace

void compile_arm64(const MachProgram& prog, const RuntimeArchSpec& spec, const AllocPlan& plan,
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
    auto push_disasm = [&](uint32_t off, const uint8_t b[4], std::string m) noexcept {
        if (!inspect_out) return;
        try {
            inspect_out->disasm.push_back({off, ssa, line, hex_enc(b, 4), std::move(m)});
        } catch (...) {
            out.error = "INSPECT_ALLOC_FAILED";
        }
    };
    auto emit32 = [&](uint32_t w, const char* m) noexcept -> uint32_t {
        const uint32_t off = code_pos();
        const uint8_t b[4] = {uint8_t(w), uint8_t(w >> 8), uint8_t(w >> 16), uint8_t(w >> 24)};
        (void)raw.append(b, 4);
        if (inspect_out) [[unlikely]] push_disasm(off, b, std::string(m));
        return off;
    };
    auto emit32_reg = [&](uint32_t w, const char* pfx, uint8_t r, bool flt) noexcept -> uint32_t {
        const uint32_t off = code_pos();
        const uint8_t b[4] = {uint8_t(w), uint8_t(w >> 8), uint8_t(w >> 16), uint8_t(w >> 24)};
        (void)raw.append(b, 4);
        if (inspect_out) [[unlikely]] {
            const auto rn = flt ? fpr_name(TargetArch::ARM64, r) : gpr_name(TargetArch::ARM64, r);
            char mbuf[48];
            std::snprintf(mbuf, sizeof(mbuf), "%s %.*s", pfx, int(rn.size()), rn.data());
            push_disasm(off, b, std::string(mbuf));
        }
        return off;
    };
    auto emit32_rr = [&](uint32_t w, const char* pfx, uint8_t d, uint8_t s, bool flt) noexcept -> uint32_t {
        const uint32_t off = code_pos();
        const uint8_t b[4] = {uint8_t(w), uint8_t(w >> 8), uint8_t(w >> 16), uint8_t(w >> 24)};
        (void)raw.append(b, 4);
        if (inspect_out) [[unlikely]] {
            const auto dn = flt ? fpr_name(TargetArch::ARM64, d) : gpr_name(TargetArch::ARM64, d);
            const auto sn = flt ? fpr_name(TargetArch::ARM64, s) : gpr_name(TargetArch::ARM64, s);
            char mbuf[48];
            std::snprintf(mbuf, sizeof(mbuf), "%s %.*s, %.*s", pfx, int(dn.size()), dn.data(), int(sn.size()), sn.data());
            push_disasm(off, b, std::string(mbuf));
        }
        return off;
    };
    auto emit32_lbl = [&](uint32_t w, const char* nm, uint16_t lbl) noexcept -> uint32_t {
        const uint32_t off = code_pos();
        const uint8_t b[4] = {uint8_t(w), uint8_t(w >> 8), uint8_t(w >> 16), uint8_t(w >> 24)};
        (void)raw.append(b, 4);
        if (inspect_out) [[unlikely]] {
            char mbuf[48];
            std::snprintf(mbuf, sizeof(mbuf), "%s L%u", nm, unsigned(lbl));
            push_disasm(off, b, std::string(mbuf));
        }
        return off;
    };
    auto emit32_bundle = [&](uint32_t w, const char* pfx, uint16_t tgt) noexcept -> uint32_t {
        const uint32_t off = code_pos();
        const uint8_t b[4] = {uint8_t(w), uint8_t(w >> 8), uint8_t(w >> 16), uint8_t(w >> 24)};
        (void)raw.append(b, 4);
        if (inspect_out) [[unlikely]] {
            char mbuf[48];
            std::snprintf(mbuf, sizeof(mbuf), "%s bundle#%u", pfx, unsigned(tgt));
            push_disasm(off, b, std::string(mbuf));
        }
        return off;
    };

    uint8_t sg[10];
    uint8_t nsg = 0;
    uint8_t sf[8];
    uint8_t nsf = 0;
    for (uint8_t r = 19; r <= 28; ++r) if ((plan.used_callee_gpr >> r) & 1u) sg[nsg++] = r;
    for (uint8_t r = 8; r <= 15; ++r)  if ((plan.used_callee_fpr >> r) & 1u) sf[nsf++] = r;

    const uint32_t out_arg_bytes = ((plan.max_out_stack_args * 8u) + 15u) & ~15u;
    const uint32_t hdr = ((uint32_t(2u + nsg + nsf) * 8u) + 15u) & ~15u;
    const uint32_t scratch_off = hdr + plan.num_spill_slots * 8u;
    const uint32_t stage_off = scratch_off + ((prog.scratch_bytes() + 7u) & ~7u);
    const uint32_t save_off = stage_off + plan.max_stage_slots * 8u;
    const uint32_t body_bytes = (save_off + plan.max_call_save_slots * 8u + 15u) & ~15u;
    const uint32_t fb = out_arg_bytes + body_bytes;

    auto mov_imm = [&](uint8_t d, int64_t val) noexcept {
        uint64_t u = uint64_t(val);
        if (val < 0 && val >= -65536) {
            emit32_reg(0x92800000u | (uint32_t(~u & 0xFFFFu) << 5) | d, "movn", d, false);
            return;
        }
        emit32_reg(0xD2800000u | (uint32_t(u & 0xFFFFu) << 5) | d, "movz", d, false);
        for (uint32_t hw = 1; hw < 4; ++hw)
            if (uint16_t c = uint16_t((u >> (hw * 16)) & 0xFFFFu))
                emit32_reg(0xF2800000u | (hw << 21) | (uint32_t(c) << 5) | d, "movk", d, false);
    };

    auto emit_mem = [&](uint32_t opc_sc, uint32_t opc_unsc, uint8_t sh, uint8_t rt, uint8_t rn, int32_t off, const char* nm) noexcept {
        const int32_t unit = 1 << sh;
        if (off >= 0 && (off % unit == 0) && (off / unit < 4096)) {
            emit32(opc_sc | (uint32_t(off / unit) << 10) | (uint32_t(rn) << 5) | rt, nm);
        } else if (off >= -256 && off <= 255) {
            emit32(opc_unsc | ((uint32_t(off) & 0x1FFu) << 12) | (uint32_t(rn) << 5) | rt, nm);
        } else {
            mov_imm(8, off);
            if (rn == 31u) emit32(0x8B2863E8u, "add x8, sp, x8");
            else           emit32(0x8B080008u | (uint32_t(rn) << 5), "add x8");
            emit32(opc_sc | (8u << 5) | rt, nm);
        }
    };

    auto emit_add_sp = [&](bool sub, uint32_t bytes) noexcept {
        if (bytes <= 4080u) {
            emit32((sub ? 0xD10003FFu : 0x910003FFu) | ((bytes & 0xFFFu) << 10), sub ? "sub sp" : "add sp");
        } else {
            mov_imm(16, bytes);
            emit32(sub ? 0xCB3063FFu : 0x8B3063FFu, sub ? "sub sp, sp, x16" : "add sp, sp, x16");
        }
    };

    if (out_arg_bytes == 0 && fb <= 504u) {
        emit32(0xA9800000u | ((uint32_t(-int32_t(fb / 8)) & 0x7Fu) << 15) | (30u << 10) | (31u << 5) | 29u, "stp x29, x30, [sp, #-fb]!");
        emit32(0x910003FDu, "mov x29, sp");
    } else {
        emit_add_sp(true, fb);
        if (out_arg_bytes <= 504u) {
            emit32(0xA9007BFDu | ((out_arg_bytes / 8u) << 15), "stp x29, x30, [sp, #out]");
        } else {
            mov_imm(16, out_arg_bytes);
            emit32(0x8B3063F0u, "add x16, sp, x16");
            emit32(0xA9007A1Du, "stp x29, x30, [x16]");
        }
        if (out_arg_bytes < 4096u) emit32(0x910003FDu | (out_arg_bytes << 10), "add x29, sp, #out");
        else { mov_imm(16, out_arg_bytes); emit32(0x8B3063FDu, "add x29, sp, x16"); }
    }

    for (uint8_t i = 0; i < nsg; ++i) emit_mem(0xF9000000u, 0xF8000000u, 3, sg[i], 29, int32_t(16 + i * 8), "str callee_x");
    const uint32_t fbase = uint32_t(16u + nsg * 8u);
    for (uint8_t j = 0; j < nsf; ++j) emit_mem(0xFD000000u, 0xFC000000u, 3, sf[j], 29, int32_t(fbase + j * 8), "str callee_d");
    if (!prog.const_pool.empty()) {
        int32_t rel = -int32_t(raw.size());
        emit32(0x10000000u | ((uint32_t(rel) & 3u) << 29) | ((uint32_t(rel >> 2) & 0x7FFFFu) << 5) | 20u, "adr x20, R_CONST");
    }

    auto mov_r = [&](uint8_t d, uint8_t s) noexcept { if (d != s) emit32_rr(0xAA0003E0u | (uint32_t(s) << 16) | d, "mov", d, s, false); };
    auto mov_f = [&](uint8_t d, uint8_t s) noexcept { if (d != s) emit32_rr(0x1E604000u | (uint32_t(s) << 5) | d, "fmov", d, s, true); };
    auto ld_g = [&](uint16_t v, uint8_t sc) noexcept -> uint8_t {
        const auto& vi = plan.vregs[v];
        if (!vi.spilled) return vi.phys_reg;
        emit_mem(0xF9400000u, 0xF8400000u, 3, sc, 29, int32_t(hdr) + vi.spill_offset, "ldr spill_x");
        return sc;
    };
    auto st_g = [&](uint16_t v, uint8_t s) noexcept {
        const auto& vi = plan.vregs[v];
        if (!vi.spilled) { mov_r(vi.phys_reg, s); return; }
        emit_mem(0xF9000000u, 0xF8000000u, 3, s, 29, int32_t(hdr) + vi.spill_offset, "str spill_x");
    };
    auto ld_f = [&](uint16_t v, uint8_t sc) noexcept -> uint8_t {
        const auto& vi = plan.vregs[v];
        if (!vi.spilled) return vi.phys_reg;
        emit_mem(0xFD400000u, 0xFC400000u, 3, sc, 29, int32_t(hdr) + vi.spill_offset, "ldr spill_d");
        return sc;
    };
    auto st_f = [&](uint16_t v, uint8_t s) noexcept {
        const auto& vi = plan.vregs[v];
        if (!vi.spilled) { mov_f(vi.phys_reg, s); return; }
        emit_mem(0xFD000000u, 0xFC000000u, 3, s, 29, int32_t(hdr) + vi.spill_offset, "str spill_d");
    };

    // Incoming parameter staging (registers + incoming stack params for >8 args).
    {
        uint8_t gi = 0, fi = 0, si = 0;
        for (uint8_t p = 0; p < prog.num_params && p < prog.num_vregs; ++p) {
            const bool flt = prog.vreg_is_float[p] != 0;
            const bool in_reg = flt ? (fi < spec.num_arg_fprs) : (gi < spec.num_arg_gprs);
            const uint8_t src = in_reg ? (flt ? spec.arg_fprs[fi++] : spec.arg_gprs[gi++]) : 0xFF;
            const uint8_t st_idx = in_reg ? 0xFF : si++;
            if (plan.vregs[p].live_start > plan.vregs[p].live_end) continue;
            if (in_reg) {
                if (flt) emit_mem(0xFD000000u, 0xFC000000u, 3, src, 29, int32_t(stage_off + p * 8u), "stage param_d");
                else     emit_mem(0xF9000000u, 0xF8000000u, 3, src, 29, int32_t(stage_off + p * 8u), "stage param_x");
            } else {
                const int32_t in_off = int32_t(body_bytes + st_idx * 8u);
                if (flt) { emit_mem(0xFD400000u, 0xFC400000u, 3, 16, 29, in_off, "ld stk_param_d"); emit_mem(0xFD000000u, 0xFC000000u, 3, 16, 29, int32_t(stage_off + p * 8u), "stage param_d"); }
                else     { emit_mem(0xF9400000u, 0xF8400000u, 3, 16, 29, in_off, "ld stk_param_x"); emit_mem(0xF9000000u, 0xF8000000u, 3, 16, 29, int32_t(stage_off + p * 8u), "stage param_x"); }
            }
        }
        for (uint8_t p = 0; p < prog.num_params && p < prog.num_vregs; ++p) {
            if (plan.vregs[p].live_start > plan.vregs[p].live_end) continue;
            uint8_t d = plan.vregs[p].spilled ? 16 : plan.vregs[p].phys_reg;
            if (prog.vreg_is_float[p]) {
                emit_mem(0xFD400000u, 0xFC400000u, 3, d, 29, int32_t(stage_off + p * 8u), "load param_d");
                if (plan.vregs[p].spilled) st_f(p, d);
            } else {
                emit_mem(0xF9400000u, 0xF8400000u, 3, d, 29, int32_t(stage_off + p * 8u), "load param_x");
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

    static constexpr uint8_t kICc[10] = {0x0, 0x1, 0xB, 0xD, 0xC, 0xA, 0x3, 0x9, 0x8, 0x2};
    static constexpr uint8_t kFCc[6]  = {0x0, 0x1, 0x4, 0x9, 0xC, 0xA};
    auto bcond = [&](uint8_t cc, uint16_t lbl, const char* nm) noexcept {
        const uint32_t di = inspect_out ? uint32_t(inspect_out->disasm.size()) : 0u;
        const uint32_t off = emit32_lbl(0x54000000u | cc, nm, lbl);
        (void)fxs.push_back({off, di, lbl, 1});
    };
    auto emit_jmp = [&](uint16_t lbl) noexcept {
        const uint32_t di = inspect_out ? uint32_t(inspect_out->disasm.size()) : 0u;
        const uint32_t off = emit32_lbl(0x14000000u, "b", lbl);
        (void)fxs.push_back({off, di, lbl, 0});
    };
    auto emit_epilogue = [&](bool do_ret) noexcept {
        for (uint8_t j = 0; j < nsf; ++j) emit_mem(0xFD400000u, 0xFC400000u, 3, sf[j], 29, int32_t(fbase + j * 8), "ldr callee_d");
        for (uint8_t i = 0; i < nsg; ++i) emit_mem(0xF9400000u, 0xF8400000u, 3, sg[i], 29, int32_t(16 + i * 8), "ldr callee_x");
        if (out_arg_bytes == 0 && fb <= 504u) {
            emit32(0xA8C00000u | (((fb / 8u) & 0x7Fu) << 15) | (30u << 10) | (31u << 5) | 29u, "ldp x29, x30");
        } else {
            if (out_arg_bytes <= 504u) emit32(0xA9407BFDu | ((out_arg_bytes / 8u) << 15), "ldp x29, x30");
            else { mov_imm(16, out_arg_bytes); emit32(0x8B3063F0u, "add x16, sp, x16"); emit32(0xA9407A1Du, "ldp x29, x30"); }
            emit_add_sp(false, fb);
        }
        if (do_ret) emit32(0xD65F03C0u, "ret");
    };
    auto emit_atomic_addr = [&](uint8_t b, int32_t off) noexcept -> uint8_t {
        if (off == 0) return b;
        if (off > 0 && off < 4096) emit32(0x91000008u | (uint32_t(off) << 10) | (uint32_t(b) << 5), "add x8, b, #imm");
        else if (off < 0 && -off < 4096) emit32(0xD1000008u | (uint32_t(-off) << 10) | (uint32_t(b) << 5), "sub x8, b, #imm");
        else { mov_imm(8, off); emit32(0x8B080008u | (uint32_t(b) << 5), "add x8"); }
        return 8u;
    };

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
                case MachOp::MovImm64: { uint8_t d = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg; mov_imm(d, int64_t(ins.imm64)); if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d); break; }
                case MachOp::LoadConstPool: { uint8_t d = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg; emit_mem(0xF9400000u, 0xF8400000u, 3, d, 20, int32_t(ins.const_idx * 8), "ldr x, [x20]"); if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d); break; }
                case MachOp::LoadConstF64:  { uint8_t d = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg; emit_mem(0xFD400000u, 0xFC400000u, 3, d, 20, int32_t(ins.const_idx * 8), "ldr d, [x20]"); if (plan.vregs[ins.dst].spilled) st_f(ins.dst, d); break; }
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
                case MachOp::LoadI64:  { uint8_t b = ld_g(ins.lhs, 16), d = plan.vregs[ins.dst].spilled ? 17 : plan.vregs[ins.dst].phys_reg; emit_mem(0xF9400000u, 0xF8400000u, 3, d, b, ins.imm32, "ldr x"); if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d); break; }
                case MachOp::LoadU32:  { uint8_t b = ld_g(ins.lhs, 16), d = plan.vregs[ins.dst].spilled ? 17 : plan.vregs[ins.dst].phys_reg; emit_mem(0xB9400000u, 0xB8400000u, 2, d, b, ins.imm32, "ldr w"); if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d); break; }
                case MachOp::LoadS32:  { uint8_t b = ld_g(ins.lhs, 16), d = plan.vregs[ins.dst].spilled ? 17 : plan.vregs[ins.dst].phys_reg; emit_mem(0xB9800000u, 0xB8800000u, 2, d, b, ins.imm32, "ldrsw"); if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d); break; }
                case MachOp::LoadU16:  { uint8_t b = ld_g(ins.lhs, 16), d = plan.vregs[ins.dst].spilled ? 17 : plan.vregs[ins.dst].phys_reg; emit_mem(0x79400000u, 0x78400000u, 1, d, b, ins.imm32, "ldrh"); if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d); break; }
                case MachOp::LoadU8:   { uint8_t b = ld_g(ins.lhs, 16), d = plan.vregs[ins.dst].spilled ? 17 : plan.vregs[ins.dst].phys_reg; emit_mem(0x39400000u, 0x38400000u, 0, d, b, ins.imm32, "ldrb"); if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d); break; }
                case MachOp::StoreI64: { uint8_t b = ld_g(ins.lhs, 16), v = ld_g(ins.rhs, 17); emit_mem(0xF9000000u, 0xF8000000u, 3, v, b, ins.imm32, "str x"); break; }
                case MachOp::StoreI32: { uint8_t b = ld_g(ins.lhs, 16), v = ld_g(ins.rhs, 17); emit_mem(0xB9000000u, 0xB8000000u, 2, v, b, ins.imm32, "str w"); break; }
                case MachOp::StoreU8:  { uint8_t b = ld_g(ins.lhs, 16), v = ld_g(ins.rhs, 17); emit_mem(0x39000000u, 0x38000000u, 0, v, b, ins.imm32, "strb"); break; }
                case MachOp::StoreU8Idx: {
                    uint8_t b = ld_g(ins.lhs, 16), ix = ld_g(ins.rhs, 17), v = 31u;
                    if (ins.fn_vreg != kInvalidVReg) v = ld_g(ins.fn_vreg, 8);
                    else if ((ins.imm32 & 0xFF) != 0) { mov_imm(8, ins.imm32 & 0xFF); v = 8u; }
                    emit32(0x38206800u | (uint32_t(ix) << 16) | (uint32_t(b) << 5) | v, "strb [b, idx]");
                    break;
                }
                case MachOp::LoadF64:  { uint8_t b = ld_g(ins.lhs, 16), d = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg; emit_mem(0xFD400000u, 0xFC400000u, 3, d, b, ins.imm32, "ldr d"); if (plan.vregs[ins.dst].spilled) st_f(ins.dst, d); break; }
                case MachOp::StoreF64: { uint8_t b = ld_g(ins.lhs, 16), v = ld_f(ins.rhs, 16); emit_mem(0xFD000000u, 0xFC000000u, 3, v, b, ins.imm32, "str d"); break; }
                case MachOp::LoadAcquireI64: {
                    uint8_t b = emit_atomic_addr(ld_g(ins.lhs, 16), ins.imm32);
                    uint8_t d = plan.vregs[ins.dst].spilled ? 17 : plan.vregs[ins.dst].phys_reg;
                    emit32(0xC8DFFC00u | (uint32_t(b) << 5) | d, "ldar");
                    if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d);
                    break;
                }
                case MachOp::StoreReleaseI64: {
                    uint8_t b = emit_atomic_addr(ld_g(ins.lhs, 16), ins.imm32);
                    uint8_t v = ld_g(ins.rhs, 17);
                    emit32(0xC89FFC00u | (uint32_t(b) << 5) | v, "stlr");
                    break;
                }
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
                case MachOp::AndImmI64: {
                    uint8_t a = ld_g(ins.lhs, 16), d = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg;
                    const uint64_t mask = uint64_t(int64_t(ins.imm32));
                    uint32_t bits = 0;
                    if (mask == 0) mov_imm(d, 0);
                    else if (mask == ~0ULL) mov_r(d, a);
                    else if (encode_arm64_bitmask64(mask, bits)) emit32(0x92400000u | bits | (uint32_t(a) << 5) | d, "and imm");
                    else { mov_imm(17, int64_t(ins.imm32)); emit32(0x8A110000u | (uint32_t(a) << 5) | d, "and x17"); }
                    if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d);
                    break;
                }
                case MachOp::ShiftImmI64: {
                    uint8_t a = ld_g(ins.lhs, 16), d = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg;
                    const uint32_t sh = uint32_t(ins.imm32) & 63u;
                    if (sh == 0) mov_r(d, a);
                    else if (ins.aux == uint8_t(ShiftKind::Shl)) emit32(0xD3400000u | (((64u - sh) & 63u) << 16) | ((63u - sh) << 10) | (uint32_t(a) << 5) | d, "lsl imm");
                    else if (ins.aux == uint8_t(ShiftKind::ShrU)) emit32(0xD340FC00u | (sh << 16) | (uint32_t(a) << 5) | d, "lsr imm");
                    else emit32(0x9340FC00u | (sh << 16) | (uint32_t(a) << 5) | d, "asr imm");
                    if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d);
                    break;
                }
                case MachOp::AddI64: case MachOp::SubI64: case MachOp::MulI64: case MachOp::AndI64:
                case MachOp::OrI64:  case MachOp::XorI64: case MachOp::ShlI64: case MachOp::ShrU64: case MachOp::SarI64: {
                    uint8_t a = ld_g(ins.lhs, 16), b = ld_g(ins.rhs, 17), d = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg;
                    uint32_t opc = ins.op == MachOp::AddI64 ? 0x8B000000u : (ins.op == MachOp::SubI64 ? 0xCB000000u : (ins.op == MachOp::MulI64 ? 0x9B007C00u :
                                  (ins.op == MachOp::AndI64 ? 0x8A000000u : (ins.op == MachOp::OrI64 ? 0xAA000000u : (ins.op == MachOp::XorI64 ? 0xCA000000u :
                                  (ins.op == MachOp::ShlI64 ? 0x9AC02000u : (ins.op == MachOp::ShrU64 ? 0x9AC02400u : 0x9AC02800u)))))));
                    emit32_reg(opc | (uint32_t(b) << 16) | (uint32_t(a) << 5) | d, "alu", d, false);
                    if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d);
                    break;
                }
                case MachOp::NegI64: { uint8_t a = ld_g(ins.lhs, 16), d = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg; emit32_reg(0xCB0003E0u | (uint32_t(a) << 16) | d, "neg", d, false); if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d); break; }
                case MachOp::SelectI64: {
                    uint8_t rc = ld_g(ins.fn_vreg, 16); emit32(0xF100001Fu | (uint32_t(rc) << 5), "cmp cond, #0");
                    uint8_t a = ld_g(ins.lhs, 16), b = ld_g(ins.rhs, 17), d = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg;
                    emit32_reg(0x9A801000u | (uint32_t(b) << 16) | (uint32_t(a) << 5) | d, "csel", d, false);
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
                    emit32_reg(0x9B007C00u | (uint32_t(b) << 16) | (uint32_t(a) << 5) | d, "mul", d, false);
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
                    uint8_t fa = ld_f(ins.lhs, 16), fb_r = ld_f(ins.rhs, 17), fd = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg;
                    uint32_t opc = ins.op == MachOp::AddF64 ? 0x1E602800u : (ins.op == MachOp::SubF64 ? 0x1E603800u : (ins.op == MachOp::MulF64 ? 0x1E600800u : 0x1E601800u));
                    emit32_reg(opc | (uint32_t(fb_r) << 16) | (uint32_t(fa) << 5) | fd, "fop", fd, true);
                    if (plan.vregs[ins.dst].spilled) st_f(ins.dst, fd);
                    break;
                }
                case MachOp::NegF64: case MachOp::SqrtF64: case MachOp::AbsF64: {
                    uint8_t fa = ld_f(ins.lhs, 16), fd = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg;
                    uint32_t opc = ins.op == MachOp::SqrtF64 ? 0x1E61C000u : (ins.op == MachOp::AbsF64 ? 0x1E60C000u : 0x1E614000u);
                    emit32_reg(opc | (uint32_t(fa) << 5) | fd, "funary", fd, true);
                    if (plan.vregs[ins.dst].spilled) st_f(ins.dst, fd);
                    break;
                }
                case MachOp::SelectF64: {
                    uint8_t rc = ld_g(ins.fn_vreg, 16); emit32(0xF100001Fu | (uint32_t(rc) << 5), "cmp cond, #0");
                    uint8_t fa = ld_f(ins.lhs, 16), fb_r = ld_f(ins.rhs, 17), fd = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg;
                    emit32_reg(0x1E601C00u | (uint32_t(fb_r) << 16) | (uint32_t(fa) << 5) | fd, "fcsel", fd, true);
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
                    uint8_t fa = ld_f(ins.lhs, 16), fb_r = ld_f(ins.rhs, 17), d = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg;
                    emit32(0x1E602000u | (uint32_t(fb_r) << 16) | (uint32_t(fa) << 5), "fcmp");
                    emit32(0x9A9F07E0u | (uint32_t(kFCc[uint8_t(ins.cond)] ^ 1u) << 12) | d, "cset");
                    if (plan.vregs[ins.dst].spilled) st_g(ins.dst, d);
                    break;
                }
                case MachOp::Jump: emit_jmp(ins.target_label); break;
                case MachOp::BranchZero: case MachOp::BranchNonZero: {
                    uint8_t r = ld_g(ins.lhs, 16); bool nz = (ins.op == MachOp::BranchNonZero);
                    const uint32_t di = inspect_out ? uint32_t(inspect_out->disasm.size()) : 0u;
                    const uint32_t off = emit32((nz ? 0xB5000000u : 0xB4000000u) | r, nz ? "cbnz" : "cbz");
                    (void)fxs.push_back({off, di, ins.target_label, 1});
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
                    uint8_t fa = ld_f(ins.lhs, 16), fb_r = ld_f(ins.rhs, 17);
                    emit32(0x1E602000u | (uint32_t(fb_r) << 16) | (uint32_t(fa) << 5), "fcmp");
                    bcond(kFCc[uint8_t(ins.cond)], ins.target_label, "b.fcc");
                    break;
                }
                case MachOp::TailJumpBundleEntry: {
                    const auto args = prog.call_args_of(ins);
                    for (size_t k = 0; k < args.size(); ++k) {
                        if (prog.vreg_is_float[args[k]]) emit_mem(0xFD000000u, 0xFC000000u, 3, ld_f(args[k], 16), 29, int32_t(stage_off + k * 8u), "stage tail_d");
                        else                             emit_mem(0xF9000000u, 0xF8000000u, 3, ld_g(args[k], 16), 29, int32_t(stage_off + k * 8u), "stage tail_x");
                    }
                    uint8_t gi = 0, fi = 0;
                    for (size_t k = 0; k < args.size(); ++k) {
                        if (prog.vreg_is_float[args[k]]) emit_mem(0xFD400000u, 0xFC400000u, 3, spec.arg_fprs[fi++], 29, int32_t(stage_off + k * 8u), "ld tail_d");
                        else                             emit_mem(0xF9400000u, 0xF8400000u, 3, spec.arg_gprs[gi++], 29, int32_t(stage_off + k * 8u), "ld tail_x");
                    }
                    emit_epilogue(false);
                    const uint32_t off = emit32_bundle(0x14000000u, "b", ins.target_label);
                    (void)relocs.push_back({off, uint8_t(ins.target_label), BundleRelocKind::Arm64Branch26});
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
                    const uint32_t fn_stage_off = stage_off + uint32_t(args.size()) * 8u;
                    if (ins.op == MachOp::CallRegI64)
                        emit_mem(0xF9000000u, 0xF8000000u, 3, ld_g(ins.fn_vreg, 16), 29, int32_t(fn_stage_off), "stage fn");
                    for (size_t k = 0; k < args.size(); ++k) {
                        if (prog.vreg_is_float[args[k]]) emit_mem(0xFD000000u, 0xFC000000u, 3, ld_f(args[k], 16), 29, int32_t(stage_off + k * 8u), "stage arg_d");
                        else                             emit_mem(0xF9000000u, 0xF8000000u, 3, ld_g(args[k], 16), 29, int32_t(stage_off + k * 8u), "stage arg_x");
                    }
                    uint32_t sslot = 0;
                    for (uint8_t r = 0; r < 31; ++r) if ((sv.gpr >> r) & 1u) emit_mem(0xF9000000u, 0xF8000000u, 3, r, 29, int32_t(save_off + (sslot++) * 8u), "save caller_x");
                    for (uint8_t r = 0; r < 32; ++r) if ((sv.fpr >> r) & 1u) emit_mem(0xFD000000u, 0xFC000000u, 3, r, 29, int32_t(save_off + (sslot++) * 8u), "save caller_d");
                    uint8_t gi = 0, fi = 0, si = 0;
                    for (size_t k = 0; k < args.size(); ++k) {
                        if (prog.vreg_is_float[args[k]]) {
                            if (fi < spec.num_arg_fprs) emit_mem(0xFD400000u, 0xFC400000u, 3, spec.arg_fprs[fi++], 29, int32_t(stage_off + k * 8u), "ld arg_d");
                            else { emit_mem(0xFD400000u, 0xFC400000u, 3, 16, 29, int32_t(stage_off + k * 8u), "ld stk_d"); emit_mem(0xFD000000u, 0xFC000000u, 3, 16, 31, int32_t((si++) * 8u), "st out_d"); }
                        } else {
                            if (gi < spec.num_arg_gprs) emit_mem(0xF9400000u, 0xF8400000u, 3, spec.arg_gprs[gi++], 29, int32_t(stage_off + k * 8u), "ld arg_x");
                            else { emit_mem(0xF9400000u, 0xF8400000u, 3, 16, 29, int32_t(stage_off + k * 8u), "ld stk_x"); emit_mem(0xF9000000u, 0xF8000000u, 3, 16, 31, int32_t((si++) * 8u), "st out_x"); }
                        }
                    }
                    if (ins.op == MachOp::CallSelfI64 || ins.op == MachOp::CallSelfF64) {
                        int32_t dw = -int32_t(code_pos() / 4u);
                        emit32(0x94000000u | (uint32_t(dw) & 0x03FFFFFFu), "bl self");
                    } else if (ins.op == MachOp::CallBundleEntry) {
                        const uint32_t off = emit32_bundle(0x94000000u, "bl", ins.target_label);
                        (void)relocs.push_back({off, uint8_t(ins.target_label), BundleRelocKind::Arm64Branch26});
                    } else if (ins.op == MachOp::CallRegI64) {
                        emit_mem(0xF9400000u, 0xF8400000u, 3, 16, 29, int32_t(fn_stage_off), "ldr x16, fn");
                        emit32(0xD63F0200u, "blr x16");
                    } else {
                        emit_mem(0xF9400000u, 0xF8400000u, 3, 16, 20, int32_t(ins.const_idx * 8), "ldr x16, [x20]");
                        emit32(0xD63F0200u, "blr x16");
                    }
                    if (ins.dst != kInvalidVReg) { if (ret_flt) mov_f(16, 0); else mov_r(16, 0); }
                    if (dst2 != kInvalidVReg) { if (ret2_flt) mov_f(17, 1); else mov_r(17, spec.ret1_gpr); }
                    sslot = 0;
                    for (uint8_t r = 0; r < 31; ++r) if ((sv.gpr >> r) & 1u) emit_mem(0xF9400000u, 0xF8400000u, 3, r, 29, int32_t(save_off + (sslot++) * 8u), "rest caller_x");
                    for (uint8_t r = 0; r < 32; ++r) if ((sv.fpr >> r) & 1u) emit_mem(0xFD400000u, 0xFC400000u, 3, r, 29, int32_t(save_off + (sslot++) * 8u), "rest caller_d");
                    if (ins.dst != kInvalidVReg) { if (ret_flt) st_f(ins.dst, 16); else st_g(ins.dst, 16); }
                    if (dst2 != kInvalidVReg) { if (ret2_flt) st_f(dst2, 17); else st_g(dst2, 17); }
                    break;
                }
                case MachOp::RetI64: { if (ins.lhs != kInvalidVReg) mov_r(0, ld_g(ins.lhs, 16)); emit_epilogue(true); break; }
                case MachOp::RetF64: { if (ins.lhs != kInvalidVReg) mov_f(0, ld_f(ins.lhs, 16)); emit_epilogue(true); break; }
                case MachOp::RetPair: {
                    const auto rk = static_cast<RetKind>(ins.aux);
                    if (rk == RetKind::PairF64) {
                        uint8_t f0 = ld_f(ins.lhs, 16), f1 = ld_f(ins.rhs, 17);
                        if (f1 == 0) {
                            if (f0 == 1) { mov_f(16, 0); mov_f(0, 1); mov_f(1, 16); }
                            else { mov_f(1, 0); mov_f(0, f0); }
                        } else {
                            mov_f(0, f0); mov_f(1, f1);
                        }
                    } else if (rk == RetKind::F64Status) {
                        mov_f(0, ld_f(ins.lhs, 16));
                        mov_r(spec.ret1_gpr, ld_g(ins.rhs, 16));
                    } else {
                        uint8_t r0 = ld_g(ins.lhs, 16), r1 = ld_g(ins.rhs, 17);
                        if (r1 == 0) {
                            if (r0 == spec.ret1_gpr) { mov_r(16, 0); mov_r(0, spec.ret1_gpr); mov_r(spec.ret1_gpr, 16); }
                            else { mov_r(spec.ret1_gpr, 0); mov_r(0, r0); }
                        } else {
                            mov_r(0, r0); mov_r(spec.ret1_gpr, r1);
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
        if (fx.lbl >= loff.size() || loff[fx.lbl] == 0xFFFFFFFFu) { out.error = "UNRESOLVED_LABEL_ARM64"; return; }
        if (size_t(fx.off) + 4u > csz) { out.error = "COMPILE_ARENA_OOM"; return; }
        int32_t dw = (int32_t(loff[fx.lbl]) - int32_t(fx.off)) / 4;
        uint32_t w = 0; std::memcpy(&w, code_base + fx.off, 4);
        w |= (fx.kind == 0) ? (uint32_t(dw) & 0x03FFFFFFu) : ((uint32_t(dw) & 0x7FFFFu) << 5);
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
    out.raw_buffer = raw.span();
    out.bundle_relocs = relocs.span();
}

} // namespace v16::substrate::detail
