// SPDX-License-Identifier: MIT
#include "reg_alloc.hpp"

#include <cstdio>
#include <cstring>

namespace v16::substrate::detail {

size_t X64Emitter::encode_vex_hdr(uint8_t* buf, bool l256, uint8_t pp, uint8_t mm, bool w,
                                  uint8_t r, uint8_t vvvv, uint8_t b, uint8_t x) noexcept {
    const uint8_t r_inv = uint8_t((~(r >> 3) & 1u) << 7);
    const uint8_t x_inv = uint8_t((~(x >> 3) & 1u) << 6);
    const uint8_t b_inv = uint8_t((~(b >> 3) & 1u) << 5);
    const uint8_t v_inv = uint8_t((~vvvv & 0xFu) << 3);
    const uint8_t l_bit = l256 ? 4u : 0u;
    if (mm == 1u && !w && x_inv != 0u && b_inv != 0u) {
        buf[0] = 0xC5u;
        buf[1] = uint8_t(r_inv | v_inv | l_bit | (pp & 3u));
        return 2u;
    }
    buf[0] = 0xC4u;
    buf[1] = uint8_t(r_inv | x_inv | b_inv | (mm & 0x1Fu));
    buf[2] = uint8_t((w ? 0x80u : 0u) | v_inv | l_bit | (pp & 3u));
    return 3u;
}

void X64Emitter::push_disasm(uint32_t off, const uint8_t* p, size_t n, std::string m) noexcept {
    if (!inspect_out) return;
    try {
        inspect_out->disasm.push_back({off, ssa, line, hex_enc(p, n), std::move(m)});
    } catch (...) {
        out.error = "INSPECT_ALLOC_FAILED";
    }
}

uint32_t X64Emitter::emit_v(const uint8_t* p, size_t n, const char* m) noexcept {
    const uint32_t off = code_pos();
    (void)raw.append(p, n);
    if (inspect_out) [[unlikely]] push_disasm(off, p, n, std::string(m));
    return off;
}

uint32_t X64Emitter::emit_b(std::initializer_list<uint8_t> bs, const char* m) noexcept {
    return emit_v(bs.begin(), bs.size(), m);
}

uint32_t X64Emitter::emit_b_lbl(std::initializer_list<uint8_t> bs, const char* nm, uint16_t lbl) noexcept {
    const uint32_t off = code_pos();
    (void)raw.append(bs.begin(), bs.size());
    if (inspect_out) [[unlikely]] {
        char mbuf[48];
        std::snprintf(mbuf, sizeof(mbuf), "%s L%u", nm, unsigned(lbl));
        push_disasm(off, bs.begin(), bs.size(), std::string(mbuf));
    }
    return off;
}

uint32_t X64Emitter::emit_b_bundle(std::initializer_list<uint8_t> bs, const char* pfx, uint16_t tgt) noexcept {
    const uint32_t off = code_pos();
    (void)raw.append(bs.begin(), bs.size());
    if (inspect_out) [[unlikely]] {
        char mbuf[48];
        std::snprintf(mbuf, sizeof(mbuf), "%s bundle#%u", pfx, unsigned(tgt));
        push_disasm(off, bs.begin(), bs.size(), std::string(mbuf));
    }
    return off;
}

void X64Emitter::rex_rr(uint8_t op, uint8_t rf, uint8_t rmf, const char* m) noexcept {
    emit_b({rex(true, rf, rmf), op, uint8_t(0xC0u | ((rf & 7u) << 3) | (rmf & 7u))}, m);
}

void X64Emitter::sse_rr(uint8_t pfx, bool w, uint8_t op, uint8_t rf, uint8_t rmf, const char* m) noexcept {
    const uint8_t rx = rex(w, rf, rmf);
    if (pfx) {
        if (rx != 0x40u) emit_b({pfx, rx, 0x0Fu, op, uint8_t(0xC0u | ((rf & 7u) << 3) | (rmf & 7u))}, m);
        else             emit_b({pfx, 0x0Fu, op, uint8_t(0xC0u | ((rf & 7u) << 3) | (rmf & 7u))}, m);
    } else {
        if (rx != 0x40u) emit_b({rx, 0x0Fu, op, uint8_t(0xC0u | ((rf & 7u) << 3) | (rmf & 7u))}, m);
        else             emit_b({0x0Fu, op, uint8_t(0xC0u | ((rf & 7u) << 3) | (rmf & 7u))}, m);
    }
}

void X64Emitter::sse_rri(uint8_t pfx, bool w, uint8_t op, uint8_t rf, uint8_t rmf, uint8_t imm8,
                         const char* m) noexcept {
    const uint8_t rx = rex(w, rf, rmf);
    const uint8_t mr = uint8_t(0xC0u | ((rf & 7u) << 3) | (rmf & 7u));
    if (pfx) {
        if (rx != 0x40u) emit_b({pfx, rx, 0x0Fu, op, mr, imm8}, m);
        else             emit_b({pfx, 0x0Fu, op, mr, imm8}, m);
    } else {
        if (rx != 0x40u) emit_b({rx, 0x0Fu, op, mr, imm8}, m);
        else             emit_b({0x0Fu, op, mr, imm8}, m);
    }
}

void X64Emitter::vex_rr(bool l256, uint8_t pp, uint8_t mm, bool w, uint8_t op, uint8_t r, uint8_t vvvv,
                        uint8_t rm, const char* m) noexcept {
    uint8_t buf[8];
    size_t n = encode_vex_hdr(buf, l256, pp, mm, w, r, vvvv, rm, 0);
    buf[n++] = op;
    buf[n++] = uint8_t(0xC0u | ((r & 7u) << 3) | (rm & 7u));
    emit_v(buf, n, m);
}

void X64Emitter::vex_rri(bool l256, uint8_t pp, uint8_t mm, bool w, uint8_t op, uint8_t r, uint8_t vvvv,
                         uint8_t rm, uint8_t imm8, const char* m) noexcept {
    uint8_t buf[8];
    size_t n = encode_vex_hdr(buf, l256, pp, mm, w, r, vvvv, rm, 0);
    buf[n++] = op;
    buf[n++] = uint8_t(0xC0u | ((r & 7u) << 3) | (rm & 7u));
    buf[n++] = imm8;
    emit_v(buf, n, m);
}

void X64Emitter::emit_mem(uint8_t pfx, bool w, bool force_rex, uint8_t op1, uint8_t op2, bool two_op,
                          uint8_t rf, uint8_t base, int32_t disp, const char* m) noexcept {
    uint8_t buf[16];
    size_t n = 0;
    if (pfx) buf[n++] = pfx;
    const uint8_t rx = rex(w, rf, base);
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
        std::memcpy(buf + n, &disp, 4);
        n += 4;
    }
    emit_v(buf, n, m);
}

void X64Emitter::vex_mem(bool l256, uint8_t pp, uint8_t mm, bool w, uint8_t op, uint8_t rf, uint8_t vvvv,
                         uint8_t base, int32_t disp, const char* m) noexcept {
    uint8_t buf[16];
    size_t n = encode_vex_hdr(buf, l256, pp, mm, w, rf, vvvv, base, 0);
    buf[n++] = op;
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
        std::memcpy(buf + n, &disp, 4);
        n += 4;
    }
    emit_v(buf, n, m);
}

void X64Emitter::emit_mov_imm64(uint8_t d, int32_t imm64, bool preserve_flags) noexcept {
    if (imm64 == 0 && !preserve_flags) {
        if (d >= 8) emit_b({0x45, 0x31, uint8_t(0xC0u | ((d & 7u) << 3) | (d & 7u))}, "xor r32,r32");
        else        emit_b({0x31, uint8_t(0xC0u | (d << 3) | d)}, "xor r32,r32");
    } else if (imm64 >= 0) {
        const uint32_t u = uint32_t(imm64);
        if (d >= 8) emit_b({0x41, uint8_t(0xB8u + (d & 7u)), uint8_t(u), uint8_t(u >> 8), uint8_t(u >> 16), uint8_t(u >> 24)}, "mov r32, imm");
        else        emit_b({uint8_t(0xB8u + d), uint8_t(u), uint8_t(u >> 8), uint8_t(u >> 16), uint8_t(u >> 24)}, "mov r32, imm");
    } else {
        const uint32_t u = uint32_t(imm64);
        emit_b({rex(true, 0, d), 0xC7, uint8_t(0xC0u | (d & 7u)), uint8_t(u), uint8_t(u >> 8), uint8_t(u >> 16), uint8_t(u >> 24)}, "mov r64, imm32");
    }
}

void X64Emitter::emit_load_const_pool(uint8_t d, uint16_t const_idx) noexcept {
    const int32_t disp = int32_t(const_idx * 8u) - int32_t(raw.size() + 7u);
    emit_b({rex(true, d, 0), 0x8B, uint8_t(0x05u | ((d & 7u) << 3)),
            uint8_t(disp), uint8_t(disp >> 8), uint8_t(disp >> 16), uint8_t(disp >> 24)}, "mov [rip]");
}

void X64Emitter::emit_load_const_f64(uint8_t d, uint16_t const_idx) noexcept {
    if (use_vex) {
        // Constant 8-byte 2-byte VEX-128 `vmovsd xmm, [rip + disp32]` (vvvv = 0 -> ~vvvv = 0xF).
        const int32_t disp = int32_t(const_idx * 8u) - int32_t(raw.size() + 8u);
        const uint8_t vex1 = uint8_t(((~(d >> 3) & 1u) << 7) | 0x7Bu);
        emit_b({0xC5u, vex1, 0x10u, uint8_t(0x05u | ((d & 7u) << 3)),
                uint8_t(disp), uint8_t(disp >> 8), uint8_t(disp >> 16), uint8_t(disp >> 24)}, "vmovsd [rip]");
        return;
    }
    const bool hi = (d >= 8);
    const uint32_t ilen = hi ? 9u : 8u;
    const int32_t disp = int32_t(const_idx * 8u) - int32_t(raw.size() + ilen);
    if (hi) emit_b({0xF2, 0x44, 0x0F, 0x10, uint8_t(0x05u | ((d & 7u) << 3)), uint8_t(disp), uint8_t(disp >> 8), uint8_t(disp >> 16), uint8_t(disp >> 24)}, "movsd [rip]");
    else    emit_b({0xF2, 0x0F, 0x10, uint8_t(0x05u | ((d & 7u) << 3)), uint8_t(disp), uint8_t(disp >> 8), uint8_t(disp >> 16), uint8_t(disp >> 24)}, "movsd [rip]");
}

void X64Emitter::emit_slot_addr(uint8_t d, int32_t sym_off) noexcept {
    if (MachProgram::is_aligned32_slot_off(sym_off)) {
        const int32_t off32 = prog.resolve_aligned32_slot_offset(sym_off);
        emit_mem(0, true, true, 0x8D, 0, false, d, 4, int32_t(vec_base) + off32, "lea slot32_addr");
    } else {
        emit_mem(0, true, true, 0x8D, 0, false, d, 5, -scratch_low + prog.resolve_slot_offset(sym_off), "lea slot_addr");
    }
}

void X64Emitter::mov_f(uint8_t d, uint8_t s) noexcept {
    if (d == s) return;
    if (use_vex) {
        // VEX-128 `vmovapd xmm_d, xmm_s` (`vvvv = 0`, zero false dep, zero-extends upper 128b).
        vex_rr(false, 1u, 1u, false, 0x28u, d, 0u, s, "vmovapd");
    } else {
        sse_rr(0xF2, false, 0x10, d, s, "movsd");
    }
}

void X64Emitter::load_f_mem(uint8_t d, uint8_t base, int32_t disp, const char* m) noexcept {
    if (use_vex) vex_mem(false, 3u, 1u, false, 0x10u, d, 0u, base, disp, m);
    else         emit_mem(0xF2, false, false, 0x0F, 0x10, true, d, base, disp, m);
}

void X64Emitter::store_f_mem(uint8_t v, uint8_t base, int32_t disp, const char* m) noexcept {
    if (use_vex) vex_mem(false, 3u, 1u, false, 0x11u, v, 0u, base, disp, m);
    else         emit_mem(0xF2, false, false, 0x0F, 0x11, true, v, base, disp, m);
}

void X64Emitter::mov_v(uint8_t d, uint8_t s) noexcept {
    if (d == s) return;
    if (opts.simd_mode == SimdMode::Avx2_256) {
        vex_rr(true, 1u, 1u, false, 0x28u, d, 0u, s, "vmovapd ymm");
    } else {
        sse_rr(0, false, 0x28u, d, s, "movaps xmm");
    }
}

void X64Emitter::load_v_aligned(uint8_t d, uint8_t base, int32_t disp, const char* m) noexcept {
    if (opts.simd_mode == SimdMode::Avx2_256) {
        vex_mem(true, 0u, 1u, false, 0x28u, d, 0u, base, disp, m);
    } else {
        emit_mem(0, false, false, 0x0F, 0x28u, true, d, base, disp, m);
    }
}

void X64Emitter::store_v_aligned(uint8_t v, uint8_t base, int32_t disp, const char* m) noexcept {
    if (opts.simd_mode == SimdMode::Avx2_256) {
        vex_mem(true, 0u, 1u, false, 0x29u, v, 0u, base, disp, m);
    } else {
        emit_mem(0, false, false, 0x0F, 0x29u, true, v, base, disp, m);
    }
}

void X64Emitter::emit_remat_g(uint16_t v, uint8_t d, bool preserve_flags) noexcept {
    const auto& def = prog.insts[plan.remat_def[v]];
    if (def.op == MachOp::MovImm64) emit_mov_imm64(d, def.imm64, preserve_flags);
    else if (def.op == MachOp::LoadConstPool) emit_load_const_pool(d, def.const_idx);
    else if (def.op == MachOp::StackSlotAddr) emit_slot_addr(d, def.imm32);
}

void X64Emitter::emit_remat_f(uint16_t v, uint8_t d) noexcept {
    const auto& def = prog.insts[plan.remat_def[v]];
    if (def.op == MachOp::LoadConstF64) emit_load_const_f64(d, def.const_idx);
}

void X64Emitter::emit_remat_v(uint16_t v, uint8_t d) noexcept {
    const auto& def = prog.insts[plan.remat_def[v]];
    if (def.op == MachOp::VecSplat && def.lhs == kInvalidVReg) {
        if (opts.simd_mode == SimdMode::Avx2_256) vex_rr(true, 1u, 1u, false, 0x57u, d, d, d, "vxorpd zero remat");
        else                                      sse_rr(0x66u, false, 0xEFu, d, d, "pxor zero remat");
    }
}

uint8_t X64Emitter::ld_g(uint16_t v, uint8_t sc, bool preserve_flags) noexcept {
    const auto& vi = plan.vregs[v];
    if (!vi.spilled) return vi.phys_reg;
    if (plan.is_remat(v)) { emit_remat_g(v, sc, preserve_flags); return sc; }
    emit_mem(0, true, true, 0x8B, 0, false, sc, 5, -(spill_base + vi.spill_offset), "ld spill gpr");
    return sc;
}

void X64Emitter::st_g(uint16_t v, uint8_t s) noexcept {
    const auto& vi = plan.vregs[v];
    if (!vi.spilled) { if (vi.phys_reg != s) rex_rr(0x89, s, vi.phys_reg, "mov"); return; }
    if (plan.is_remat(v)) return;
    emit_mem(0, true, true, 0x89, 0, false, s, 5, -(spill_base + vi.spill_offset), "st spill gpr");
}

uint8_t X64Emitter::ld_f(uint16_t v, uint8_t sc) noexcept {
    const auto& vi = plan.vregs[v];
    if (!vi.spilled) return vi.phys_reg;
    if (plan.is_remat(v)) { emit_remat_f(v, sc); return sc; }
    load_f_mem(sc, 5, -(spill_base + vi.spill_offset), "ld spill fpr");
    return sc;
}

void X64Emitter::st_f(uint16_t v, uint8_t s) noexcept {
    const auto& vi = plan.vregs[v];
    if (!vi.spilled) { mov_f(vi.phys_reg, s); return; }
    if (plan.is_remat(v)) return;
    store_f_mem(s, 5, -(spill_base + vi.spill_offset), "st spill fpr");
}

uint8_t X64Emitter::ld_v(uint16_t v, uint8_t sc) noexcept {
    const auto& vi = plan.vregs[v];
    if (!vi.spilled) return vi.phys_reg;
    if (plan.is_remat(v)) { emit_remat_v(v, sc); return sc; }
    load_v_aligned(sc, 4, int32_t(vec_spill_base) + vi.spill_offset, "ld spill vec");
    return sc;
}

void X64Emitter::st_v(uint16_t v, uint8_t s) noexcept {
    const auto& vi = plan.vregs[v];
    if (!vi.spilled) { mov_v(vi.phys_reg, s); return; }
    if (plan.is_remat(v)) return;
    store_v_aligned(s, 4, int32_t(vec_spill_base) + vi.spill_offset, "st spill vec");
}

void X64Emitter::jcc32(uint8_t cc2, uint16_t lbl, const char* nm) noexcept {
    const uint32_t di = inspect_out ? uint32_t(inspect_out->disasm.size()) : 0u;
    const uint32_t off = emit_b_lbl({0x0F, cc2, 0, 0, 0, 0}, nm, lbl);
    (void)fxs.push_back({off, di, lbl, 1});
}

void compile_x86_64(const MachProgram& prog, const RuntimeArchSpec& spec, const AllocPlan& plan,
                    CompileOptions opts, CompiledArtifact& out,
                    InspectArtifact* inspect_out) noexcept {
    CompileArena& arena = prog.arena();
    const uint32_t cp_bytes = uint32_t(prog.const_pool.size() * sizeof(uint64_t));
    out.const_pool_bytes = cp_bytes;
    out.entry_offset = cp_bytes;

    ArenaVec<uint8_t> raw(arena);
    ArenaVec<Fixup> fxs(arena);
    ArenaVec<uint32_t> loff(arena);
    ArenaVec<BundleReloc> relocs(arena);
    const size_t est_bytes = size_t(cp_bytes) + prog.insts.size() * 8u + 96u;
    if (!raw.reserve(est_bytes) || !raw.resize_uninit(cp_bytes) ||
        !loff.resize(prog.num_labels, 0xFFFFFFFFu)) {
        out.error = "COMPILE_ARENA_OOM";
        return;
    }
    for (size_t i = 0; i < prog.const_pool.size(); ++i) {
        std::memcpy(raw.data() + i * 8u, &prog.const_pool[i].raw_bits, 8u);
    }

    uint8_t sg[5];
    uint8_t nsg = 0;
    for (uint8_t r : {uint8_t(3), uint8_t(12), uint8_t(13), uint8_t(14), uint8_t(15)}) {
        if ((plan.used_callee_gpr >> r) & 1u) sg[nsg++] = r;
    }

    // Dual-anchor stack frame:
    //   [rbp - rbp_zone .. rbp)              -> callee GPRs, 8B spills, 8/16B FrameSlots, 8B call saves
    //   [align pad 0 or 16 B]                -> absorbed by `and rsp, -32` when `need_align32`
    //   [rsp + vec_base .. rsp + rsp_zone)   -> 32B FrameSlots, vb-byte Vec spills, vb-byte Vec call saves
    //   [rsp + 0 .. rsp + out_arg_bytes)     -> outgoing stack args (`[rsp + si*8]`, zero collision!)
    const uint32_t vb = simd_vec_bytes(opts.simd_mode);
    const uint32_t eff_vb = (vb > 0u) ? vb : 16u;
    const int32_t spill_base = int32_t(nsg * 8u + 8u);
    const int32_t scratch_aligned = int32_t((prog.scratch_bytes() + 7u) & ~7u);
    const int32_t scratch_low = spill_base + int32_t(plan.num_spill_slots * 8u) + scratch_aligned;
    const int32_t save_base = scratch_low + 8;
    const uint32_t rbp_zone = (uint32_t(save_base + int32_t(plan.max_call_save_slots) * 8) + 15u) & ~15u;

    const uint32_t out_arg_bytes = ((plan.max_out_stack_args * 8u) + 15u) & ~15u;
    const uint32_t vec_bytes_total = prog.vec_scratch_bytes() +
                                     plan.num_vec_spill_slots * eff_vb +
                                     plan.max_vec_call_save_slots * eff_vb;
    const bool need_align32 = ((opts.simd_mode == SimdMode::Avx2_256) && (vec_bytes_total > 0u)) ||
                              (prog.vec_scratch_bytes() > 0u);
    const uint32_t vec_align = need_align32 ? 32u : 16u;
    const uint32_t vec_base = (out_arg_bytes + vec_align - 1u) & ~(vec_align - 1u);
    const uint32_t vec_spill_base = vec_base + prog.vec_scratch_bytes();
    const uint32_t vec_save_base = vec_spill_base + plan.num_vec_spill_slots * eff_vb;
    const uint32_t rsp_zone = (vec_bytes_total > 0u) ? (vec_base + vec_bytes_total) : out_arg_bytes;
    const uint32_t fb = (rbp_zone + rsp_zone + 15u) & ~15u;

    // Under `Avx2_256`, ALL bundle entries emit VEX-128 scalar FP to eliminate AVX/SSE transition stalls!
    const bool use_vex = (opts.simd_mode == SimdMode::Avx2_256);

    X64Emitter e{prog, spec, plan, opts, out, inspect_out, raw, fxs, use_vex,
                 cp_bytes, spill_base, scratch_low, save_base, vec_base, vec_spill_base, vec_save_base, 0, 0};

    auto emit_alu_imm = [&](uint8_t ext, uint8_t reg, int32_t imm, const char* m) noexcept {
        if (imm >= -128 && imm <= 127) {
            e.emit_b({X64Emitter::rex(true, 0, reg), 0x83, uint8_t(ext | (reg & 7u)), uint8_t(int8_t(imm))}, m);
        } else {
            const uint32_t u = uint32_t(imm);
            e.emit_b({X64Emitter::rex(true, 0, reg), 0x81, uint8_t(ext | (reg & 7u)),
                      uint8_t(u), uint8_t(u >> 8), uint8_t(u >> 16), uint8_t(u >> 24)}, m);
        }
    };
    auto emit_sib_store_u8 = [&](uint8_t base, uint8_t idx, uint8_t val_r, bool use_imm, uint8_t imm8) noexcept {
        if ((idx & 7u) == 4u) {
            if ((base & 7u) != 4u) { uint8_t t = base; base = idx; idx = t; }
            else { e.rex_rr(0x89, idx, 11, "mov r11, idx"); idx = 11; }
        }
        uint8_t buf[12];
        size_t n = 0;
        const uint8_t rf = use_imm ? 0u : val_r;
        const uint8_t rx = X64Emitter::rex(false, rf, base, idx);
        if (rx != 0x40u || (!use_imm && val_r >= 4u)) buf[n++] = rx;
        buf[n++] = use_imm ? 0xC6u : 0x88u;
        const bool need_disp0 = ((base & 7u) == 5u);
        buf[n++] = uint8_t((need_disp0 ? 0x44u : 0x04u) | ((rf & 7u) << 3));
        buf[n++] = uint8_t(((idx & 7u) << 3) | (base & 7u));
        if (need_disp0) buf[n++] = 0x00u;
        if (use_imm) buf[n++] = imm8;
        e.emit_v(buf, n, use_imm ? "mov [b+i], imm8" : "mov [b+i], r8");
    };
    auto emit_ucomisd = [&](uint8_t rf, uint8_t rmf, const char* m) noexcept {
        if (use_vex) e.vex_rr(false, 1u, 1u, false, 0x2Eu, rf, 0u, rmf, m);
        else         e.sse_rr(0x66u, false, 0x2Eu, rf, rmf, m);
    };

    e.emit_b({0x55}, "push rbp");
    e.emit_b({0x48, 0x89, 0xE5}, "mov rbp, rsp");
    if (fb > 0) emit_alu_imm(0xE8u, 4, int32_t(fb), "sub rsp, fb");
    if (need_align32) e.emit_b({0x48, 0x83, 0xE4, 0xE0}, "and rsp, -32");
    for (uint8_t i = 0; i < nsg; ++i) {
        e.emit_mem(0, true, true, 0x89, 0, false, sg[i], 5, -int32_t((i + 1u) * 8u), "save callee");
    }

    auto emit_gpr_pmove = [&](const MoveLoc& dst, const MoveLoc& src) noexcept {
        auto base_off = [&](const MoveLoc& m, uint8_t& base, int32_t& off) noexcept {
            if (m.tag == 2u) { base = 4u; off = m.offset; }
            else if (m.tag == 1u) { base = 5u; off = 16 + m.offset; }
            else { base = 5u; off = -(spill_base + m.offset); }
        };
        if (dst.kind == MoveLoc::Kind::Reg) {
            if (src.kind == MoveLoc::Kind::Reg) {
                if (dst.reg != src.reg) e.rex_rr(0x89, src.reg, dst.reg, "mov pmove");
            } else if (src.kind == MoveLoc::Kind::Remat) {
                e.emit_remat_g(uint16_t(src.offset), dst.reg);
            } else {
                uint8_t base = 5u; int32_t off = 0;
                base_off(src, base, off);
                e.emit_mem(0, true, true, 0x8B, 0, false, dst.reg, base, off, "ld pmove_gpr");
            }
        } else {
            uint8_t sreg = 10u;
            if (src.kind == MoveLoc::Kind::Reg) {
                sreg = src.reg;
            } else if (src.kind == MoveLoc::Kind::Remat) {
                e.emit_remat_g(uint16_t(src.offset), 10u);
            } else {
                uint8_t sb = 5u; int32_t soff = 0;
                base_off(src, sb, soff);
                e.emit_mem(0, true, true, 0x8B, 0, false, 10u, sb, soff, "ld pmove_gpr");
            }
            uint8_t db = 5u; int32_t doff = 0;
            base_off(dst, db, doff);
            e.emit_mem(0, true, true, 0x89, 0, false, sreg, db, doff, "st pmove_gpr");
        }
    };
    auto emit_fpr_pmove = [&](const MoveLoc& dst, const MoveLoc& src) noexcept {
        auto base_off = [&](const MoveLoc& m, uint8_t& base, int32_t& off) noexcept {
            if (m.tag == 2u) { base = 4u; off = m.offset; }
            else if (m.tag == 1u) { base = 5u; off = 16 + m.offset; }
            else { base = 5u; off = -(spill_base + m.offset); }
        };
        if (dst.kind == MoveLoc::Kind::Reg) {
            if (src.kind == MoveLoc::Kind::Reg) {
                e.mov_f(dst.reg, src.reg);
            } else if (src.kind == MoveLoc::Kind::Remat) {
                e.emit_remat_f(uint16_t(src.offset), dst.reg);
            } else {
                uint8_t base = 5u; int32_t off = 0;
                base_off(src, base, off);
                e.load_f_mem(dst.reg, base, off, "ld pmove_xmm");
            }
        } else {
            uint8_t sreg = 14u;
            if (src.kind == MoveLoc::Kind::Reg) {
                sreg = src.reg;
            } else if (src.kind == MoveLoc::Kind::Remat) {
                e.emit_remat_f(uint16_t(src.offset), 14u);
            } else {
                uint8_t sb = 5u; int32_t soff = 0;
                base_off(src, sb, soff);
                e.load_f_mem(14u, sb, soff, "ld pmove_xmm");
            }
            uint8_t db = 5u; int32_t doff = 0;
            base_off(dst, db, doff);
            e.store_f_mem(sreg, db, doff, "st pmove_xmm");
        }
    };

    // Incoming parameter transfer via QBE ParallelMoveResolver (zero stack staging!).
    {
        ParallelMove gm[kMaxCallArgs]{};
        ParallelMove fm[kMaxCallArgs]{};
        size_t ng = 0, nf = 0;
        uint8_t gi = 0, fi = 0, si = 0;
        for (uint8_t p = 0; p < prog.num_params && p < prog.num_vregs; ++p) {
            const bool flt = prog.vreg_bank(p) == VRegBank::Fpr64;
            const bool in_reg = flt ? (fi < spec.num_arg_fprs) : (gi < spec.num_arg_gprs);
            const uint8_t src_r = in_reg ? (flt ? spec.arg_fprs[fi++] : spec.arg_gprs[gi++]) : 0xFF;
            const uint8_t st_idx = in_reg ? 0xFF : si++;
            if (plan.vregs[p].live_start > plan.vregs[p].live_end) continue;
            const MoveLoc src = in_reg ? MoveLoc{MoveLoc::Kind::Reg, src_r, 0, 0}
                                       : MoveLoc{MoveLoc::Kind::Mem, 0, int32_t(st_idx * 8u), 1};
            const MoveLoc dst = plan.vregs[p].spilled
                ? MoveLoc{MoveLoc::Kind::Mem, 0, plan.vregs[p].spill_offset, 0}
                : MoveLoc{MoveLoc::Kind::Reg, plan.vregs[p].phys_reg, 0, 0};
            if (flt) fm[nf++] = {dst, src};
            else     gm[ng++] = {dst, src};
        }
        resolve_parallel_moves(std::span<ParallelMove>(gm, ng), 10u, emit_gpr_pmove);
        resolve_parallel_moves(std::span<ParallelMove>(fm, nf), 14u, emit_fpr_pmove);
    }

    auto emit_jmp = [&](uint16_t lbl) noexcept {
        const uint32_t di = inspect_out ? uint32_t(inspect_out->disasm.size()) : 0u;
        const uint32_t off = e.emit_b_lbl({0xE9, 0, 0, 0, 0}, "jmp", lbl);
        (void)fxs.push_back({off, di, lbl, 0});
    };
    auto emit_epilogue = [&](bool do_ret) noexcept {
        for (uint8_t i = 0; i < nsg; ++i) {
            e.emit_mem(0, true, true, 0x8B, 0, false, sg[i], 5, -int32_t((i + 1u) * 8u), "rest callee");
        }
        if (plan.uses_ymm256) e.emit_b({0xC5u, 0xF8u, 0x77u}, "vzeroupper");
        if (do_ret) e.emit_b({0x48, 0x89, 0xEC, 0x5D, 0xC3}, "leave; ret");
        else        e.emit_b({0x48, 0x89, 0xEC, 0x5D}, "leave");
    };
    auto vreg_move_src = [&](uint16_t v) noexcept -> MoveLoc {
        if (plan.is_remat(v)) return MoveLoc{MoveLoc::Kind::Remat, 0, int32_t(v), 0};
        if (plan.vregs[v].spilled) return MoveLoc{MoveLoc::Kind::Mem, 0, plan.vregs[v].spill_offset, 0};
        return MoveLoc{MoveLoc::Kind::Reg, plan.vregs[v].phys_reg, 0, 0};
    };

    static constexpr uint8_t X64_JCC[10]   = {0x84, 0x85, 0x8C, 0x8E, 0x8F, 0x8D, 0x82, 0x86, 0x87, 0x83};
    static constexpr uint8_t X64_SETCC[10] = {0x94, 0x95, 0x9C, 0x9E, 0x9F, 0x9D, 0x92, 0x96, 0x97, 0x93};

    bool recorded_hot_end = false;
    for (const auto& blk : plan.layout) {
        if (blk.is_cold && !recorded_hot_end) {
            out.hot_code_bytes = e.code_pos();
            recorded_hot_end = true;
        }
        for (uint32_t idx = blk.start; idx < blk.end; ++idx) {
            if (arena.oom()) { out.error = "COMPILE_ARENA_OOM"; return; }
            const auto& ins = prog.insts[idx];
            e.ssa = ins.ssa_id; e.line = ins.py_line;
            if ((K_MACH_OP_TABLE[static_cast<uint8_t>(ins.op)].flags & mach_op_flags::SIMD_OP) != 0u) {
                emit_vec_x86_64(e, ins);
                continue;
            }
            switch (ins.op) {
                case MachOp::Label: if (ins.target_label < loff.size()) loff[ins.target_label] = e.code_pos(); break;
                case MachOp::MovImm64: {
                    if (plan.is_remat(ins.dst)) break;
                    const uint8_t d = plan.vregs[ins.dst].spilled ? 10 : plan.vregs[ins.dst].phys_reg;
                    e.emit_mov_imm64(d, ins.imm64);
                    if (plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d);
                    break;
                }
                case MachOp::LoadConstPool: {
                    if (plan.is_remat(ins.dst)) break;
                    const uint8_t d = plan.vregs[ins.dst].spilled ? 10 : plan.vregs[ins.dst].phys_reg;
                    e.emit_load_const_pool(d, ins.const_idx);
                    if (plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d);
                    break;
                }
                case MachOp::LoadConstF64: {
                    if (plan.is_remat(ins.dst)) break;
                    const uint8_t d = plan.vregs[ins.dst].spilled ? 14 : plan.vregs[ins.dst].phys_reg;
                    e.emit_load_const_f64(d, ins.const_idx);
                    if (plan.vregs[ins.dst].spilled) e.st_f(ins.dst, d);
                    break;
                }
                case MachOp::MovReg: e.st_g(ins.dst, e.ld_g(ins.lhs, 10)); break;
                case MachOp::MovF64: e.st_f(ins.dst, e.ld_f(ins.lhs, 14)); break;
                case MachOp::StackSlotAddr: {
                    if (plan.is_remat(ins.dst)) break;
                    const uint8_t d = plan.vregs[ins.dst].spilled ? 10 : plan.vregs[ins.dst].phys_reg;
                    e.emit_slot_addr(d, ins.imm32);
                    if (plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d);
                    break;
                }
                case MachOp::LoadI64:        { uint8_t b = e.ld_g(ins.lhs, 10), d = plan.vregs[ins.dst].spilled ? 11 : plan.vregs[ins.dst].phys_reg; e.emit_mem(0, true, true, 0x8B, 0, false, d, b, ins.imm32, "mov r64,[m]"); if (plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d); break; }
                case MachOp::LoadAcquireI64: { uint8_t b = e.ld_g(ins.lhs, 10), d = plan.vregs[ins.dst].spilled ? 11 : plan.vregs[ins.dst].phys_reg; e.emit_mem(0, true, true, 0x8B, 0, false, d, b, ins.imm32, "mov.acq r64,[m]"); if (plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d); break; }
                case MachOp::LoadU32:        { uint8_t b = e.ld_g(ins.lhs, 10), d = plan.vregs[ins.dst].spilled ? 11 : plan.vregs[ins.dst].phys_reg; e.emit_mem(0, false, false, 0x8B, 0, false, d, b, ins.imm32, "mov r32,[m]"); if (plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d); break; }
                case MachOp::LoadS32:        { uint8_t b = e.ld_g(ins.lhs, 10), d = plan.vregs[ins.dst].spilled ? 11 : plan.vregs[ins.dst].phys_reg; e.emit_mem(0, true, true, 0x63, 0, false, d, b, ins.imm32, "movsxd"); if (plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d); break; }
                case MachOp::LoadU16:        { uint8_t b = e.ld_g(ins.lhs, 10), d = plan.vregs[ins.dst].spilled ? 11 : plan.vregs[ins.dst].phys_reg; e.emit_mem(0, true, true, 0x0F, 0xB7, true, d, b, ins.imm32, "movzx u16"); if (plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d); break; }
                case MachOp::LoadU8:         { uint8_t b = e.ld_g(ins.lhs, 10), d = plan.vregs[ins.dst].spilled ? 11 : plan.vregs[ins.dst].phys_reg; e.emit_mem(0, true, true, 0x0F, 0xB6, true, d, b, ins.imm32, "movzx u8"); if (plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d); break; }
                case MachOp::StoreI64:        { uint8_t b = e.ld_g(ins.lhs, 10), v = e.ld_g(ins.rhs, 11); e.emit_mem(0, true, true, 0x89, 0, false, v, b, ins.imm32, "mov [m],r64"); break; }
                case MachOp::StoreReleaseI64: { uint8_t b = e.ld_g(ins.lhs, 10), v = e.ld_g(ins.rhs, 11); e.emit_mem(0, true, true, 0x89, 0, false, v, b, ins.imm32, "mov.rel [m],r64"); break; }
                case MachOp::StoreI32:        { uint8_t b = e.ld_g(ins.lhs, 10), v = e.ld_g(ins.rhs, 11); e.emit_mem(0, false, false, 0x89, 0, false, v, b, ins.imm32, "mov [m],r32"); break; }
                case MachOp::StoreU8:         { uint8_t b = e.ld_g(ins.lhs, 10), v = e.ld_g(ins.rhs, 11); e.emit_mem(0, false, true, 0x88, 0, false, v, b, ins.imm32, "mov [m],r8"); break; }
                case MachOp::StoreU8Idx: {
                    const uint8_t b = e.ld_g(ins.lhs, 10), ix = e.ld_g(ins.rhs, 11);
                    if (ins.fn_vreg != kInvalidVReg) {
                        uint8_t v = plan.vregs[ins.fn_vreg].spilled ? 0xFF : plan.vregs[ins.fn_vreg].phys_reg;
                        if (v == 0xFF) {
                            if (b != 10) e.rex_rr(0x89, b, 10, "mov r10, b");
                            e.rex_rr(0x01, ix, 10, "add r10, idx");
                            v = e.ld_g(ins.fn_vreg, 11);
                            e.emit_mem(0, false, true, 0x88, 0, false, v, 10, 0, "mov [r10], r8");
                        } else {
                            emit_sib_store_u8(b, ix, v, false, 0);
                        }
                    } else {
                        emit_sib_store_u8(b, ix, 0, true, uint8_t(ins.imm32 & 0xFF));
                    }
                    break;
                }
                case MachOp::LoadF64:  { uint8_t b = e.ld_g(ins.lhs, 10), d = plan.vregs[ins.dst].spilled ? 14 : plan.vregs[ins.dst].phys_reg; e.load_f_mem(d, b, ins.imm32, use_vex ? "vmovsd xmm,[m]" : "movsd xmm,[m]"); if (plan.vregs[ins.dst].spilled) e.st_f(ins.dst, d); break; }
                case MachOp::StoreF64: { uint8_t b = e.ld_g(ins.lhs, 10), v = e.ld_f(ins.rhs, 14); e.store_f_mem(v, b, ins.imm32, use_vex ? "vmovsd [m],xmm" : "movsd [m],xmm"); break; }
                case MachOp::AddImmI64: case MachOp::SubImmI64: case MachOp::AndImmI64: {
                    const uint8_t a = e.ld_g(ins.lhs, 10), d = plan.vregs[ins.dst].spilled ? 10 : plan.vregs[ins.dst].phys_reg;
                    if (d != a) e.rex_rr(0x89, a, d, "mov");
                    const uint8_t ext = (ins.op == MachOp::SubImmI64) ? 0xE8u : (ins.op == MachOp::AndImmI64 ? 0xE0u : 0xC0u);
                    emit_alu_imm(ext, d, ins.imm32, ins.op == MachOp::AndImmI64 ? "and imm" : "alu imm");
                    if (plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d);
                    break;
                }
                case MachOp::ShiftImmI64: {
                    const uint8_t a = e.ld_g(ins.lhs, 10), d = plan.vregs[ins.dst].spilled ? 10 : plan.vregs[ins.dst].phys_reg;
                    if (d != a) e.rex_rr(0x89, a, d, "mov");
                    const uint8_t sh = uint8_t(ins.imm32 & 63);
                    if (sh != 0) {
                        const uint8_t ext = (ins.aux == uint8_t(ShiftKind::Shl)) ? 0xE0u : (ins.aux == uint8_t(ShiftKind::ShrU) ? 0xE8u : 0xF8u);
                        e.emit_b({X64Emitter::rex(true, 0, d), 0xC1, uint8_t(ext | (d & 7u)), sh}, "shift imm");
                    }
                    if (plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d);
                    break;
                }
                case MachOp::AddI64: case MachOp::SubI64: case MachOp::AndI64: case MachOp::OrI64: case MachOp::XorI64:
                case MachOp::AddI64Ovf: case MachOp::SubI64Ovf: {
                    const uint8_t a = e.ld_g(ins.lhs, 10);
                    uint8_t b = e.ld_g(ins.rhs, 11);
                    const uint8_t d = plan.vregs[ins.dst].spilled ? 10 : plan.vregs[ins.dst].phys_reg;
                    if (d != a) { if (d == b) { e.rex_rr(0x89, b, 11, "mov r11"); b = 11; } e.rex_rr(0x89, a, d, "mov"); }
                    const uint8_t op = (ins.op == MachOp::SubI64 || ins.op == MachOp::SubI64Ovf) ? 0x29 : (ins.op == MachOp::AndI64 ? 0x21 : (ins.op == MachOp::OrI64 ? 0x09 : (ins.op == MachOp::XorI64 ? 0x31 : 0x01)));
                    e.rex_rr(op, b, d, "alu64");
                    if (plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d);
                    if (ins.op == MachOp::AddI64Ovf || ins.op == MachOp::SubI64Ovf) e.jcc32(0x80, ins.target_label, "jo");
                    break;
                }
                case MachOp::MulI64: case MachOp::MulI64Ovf: {
                    const uint8_t a = e.ld_g(ins.lhs, 10);
                    uint8_t b = e.ld_g(ins.rhs, 11);
                    const uint8_t d = plan.vregs[ins.dst].spilled ? 10 : plan.vregs[ins.dst].phys_reg;
                    if (d != a) { if (d == b) { e.rex_rr(0x89, b, 11, "mov r11"); b = 11; } e.rex_rr(0x89, a, d, "mov"); }
                    e.sse_rr(0, true, 0xAF, d, b, "imul");
                    if (plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d);
                    if (ins.op == MachOp::MulI64Ovf) e.jcc32(0x80, ins.target_label, "jo");
                    break;
                }
                case MachOp::ShlI64: case MachOp::ShrU64: case MachOp::SarI64: {
                    if (ins.op == MachOp::ShrU64 && idx + 1 < blk.end) {
                        const auto& nxt = prog.insts[idx + 1];
                        if (nxt.op == MachOp::AndImmI64 && nxt.lhs == ins.dst && nxt.imm32 == 1 &&
                            plan.vregs[ins.dst].live_start == idx && plan.vregs[ins.dst].live_end == idx + 1) {
                            const uint8_t r_bits = e.ld_g(ins.lhs, 10), r_idx = e.ld_g(ins.rhs, 11);
                            e.sse_rr(0, true, 0xA3, r_idx, r_bits, "bt");
                            if (idx + 2 < blk.end &&
                                (prog.insts[idx + 2].op == MachOp::BranchNonZero || prog.insts[idx + 2].op == MachOp::BranchZero) &&
                                prog.insts[idx + 2].lhs == nxt.dst &&
                                plan.vregs[nxt.dst].live_start == idx + 1 && plan.vregs[nxt.dst].live_end == idx + 2) {
                                const auto& br = prog.insts[idx + 2];
                                e.jcc32(br.op == MachOp::BranchNonZero ? 0x82 : 0x83, br.target_label,
                                        br.op == MachOp::BranchNonZero ? "jc" : "jnc");
                                idx += 2;
                                break;
                            }
                            const uint8_t d = plan.vregs[nxt.dst].spilled ? 10 : plan.vregs[nxt.dst].phys_reg;
                            e.emit_b({0x41, 0x0F, 0x92, 0xC2}, "setc r10b");
                            e.sse_rr(0, true, 0xB6, d, 10, "movzx r64, r10b");
                            if (plan.vregs[nxt.dst].spilled) e.st_g(nxt.dst, d);
                            idx += 1;
                            break;
                        }
                    }
                    uint8_t a = e.ld_g(ins.lhs, 10);
                    const uint8_t b = e.ld_g(ins.rhs, 11), d = plan.vregs[ins.dst].spilled ? 10 : plan.vregs[ins.dst].phys_reg;
                    if (a == 1) { e.rex_rr(0x89, 1, 10, "mov r10, rcx"); a = 10; }
                    if (b != 1) e.rex_rr(0x89, b, 1, "mov rcx");
                    if (d != a) e.rex_rr(0x89, a, d, "mov");
                    const uint8_t ext = (ins.op == MachOp::ShlI64) ? 0xE0u : (ins.op == MachOp::ShrU64 ? 0xE8u : 0xF8u);
                    e.emit_b({X64Emitter::rex(true, 0, d), 0xD3, uint8_t(ext | (d & 7u))},
                             ins.op == MachOp::ShlI64 ? "shl cl" : (ins.op == MachOp::ShrU64 ? "shr cl" : "sar cl"));
                    if (plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d);
                    break;
                }
                case MachOp::NegI64: {
                    const uint8_t a = e.ld_g(ins.lhs, 10), d = plan.vregs[ins.dst].spilled ? 10 : plan.vregs[ins.dst].phys_reg;
                    if (d != a) e.rex_rr(0x89, a, d, "mov");
                    e.emit_b({X64Emitter::rex(true, 0, d), 0xF7, uint8_t(0xD8u | (d & 7u))}, "neg");
                    if (plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d);
                    break;
                }
                case MachOp::SelectI64: {
                    const uint8_t rc = e.ld_g(ins.fn_vreg, 10);
                    e.rex_rr(0x85, rc, rc, "test cond");
                    uint8_t a = e.ld_g(ins.lhs, 10, /*preserve_flags=*/true);
                    const uint8_t b = e.ld_g(ins.rhs, 11, /*preserve_flags=*/true);
                    const uint8_t d = plan.vregs[ins.dst].spilled ? 11 : plan.vregs[ins.dst].phys_reg;
                    if (d != b) { if (d == a) { e.rex_rr(0x89, a, 10, "mov r10"); a = 10; } e.rex_rr(0x89, b, d, "mov"); }
                    e.sse_rr(0, true, 0x45, d, a, "cmovnz");
                    if (plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d);
                    break;
                }
                case MachOp::CvtI64ToF64: {
                    const uint8_t a = e.ld_g(ins.lhs, 10), d = plan.vregs[ins.dst].spilled ? 14 : plan.vregs[ins.dst].phys_reg;
                    if (use_vex) {
                        e.vex_rr(false, 1u, 1u, false, 0x57u, d, d, d, "vxorpd");
                        e.vex_rr(false, 3u, 1u, true, 0x2Au, d, d, a, "vcvtsi2sd");
                    } else {
                        e.sse_rr(0xF2, true, 0x2A, d, a, "cvtsi2sd");
                    }
                    if (plan.vregs[ins.dst].spilled) e.st_f(ins.dst, d);
                    break;
                }
                case MachOp::CvtF64ToI64: {
                    const uint8_t a = e.ld_f(ins.lhs, 14), d = plan.vregs[ins.dst].spilled ? 10 : plan.vregs[ins.dst].phys_reg;
                    if (use_vex) e.vex_rr(false, 3u, 1u, true, 0x2Cu, d, 0u, a, "vcvttsd2si");
                    else         e.sse_rr(0xF2, true, 0x2C, d, a, "cvttsd2si");
                    if (plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d);
                    break;
                }
                case MachOp::BitcastF64ToI64: {
                    const uint8_t a = e.ld_f(ins.lhs, 14), d = plan.vregs[ins.dst].spilled ? 10 : plan.vregs[ins.dst].phys_reg;
                    if (use_vex) e.vex_rr(false, 1u, 1u, true, 0x7Eu, a, 0u, d, "vmovq r64, xmm");
                    else         e.sse_rr(0x66, true, 0x7E, a, d, "movq r64, xmm");
                    if (plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d);
                    break;
                }
                case MachOp::BitcastI64ToF64: {
                    const uint8_t a = e.ld_g(ins.lhs, 10), d = plan.vregs[ins.dst].spilled ? 14 : plan.vregs[ins.dst].phys_reg;
                    if (use_vex) e.vex_rr(false, 1u, 1u, true, 0x6Eu, d, 0u, a, "vmovq xmm, r64");
                    else         e.sse_rr(0x66, true, 0x6E, d, a, "movq xmm, r64");
                    if (plan.vregs[ins.dst].spilled) e.st_f(ins.dst, d);
                    break;
                }
                case MachOp::AddF64: case MachOp::SubF64: case MachOp::MulF64: case MachOp::DivF64: {
                    const uint8_t fa = e.ld_f(ins.lhs, 14);
                    uint8_t fb_r = e.ld_f(ins.rhs, 15);
                    const uint8_t fd = plan.vregs[ins.dst].spilled ? 14 : plan.vregs[ins.dst].phys_reg;
                    const uint8_t op = ins.op == MachOp::AddF64 ? 0x58 : (ins.op == MachOp::SubF64 ? 0x5C : (ins.op == MachOp::MulF64 ? 0x59 : 0x5E));
                    if (use_vex) {
                        e.vex_rr(false, 3u, 1u, false, op, fd, fa, fb_r, "vfop_sd");
                    } else {
                        if (fd != fa) { if (fd == fb_r) { e.sse_rr(0xF2, false, 0x10, 15, fb_r, "movsd xmm15"); fb_r = 15; } e.sse_rr(0xF2, false, 0x10, fd, fa, "movsd"); }
                        e.sse_rr(0xF2, false, op, fd, fb_r, "fop_sd");
                    }
                    if (plan.vregs[ins.dst].spilled) e.st_f(ins.dst, fd);
                    break;
                }
                case MachOp::SqrtF64: {
                    const uint8_t fa = e.ld_f(ins.lhs, 14), fd = plan.vregs[ins.dst].spilled ? 14 : plan.vregs[ins.dst].phys_reg;
                    if (use_vex) e.vex_rr(false, 3u, 1u, false, 0x51u, fd, fa, fa, "vsqrtsd");
                    else         e.sse_rr(0xF2, false, 0x51, fd, fa, "sqrtsd");
                    if (plan.vregs[ins.dst].spilled) e.st_f(ins.dst, fd);
                    break;
                }
                case MachOp::NegF64: case MachOp::AbsF64: {
                    const uint8_t fa = e.ld_f(ins.lhs, 14), fd = plan.vregs[ins.dst].spilled ? 14 : plan.vregs[ins.dst].phys_reg;
                    if (use_vex) e.vex_rr(false, 1u, 1u, true, 0x7Eu, fa, 0u, 10u, "vmovq r10, xmm");
                    else         e.sse_rr(0x66, true, 0x7E, fa, 10, "movq r10, xmm");
                    e.emit_b({0x49, 0x0F, 0xBA, uint8_t(ins.op == MachOp::NegF64 ? 0xFAu : 0xF2u), 0x3F},
                             ins.op == MachOp::NegF64 ? "btc r10,63" : "btr r10,63");
                    if (use_vex) e.vex_rr(false, 1u, 1u, true, 0x6Eu, fd, 0u, 10u, "vmovq xmm, r10");
                    else         e.sse_rr(0x66, true, 0x6E, fd, 10, "movq xmm, r10");
                    if (plan.vregs[ins.dst].spilled) e.st_f(ins.dst, fd);
                    break;
                }
                case MachOp::SelectF64: {
                    const uint8_t fa = e.ld_f(ins.lhs, 14), fb_r = e.ld_f(ins.rhs, 15);
                    if (fa != 14) e.mov_f(14, fa);
                    if (fb_r != 15) e.mov_f(15, fb_r);
                    const uint8_t rc = e.ld_g(ins.fn_vreg, 10);
                    e.rex_rr(0x85, rc, rc, "test cond");
                    const uint32_t jnz_di = inspect_out ? uint32_t(inspect_out->disasm.size()) : 0u;
                    const uint32_t jnz_off = e.emit_b({0x75, 0x00}, "jnz +skip");
                    e.mov_f(14, 15);
                    const uint8_t rel8 = static_cast<uint8_t>(e.code_pos() - (jnz_off + 2u));
                    if (size_t(cp_bytes) + size_t(jnz_off) + 2u <= raw.size()) {
                        raw[size_t(cp_bytes) + size_t(jnz_off) + 1u] = rel8;
                        if (inspect_out && jnz_di < inspect_out->disasm.size()) [[unlikely]] {
                            try {
                                inspect_out->disasm[jnz_di].hex_bytes = hex_enc(raw.data() + cp_bytes + jnz_off, 2);
                            } catch (...) {
                                out.error = "INSPECT_ALLOC_FAILED";
                                return;
                            }
                        }
                    }
                    e.st_f(ins.dst, 14);
                    break;
                }
                case MachOp::CmpI64: {
                    const uint8_t a = e.ld_g(ins.lhs, 10), b = e.ld_g(ins.rhs, 11), d = plan.vregs[ins.dst].spilled ? 10 : plan.vregs[ins.dst].phys_reg;
                    e.rex_rr(0x39, b, a, "cmp");
                    e.emit_b({0x41, 0x0F, X64_SETCC[uint8_t(ins.cond)], 0xC2}, "setcc r10b");
                    e.sse_rr(0, true, 0xB6, d, 10, "movzx r64, r10b");
                    if (plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d);
                    break;
                }
                case MachOp::CmpF64: {
                    const uint8_t fa = e.ld_f(ins.lhs, 14), fb_r = e.ld_f(ins.rhs, 15), d = plan.vregs[ins.dst].spilled ? 10 : plan.vregs[ins.dst].phys_reg;
                    if (ins.cond == CondCode::Lt || ins.cond == CondCode::Le) {
                        emit_ucomisd(fb_r, fa, "ucomisd b, a");
                        e.emit_b({0x41, 0x0F, uint8_t(ins.cond == CondCode::Lt ? 0x97u : 0x93u), 0xC2}, "seta/ae r10b");
                    } else if (ins.cond == CondCode::Gt || ins.cond == CondCode::Ge) {
                        emit_ucomisd(fa, fb_r, "ucomisd a, b");
                        e.emit_b({0x41, 0x0F, uint8_t(ins.cond == CondCode::Gt ? 0x97u : 0x93u), 0xC2}, "seta/ae r10b");
                    } else if (ins.cond == CondCode::Eq) {
                        emit_ucomisd(fa, fb_r, "ucomisd a, b");
                        e.emit_b({0x41, 0x0F, 0x94, 0xC2, 0x41, 0x0F, 0x9B, 0xC3, 0x45, 0x20, 0xDA}, "sete&setnp");
                    } else {
                        emit_ucomisd(fa, fb_r, "ucomisd a, b");
                        e.emit_b({0x41, 0x0F, 0x95, 0xC2, 0x41, 0x0F, 0x9A, 0xC3, 0x45, 0x08, 0xDA}, "setne|setp");
                    }
                    e.sse_rr(0, true, 0xB6, d, 10, "movzx r64, r10b");
                    if (plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d);
                    break;
                }
                case MachOp::Jump: emit_jmp(ins.target_label); break;
                case MachOp::BranchZero: case MachOp::BranchNonZero: {
                    const uint8_t r = e.ld_g(ins.lhs, 10); e.rex_rr(0x85, r, r, "test");
                    e.jcc32(ins.op == MachOp::BranchNonZero ? 0x85 : 0x84, ins.target_label, ins.op == MachOp::BranchNonZero ? "jnz" : "jz");
                    break;
                }
                case MachOp::BranchCmpI64: {
                    const uint8_t a = e.ld_g(ins.lhs, 10), b = e.ld_g(ins.rhs, 11); e.rex_rr(0x39, b, a, "cmp");
                    e.jcc32(X64_JCC[uint8_t(ins.cond)], ins.target_label, "jcc");
                    break;
                }
                case MachOp::BranchCmpImmI64: {
                    const uint8_t a = e.ld_g(ins.lhs, 10);
                    emit_alu_imm(0xF8u, a, ins.imm32, "cmp imm");
                    e.jcc32(X64_JCC[uint8_t(ins.cond)], ins.target_label, "jcc");
                    break;
                }
                case MachOp::BranchCmpF64: {
                    const uint8_t fa = e.ld_f(ins.lhs, 14), fb_r = e.ld_f(ins.rhs, 15);
                    if (ins.cond == CondCode::Lt || ins.cond == CondCode::Le) {
                        emit_ucomisd(fb_r, fa, "ucomisd b, a");
                        e.jcc32(ins.cond == CondCode::Lt ? 0x87 : 0x83, ins.target_label, "ja/ae");
                    } else if (ins.cond == CondCode::Gt || ins.cond == CondCode::Ge) {
                        emit_ucomisd(fa, fb_r, "ucomisd a, b");
                        e.jcc32(ins.cond == CondCode::Gt ? 0x87 : 0x83, ins.target_label, "ja/ae");
                    } else if (ins.cond == CondCode::Eq) {
                        emit_ucomisd(fa, fb_r, "ucomisd a, b");
                        e.emit_b({0x7A, 0x06}, "jp +6");
                        e.jcc32(0x84, ins.target_label, "je");
                    } else {
                        emit_ucomisd(fa, fb_r, "ucomisd a, b");
                        e.jcc32(0x8A, ins.target_label, "jp");
                        e.jcc32(0x85, ins.target_label, "jne");
                    }
                    break;
                }
                case MachOp::TailJumpBundleEntry: {
                    const auto args = prog.call_args_of(ins);
                    ParallelMove gm[kMaxCallArgs]{};
                    ParallelMove fm[kMaxCallArgs]{};
                    size_t ng = 0, nf = 0;
                    uint8_t gi = 0, fi = 0;
                    for (uint16_t av : args) {
                        if (prog.vreg_bank(av) == VRegBank::Fpr64) {
                            fm[nf++] = {MoveLoc{MoveLoc::Kind::Reg, spec.arg_fprs[fi++], 0, 0}, vreg_move_src(av)};
                        } else {
                            gm[ng++] = {MoveLoc{MoveLoc::Kind::Reg, spec.arg_gprs[gi++], 0, 0}, vreg_move_src(av)};
                        }
                    }
                    resolve_parallel_moves(std::span<ParallelMove>(gm, ng), 10u, emit_gpr_pmove);
                    resolve_parallel_moves(std::span<ParallelMove>(fm, nf), 14u, emit_fpr_pmove);
                    emit_epilogue(false);
                    const uint32_t off = e.emit_b_bundle({0xE9, 0, 0, 0, 0}, "jmp", ins.target_label);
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
                    const bool ret_flt = mach_op_dst_bank(ins) == OpBank::Fpr64;
                    const bool ret2_flt = mach_op_dst2_bank(ins) == OpBank::Fpr64;

                    // 1. Save live caller-saved GPRs, FPR64s, and aligned Vec regs first (zero reg clobber).
                    int32_t sslot = 0;
                    for (uint8_t r = 0; r < 16; ++r) if ((sv.gpr >> r) & 1u) e.emit_mem(0, true, true, 0x89, 0, false, r, 5, -(save_base + (sslot++) * 8), "save caller_gpr");
                    for (uint8_t r = 0; r < 16; ++r) if ((sv.fpr64 >> r) & 1u) e.store_f_mem(r, 5, -(save_base + (sslot++) * 8), "save caller_xmm");
                    uint32_t vslot = 0;
                    for (uint8_t r = 0; r < 16; ++r) if ((sv.vec >> r) & 1u) e.store_v_aligned(r, 4, int32_t(vec_save_base + (vslot++) * eff_vb), "save caller_vec");

                    // 2. Transfer call arguments (+ fn_vreg -> r11) via QBE ParallelMoveResolver.
                    ParallelMove gm[kMaxCallArgs + 1]{};
                    ParallelMove fm[kMaxCallArgs]{};
                    size_t ng = 0, nf = 0;
                    if (ins.op == MachOp::CallRegI64) {
                        gm[ng++] = {MoveLoc{MoveLoc::Kind::Reg, 11u, 0, 0}, vreg_move_src(ins.fn_vreg)};
                    }
                    uint8_t gi = 0, fi = 0, si = 0;
                    for (uint16_t av : args) {
                        const MoveLoc src = vreg_move_src(av);
                        if (prog.vreg_bank(av) == VRegBank::Fpr64) {
                            const MoveLoc dst = (fi < spec.num_arg_fprs)
                                ? MoveLoc{MoveLoc::Kind::Reg, spec.arg_fprs[fi++], 0, 0}
                                : MoveLoc{MoveLoc::Kind::Mem, 0, int32_t((si++) * 8u), 2};
                            fm[nf++] = {dst, src};
                        } else {
                            const MoveLoc dst = (gi < spec.num_arg_gprs)
                                ? MoveLoc{MoveLoc::Kind::Reg, spec.arg_gprs[gi++], 0, 0}
                                : MoveLoc{MoveLoc::Kind::Mem, 0, int32_t((si++) * 8u), 2};
                            gm[ng++] = {dst, src};
                        }
                    }
                    resolve_parallel_moves(std::span<ParallelMove>(gm, ng), 10u, emit_gpr_pmove);
                    resolve_parallel_moves(std::span<ParallelMove>(fm, nf), 14u, emit_fpr_pmove);

                    // 3. Emit `vzeroupper` before ALL non-self calls (including CallBundleEntry!).
                    if (plan.uses_ymm256 && ins.op != MachOp::CallSelfI64 && ins.op != MachOp::CallSelfF64) {
                        e.emit_b({0xC5u, 0xF8u, 0x77u}, "vzeroupper");
                    }

                    // 4. Emit call.
                    if (ins.op == MachOp::CallSelfI64 || ins.op == MachOp::CallSelfF64) {
                        const int64_t rel64 = -int64_t(e.code_pos() + 5u);
                        if (rel64 < INT32_MIN || rel64 > INT32_MAX) {
                            out.error = "BRANCH_DISP_OVERFLOW_X86_64";
                            return;
                        }
                        const int32_t rel = static_cast<int32_t>(rel64);
                        e.emit_b({0xE8, uint8_t(rel), uint8_t(rel >> 8), uint8_t(rel >> 16), uint8_t(rel >> 24)}, "call self");
                    } else if (ins.op == MachOp::CallBundleEntry) {
                        const uint32_t off = e.emit_b_bundle({0xE8, 0, 0, 0, 0}, "call", ins.target_label);
                        (void)relocs.push_back({off + 1u, uint8_t(ins.target_label), BundleRelocKind::X64Rel32});
                    } else if (ins.op == MachOp::CallRegI64) {
                        e.emit_b({0x41, 0xFF, 0xD3}, "call r11");
                    } else {
                        const int32_t disp = int32_t(ins.const_idx * 8) - int32_t(raw.size() + 6u);
                        e.emit_b({0xFF, 0x15, uint8_t(disp), uint8_t(disp >> 8), uint8_t(disp >> 16), uint8_t(disp >> 24)}, "call [rip]");
                    }

                    // 5. Capture returns, restore caller-saved regs, commit results.
                    if (ins.dst != kInvalidVReg) { if (ret_flt) e.mov_f(14, 0); else e.rex_rr(0x89, 0, 10, "mov r10, rax"); }
                    if (dst2 != kInvalidVReg) { if (ret2_flt) e.mov_f(15, 1); else e.rex_rr(0x89, spec.ret1_gpr, 11, "mov r11, rdx"); }
                    sslot = 0;
                    for (uint8_t r = 0; r < 16; ++r) if ((sv.gpr >> r) & 1u) e.emit_mem(0, true, true, 0x8B, 0, false, r, 5, -(save_base + (sslot++) * 8), "rest caller_gpr");
                    for (uint8_t r = 0; r < 16; ++r) if ((sv.fpr64 >> r) & 1u) e.load_f_mem(r, 5, -(save_base + (sslot++) * 8), "rest caller_xmm");
                    vslot = 0;
                    for (uint8_t r = 0; r < 16; ++r) if ((sv.vec >> r) & 1u) e.load_v_aligned(r, 4, int32_t(vec_save_base + (vslot++) * eff_vb), "rest caller_vec");
                    if (ins.dst != kInvalidVReg) { if (ret_flt) e.st_f(ins.dst, 14); else e.st_g(ins.dst, 10); }
                    if (dst2 != kInvalidVReg) { if (ret2_flt) e.st_f(dst2, 15); else e.st_g(dst2, 11); }
                    break;
                }
                case MachOp::RetI64: { if (ins.lhs != kInvalidVReg) { const uint8_t r = e.ld_g(ins.lhs, 10); if (r != 0) e.rex_rr(0x89, r, 0, "mov rax"); } emit_epilogue(true); break; }
                case MachOp::RetF64: { if (ins.lhs != kInvalidVReg) { const uint8_t r = e.ld_f(ins.lhs, 14); e.mov_f(0, r); } emit_epilogue(true); break; }
                case MachOp::RetPair: {
                    const auto rk = static_cast<RetKind>(ins.aux);
                    if (rk == RetKind::PairF64) {
                        const uint8_t f0 = e.ld_f(ins.lhs, 14), f1 = e.ld_f(ins.rhs, 15);
                        if (f1 == 0) {
                            if (f0 == 1) { e.mov_f(14, 0); e.mov_f(0, 1); e.mov_f(1, 14); }
                            else { e.mov_f(1, 0); e.mov_f(0, f0); }
                        } else {
                            e.mov_f(0, f0); e.mov_f(1, f1);
                        }
                    } else if (rk == RetKind::F64Status) {
                        const uint8_t rf = e.ld_f(ins.lhs, 14), rs = e.ld_g(ins.rhs, 10);
                        e.mov_f(0, rf);
                        if (rs != spec.ret1_gpr) e.rex_rr(0x89, rs, spec.ret1_gpr, "mov rdx");
                    } else {
                        const uint8_t r0 = e.ld_g(ins.lhs, 10), r1 = e.ld_g(ins.rhs, 11);
                        if (r1 == 0) {
                            if (r0 == spec.ret1_gpr) { e.rex_rr(0x89, 0, 10, "mov r10, rax"); e.rex_rr(0x89, spec.ret1_gpr, 0, "mov rax, rdx"); e.rex_rr(0x89, 10, spec.ret1_gpr, "mov rdx, r10"); }
                            else { e.rex_rr(0x89, 0, spec.ret1_gpr, "mov rdx, rax"); if (r0 != 0) e.rex_rr(0x89, r0, 0, "mov rax"); }
                        } else {
                            if (r0 != 0) e.rex_rr(0x89, r0, 0, "mov rax");
                            if (r1 != spec.ret1_gpr) e.rex_rr(0x89, r1, spec.ret1_gpr, "mov rdx");
                        }
                    }
                    emit_epilogue(true);
                    break;
                }
                default: break;
            }
        }
        if (blk.fallthrough_lbl != 0xFFFF) emit_jmp(blk.fallthrough_lbl);
    }
    if (arena.oom()) { out.error = "COMPILE_ARENA_OOM"; return; }
    if (!recorded_hot_end) out.hot_code_bytes = e.code_pos();

    uint8_t* const code_base = raw.data() + cp_bytes;
    const size_t csz = raw.size() - cp_bytes;
    for (const auto& fx : fxs) {
        if (fx.lbl >= loff.size() || loff[fx.lbl] == 0xFFFFFFFFu) { out.error = "UNRESOLVED_LABEL_X86_64"; return; }
        const uint32_t len = (fx.kind == 0) ? 5u : 6u;
        if (size_t(fx.off) + len > csz) { out.error = "COMPILE_ARENA_OOM"; return; }
        const int64_t rel64 = int64_t(loff[fx.lbl]) - int64_t(fx.off + len);
        if (rel64 < INT32_MIN || rel64 > INT32_MAX) {
            out.error = "BRANCH_DISP_OVERFLOW_X86_64";
            return;
        }
        const int32_t rel = static_cast<int32_t>(rel64);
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
