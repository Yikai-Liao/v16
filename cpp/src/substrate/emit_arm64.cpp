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

void Arm64Emitter::push_disasm(uint32_t off, const uint8_t b[4], std::string m) noexcept {
    if (!inspect_out) return;
    try {
        inspect_out->disasm.push_back({off, ssa, line, hex_enc(b, 4), std::move(m)});
    } catch (...) {
        out.error = "INSPECT_ALLOC_FAILED";
    }
}

uint32_t Arm64Emitter::emit32(uint32_t w, const char* m) noexcept {
    const uint32_t off = code_pos();
    const uint8_t b[4] = {uint8_t(w), uint8_t(w >> 8), uint8_t(w >> 16), uint8_t(w >> 24)};
    (void)raw.append(b, 4);
    if (inspect_out) [[unlikely]] push_disasm(off, b, std::string(m));
    return off;
}

uint32_t Arm64Emitter::emit32_reg(uint32_t w, const char* pfx, uint8_t r, bool flt) noexcept {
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
}

uint32_t Arm64Emitter::emit32_rr(uint32_t w, const char* pfx, uint8_t d, uint8_t s, bool flt) noexcept {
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
}

uint32_t Arm64Emitter::emit32_lbl(uint32_t w, const char* nm, uint16_t lbl) noexcept {
    const uint32_t off = code_pos();
    const uint8_t b[4] = {uint8_t(w), uint8_t(w >> 8), uint8_t(w >> 16), uint8_t(w >> 24)};
    (void)raw.append(b, 4);
    if (inspect_out) [[unlikely]] {
        char mbuf[48];
        std::snprintf(mbuf, sizeof(mbuf), "%s L%u", nm, unsigned(lbl));
        push_disasm(off, b, std::string(mbuf));
    }
    return off;
}

uint32_t Arm64Emitter::emit32_bundle(uint32_t w, const char* pfx, uint16_t tgt) noexcept {
    const uint32_t off = code_pos();
    const uint8_t b[4] = {uint8_t(w), uint8_t(w >> 8), uint8_t(w >> 16), uint8_t(w >> 24)};
    (void)raw.append(b, 4);
    if (inspect_out) [[unlikely]] {
        char mbuf[48];
        std::snprintf(mbuf, sizeof(mbuf), "%s bundle#%u", pfx, unsigned(tgt));
        push_disasm(off, b, std::string(mbuf));
    }
    return off;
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

void Arm64Emitter::emit_mem(uint32_t opc_sc, uint32_t opc_unsc, uint8_t sh, uint8_t rt, uint8_t rn,
                            int32_t off, const char* nm) noexcept {
    const int32_t unit = 1 << sh;
    if (off >= 0 && (off % unit == 0) && (off / unit < 4096)) {
        emit32(opc_sc | (uint32_t(off / unit) << 10) | (uint32_t(rn) << 5) | rt, nm);
    } else if (off >= -256 && off <= 255) {
        emit32(opc_unsc | ((uint32_t(off) & 0x1FFu) << 12) | (uint32_t(rn) << 5) | rt, nm);
    } else {
        mov_imm(8, int64_t(off));
        if (rn == 31u) emit32(0x8B2863E8u, "add x8, sp, x8");
        else           emit32(0x8B080008u | (uint32_t(rn) << 5), "add x8");
        emit32(opc_sc | (8u << 5) | rt, nm);
    }
}

void Arm64Emitter::mov_r(uint8_t d, uint8_t s) noexcept {
    if (d != s) emit32_rr(0xAA0003E0u | (uint32_t(s) << 16) | d, "mov", d, s, false);
}

void Arm64Emitter::mov_f(uint8_t d, uint8_t s) noexcept {
    if (d != s) emit32_rr(0x1E604000u | (uint32_t(s) << 5) | d, "fmov", d, s, true);
}

void Arm64Emitter::mov_v(uint8_t d, uint8_t s) noexcept {
    if (d != s) emit32(0x4EA01C00u | (uint32_t(s) << 16) | (uint32_t(s) << 5) | d, "mov.16b");
}

void Arm64Emitter::emit_remat_g(uint16_t v, uint8_t d) noexcept {
    const auto& def = prog.insts[plan.remat_def[v]];
    if (def.op == MachOp::MovImm64) {
        mov_imm(d, int64_t(def.imm64));
    } else if (def.op == MachOp::LoadConstPool) {
        emit_mem(0xF9400000u, 0xF8400000u, 3, d, 20, int32_t(def.const_idx * 8u), "ldr x, [x20] remat");
    } else if (def.op == MachOp::StackSlotAddr) {
        const int32_t off = MachProgram::is_aligned32_slot_off(def.imm32)
            ? (int32_t(vec_scratch_off) + prog.resolve_aligned32_slot_offset(def.imm32))
            : (int32_t(scratch_off) + prog.resolve_slot_offset(def.imm32));
        if (off >= 0 && off < 4096) emit32(0x91000000u | (uint32_t(off) << 10) | (29u << 5) | d, "add slot_addr remat");
        else { mov_imm(d, off); emit32(0x8B0003A0u | (uint32_t(d) << 16) | d, "add slot_addr remat"); }
    }
}

void Arm64Emitter::emit_remat_f(uint16_t v, uint8_t d) noexcept {
    const auto& def = prog.insts[plan.remat_def[v]];
    if (def.op == MachOp::LoadConstF64) {
        emit_mem(0xFD400000u, 0xFC400000u, 3, d, 20, int32_t(def.const_idx * 8u), "ldr d, [x20] remat");
    }
}

void Arm64Emitter::emit_remat_v(uint16_t v, uint8_t d) noexcept {
    const auto& def = prog.insts[plan.remat_def[v]];
    if (def.op == MachOp::VecSplat && def.lhs == kInvalidVReg) {
        emit32(0x6E201C00u | (uint32_t(d) << 16) | (uint32_t(d) << 5) | d, "eor.16b zero remat");
    }
}

uint8_t Arm64Emitter::ld_g(uint16_t v, uint8_t sc) noexcept {
    const auto& vi = plan.vregs[v];
    if (!vi.spilled) return vi.phys_reg;
    if (plan.is_remat(v)) { emit_remat_g(v, sc); return sc; }
    emit_mem(0xF9400000u, 0xF8400000u, 3, sc, 29, int32_t(hdr) + vi.spill_offset, "ldr spill_x");
    return sc;
}

void Arm64Emitter::st_g(uint16_t v, uint8_t s) noexcept {
    const auto& vi = plan.vregs[v];
    if (!vi.spilled) { mov_r(vi.phys_reg, s); return; }
    if (plan.is_remat(v)) return;
    emit_mem(0xF9000000u, 0xF8000000u, 3, s, 29, int32_t(hdr) + vi.spill_offset, "str spill_x");
}

uint8_t Arm64Emitter::ld_f(uint16_t v, uint8_t sc) noexcept {
    const auto& vi = plan.vregs[v];
    if (!vi.spilled) return vi.phys_reg;
    if (plan.is_remat(v)) { emit_remat_f(v, sc); return sc; }
    emit_mem(0xFD400000u, 0xFC400000u, 3, sc, 29, int32_t(hdr) + vi.spill_offset, "ldr spill_d");
    return sc;
}

void Arm64Emitter::st_f(uint16_t v, uint8_t s) noexcept {
    const auto& vi = plan.vregs[v];
    if (!vi.spilled) { mov_f(vi.phys_reg, s); return; }
    if (plan.is_remat(v)) return;
    emit_mem(0xFD000000u, 0xFC000000u, 3, s, 29, int32_t(hdr) + vi.spill_offset, "str spill_d");
}

uint8_t Arm64Emitter::ld_v(uint16_t v, uint8_t sc) noexcept {
    const auto& vi = plan.vregs[v];
    if (!vi.spilled) return vi.phys_reg;
    if (plan.is_remat(v)) { emit_remat_v(v, sc); return sc; }
    emit_mem(0x3DC00000u, 0x3CC00000u, 4, sc, 29, int32_t(vec_spill_off) + vi.spill_offset, "ldr spill_q");
    return sc;
}

void Arm64Emitter::st_v(uint16_t v, uint8_t s) noexcept {
    const auto& vi = plan.vregs[v];
    if (!vi.spilled) { mov_v(vi.phys_reg, s); return; }
    if (plan.is_remat(v)) return;
    emit_mem(0x3D800000u, 0x3C800000u, 4, s, 29, int32_t(vec_spill_off) + vi.spill_offset, "str spill_q");
}

void Arm64Emitter::bcond(uint8_t cc, uint16_t lbl, const char* nm) noexcept {
    const uint32_t di = inspect_out ? uint32_t(inspect_out->disasm.size()) : 0u;
    const uint32_t off = emit32_lbl(0x54000000u | cc, nm, lbl);
    (void)fxs.push_back({off, di, lbl, 1});
}

void Arm64Emitter::emit_cbnz(uint8_t reg, uint16_t lbl, const char* nm) noexcept {
    const uint32_t di = inspect_out ? uint32_t(inspect_out->disasm.size()) : 0u;
    const uint32_t off = emit32_lbl(0xB5000000u | reg, nm, lbl);
    (void)fxs.push_back({off, di, lbl, 1});
}

void compile_arm64(const MachProgram& prog, const RuntimeArchSpec& spec, const AllocPlan& plan,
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

    uint8_t sg[10];
    uint8_t nsg = 0;
    uint8_t sf[8];
    uint8_t nsf = 0;
    uint8_t sq[8];
    uint8_t nsq = 0;
    for (uint8_t r = 19; r <= 28; ++r) {
        if ((plan.used_callee_gpr >> r) & 1u) sg[nsg++] = r;
    }
    for (uint8_t r = 8; r <= 15; ++r) {
        if ((plan.used_callee_vec >> r) & 1u) sq[nsq++] = r;
        else if ((plan.used_callee_fpr >> r) & 1u) sf[nsf++] = r;
    }

    const uint32_t out_arg_bytes = ((plan.max_out_stack_args * 8u) + 15u) & ~15u;
    const uint32_t fbase = uint32_t(16u + nsg * 8u);
    const uint32_t qvbase = (fbase + uint32_t(nsf) * 8u + 15u) & ~15u;
    const uint32_t hdr = (qvbase + uint32_t(nsq) * 16u + 15u) & ~15u;
    const uint32_t scratch_off = hdr + plan.num_spill_slots * 8u;
    const uint32_t save_off = scratch_off + ((prog.scratch_bytes() + 7u) & ~7u);
    const uint32_t vec_scratch_off = (save_off + plan.max_call_save_slots * 8u + 15u) & ~15u;
    const uint32_t vec_spill_off = vec_scratch_off + prog.vec_scratch_bytes();
    const uint32_t vec_save_off = vec_spill_off + plan.num_vec_spill_slots * 16u;
    const uint32_t body_bytes = (vec_save_off + plan.max_vec_call_save_slots * 16u + 15u) & ~15u;
    const uint32_t fb = out_arg_bytes + body_bytes;

    Arm64Emitter e{prog, spec, plan, opts, out, inspect_out, raw, fxs,
                   cp_bytes, hdr, scratch_off, vec_scratch_off, vec_spill_off, save_off, vec_save_off, 0, 0};

    auto emit_add_sp = [&](bool sub, uint32_t bytes) noexcept {
        if (bytes <= 4080u) {
            e.emit32((sub ? 0xD10003FFu : 0x910003FFu) | ((bytes & 0xFFFu) << 10), sub ? "sub sp" : "add sp");
        } else {
            e.mov_imm(16, bytes);
            e.emit32(sub ? 0xCB3063FFu : 0x8B3063FFu, sub ? "sub sp, sp, x16" : "add sp, sp, x16");
        }
    };

    if (out_arg_bytes == 0 && fb <= 504u) {
        e.emit32(0xA9800000u | ((uint32_t(-int32_t(fb / 8)) & 0x7Fu) << 15) | (30u << 10) | (31u << 5) | 29u,
                 "stp x29, x30, [sp, #-fb]!");
        e.emit32(0x910003FDu, "mov x29, sp");
    } else {
        emit_add_sp(true, fb);
        if (out_arg_bytes <= 504u) {
            e.emit32(0xA9007BFDu | ((out_arg_bytes / 8u) << 15), "stp x29, x30, [sp, #out]");
        } else {
            e.mov_imm(16, out_arg_bytes);
            e.emit32(0x8B3063F0u, "add x16, sp, x16");
            e.emit32(0xA9007A1Du, "stp x29, x30, [x16]");
        }
        if (out_arg_bytes < 4096u) e.emit32(0x910003FDu | (out_arg_bytes << 10), "add x29, sp, #out");
        else { e.mov_imm(16, out_arg_bytes); e.emit32(0x8B3063FDu, "add x29, sp, x16"); }
    }

    for (uint8_t i = 0; i < nsg; ++i) e.emit_mem(0xF9000000u, 0xF8000000u, 3, sg[i], 29, int32_t(16 + i * 8), "str callee_x");
    for (uint8_t j = 0; j < nsf; ++j) e.emit_mem(0xFD000000u, 0xFC000000u, 3, sf[j], 29, int32_t(fbase + j * 8), "str callee_d");
    for (uint8_t q = 0; q < nsq; ++q) e.emit_mem(0x3D800000u, 0x3C800000u, 4, sq[q], 29, int32_t(qvbase + q * 16), "str callee_q");
    if (!prog.const_pool.empty()) {
        const int64_t rel = -int64_t(raw.size());
        if (rel < -(1LL << 20) || rel >= (1LL << 20)) {
            out.error = "BRANCH_DISP_OVERFLOW_ARM64_ADR";
            return;
        }
        const auto rel32 = static_cast<int32_t>(rel);
        e.emit32(0x10000000u | ((uint32_t(rel32) & 3u) << 29) | ((uint32_t(rel32 >> 2) & 0x7FFFFu) << 5) | 20u,
                 "adr x20, R_CONST");
    }

    auto emit_gpr_pmove = [&](const MoveLoc& dst, const MoveLoc& src) noexcept {
        auto base_off = [&](const MoveLoc& m, uint8_t& base, int32_t& off) noexcept {
            if (m.tag == 2u) { base = 31u; off = m.offset; }
            else if (m.tag == 1u) { base = 29u; off = int32_t(body_bytes) + m.offset; }
            else { base = 29u; off = int32_t(hdr) + m.offset; }
        };
        if (dst.kind == MoveLoc::Kind::Reg) {
            if (src.kind == MoveLoc::Kind::Reg) {
                e.mov_r(dst.reg, src.reg);
            } else if (src.kind == MoveLoc::Kind::Remat) {
                e.emit_remat_g(uint16_t(src.offset), dst.reg);
            } else {
                uint8_t base = 29u; int32_t off = 0;
                base_off(src, base, off);
                e.emit_mem(0xF9400000u, 0xF8400000u, 3, dst.reg, base, off, "ldr pmove_x");
            }
        } else {
            uint8_t sreg = 16u;
            if (src.kind == MoveLoc::Kind::Reg) {
                sreg = src.reg;
            } else if (src.kind == MoveLoc::Kind::Remat) {
                e.emit_remat_g(uint16_t(src.offset), 16u);
            } else {
                uint8_t sb = 29u; int32_t soff = 0;
                base_off(src, sb, soff);
                e.emit_mem(0xF9400000u, 0xF8400000u, 3, 16u, sb, soff, "ldr pmove_x");
            }
            uint8_t db = 29u; int32_t doff = 0;
            base_off(dst, db, doff);
            e.emit_mem(0xF9000000u, 0xF8000000u, 3, sreg, db, doff, "str pmove_x");
        }
    };
    auto emit_fpr_pmove = [&](const MoveLoc& dst, const MoveLoc& src) noexcept {
        auto base_off = [&](const MoveLoc& m, uint8_t& base, int32_t& off) noexcept {
            if (m.tag == 2u) { base = 31u; off = m.offset; }
            else if (m.tag == 1u) { base = 29u; off = int32_t(body_bytes) + m.offset; }
            else { base = 29u; off = int32_t(hdr) + m.offset; }
        };
        if (dst.kind == MoveLoc::Kind::Reg) {
            if (src.kind == MoveLoc::Kind::Reg) {
                e.mov_f(dst.reg, src.reg);
            } else if (src.kind == MoveLoc::Kind::Remat) {
                e.emit_remat_f(uint16_t(src.offset), dst.reg);
            } else {
                uint8_t base = 29u; int32_t off = 0;
                base_off(src, base, off);
                e.emit_mem(0xFD400000u, 0xFC400000u, 3, dst.reg, base, off, "ldr pmove_d");
            }
        } else {
            uint8_t sreg = 16u;
            if (src.kind == MoveLoc::Kind::Reg) {
                sreg = src.reg;
            } else if (src.kind == MoveLoc::Kind::Remat) {
                e.emit_remat_f(uint16_t(src.offset), 16u);
            } else {
                uint8_t sb = 29u; int32_t soff = 0;
                base_off(src, sb, soff);
                e.emit_mem(0xFD400000u, 0xFC400000u, 3, 16u, sb, soff, "ldr pmove_d");
            }
            uint8_t db = 29u; int32_t doff = 0;
            base_off(dst, db, doff);
            e.emit_mem(0xFD000000u, 0xFC000000u, 3, sreg, db, doff, "str pmove_d");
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
        resolve_parallel_moves(std::span<ParallelMove>(gm, ng), 16u, emit_gpr_pmove);
        resolve_parallel_moves(std::span<ParallelMove>(fm, nf), 16u, emit_fpr_pmove);
    }

    static constexpr uint8_t ARM64_ICC[10] = {0x0, 0x1, 0xB, 0xD, 0xC, 0xA, 0x3, 0x9, 0x8, 0x2};
    static constexpr uint8_t ARM64_FCC[6]  = {0x0, 0x1, 0x4, 0x9, 0xC, 0xA};

    auto emit_jmp = [&](uint16_t lbl) noexcept {
        const uint32_t di = inspect_out ? uint32_t(inspect_out->disasm.size()) : 0u;
        const uint32_t off = e.emit32_lbl(0x14000000u, "b", lbl);
        (void)fxs.push_back({off, di, lbl, 0});
    };
    auto emit_epilogue = [&](bool do_ret) noexcept {
        for (uint8_t q = 0; q < nsq; ++q) e.emit_mem(0x3DC00000u, 0x3CC00000u, 4, sq[q], 29, int32_t(qvbase + q * 16), "ldr callee_q");
        for (uint8_t j = 0; j < nsf; ++j) e.emit_mem(0xFD400000u, 0xFC400000u, 3, sf[j], 29, int32_t(fbase + j * 8), "ldr callee_d");
        for (uint8_t i = 0; i < nsg; ++i) e.emit_mem(0xF9400000u, 0xF8400000u, 3, sg[i], 29, int32_t(16 + i * 8), "ldr callee_x");
        if (out_arg_bytes == 0 && fb <= 504u) {
            e.emit32(0xA8C00000u | (((fb / 8u) & 0x7Fu) << 15) | (30u << 10) | (31u << 5) | 29u, "ldp x29, x30");
        } else {
            if (out_arg_bytes <= 504u) e.emit32(0xA9407BFDu | ((out_arg_bytes / 8u) << 15), "ldp x29, x30");
            else { e.mov_imm(16, out_arg_bytes); e.emit32(0x8B3063F0u, "add x16, sp, x16"); e.emit32(0xA9407A1Du, "ldp x29, x30"); }
            emit_add_sp(false, fb);
        }
        if (do_ret) e.emit32(0xD65F03C0u, "ret");
    };
    auto emit_atomic_addr = [&](uint8_t b, int32_t off) noexcept -> uint8_t {
        const int64_t off64 = off;
        if (off64 == 0) return b;
        if (off64 > 0 && off64 < 4096) e.emit32(0x91000008u | (uint32_t(off64) << 10) | (uint32_t(b) << 5), "add x8, b, #imm");
        else if (off64 < 0 && -off64 < 4096) e.emit32(0xD1000008u | (uint32_t(-off64) << 10) | (uint32_t(b) << 5), "sub x8, b, #imm");
        else { e.mov_imm(8, off64); e.emit32(0x8B080008u | (uint32_t(b) << 5), "add x8"); }
        return 8u;
    };

    auto vreg_move_src = [&](uint16_t v) noexcept -> MoveLoc {
        if (plan.is_remat(v)) return MoveLoc{MoveLoc::Kind::Remat, 0, int32_t(v), 0};
        if (plan.vregs[v].spilled) return MoveLoc{MoveLoc::Kind::Mem, 0, plan.vregs[v].spill_offset, 0};
        return MoveLoc{MoveLoc::Kind::Reg, plan.vregs[v].phys_reg, 0, 0};
    };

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
                emit_vec_arm64(e, ins);
                continue;
            }
            switch (ins.op) {
                case MachOp::Label: if (ins.target_label < loff.size()) loff[ins.target_label] = e.code_pos(); break;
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
                    e.emit_mem(0xF9400000u, 0xF8400000u, 3, d, 20, int32_t(ins.const_idx * 8), "ldr x, [x20]");
                    if (plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d);
                    break;
                }
                case MachOp::LoadConstF64: {
                    if (plan.is_remat(ins.dst)) break;
                    const uint8_t d = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg;
                    e.emit_mem(0xFD400000u, 0xFC400000u, 3, d, 20, int32_t(ins.const_idx * 8), "ldr d, [x20]");
                    if (plan.vregs[ins.dst].spilled) e.st_f(ins.dst, d);
                    break;
                }
                case MachOp::MovReg: e.st_g(ins.dst, e.ld_g(ins.lhs, 16)); break;
                case MachOp::MovF64: e.st_f(ins.dst, e.ld_f(ins.lhs, 16)); break;
                case MachOp::StackSlotAddr: {
                    if (plan.is_remat(ins.dst)) break;
                    const uint8_t d = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg;
                    const int32_t off = MachProgram::is_aligned32_slot_off(ins.imm32)
                        ? (int32_t(vec_scratch_off) + prog.resolve_aligned32_slot_offset(ins.imm32))
                        : (int32_t(scratch_off) + prog.resolve_slot_offset(ins.imm32));
                    if (off >= 0 && off < 4096) e.emit32(0x91000000u | (uint32_t(off) << 10) | (29u << 5) | d, "add slot_addr");
                    else { e.mov_imm(d, off); e.emit32(0x8B0003A0u | (uint32_t(d) << 16) | d, "add slot_addr"); }
                    if (plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d);
                    break;
                }
                case MachOp::LoadI64:  { uint8_t b = e.ld_g(ins.lhs, 16), d = plan.vregs[ins.dst].spilled ? 17 : plan.vregs[ins.dst].phys_reg; e.emit_mem(0xF9400000u, 0xF8400000u, 3, d, b, ins.imm32, "ldr x"); if (plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d); break; }
                case MachOp::LoadU32:  { uint8_t b = e.ld_g(ins.lhs, 16), d = plan.vregs[ins.dst].spilled ? 17 : plan.vregs[ins.dst].phys_reg; e.emit_mem(0xB9400000u, 0xB8400000u, 2, d, b, ins.imm32, "ldr w"); if (plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d); break; }
                case MachOp::LoadS32:  { uint8_t b = e.ld_g(ins.lhs, 16), d = plan.vregs[ins.dst].spilled ? 17 : plan.vregs[ins.dst].phys_reg; e.emit_mem(0xB9800000u, 0xB8800000u, 2, d, b, ins.imm32, "ldrsw"); if (plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d); break; }
                case MachOp::LoadU16:  { uint8_t b = e.ld_g(ins.lhs, 16), d = plan.vregs[ins.dst].spilled ? 17 : plan.vregs[ins.dst].phys_reg; e.emit_mem(0x79400000u, 0x78400000u, 1, d, b, ins.imm32, "ldrh"); if (plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d); break; }
                case MachOp::LoadU8:   { uint8_t b = e.ld_g(ins.lhs, 16), d = plan.vregs[ins.dst].spilled ? 17 : plan.vregs[ins.dst].phys_reg; e.emit_mem(0x39400000u, 0x38400000u, 0, d, b, ins.imm32, "ldrb"); if (plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d); break; }
                case MachOp::StoreI64: { uint8_t b = e.ld_g(ins.lhs, 16), v = e.ld_g(ins.rhs, 17); e.emit_mem(0xF9000000u, 0xF8000000u, 3, v, b, ins.imm32, "str x"); break; }
                case MachOp::StoreI32: { uint8_t b = e.ld_g(ins.lhs, 16), v = e.ld_g(ins.rhs, 17); e.emit_mem(0xB9000000u, 0xB8000000u, 2, v, b, ins.imm32, "str w"); break; }
                case MachOp::StoreU8:  { uint8_t b = e.ld_g(ins.lhs, 16), v = e.ld_g(ins.rhs, 17); e.emit_mem(0x39000000u, 0x38000000u, 0, v, b, ins.imm32, "strb"); break; }
                case MachOp::StoreU8Idx: {
                    uint8_t b = e.ld_g(ins.lhs, 16), ix = e.ld_g(ins.rhs, 17), v = 31u;
                    if (ins.fn_vreg != kInvalidVReg) v = e.ld_g(ins.fn_vreg, 8);
                    else if ((ins.imm32 & 0xFF) != 0) { e.mov_imm(8, ins.imm32 & 0xFF); v = 8u; }
                    e.emit32(0x38206800u | (uint32_t(ix) << 16) | (uint32_t(b) << 5) | v, "strb [b, idx]");
                    break;
                }
                case MachOp::LoadF64:  { uint8_t b = e.ld_g(ins.lhs, 16), d = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg; e.emit_mem(0xFD400000u, 0xFC400000u, 3, d, b, ins.imm32, "ldr d"); if (plan.vregs[ins.dst].spilled) e.st_f(ins.dst, d); break; }
                case MachOp::StoreF64: { uint8_t b = e.ld_g(ins.lhs, 16), v = e.ld_f(ins.rhs, 16); e.emit_mem(0xFD000000u, 0xFC000000u, 3, v, b, ins.imm32, "str d"); break; }
                case MachOp::LoadAcquireI64: {
                    const uint8_t b = emit_atomic_addr(e.ld_g(ins.lhs, 16), ins.imm32);
                    const uint8_t d = plan.vregs[ins.dst].spilled ? 17 : plan.vregs[ins.dst].phys_reg;
                    e.emit32(0xC8DFFC00u | (uint32_t(b) << 5) | d, "ldar");
                    if (plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d);
                    break;
                }
                case MachOp::StoreReleaseI64: {
                    const uint8_t b = emit_atomic_addr(e.ld_g(ins.lhs, 16), ins.imm32);
                    const uint8_t v = e.ld_g(ins.rhs, 17);
                    e.emit32(0xC89FFC00u | (uint32_t(b) << 5) | v, "stlr");
                    break;
                }
                case MachOp::AddImmI64: case MachOp::SubImmI64: {
                    const uint8_t a = e.ld_g(ins.lhs, 16), d = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg;
                    bool sub = (ins.op == MachOp::SubImmI64);
                    int64_t v = ins.imm32;
                    if (v < 0) { sub = !sub; v = -v; }
                    if (v >= 0 && v < 4096) e.emit32((sub ? 0xD1000000u : 0x91000000u) | (uint32_t(v) << 10) | (uint32_t(a) << 5) | d, sub ? "sub imm" : "add imm");
                    else { e.mov_imm(17, ins.imm32); e.emit32((ins.op == MachOp::SubImmI64 ? 0xCB110000u : 0x8B110000u) | (uint32_t(a) << 5) | d, "alu imm"); }
                    if (plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d);
                    break;
                }
                case MachOp::AndImmI64: {
                    const uint8_t a = e.ld_g(ins.lhs, 16), d = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg;
                    const uint64_t mask = uint64_t(int64_t(ins.imm32));
                    uint32_t bits = 0;
                    if (mask == 0) e.mov_imm(d, 0);
                    else if (mask == ~0ULL) e.mov_r(d, a);
                    else if (encode_arm64_bitmask64(mask, bits)) e.emit32(0x92400000u | bits | (uint32_t(a) << 5) | d, "and imm");
                    else { e.mov_imm(17, int64_t(ins.imm32)); e.emit32(0x8A110000u | (uint32_t(a) << 5) | d, "and x17"); }
                    if (plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d);
                    break;
                }
                case MachOp::ShiftImmI64: {
                    const uint8_t a = e.ld_g(ins.lhs, 16), d = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg;
                    const uint32_t sh = uint32_t(ins.imm32) & 63u;
                    if (sh == 0) e.mov_r(d, a);
                    else if (ins.aux == uint8_t(ShiftKind::Shl)) e.emit32(0xD3400000u | (((64u - sh) & 63u) << 16) | ((63u - sh) << 10) | (uint32_t(a) << 5) | d, "lsl imm");
                    else if (ins.aux == uint8_t(ShiftKind::ShrU)) e.emit32(0xD340FC00u | (sh << 16) | (uint32_t(a) << 5) | d, "lsr imm");
                    else e.emit32(0x9340FC00u | (sh << 16) | (uint32_t(a) << 5) | d, "asr imm");
                    if (plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d);
                    break;
                }
                case MachOp::AddI64: case MachOp::SubI64: case MachOp::MulI64: case MachOp::AndI64:
                case MachOp::OrI64:  case MachOp::XorI64: case MachOp::ShlI64: case MachOp::ShrU64: case MachOp::SarI64: {
                    const uint8_t a = e.ld_g(ins.lhs, 16), b = e.ld_g(ins.rhs, 17), d = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg;
                    const uint32_t opc = ins.op == MachOp::AddI64 ? 0x8B000000u : (ins.op == MachOp::SubI64 ? 0xCB000000u : (ins.op == MachOp::MulI64 ? 0x9B007C00u :
                                  (ins.op == MachOp::AndI64 ? 0x8A000000u : (ins.op == MachOp::OrI64 ? 0xAA000000u : (ins.op == MachOp::XorI64 ? 0xCA000000u :
                                  (ins.op == MachOp::ShlI64 ? 0x9AC02000u : (ins.op == MachOp::ShrU64 ? 0x9AC02400u : 0x9AC02800u)))))));
                    e.emit32_reg(opc | (uint32_t(b) << 16) | (uint32_t(a) << 5) | d, "alu", d, false);
                    if (plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d);
                    break;
                }
                case MachOp::NegI64: { const uint8_t a = e.ld_g(ins.lhs, 16), d = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg; e.emit32_reg(0xCB0003E0u | (uint32_t(a) << 16) | d, "neg", d, false); if (plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d); break; }
                case MachOp::SelectI64: {
                    const uint8_t rc = e.ld_g(ins.fn_vreg, 16); e.emit32(0xF100001Fu | (uint32_t(rc) << 5), "cmp cond, #0");
                    const uint8_t a = e.ld_g(ins.lhs, 16), b = e.ld_g(ins.rhs, 17), d = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg;
                    e.emit32_reg(0x9A801000u | (uint32_t(b) << 16) | (uint32_t(a) << 5) | d, "csel", d, false);
                    if (plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d);
                    break;
                }
                case MachOp::AddI64Ovf: case MachOp::SubI64Ovf: {
                    const uint8_t a = e.ld_g(ins.lhs, 16), b = e.ld_g(ins.rhs, 17), d = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg;
                    e.emit32(((ins.op == MachOp::AddI64Ovf) ? 0xAB000000u : 0xEB000000u) | (uint32_t(b) << 16) | (uint32_t(a) << 5) | d, "adds/subs");
                    if (plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d);
                    e.bcond(0x6u, ins.target_label, "b.vs");
                    break;
                }
                case MachOp::MulI64Ovf: {
                    const uint8_t a = e.ld_g(ins.lhs, 16), b = e.ld_g(ins.rhs, 17), d = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg;
                    e.emit32(0x9B407C00u | (uint32_t(b) << 16) | (uint32_t(a) << 5) | 8u, "smulh x8");
                    e.emit32_reg(0x9B007C00u | (uint32_t(b) << 16) | (uint32_t(a) << 5) | d, "mul", d, false);
                    e.emit32(0xEB80FC1Fu | (uint32_t(d) << 16) | (8u << 5), "cmp x8, asr #63");
                    if (plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d);
                    e.bcond(0x1u, ins.target_label, "b.ne");
                    break;
                }
                case MachOp::CvtI64ToF64:     { const uint8_t a = e.ld_g(ins.lhs, 16), d = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg; e.emit32(0x9E620000u | (uint32_t(a) << 5) | d, "scvtf"); if (plan.vregs[ins.dst].spilled) e.st_f(ins.dst, d); break; }
                case MachOp::CvtF64ToI64:     { const uint8_t a = e.ld_f(ins.lhs, 16), d = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg; e.emit32(0x9E780000u | (uint32_t(a) << 5) | d, "fcvtzs"); if (plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d); break; }
                case MachOp::BitcastF64ToI64: { const uint8_t a = e.ld_f(ins.lhs, 16), d = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg; e.emit32(0x9E660000u | (uint32_t(a) << 5) | d, "fmov x, d"); if (plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d); break; }
                case MachOp::BitcastI64ToF64: { const uint8_t a = e.ld_g(ins.lhs, 16), d = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg; e.emit32(0x9E670000u | (uint32_t(a) << 5) | d, "fmov d, x"); if (plan.vregs[ins.dst].spilled) e.st_f(ins.dst, d); break; }
                case MachOp::AddF64: case MachOp::SubF64: case MachOp::MulF64: case MachOp::DivF64: {
                    const uint8_t fa = e.ld_f(ins.lhs, 16), fb_r = e.ld_f(ins.rhs, 17), fd = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg;
                    const uint32_t opc = ins.op == MachOp::AddF64 ? 0x1E602800u : (ins.op == MachOp::SubF64 ? 0x1E603800u : (ins.op == MachOp::MulF64 ? 0x1E600800u : 0x1E601800u));
                    e.emit32_reg(opc | (uint32_t(fb_r) << 16) | (uint32_t(fa) << 5) | fd, "fop", fd, true);
                    if (plan.vregs[ins.dst].spilled) e.st_f(ins.dst, fd);
                    break;
                }
                case MachOp::NegF64: case MachOp::SqrtF64: case MachOp::AbsF64: {
                    const uint8_t fa = e.ld_f(ins.lhs, 16), fd = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg;
                    const uint32_t opc = ins.op == MachOp::SqrtF64 ? 0x1E61C000u : (ins.op == MachOp::AbsF64 ? 0x1E60C000u : 0x1E614000u);
                    e.emit32_reg(opc | (uint32_t(fa) << 5) | fd, "funary", fd, true);
                    if (plan.vregs[ins.dst].spilled) e.st_f(ins.dst, fd);
                    break;
                }
                case MachOp::SelectF64: {
                    const uint8_t rc = e.ld_g(ins.fn_vreg, 16); e.emit32(0xF100001Fu | (uint32_t(rc) << 5), "cmp cond, #0");
                    const uint8_t fa = e.ld_f(ins.lhs, 16), fb_r = e.ld_f(ins.rhs, 17), fd = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg;
                    e.emit32_reg(0x1E601C00u | (uint32_t(fb_r) << 16) | (uint32_t(fa) << 5) | fd, "fcsel", fd, true);
                    if (plan.vregs[ins.dst].spilled) e.st_f(ins.dst, fd);
                    break;
                }
                case MachOp::CmpI64: {
                    const uint8_t a = e.ld_g(ins.lhs, 16), b = e.ld_g(ins.rhs, 17), d = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg;
                    e.emit32(0xEB00001Fu | (uint32_t(b) << 16) | (uint32_t(a) << 5), "cmp");
                    e.emit32(0x9A9F07E0u | (uint32_t(ARM64_ICC[uint8_t(ins.cond)] ^ 1u) << 12) | d, "cset");
                    if (plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d);
                    break;
                }
                case MachOp::CmpF64: {
                    const uint8_t fa = e.ld_f(ins.lhs, 16), fb_r = e.ld_f(ins.rhs, 17), d = plan.vregs[ins.dst].spilled ? 16 : plan.vregs[ins.dst].phys_reg;
                    e.emit32(0x1E602000u | (uint32_t(fb_r) << 16) | (uint32_t(fa) << 5), "fcmp");
                    e.emit32(0x9A9F07E0u | (uint32_t(ARM64_FCC[uint8_t(ins.cond)] ^ 1u) << 12) | d, "cset");
                    if (plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d);
                    break;
                }
                case MachOp::Jump: emit_jmp(ins.target_label); break;
                case MachOp::BranchZero: case MachOp::BranchNonZero: {
                    const uint8_t r = e.ld_g(ins.lhs, 16); const bool nz = (ins.op == MachOp::BranchNonZero);
                    const uint32_t di = inspect_out ? uint32_t(inspect_out->disasm.size()) : 0u;
                    const uint32_t off = e.emit32((nz ? 0xB5000000u : 0xB4000000u) | r, nz ? "cbnz" : "cbz");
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
                    if (ins.imm32 >= 0 && ins.imm32 < 4096) e.emit32(0xF100001Fu | (uint32_t(ins.imm32) << 10) | (uint32_t(a) << 5), "cmp imm");
                    else { e.mov_imm(17, ins.imm32); e.emit32(0xEB11001Fu | (uint32_t(a) << 5), "cmp"); }
                    e.bcond(ARM64_ICC[uint8_t(ins.cond)], ins.target_label, "b.cc");
                    break;
                }
                case MachOp::BranchCmpF64: {
                    const uint8_t fa = e.ld_f(ins.lhs, 16), fb_r = e.ld_f(ins.rhs, 17);
                    e.emit32(0x1E602000u | (uint32_t(fb_r) << 16) | (uint32_t(fa) << 5), "fcmp");
                    e.bcond(ARM64_FCC[uint8_t(ins.cond)], ins.target_label, "b.fcc");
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
                    resolve_parallel_moves(std::span<ParallelMove>(gm, ng), 16u, emit_gpr_pmove);
                    resolve_parallel_moves(std::span<ParallelMove>(fm, nf), 16u, emit_fpr_pmove);
                    emit_epilogue(false);
                    const uint32_t off = e.emit32_bundle(0x14000000u, "b", ins.target_label);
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
                    const bool ret_flt = mach_op_dst_bank(ins) == OpBank::Fpr64;
                    const bool ret2_flt = mach_op_dst2_bank(ins) == OpBank::Fpr64;

                    // 1. Save live caller-saved GPRs, FPR64s, and full 128-bit Vec Q-regs first (zero reg clobber).
                    uint32_t sslot = 0;
                    for (uint8_t r = 0; r < 31; ++r) if ((sv.gpr >> r) & 1u) e.emit_mem(0xF9000000u, 0xF8000000u, 3, r, 29, int32_t(save_off + (sslot++) * 8u), "save caller_x");
                    for (uint8_t r = 0; r < 32; ++r) if ((sv.fpr64 >> r) & 1u) e.emit_mem(0xFD000000u, 0xFC000000u, 3, r, 29, int32_t(save_off + (sslot++) * 8u), "save caller_d");
                    uint32_t vslot = 0;
                    for (uint8_t r = 0; r < 32; ++r) if ((sv.vec >> r) & 1u) e.emit_mem(0x3D800000u, 0x3C800000u, 4, r, 29, int32_t(vec_save_off + (vslot++) * 16u), "save caller_q");

                    // 2. Transfer call arguments (+ fn_vreg -> x17) via QBE ParallelMoveResolver.
                    ParallelMove gm[kMaxCallArgs + 1]{};
                    ParallelMove fm[kMaxCallArgs]{};
                    size_t ng = 0, nf = 0;
                    if (ins.op == MachOp::CallRegI64) {
                        gm[ng++] = {MoveLoc{MoveLoc::Kind::Reg, 17u, 0, 0}, vreg_move_src(ins.fn_vreg)};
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
                    resolve_parallel_moves(std::span<ParallelMove>(gm, ng), 16u, emit_gpr_pmove);
                    resolve_parallel_moves(std::span<ParallelMove>(fm, nf), 16u, emit_fpr_pmove);

                    // 3. Emit call.
                    if (ins.op == MachOp::CallSelfI64 || ins.op == MachOp::CallSelfF64) {
                        const int64_t dw = -int64_t(e.code_pos() / 4u);
                        if (dw < -(1LL << 25) || dw >= (1LL << 25)) {
                            out.error = "BRANCH_DISP_OVERFLOW_ARM64";
                            return;
                        }
                        e.emit32(0x94000000u | (uint32_t(static_cast<int32_t>(dw)) & 0x03FFFFFFu), "bl self");
                    } else if (ins.op == MachOp::CallBundleEntry) {
                        const uint32_t off = e.emit32_bundle(0x94000000u, "bl", ins.target_label);
                        (void)relocs.push_back({off, uint8_t(ins.target_label), BundleRelocKind::Arm64Branch26});
                    } else if (ins.op == MachOp::CallRegI64) {
                        e.emit32(0xD63F0220u, "blr x17");
                    } else {
                        e.emit_mem(0xF9400000u, 0xF8400000u, 3, 16, 20, int32_t(ins.const_idx * 8), "ldr x16, [x20]");
                        e.emit32(0xD63F0200u, "blr x16");
                    }

                    // 4. Capture returns, restore caller-saved regs, commit results.
                    if (ins.dst != kInvalidVReg) { if (ret_flt) e.mov_f(16, 0); else e.mov_r(16, 0); }
                    if (dst2 != kInvalidVReg) { if (ret2_flt) e.mov_f(17, 1); else e.mov_r(17, spec.ret1_gpr); }
                    sslot = 0;
                    for (uint8_t r = 0; r < 31; ++r) if ((sv.gpr >> r) & 1u) e.emit_mem(0xF9400000u, 0xF8400000u, 3, r, 29, int32_t(save_off + (sslot++) * 8u), "rest caller_x");
                    for (uint8_t r = 0; r < 32; ++r) if ((sv.fpr64 >> r) & 1u) e.emit_mem(0xFD400000u, 0xFC400000u, 3, r, 29, int32_t(save_off + (sslot++) * 8u), "rest caller_d");
                    vslot = 0;
                    for (uint8_t r = 0; r < 32; ++r) if ((sv.vec >> r) & 1u) e.emit_mem(0x3DC00000u, 0x3CC00000u, 4, r, 29, int32_t(vec_save_off + (vslot++) * 16u), "rest caller_q");
                    if (ins.dst != kInvalidVReg) { if (ret_flt) e.st_f(ins.dst, 16); else e.st_g(ins.dst, 16); }
                    if (dst2 != kInvalidVReg) { if (ret2_flt) e.st_f(dst2, 17); else e.st_g(dst2, 17); }
                    break;
                }
                case MachOp::RetI64: { if (ins.lhs != kInvalidVReg) e.mov_r(0, e.ld_g(ins.lhs, 16)); emit_epilogue(true); break; }
                case MachOp::RetF64: { if (ins.lhs != kInvalidVReg) e.mov_f(0, e.ld_f(ins.lhs, 16)); emit_epilogue(true); break; }
                case MachOp::RetPair: {
                    const auto rk = static_cast<RetKind>(ins.aux);
                    if (rk == RetKind::PairF64) {
                        const uint8_t f0 = e.ld_f(ins.lhs, 16), f1 = e.ld_f(ins.rhs, 17);
                        if (f1 == 0) {
                            if (f0 == 1) { e.mov_f(16, 0); e.mov_f(0, 1); e.mov_f(1, 16); }
                            else { e.mov_f(1, 0); e.mov_f(0, f0); }
                        } else {
                            e.mov_f(0, f0); e.mov_f(1, f1);
                        }
                    } else if (rk == RetKind::F64Status) {
                        e.mov_f(0, e.ld_f(ins.lhs, 16));
                        e.mov_r(spec.ret1_gpr, e.ld_g(ins.rhs, 16));
                    } else {
                        const uint8_t r0 = e.ld_g(ins.lhs, 16), r1 = e.ld_g(ins.rhs, 17);
                        if (r1 == 0) {
                            if (r0 == spec.ret1_gpr) { e.mov_r(16, 0); e.mov_r(0, spec.ret1_gpr); e.mov_r(spec.ret1_gpr, 16); }
                            else { e.mov_r(spec.ret1_gpr, 0); e.mov_r(0, r0); }
                        } else {
                            e.mov_r(0, r0); e.mov_r(spec.ret1_gpr, r1);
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
        if (fx.lbl >= loff.size() || loff[fx.lbl] == 0xFFFFFFFFu) { out.error = "UNRESOLVED_LABEL_ARM64"; return; }
        if (size_t(fx.off) + 4u > csz) { out.error = "COMPILE_ARENA_OOM"; return; }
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
        uint32_t w = 0; std::memcpy(&w, code_base + fx.off, 4);
        w |= (fx.kind == 0) ? (uint32_t(static_cast<int32_t>(dw)) & 0x03FFFFFFu)
                            : ((uint32_t(static_cast<int32_t>(dw)) & 0x7FFFFu) << 5);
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
