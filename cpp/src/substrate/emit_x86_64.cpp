// SPDX-License-Identifier: MIT
#include "reg_alloc.hpp"

#include <cstdio>
#include <cstring>

namespace v16::substrate::detail {

namespace {
struct X64Emitter {
    const MachProgram&       prog;
    const RuntimeArchSpec&   spec;
    const AllocPlan&         plan;
    CompiledArtifact&        out;
    InspectArtifact*         inspect_out;
    arena_vec<uint8_t>&      raw;
    arena_vec<Fixup>&        fxs;
    arena_vec<mach_pc_mark>& pc_marks;
    bool                     use_vex    = false;
    uint32_t                 cp_bytes   = 0;
    int32_t                  spill_base = 0, scratch_low = 0, save_base = 0;
    uint32_t                 ssa = 0, line = 0;

    [[nodiscard]] uint32_t code_pos() const noexcept { return uint32_t(raw.size() - cp_bytes); }
    [[nodiscard]] static constexpr uint8_t rex(
        bool w, uint8_t r, uint8_t b, uint8_t x = 0
    ) noexcept {
        return uint8_t(
            0x40u | (w ? 8u : 0u) | (((r >> 3) & 1u) << 2) | (((x >> 3) & 1u) << 1)
            | ((b >> 3) & 1u)
        );
    }
    static size_t encode_vex_hdr(
        uint8_t* buf,
        bool     l256,
        uint8_t  pp,
        uint8_t  mm,
        bool     w,
        uint8_t  r,
        uint8_t  vvvv,
        uint8_t  b,
        uint8_t  x = 0
    ) noexcept;

    void     push_disasm(uint32_t off, const uint8_t* p, size_t n, std::string m) noexcept;
    uint32_t emit_v(const uint8_t* p, size_t n, const char* m) noexcept;
    uint32_t emit_b(std::initializer_list<uint8_t> bs, const char* m) noexcept;
    template<typename... Bytes>
    uint32_t emit_bytes(const char* m, Bytes... bytes) noexcept {
        const uint8_t data[] = {static_cast<uint8_t>(bytes)...};
        return emit_v(data, sizeof(data), m);
    }
    void emit_modrm_imm32(
        uint8_t rex_b, uint8_t op, uint8_t modrm, int32_t imm, const char* m
    ) noexcept;
    void     mem64(uint8_t op, uint8_t r, uint8_t base, int32_t disp, const char* m) noexcept;
    uint32_t emit_b_lbl(std::initializer_list<uint8_t> bs, const char* nm, uint16_t lbl) noexcept;

    void rex_rr(uint8_t op, uint8_t rf, uint8_t rmf, const char* m) noexcept;
    void sse_rr(uint8_t pfx, bool w, uint8_t op, uint8_t rf, uint8_t rmf, const char* m) noexcept;
    void vex_sd(uint8_t op, uint8_t d, uint8_t v, uint8_t rm, const char* m) noexcept;
    void sse_sd(uint8_t op, uint8_t d, uint8_t rm, const char* m) noexcept;
    void vex_rr(
        bool        l256,
        uint8_t     pp,
        uint8_t     mm,
        bool        w,
        uint8_t     op,
        uint8_t     r,
        uint8_t     vvvv,
        uint8_t     rm,
        const char* m
    ) noexcept;
    void emit_mem(
        uint8_t     pfx,
        bool        w,
        bool        force_rex,
        uint8_t     op1,
        uint8_t     op2,
        bool        two_op,
        uint8_t     rf,
        uint8_t     base,
        int32_t     disp,
        const char* m
    ) noexcept;
    void vex_mem(
        bool        l256,
        uint8_t     pp,
        uint8_t     mm,
        bool        w,
        uint8_t     op,
        uint8_t     rf,
        uint8_t     vvvv,
        uint8_t     base,
        int32_t     disp,
        const char* m
    ) noexcept;
    void    emit_mov_imm64(uint8_t d, int32_t imm64, bool preserve_flags = false) noexcept;
    void    emit_load_const_pool(uint8_t d, uint16_t const_idx) noexcept;
    void    emit_load_const_f64(uint8_t d, uint16_t const_idx) noexcept;
    void    emit_slot_addr(uint8_t d, int32_t sym_off) noexcept;
    void    mov_f(uint8_t d, uint8_t s) noexcept;
    void    load_f_mem(uint8_t d, uint8_t base, int32_t disp, const char* m) noexcept;
    void    store_f_mem(uint8_t v, uint8_t base, int32_t disp, const char* m) noexcept;
    void    emit_remat_g(uint16_t v, uint8_t d, bool preserve_flags = false) noexcept;
    void    emit_remat_f(uint16_t v, uint8_t d) noexcept;
    uint8_t ld_g(uint16_t v, uint8_t sc, bool preserve_flags = false) noexcept;
    void    st_g(uint16_t v, uint8_t s) noexcept;
    uint8_t ld_f(uint16_t v, uint8_t sc) noexcept;
    void    st_f(uint16_t v, uint8_t s) noexcept;
    void    jcc32(uint8_t cc2, uint16_t lbl, const char* nm) noexcept;
};
}   // namespace

size_t X64Emitter::encode_vex_hdr(
    uint8_t* buf,
    bool     l256,
    uint8_t  pp,
    uint8_t  mm,
    bool     w,
    uint8_t  r,
    uint8_t  vvvv,
    uint8_t  b,
    uint8_t  x
) noexcept {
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
    } catch (...) { out.error = "INSPECT_ALLOC_FAILED"; }
}

uint32_t X64Emitter::emit_v(const uint8_t* p, size_t n, const char* m) noexcept {
    const uint32_t off = code_pos();
    (void)raw.append(p, n);
    (void)pc_marks.push_back({off, ssa});
    if (inspect_out) [[unlikely]]
        push_disasm(off, p, n, std::string(m));
    return off;
}

uint32_t X64Emitter::emit_b(std::initializer_list<uint8_t> bs, const char* m) noexcept {
    return emit_v(bs.begin(), bs.size(), m);
}

uint32_t X64Emitter::emit_b_lbl(
    std::initializer_list<uint8_t> bs, const char* nm, uint16_t lbl
) noexcept {
    const uint32_t off = code_pos();
    (void)raw.append(bs.begin(), bs.size());
    (void)pc_marks.push_back({off, ssa});
    if (inspect_out) [[unlikely]] {
        char mbuf[48];
        std::snprintf(mbuf, sizeof(mbuf), "%s L%u", nm, unsigned(lbl));
        push_disasm(off, bs.begin(), bs.size(), std::string(mbuf));
    }
    return off;
}

void X64Emitter::rex_rr(uint8_t op, uint8_t rf, uint8_t rmf, const char* m) noexcept {
    emit_b({rex(true, rf, rmf), op, uint8_t(0xC0u | ((rf & 7u) << 3) | (rmf & 7u))}, m);
}

void X64Emitter::sse_rr(
    uint8_t pfx, bool w, uint8_t op, uint8_t rf, uint8_t rmf, const char* m
) noexcept {
    const uint8_t rx = rex(w, rf, rmf);
    if (pfx) {
        if (rx != 0x40u)
            emit_b({pfx, rx, 0x0Fu, op, uint8_t(0xC0u | ((rf & 7u) << 3) | (rmf & 7u))}, m);
        else
            emit_b({pfx, 0x0Fu, op, uint8_t(0xC0u | ((rf & 7u) << 3) | (rmf & 7u))}, m);
    } else {
        if (rx != 0x40u)
            emit_b({rx, 0x0Fu, op, uint8_t(0xC0u | ((rf & 7u) << 3) | (rmf & 7u))}, m);
        else
            emit_b({0x0Fu, op, uint8_t(0xC0u | ((rf & 7u) << 3) | (rmf & 7u))}, m);
    }
}

void X64Emitter::vex_rr(
    bool        l256,
    uint8_t     pp,
    uint8_t     mm,
    bool        w,
    uint8_t     op,
    uint8_t     r,
    uint8_t     vvvv,
    uint8_t     rm,
    const char* m
) noexcept {
    uint8_t buf[8];
    size_t  n = encode_vex_hdr(buf, l256, pp, mm, w, r, vvvv, rm, 0);
    buf[n++]  = op;
    buf[n++]  = uint8_t(0xC0u | ((r & 7u) << 3) | (rm & 7u));
    emit_v(buf, n, m);
}

void X64Emitter::emit_mem(
    uint8_t     pfx,
    bool        w,
    bool        force_rex,
    uint8_t     op1,
    uint8_t     op2,
    bool        two_op,
    uint8_t     rf,
    uint8_t     base,
    int32_t     disp,
    const char* m
) noexcept {
    uint8_t buf[16];
    size_t  n = 0;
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

void X64Emitter::vex_mem(
    bool        l256,
    uint8_t     pp,
    uint8_t     mm,
    bool        w,
    uint8_t     op,
    uint8_t     rf,
    uint8_t     vvvv,
    uint8_t     base,
    int32_t     disp,
    const char* m
) noexcept {
    uint8_t buf[16];
    size_t  n = encode_vex_hdr(buf, l256, pp, mm, w, rf, vvvv, base, 0);
    buf[n++]  = op;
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

void X64Emitter::vex_sd(uint8_t op, uint8_t d, uint8_t v, uint8_t rm, const char* m) noexcept {
    vex_rr(false, 3u, 1u, false, op, d, v, rm, m);
}

void X64Emitter::sse_sd(uint8_t op, uint8_t d, uint8_t rm, const char* m) noexcept {
    sse_rr(0xF2u, false, op, d, rm, m);
}

void X64Emitter::mem64(uint8_t op, uint8_t r, uint8_t base, int32_t disp, const char* m) noexcept {
    emit_mem(0, true, true, op, 0, false, r, base, disp, m);
}

void X64Emitter::emit_modrm_imm32(
    uint8_t rex_b, uint8_t op, uint8_t modrm, int32_t imm, const char* m
) noexcept {
    const uint32_t u = static_cast<uint32_t>(imm);
    emit_b({rex_b, op, modrm, uint8_t(u), uint8_t(u >> 8), uint8_t(u >> 16), uint8_t(u >> 24)}, m);
}

void X64Emitter::emit_mov_imm64(uint8_t d, int32_t imm64, bool preserve_flags) noexcept {
    if (imm64 == 0 && !preserve_flags) {
        if (d >= 8)
            emit_bytes("xor r32,r32", 0x45, 0x31, uint8_t(0xC0u | ((d & 7u) << 3) | (d & 7u)));
        else
            emit_bytes("xor r32,r32", 0x31, uint8_t(0xC0u | (d << 3) | d));
    } else if (imm64 >= 0) {
        const uint32_t u = uint32_t(imm64);
        if (d >= 8)
            emit_b(
                {0x41,
                 uint8_t(0xB8u + (d & 7u)),
                 uint8_t(u),
                 uint8_t(u >> 8),
                 uint8_t(u >> 16),
                 uint8_t(u >> 24)},
                "mov r32, imm"
            );
        else
            emit_b(
                {uint8_t(0xB8u + d),
                 uint8_t(u),
                 uint8_t(u >> 8),
                 uint8_t(u >> 16),
                 uint8_t(u >> 24)},
                "mov r32, imm"
            );
    } else {
        emit_modrm_imm32(rex(true, 0, d), 0xC7, uint8_t(0xC0u | (d & 7u)), imm64, "mov r64, imm32");
    }
}

void X64Emitter::emit_load_const_pool(uint8_t d, uint16_t const_idx) noexcept {
    const int32_t disp = int32_t(const_idx * 8u) - int32_t(raw.size() + 7u);
    emit_b(
        {rex(true, d, 0),
         0x8B,
         uint8_t(0x05u | ((d & 7u) << 3)),
         uint8_t(disp),
         uint8_t(disp >> 8),
         uint8_t(disp >> 16),
         uint8_t(disp >> 24)},
        "mov [rip]"
    );
}

void X64Emitter::emit_load_const_f64(uint8_t d, uint16_t const_idx) noexcept {
    if (use_vex) {
        // Constant 8-byte 2-byte VEX-128 `vmovsd xmm, [rip + disp32]` (vvvv = 0 -> ~vvvv = 0xF).
        const int32_t disp = int32_t(const_idx * 8u) - int32_t(raw.size() + 8u);
        const uint8_t vex1 = uint8_t(((~(d >> 3) & 1u) << 7) | 0x7Bu);
        emit_b(
            {0xC5u,
             vex1,
             0x10u,
             uint8_t(0x05u | ((d & 7u) << 3)),
             uint8_t(disp),
             uint8_t(disp >> 8),
             uint8_t(disp >> 16),
             uint8_t(disp >> 24)},
            "vmovsd [rip]"
        );
        return;
    }
    const bool     hi   = (d >= 8);
    const uint32_t ilen = hi ? 9u : 8u;
    const int32_t  disp = int32_t(const_idx * 8u) - int32_t(raw.size() + ilen);
    if (hi)
        emit_b(
            {0xF2,
             0x44,
             0x0F,
             0x10,
             uint8_t(0x05u | ((d & 7u) << 3)),
             uint8_t(disp),
             uint8_t(disp >> 8),
             uint8_t(disp >> 16),
             uint8_t(disp >> 24)},
            "movsd [rip]"
        );
    else
        emit_b(
            {0xF2,
             0x0F,
             0x10,
             uint8_t(0x05u | ((d & 7u) << 3)),
             uint8_t(disp),
             uint8_t(disp >> 8),
             uint8_t(disp >> 16),
             uint8_t(disp >> 24)},
            "movsd [rip]"
        );
}

void X64Emitter::emit_slot_addr(uint8_t d, int32_t sym_off) noexcept {
    const int32_t disp = -scratch_low + prog.resolve_slot_offset(sym_off);
    mem64(0x8D, d, 5, disp, "lea slot_addr");
}

void X64Emitter::mov_f(uint8_t d, uint8_t s) noexcept {
    if (d == s) return;
    if (use_vex) {
        // VEX-128 `vmovapd xmm_d, xmm_s` (`vvvv = 0`, zero false dep, zero-extends upper 128b).
        vex_rr(false, 1u, 1u, false, 0x28u, d, 0u, s, "vmovapd");
    } else {
        sse_sd(0x10, d, s, "movsd");
    }
}

void X64Emitter::load_f_mem(uint8_t d, uint8_t base, int32_t disp, const char* m) noexcept {
    if (use_vex)
        vex_mem(false, 3u, 1u, false, 0x10u, d, 0u, base, disp, m);
    else
        emit_mem(0xF2, false, false, 0x0F, 0x10, true, d, base, disp, m);
}

void X64Emitter::store_f_mem(uint8_t v, uint8_t base, int32_t disp, const char* m) noexcept {
    if (use_vex)
        vex_mem(false, 3u, 1u, false, 0x11u, v, 0u, base, disp, m);
    else
        emit_mem(0xF2, false, false, 0x0F, 0x11, true, v, base, disp, m);
}

void X64Emitter::emit_remat_g(uint16_t v, uint8_t d, bool preserve_flags) noexcept {
    const auto& def = prog.insts[plan.remat_def[v]];
    if (def.op == MachOp::MovImm64)
        emit_mov_imm64(d, def.imm64, preserve_flags);
    else if (def.op == MachOp::LoadConstPool)
        emit_load_const_pool(d, def.const_idx);
    else if (def.op == MachOp::StackSlotAddr)
        emit_slot_addr(d, def.imm32);
}

void X64Emitter::emit_remat_f(uint16_t v, uint8_t d) noexcept {
    const auto& def = prog.insts[plan.remat_def[v]];
    if (def.op == MachOp::LoadConstF64) emit_load_const_f64(d, def.const_idx);
}

uint8_t X64Emitter::ld_g(uint16_t v, uint8_t sc, bool preserve_flags) noexcept {
    const auto& vi = plan.vregs[v];
    if (!vi.spilled) return vi.phys_reg;
    if (plan.is_remat(v)) {
        emit_remat_g(v, sc, preserve_flags);
        return sc;
    }
    mem64(0x8B, sc, 5, -(spill_base + vi.spill_offset), "ld spill gpr");
    return sc;
}

void X64Emitter::st_g(uint16_t v, uint8_t s) noexcept {
    const auto& vi = plan.vregs[v];
    if (!vi.spilled) {
        if (vi.phys_reg != s) rex_rr(0x89, s, vi.phys_reg, "mov");
        return;
    }
    if (plan.is_remat(v)) return;
    mem64(0x89, s, 5, -(spill_base + vi.spill_offset), "st spill gpr");
}

uint8_t X64Emitter::ld_f(uint16_t v, uint8_t sc) noexcept {
    const auto& vi = plan.vregs[v];
    if (!vi.spilled) return vi.phys_reg;
    if (plan.is_remat(v)) {
        emit_remat_f(v, sc);
        return sc;
    }
    load_f_mem(sc, 5, -(spill_base + vi.spill_offset), "ld spill fpr");
    return sc;
}

void X64Emitter::st_f(uint16_t v, uint8_t s) noexcept {
    const auto& vi = plan.vregs[v];
    if (!vi.spilled) {
        mov_f(vi.phys_reg, s);
        return;
    }
    if (plan.is_remat(v)) return;
    store_f_mem(s, 5, -(spill_base + vi.spill_offset), "st spill fpr");
}

void X64Emitter::jcc32(uint8_t cc2, uint16_t lbl, const char* nm) noexcept {
    const uint32_t di  = inspect_out ? uint32_t(inspect_out->disasm.size()) : 0u;
    const uint32_t off = emit_b_lbl({0x0F, cc2, 0, 0, 0, 0}, nm, lbl);
    (void)fxs.push_back({off, di, lbl, 1});
}

void compile_x86_64(
    const MachProgram&     prog,
    const RuntimeArchSpec& spec,
    const AllocPlan&       plan,
    CompileOptions         opts,
    CompiledArtifact&      out,
    InspectArtifact*       inspect_out
) noexcept {
    compile_arena& arena    = prog.arena();
    const uint32_t cp_bytes = uint32_t(prog.const_pool.size() * sizeof(uint64_t));
    out.const_pool_bytes    = cp_bytes;
    out.entry_offset        = cp_bytes;

    arena_vec<uint8_t>      raw(arena);
    arena_vec<Fixup>        fxs(arena);
    arena_vec<uint32_t>     loff(arena);
    arena_vec<uint32_t>     tramp_relocs(arena);
    arena_vec<mach_pc_mark> pc_marks(arena);
    const uint16_t          deopt_bridge_lbl = prog.num_labels;
    const size_t            est_bytes        = size_t(cp_bytes) + prog.insts.size() * 8u + 128u;
    if (!raw.reserve(est_bytes) || !raw.resize_uninit(cp_bytes)
        || !pc_marks.reserve(prog.insts.size() * 2u + 16u)
        || !loff.resize(static_cast<size_t>(prog.num_labels) + 1u, 0xFFFFFFFFu)) {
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

    // 16B-aligned stack frame:
    //   [rbp - rbp_zone .. rbp)              -> callee GPRs, 8B spills, FrameSlots, 8B call saves
    //   [rsp + 0 .. rsp + out_arg_bytes)     -> outgoing stack args (`[rsp + si*8]`)
    const int32_t spill_base      = static_cast<int32_t>(nsg * 8u + 8u);
    const int32_t scratch_aligned = static_cast<int32_t>((prog.scratch_bytes() + 7u) & ~7u);
    const int32_t scratch_low
        = spill_base + static_cast<int32_t>(plan.num_spill_slots * 8u) + scratch_aligned;
    const int32_t  save_base = scratch_low + 8;
    const uint32_t rbp_zone
        = (static_cast<uint32_t>(save_base + static_cast<int32_t>(plan.max_call_save_slots) * 8)
           + 15u)
          & ~15u;
    const uint32_t out_arg_bytes = ((plan.max_out_stack_args * 8u) + 15u) & ~15u;
    const uint32_t fb            = (rbp_zone + out_arg_bytes + 15u) & ~15u;

    serialize_deopt_meta(prog, plan, true, spill_base, -scratch_low, raw.data());

    // Under `Avx2_256`, emit VEX-128 scalar FP to eliminate AVX/SSE transition stalls!
    const bool use_vex = (opts.simd_mode == SimdMode::Avx2_256);

    X64Emitter e{
        prog,
        spec,
        plan,
        out,
        inspect_out,
        raw,
        fxs,
        pc_marks,
        use_vex,
        cp_bytes,
        spill_base,
        scratch_low,
        save_base,
        0,
        0
    };

    auto emit_alu_imm = [&](uint8_t ext, uint8_t reg, int32_t imm, const char* m) noexcept {
        if (imm >= -128 && imm <= 127) {
            e.emit_b(
                {X64Emitter::rex(true, 0, reg),
                 0x83,
                 uint8_t(ext | (reg & 7u)),
                 uint8_t(int8_t(imm))},
                m
            );
        } else {
            const uint32_t u = uint32_t(imm);
            e.emit_b(
                {X64Emitter::rex(true, 0, reg),
                 0x81,
                 uint8_t(ext | (reg & 7u)),
                 uint8_t(u),
                 uint8_t(u >> 8),
                 uint8_t(u >> 16),
                 uint8_t(u >> 24)},
                m
            );
        }
    };
    auto emit_ucomisd = [&](uint8_t rf, uint8_t rmf, const char* m) noexcept {
        if (use_vex)
            e.vex_rr(false, 1u, 1u, false, 0x2Eu, rf, 0u, rmf, m);
        else
            e.sse_rr(0x66u, false, 0x2Eu, rf, rmf, m);
    };

    e.emit_bytes("push rbp", 0x55);
    e.emit_bytes("mov rbp, rsp", 0x48, 0x89, 0xE5);
    if (fb > 0) emit_alu_imm(0xE8u, 4, int32_t(fb), "sub rsp, fb");
    for (uint8_t i = 0; i < nsg; ++i) {
        const auto disp = -static_cast<int32_t>((i + 1u) * 8u);
        e.mem64(0x89, sg[i], 5, disp, "save callee");
    }

    auto gpr_mem = [&](bool load, uint8_t r, uint8_t base, int32_t off, const char* m) noexcept {
        e.emit_mem(0, true, true, load ? 0x8Bu : 0x89u, 0, false, r, base, off, m);
    };
    auto emit_pmove = [&](bool flt, const MoveLoc& dst, const MoveLoc& src) noexcept {
        struct FrameAddr {
            uint8_t base;
            int32_t off;
        };
        auto addr = [&](const MoveLoc& m) noexcept -> FrameAddr {
            if (m.tag == 2u) return {4u, m.offset};
            if (m.tag == 1u) return {5u, 16 + m.offset};
            return {5u, -(spill_base + m.offset)};
        };
        auto load_into = [&](uint8_t r) noexcept {
            if (src.kind == MoveLoc::Kind::Reg) {
                if (flt)
                    e.mov_f(r, src.reg);
                else if (r != src.reg)
                    e.rex_rr(0x89, src.reg, r, "mov pmove");
            } else if (src.kind == MoveLoc::Kind::Remat) {
                const auto rv = static_cast<uint16_t>(src.offset);
                flt ? e.emit_remat_f(rv, r) : e.emit_remat_g(rv, r);
            } else {
                const FrameAddr a = addr(src);
                flt ? e.load_f_mem(r, a.base, a.off, "ld pmove_xmm") :
                      gpr_mem(true, r, a.base, a.off, "ld pmove_gpr");
            }
        };
        if (dst.kind == MoveLoc::Kind::Reg) return load_into(dst.reg);
        const uint8_t sc   = flt ? 14u : 10u;
        const uint8_t sreg = (src.kind == MoveLoc::Kind::Reg) ? src.reg : sc;
        if (src.kind != MoveLoc::Kind::Reg) load_into(sc);
        const FrameAddr da = addr(dst);
        flt ? e.store_f_mem(sreg, da.base, da.off, "st pmove_xmm") :
              gpr_mem(false, sreg, da.base, da.off, "st pmove_gpr");
    };
    auto xfer_call_saves = [&](bool ld, const CallSaveMasks& sv) noexcept {
        int32_t sslot = 0;
        auto    soff  = [&]() noexcept { return -(save_base + (sslot++) * 8); };
        for (uint8_t r = 0; r < 16; ++r)
            if ((sv.gpr >> r) & 1u)
                gpr_mem(ld, r, 5, soff(), ld ? "rest caller_gpr" : "save caller_gpr");
        for (uint8_t r = 0; r < 16; ++r)
            if ((sv.fpr64 >> r) & 1u) {
                const int32_t foff = soff();
                ld ? e.load_f_mem(r, 5, foff, "rest caller_xmm") :
                     e.store_f_mem(r, 5, foff, "save caller_xmm");
            }
    };
    emit_abi_moves(AbiMoveDir::Params, e, {}, 10u, 14u, emit_pmove);

    auto emit_jmp = [&](uint16_t lbl) noexcept {
        const uint32_t di  = inspect_out ? uint32_t(inspect_out->disasm.size()) : 0u;
        const uint32_t off = e.emit_b_lbl({0xE9, 0, 0, 0, 0}, "jmp", lbl);
        (void)fxs.push_back({off, di, lbl, 0});
    };
    auto emit_epilogue = [&]() noexcept {
        for (uint8_t i = 0; i < nsg; ++i) {
            const int32_t disp = -static_cast<int32_t>((i + 1u) * 8u);
            e.mem64(0x8B, sg[i], 5, disp, "rest callee");
        }
        e.emit_bytes("leave; ret", 0x48, 0x89, 0xEC, 0x5D, 0xC3);
    };

    static constexpr uint8_t X64_JCC[10]
        = {0x84, 0x85, 0x8C, 0x8E, 0x8F, 0x8D, 0x82, 0x86, 0x87, 0x83};
    static constexpr uint8_t X64_SETCC[10]
        = {0x94, 0x95, 0x9C, 0x9E, 0x9F, 0x9D, 0x92, 0x96, 0x97, 0x93};

    bool recorded_hot_end = false;
    for (const auto& blk : plan.layout) {
        if (blk.is_cold && !recorded_hot_end) {
            out.hot_code_bytes = e.code_pos();
            recorded_hot_end   = true;
        }
        for (uint32_t idx = blk.start; idx < blk.end; ++idx) {
            if (arena.oom()) {
                out.error = "COMPILE_ARENA_OOM";
                return;
            }
            const auto& ins = prog.insts[idx];
            e.ssa           = ins.ssa_id;
            e.line          = ins.py_line;
            switch (ins.op) {
            case MachOp::Label:
                if (ins.target_label < loff.size()) loff[ins.target_label] = e.code_pos();
                break;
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
            case MachOp::LoadI64:
            case MachOp::LoadU32:
            case MachOp::LoadS32:
            case MachOp::LoadU16:
            case MachOp::LoadS16:
            case MachOp::LoadU8:
            case MachOp::LoadS8: {
                const uint8_t b = e.ld_g(ins.lhs, 10), d = plan.dst_reg(ins.dst, 11);
                const bool    w64 = (ins.op != MachOp::LoadU32);
                const bool    two
                    = (ins.op == MachOp::LoadU16 || ins.op == MachOp::LoadS16
                       || ins.op == MachOp::LoadU8 || ins.op == MachOp::LoadS8);
                const uint8_t op1 = two ? 0x0Fu : (ins.op == MachOp::LoadS32 ? 0x63u : 0x8Bu);
                const uint8_t op2 = (ins.op == MachOp::LoadU16) ? 0xB7u :
                                    (ins.op == MachOp::LoadS16) ? 0xBFu :
                                    (ins.op == MachOp::LoadS8)  ? 0xBEu :
                                                                  0xB6u;
                const char*   mn  = (ins.op == MachOp::LoadI64) ? "mov r64,[m]" :
                                    (ins.op == MachOp::LoadU32) ? "mov r32,[m]" :
                                    (ins.op == MachOp::LoadS32) ? "movsxd" :
                                    (ins.op == MachOp::LoadU16) ? "movzx u16" :
                                    (ins.op == MachOp::LoadS16) ? "movsx s16" :
                                    (ins.op == MachOp::LoadS8)  ? "movsx s8" :
                                                                  "movzx u8";
                e.emit_mem(0, w64, w64, op1, op2, two, d, b, ins.imm32, mn);
                e.st_g(ins.dst, d);
                break;
            }
            case MachOp::StoreI64:
            case MachOp::StoreI32:
            case MachOp::StoreI16:
            case MachOp::StoreU8: {
                const uint8_t b = e.ld_g(ins.lhs, 10), v = e.ld_g(ins.rhs, 11);
                const bool    is64 = (ins.op == MachOp::StoreI64);
                const bool    is16 = (ins.op == MachOp::StoreI16);
                const bool    is8  = (ins.op == MachOp::StoreU8);
                const uint8_t pfx  = is16 ? 0x66u : 0u;
                const uint8_t op   = is8 ? 0x88u : 0x89u;
                const char*   mn   = is64 ? "mov [m],r64" :
                                     is16 ? "mov [m],r16" :
                                     is8  ? "mov [m],r8" :
                                            "mov [m],r32";
                e.emit_mem(pfx, is64, is64 || is8, op, 0, false, v, b, ins.imm32, mn);
                break;
            }
            case MachOp::LoadF64: {
                const uint8_t b = e.ld_g(ins.lhs, 10);
                const uint8_t d = plan.dst_reg(ins.dst, 14);
                e.load_f_mem(d, b, ins.imm32, use_vex ? "vmovsd xmm,[m]" : "movsd xmm,[m]");
                if (plan.vregs[ins.dst].spilled) e.st_f(ins.dst, d);
                break;
            }
            case MachOp::LoadF32AsF64: {
                const uint8_t b = e.ld_g(ins.lhs, 10);
                const uint8_t d = plan.dst_reg(ins.dst, 14);
                if (use_vex) {
                    e.vex_rr(false, 1u, 1u, false, 0x57u, d, d, d, "vxorpd");
                    e.vex_mem(false, 2u, 1u, false, 0x5Au, d, d, b, ins.imm32, "vcvtss2sd xmm,[m]");
                } else {
                    e.emit_mem(
                        0xF3u, false, false, 0x0Fu, 0x5Au, true, d, b, ins.imm32, "cvtss2sd xmm,[m]"
                    );
                }
                if (plan.vregs[ins.dst].spilled) e.st_f(ins.dst, d);
                break;
            }
            case MachOp::StoreF64: {
                const uint8_t b = e.ld_g(ins.lhs, 10);
                const uint8_t v = e.ld_f(ins.rhs, 14);
                e.store_f_mem(v, b, ins.imm32, use_vex ? "vmovsd [m],xmm" : "movsd [m],xmm");
                break;
            }
            case MachOp::StoreF64AsF32: {
                const uint8_t b = e.ld_g(ins.lhs, 10);
                const uint8_t v = e.ld_f(ins.rhs, 15);
                if (use_vex) {
                    e.vex_sd(0x5Au, 14u, v, v, "vcvtsd2ss");
                    e.vex_mem(false, 2u, 1u, false, 0x11u, 14u, 0u, b, ins.imm32, "vmovss [m],xmm");
                } else {
                    e.sse_sd(0x5Au, 14u, v, "cvtsd2ss");
                    e.emit_mem(
                        0xF3u, false, false, 0x0Fu, 0x11u, true, 14u, b, ins.imm32, "movss [m],xmm"
                    );
                }
                break;
            }
            case MachOp::AddImmI64:
            case MachOp::AndImmI64: {
                const uint8_t a = e.ld_g(ins.lhs, 10);
                const uint8_t d = plan.vregs[ins.dst].spilled ? 10 : plan.vregs[ins.dst].phys_reg;
                if (d != a) e.rex_rr(0x89, a, d, "mov");
                const uint8_t ext = (ins.op == MachOp::AndImmI64) ? 0xE0u : 0xC0u;
                emit_alu_imm(
                    ext, d, ins.imm32, ins.op == MachOp::AndImmI64 ? "and imm" : "add imm"
                );
                if (plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d);
                break;
            }
            case MachOp::ShiftImmI64: {
                const uint8_t a = e.ld_g(ins.lhs, 10),
                              d = plan.vregs[ins.dst].spilled ? 10 : plan.vregs[ins.dst].phys_reg;
                if (d != a) e.rex_rr(0x89, a, d, "mov");
                const uint8_t sh = uint8_t(ins.imm32 & 63);
                if (sh != 0) {
                    const uint8_t ext = (ins.aux == uint8_t(ShiftKind::Shl)) ?
                                            0xE0u :
                                            (ins.aux == uint8_t(ShiftKind::ShrU) ? 0xE8u : 0xF8u);
                    e.emit_b(
                        {X64Emitter::rex(true, 0, d), 0xC1, uint8_t(ext | (d & 7u)), sh},
                        "shift imm"
                    );
                }
                if (plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d);
                break;
            }
            case MachOp::AddI64:
            case MachOp::SubI64:
            case MachOp::AndI64:
            case MachOp::OrI64:
            case MachOp::XorI64:
            case MachOp::AddI64Ovf:
            case MachOp::SubI64Ovf: {
                const uint8_t a = e.ld_g(ins.lhs, 10);
                uint8_t       b = e.ld_g(ins.rhs, 11);
                const uint8_t d = plan.vregs[ins.dst].spilled ? 10 : plan.vregs[ins.dst].phys_reg;
                if (d != a) {
                    if (d == b) {
                        e.rex_rr(0x89, b, 11, "mov r11");
                        b = 11;
                    }
                    e.rex_rr(0x89, a, d, "mov");
                }
                const uint8_t op = (ins.op == MachOp::SubI64 || ins.op == MachOp::SubI64Ovf) ?
                                       0x29 :
                                       (ins.op == MachOp::AndI64 ?
                                            0x21 :
                                            (ins.op == MachOp::OrI64 ?
                                                 0x09 :
                                                 (ins.op == MachOp::XorI64 ? 0x31 : 0x01)));
                e.rex_rr(op, b, d, "alu64");
                if (plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d);
                if (ins.op == MachOp::AddI64Ovf || ins.op == MachOp::SubI64Ovf)
                    e.jcc32(0x80, ins.target_label, "jo");
                break;
            }
            case MachOp::MulI64:
            case MachOp::MulI64Ovf: {
                const uint8_t a = e.ld_g(ins.lhs, 10);
                uint8_t       b = e.ld_g(ins.rhs, 11);
                const uint8_t d = plan.vregs[ins.dst].spilled ? 10 : plan.vregs[ins.dst].phys_reg;
                if (d != a) {
                    if (d == b) {
                        e.rex_rr(0x89, b, 11, "mov r11");
                        b = 11;
                    }
                    e.rex_rr(0x89, a, d, "mov");
                }
                e.sse_rr(0, true, 0xAF, d, b, "imul");
                if (plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d);
                if (ins.op == MachOp::MulI64Ovf) e.jcc32(0x80, ins.target_label, "jo");
                break;
            }
            case MachOp::ShlI64:
            case MachOp::SarI64: {
                uint8_t       a = e.ld_g(ins.lhs, 10);
                const uint8_t b = e.ld_g(ins.rhs, 11);
                const uint8_t d = plan.vregs[ins.dst].spilled ? 10 : plan.vregs[ins.dst].phys_reg;
                if (a == 1) {
                    e.rex_rr(0x89, 1, 10, "mov r10, rcx");
                    a = 10;
                }
                if (b != 1) e.rex_rr(0x89, b, 1, "mov rcx");
                if (d != a) e.rex_rr(0x89, a, d, "mov");
                const uint8_t ext = (ins.op == MachOp::ShlI64) ? 0xE0u : 0xF8u;
                const uint8_t mr  = static_cast<uint8_t>(ext | (d & 7u));
                e.emit_b(
                    {X64Emitter::rex(true, 0, d), 0xD3, mr},
                    ins.op == MachOp::ShlI64 ? "shl cl" : "sar cl"
                );
                if (plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d);
                break;
            }
            case MachOp::NegI64: {
                const uint8_t a = e.ld_g(ins.lhs, 10),
                              d = plan.vregs[ins.dst].spilled ? 10 : plan.vregs[ins.dst].phys_reg;
                if (d != a) e.rex_rr(0x89, a, d, "mov");
                e.emit_bytes("neg", X64Emitter::rex(true, 0, d), 0xF7, uint8_t(0xD8u | (d & 7u)));
                if (plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d);
                break;
            }
            case MachOp::SelectI64: {
                const uint8_t rc = e.ld_g(ins.fn_vreg, 10);
                e.rex_rr(0x85, rc, rc, "test cond");
                uint8_t       a = e.ld_g(ins.lhs, 10, /*preserve_flags=*/true);
                const uint8_t b = e.ld_g(ins.rhs, 11, /*preserve_flags=*/true);
                const uint8_t d = plan.vregs[ins.dst].spilled ? 11 : plan.vregs[ins.dst].phys_reg;
                if (d != b) {
                    if (d == a) {
                        e.rex_rr(0x89, a, 10, "mov r10");
                        a = 10;
                    }
                    e.rex_rr(0x89, b, d, "mov");
                }
                e.sse_rr(0, true, 0x45, d, a, "cmovnz");
                if (plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d);
                break;
            }
            case MachOp::CvtI64ToF64: {
                const uint8_t a = e.ld_g(ins.lhs, 10);
                const uint8_t d = plan.vregs[ins.dst].spilled ? 14 : plan.vregs[ins.dst].phys_reg;
                if (use_vex) {
                    e.vex_rr(false, 1u, 1u, false, 0x57u, d, d, d, "vxorpd");
                    e.vex_rr(false, 3u, 1u, true, 0x2Au, d, d, a, "vcvtsi2sd");
                } else {
                    e.sse_rr(0xF2, true, 0x2A, d, a, "cvtsi2sd");
                }
                if (plan.vregs[ins.dst].spilled) e.st_f(ins.dst, d);
                break;
            }
            case MachOp::BitcastF64ToI64: {
                const uint8_t a = e.ld_f(ins.lhs, 14);
                const uint8_t d = plan.vregs[ins.dst].spilled ? 10 : plan.vregs[ins.dst].phys_reg;
                if (use_vex)
                    e.vex_rr(false, 1u, 1u, true, 0x7Eu, a, 0u, d, "vmovq r64, xmm");
                else
                    e.sse_rr(0x66, true, 0x7E, a, d, "movq r64, xmm");
                if (plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d);
                break;
            }
            case MachOp::AddF64:
            case MachOp::SubF64:
            case MachOp::MulF64:
            case MachOp::DivF64: {
                const uint8_t fa   = e.ld_f(ins.lhs, 14);
                uint8_t       fb_r = e.ld_f(ins.rhs, 15);
                const uint8_t fd = plan.vregs[ins.dst].spilled ? 14 : plan.vregs[ins.dst].phys_reg;
                const uint8_t op
                    = ins.op == MachOp::AddF64 ?
                          0x58 :
                          (ins.op == MachOp::SubF64 ? 0x5C :
                                                      (ins.op == MachOp::MulF64 ? 0x59 : 0x5E));
                if (use_vex) {
                    e.vex_sd(op, fd, fa, fb_r, "vfop_sd");
                } else {
                    if (fd != fa) {
                        if (fd == fb_r) {
                            e.sse_sd(0x10, 15, fb_r, "movsd xmm15");
                            fb_r = 15;
                        }
                        e.sse_sd(0x10, fd, fa, "movsd");
                    }
                    e.sse_sd(op, fd, fb_r, "fop_sd");
                }
                if (plan.vregs[ins.dst].spilled) e.st_f(ins.dst, fd);
                break;
            }
            case MachOp::SqrtF64: {
                const uint8_t fa = e.ld_f(ins.lhs, 14),
                              fd = plan.vregs[ins.dst].spilled ? 14 : plan.vregs[ins.dst].phys_reg;
                if (use_vex)
                    e.vex_sd(0x51u, fd, fa, fa, "vsqrtsd");
                else
                    e.sse_sd(0x51, fd, fa, "sqrtsd");
                if (plan.vregs[ins.dst].spilled) e.st_f(ins.dst, fd);
                break;
            }
            case MachOp::NegF64:
            case MachOp::AbsF64: {
                const uint8_t fa = e.ld_f(ins.lhs, 14),
                              fd = plan.vregs[ins.dst].spilled ? 14 : plan.vregs[ins.dst].phys_reg;
                if (use_vex)
                    e.vex_rr(false, 1u, 1u, true, 0x7Eu, fa, 0u, 10u, "vmovq r10, xmm");
                else
                    e.sse_rr(0x66, true, 0x7E, fa, 10, "movq r10, xmm");
                e.emit_b(
                    {0x49, 0x0F, 0xBA, uint8_t(ins.op == MachOp::NegF64 ? 0xFAu : 0xF2u), 0x3F},
                    ins.op == MachOp::NegF64 ? "btc r10,63" : "btr r10,63"
                );
                if (use_vex)
                    e.vex_rr(false, 1u, 1u, true, 0x6Eu, fd, 0u, 10u, "vmovq xmm, r10");
                else
                    e.sse_rr(0x66, true, 0x6E, fd, 10, "movq xmm, r10");
                if (plan.vregs[ins.dst].spilled) e.st_f(ins.dst, fd);
                break;
            }
            case MachOp::SelectF64: {
                const uint8_t fa = e.ld_f(ins.lhs, 14), fb_r = e.ld_f(ins.rhs, 15);
                if (fa != 14) e.mov_f(14, fa);
                if (fb_r != 15) e.mov_f(15, fb_r);
                const uint8_t rc = e.ld_g(ins.fn_vreg, 10);
                e.rex_rr(0x85, rc, rc, "test cond");
                const uint32_t jnz_di  = inspect_out ? uint32_t(inspect_out->disasm.size()) : 0u;
                const uint32_t jnz_off = e.emit_bytes("jnz +skip", 0x75, 0x00);
                e.mov_f(14, 15);
                const uint8_t rel8 = static_cast<uint8_t>(e.code_pos() - (jnz_off + 2u));
                if (size_t(cp_bytes) + size_t(jnz_off) + 2u <= raw.size()) {
                    raw[size_t(cp_bytes) + size_t(jnz_off) + 1u] = rel8;
                    if (inspect_out && jnz_di < inspect_out->disasm.size()) [[unlikely]] {
                        try {
                            inspect_out->disasm[jnz_di].hex_bytes
                                = hex_enc(raw.data() + cp_bytes + jnz_off, 2);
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
                const uint8_t a = e.ld_g(ins.lhs, 10), b = e.ld_g(ins.rhs, 11),
                              d = plan.vregs[ins.dst].spilled ? 10 : plan.vregs[ins.dst].phys_reg;
                e.rex_rr(0x39, b, a, "cmp");
                e.emit_bytes("setcc r10b", 0x41, 0x0F, X64_SETCC[uint8_t(ins.cond)], 0xC2);
                e.sse_rr(0, true, 0xB6, d, 10, "movzx r64, r10b");
                if (plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d);
                break;
            }
            case MachOp::CmpF64: {
                const uint8_t fa = e.ld_f(ins.lhs, 14), fb_r = e.ld_f(ins.rhs, 15),
                              d = plan.vregs[ins.dst].spilled ? 10 : plan.vregs[ins.dst].phys_reg;
                if (ins.cond == CondCode::Lt || ins.cond == CondCode::Le) {
                    emit_ucomisd(fb_r, fa, "ucomisd b, a");
                    e.emit_b(
                        {0x41, 0x0F, uint8_t(ins.cond == CondCode::Lt ? 0x97u : 0x93u), 0xC2},
                        "seta/ae r10b"
                    );
                } else if (ins.cond == CondCode::Gt || ins.cond == CondCode::Ge) {
                    emit_ucomisd(fa, fb_r, "ucomisd a, b");
                    e.emit_b(
                        {0x41, 0x0F, uint8_t(ins.cond == CondCode::Gt ? 0x97u : 0x93u), 0xC2},
                        "seta/ae r10b"
                    );
                } else if (ins.cond == CondCode::Eq) {
                    emit_ucomisd(fa, fb_r, "ucomisd a, b");
                    e.emit_b(
                        {0x41, 0x0F, 0x94, 0xC2, 0x41, 0x0F, 0x9B, 0xC3, 0x45, 0x20, 0xDA},
                        "sete&setnp"
                    );
                } else {
                    emit_ucomisd(fa, fb_r, "ucomisd a, b");
                    e.emit_b(
                        {0x41, 0x0F, 0x95, 0xC2, 0x41, 0x0F, 0x9A, 0xC3, 0x45, 0x08, 0xDA},
                        "setne|setp"
                    );
                }
                e.sse_rr(0, true, 0xB6, d, 10, "movzx r64, r10b");
                if (plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d);
                break;
            }
            case MachOp::Jump: emit_jmp(ins.target_label); break;
            case MachOp::BranchZero:
            case MachOp::BranchNonZero: {
                const uint8_t r = e.ld_g(ins.lhs, 10);
                e.rex_rr(0x85, r, r, "test");
                e.jcc32(
                    ins.op == MachOp::BranchNonZero ? 0x85 : 0x84,
                    ins.target_label,
                    ins.op == MachOp::BranchNonZero ? "jnz" : "jz"
                );
                break;
            }
            case MachOp::BranchCmpI64: {
                const uint8_t a = e.ld_g(ins.lhs, 10), b = e.ld_g(ins.rhs, 11);
                e.rex_rr(0x39, b, a, "cmp");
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
                    e.emit_bytes("jp +6", 0x7A, 0x06);
                    e.jcc32(0x84, ins.target_label, "je");
                } else {
                    emit_ucomisd(fa, fb_r, "ucomisd a, b");
                    e.jcc32(0x8A, ins.target_label, "jp");
                    e.jcc32(0x85, ins.target_label, "jne");
                }
                break;
            }
            case MachOp::CallConstPtrI64:
            case MachOp::CallConstPtrF64:
            case MachOp::CallConstPtrBoxF64:
            case MachOp::CallIndirectI64:
            case MachOp::CallSelfI64: {
                const auto sv      = plan.call_saves[idx];
                const auto args    = prog.call_args_of(ins);
                const bool ret_flt = mach_op_dst_bank(ins) == OpBank::Fpr64;

                xfer_call_saves(false, sv);
                const uint8_t indirect_source
                    = (ins.op == MachOp::CallIndirectI64) ? e.ld_g(ins.lhs, 11) : 11u;
                if (ins.op == MachOp::CallIndirectI64 && indirect_source != 11u) {
                    e.rex_rr(0x89, indirect_source, 11u, "mov r11, target");
                }
                emit_abi_moves(AbiMoveDir::CallArgs, e, args, 10u, 14u, emit_pmove);

                if (ins.op == MachOp::CallIndirectI64) {
                    e.emit_bytes("call r11", 0x41, 0xFF, 0xD3);
                } else if (ins.op == MachOp::CallSelfI64) {
                    const int64_t rel64 = -static_cast<int64_t>(e.code_pos() + 5u);
                    if (rel64 < INT32_MIN || rel64 > INT32_MAX) {
                        out.error = "BRANCH_DISP_OVERFLOW_X86_64";
                        return;
                    }
                    const auto rel = static_cast<uint32_t>(static_cast<int32_t>(rel64));
                    e.emit_b(
                        {0xE8,
                         static_cast<uint8_t>(rel),
                         static_cast<uint8_t>(rel >> 8),
                         static_cast<uint8_t>(rel >> 16),
                         static_cast<uint8_t>(rel >> 24)},
                        "call self"
                    );
                } else {
                    const int32_t disp = static_cast<int32_t>(ins.const_idx * 8u)
                                         - static_cast<int32_t>(raw.size() + 6u);
                    const auto    du   = static_cast<uint32_t>(disp);
                    e.emit_b(
                        {0xFF,
                         0x15,
                         static_cast<uint8_t>(du),
                         static_cast<uint8_t>(du >> 8),
                         static_cast<uint8_t>(du >> 16),
                         static_cast<uint8_t>(du >> 24)},
                        "call [rip]"
                    );
                }

                if (ins.dst != kInvalidVReg) {
                    if (ret_flt)
                        e.mov_f(14, 0);
                    else
                        e.rex_rr(0x89, 0, 10, "mov r10, rax");
                }
                xfer_call_saves(true, sv);
                if (ins.dst != kInvalidVReg) {
                    if (ret_flt)
                        e.st_f(ins.dst, 14);
                    else
                        e.st_g(ins.dst, 10);
                }
                break;
            }
            case MachOp::MemBarrier: {
                if (ins.aux == 0u || ins.aux >= 3u) { e.emit_bytes("mfence", 0x0F, 0xAE, 0xF0); }
                break;
            }
            case MachOp::DeoptSpill: {
                const auto pid = static_cast<uint32_t>(ins.imm32);
                e.emit_b(
                    {0x41,
                     0xBA,
                     static_cast<uint8_t>(pid),
                     static_cast<uint8_t>(pid >> 8),
                     static_cast<uint8_t>(pid >> 16),
                     static_cast<uint8_t>(pid >> 24)},
                    "mov r10d, plan_idx"
                );
                const uint32_t di
                    = inspect_out ? static_cast<uint32_t>(inspect_out->disasm.size()) : 0u;
                const uint32_t coff = e.emit_b_lbl({0xE8, 0, 0, 0, 0}, "call", deopt_bridge_lbl);
                (void)fxs.push_back({coff, di, deopt_bridge_lbl, 0});
                break;
            }
            case MachOp::RetI64: {
                if (ins.lhs != kInvalidVReg) {
                    const uint8_t r = e.ld_g(ins.lhs, 10);
                    if (r != 0) e.rex_rr(0x89, r, 0, "mov rax");
                }
                emit_epilogue();
                break;
            }
            case MachOp::RetF64: {
                if (ins.lhs != kInvalidVReg) {
                    const uint8_t r = e.ld_f(ins.lhs, 14);
                    e.mov_f(0, r);
                }
                emit_epilogue();
                break;
            }
            default: break;
            }
        }
        if (blk.fallthrough_lbl != 0xFFFF) emit_jmp(blk.fallthrough_lbl);
    }
    if (!prog.deopt_plans.empty()) {
        if (!recorded_hot_end) {
            out.hot_code_bytes = e.code_pos();
            recorded_hot_end   = true;
        }
        e.ssa                  = 0;
        e.line                 = 0;
        loff[deopt_bridge_lbl] = e.code_pos();
        const int32_t disp     = static_cast<int32_t>(prog.deopt_meta_cp_start * 8u)
                                 - static_cast<int32_t>(raw.size() + 7u);
        const auto    du       = static_cast<uint32_t>(disp);
        e.emit_b(
            {0x4C,
             0x8D,
             0x1D,
             static_cast<uint8_t>(du),
             static_cast<uint8_t>(du >> 8),
             static_cast<uint8_t>(du >> 16),
             static_cast<uint8_t>(du >> 24)},
            "lea r11, [rip+meta]"
        );
        const uint32_t joff = e.emit_bytes("jmp slab_trampoline", 0xE9, 0, 0, 0, 0);
        (void)tramp_relocs.push_back(joff + 1u);
    }
    if (arena.oom()) {
        out.error = "COMPILE_ARENA_OOM";
        return;
    }
    if (!recorded_hot_end) out.hot_code_bytes = e.code_pos();

    uint8_t* const code_base = raw.data() + cp_bytes;
    const size_t   csz       = raw.size() - cp_bytes;
    for (const auto& fx : fxs) {
        if (fx.lbl >= loff.size() || loff[fx.lbl] == 0xFFFFFFFFu) {
            out.error = "UNRESOLVED_LABEL_X86_64";
            return;
        }
        const uint32_t len = (fx.kind == 0) ? 5u : 6u;
        if (size_t(fx.off) + len > csz) {
            out.error = "COMPILE_ARENA_OOM";
            return;
        }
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
    out.raw_buffer   = raw.span();
    out.tramp_relocs = tramp_relocs.span();
    out.pc_marks     = pc_marks.span();
}

}   // namespace v16::substrate::detail
